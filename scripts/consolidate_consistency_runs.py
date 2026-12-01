"""
Consolidate 3 self-consistency runs into one canonical record per (segment_id, direction).

Field strategies:
  - Provenance/identity fields: run 1 value unchanged
  - speech_act_intent: list, exact-match dedup across 3 runs
  - mandatory_cultural_constraints + checklist_layer_*: semantic dedup via LaBSE (cosine >= threshold)
  - conversation_context, user_b_context: pick run with highest (sim_to_source - sim_to_checklist)
  - verification_prompt: rebuild from merged checklist items, normalize "interpreter's response" -> "translation"
  - consistency_run_id / consistency_temperature: dropped
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PAIRS = ["ar-bn", "ar-id", "ar-ko", "bn-id", "bn-ko", "id-ko"]
DEDUP_THRESHOLD = 0.80

# Taken verbatim from run 1
RUN1_FIELDS = [
    "seed_file",
    "seed_split",
    "seed_row_id",
    "Category",
    "Source Concept (Original Source Language)",
    "Verification Goal (Target Receiver)",
    'Linguistic/Cultural "Trap"',
    "source_language",
    "target_language",
    "source_language_code",
    "target_language_code",
    "direction",
    "lang_pair",
    "segment_file",
    "segment_id",
    "source_text",
    "reference_target_text",
    "pragmatic_analysis",
    "semantic_core",
    "context_window_summary",
    "user_a_context",
    "reasons",
    "source_row",
]

# List fields that get semantic dedup
CHECKLIST_FIELDS = [
    "mandatory_cultural_constraints",
    "checklist_layer_1_semantic_core",
    "checklist_layer_2_pragmatic_function",
    "checklist_layer_3_cultural_social_constraints",
]

_model = None


def _load_labse():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("sentence-transformers/LaBSE")
    return _model


def _embed(texts: List[str]) -> np.ndarray:
    """Embed texts with LaBSE; returns L2-normalized vectors, shape (N, D)."""
    model = _load_labse()
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def _semantic_dedup(items: List[str], threshold: float) -> List[str]:
    """Greedy dedup: drop items whose cosine similarity to any already-kept item exceeds threshold.
    Items earlier in the list (run 1 first) take priority."""
    if not items:
        return []
    vecs = _embed(items)
    kept: List[str] = []
    kept_vecs: List[np.ndarray] = []
    for item, vec in zip(items, vecs):
        if all(_cosine(vec, kv) < threshold for kv in kept_vecs):
            kept.append(item)
            kept_vecs.append(vec)
    return kept


def _merge_list_field(runs: List[dict], field: str, threshold: float) -> List[str]:
    """Pool items from all runs (run 1 first), exact-dedup then semantic-dedup."""
    seen_exact: set = set()
    pooled: List[str] = []
    for run in runs:
        for item in run.get(field, []):
            if item not in seen_exact:
                seen_exact.add(item)
                pooled.append(item)
    return _semantic_dedup(pooled, threshold)


def _checklist_anchor(merged: Dict[str, List[str]]) -> np.ndarray:
    """Mean of per-item embeddings across all merged checklist fields, then L2-normalize."""
    items = []
    for field in CHECKLIST_FIELDS:
        items.extend(merged.get(field, []))
    if not items:
        return np.zeros(768)
    vecs = _embed(items)
    mean = vecs.mean(axis=0)
    norm = np.linalg.norm(mean)
    return mean / norm if norm > 0 else mean


def _select_by_score(
    candidates: List[str],
    source_vec: np.ndarray,
    checklist_vec: np.ndarray,
) -> str:
    """Pick candidate with highest (sim_to_source - sim_to_checklist)."""
    if len(candidates) == 1:
        return candidates[0]
    cand_vecs = _embed(candidates)
    scores = [
        _cosine(v, source_vec) - _cosine(v, checklist_vec)
        for v in cand_vecs
    ]
    return candidates[int(np.argmax(scores))]


def _normalize_verification_text(text: str) -> str:
    """Standardize interpreter-output references to 'the translation'."""
    text = re.sub(r"the interpreter'?s (response|translation)", "the translation", text, flags=re.IGNORECASE)
    text = re.sub(r"interpreter'?s (response|translation)", "translation", text, flags=re.IGNORECASE)
    # Guard: keep "User B's response" / "target recipient's response" intact
    return text


def _build_verification_prompt(merged: Dict[str, List[str]]) -> str:
    """Numbered list from all merged checklist items, normalized."""
    items = []
    for field in CHECKLIST_FIELDS:
        items.extend(merged.get(field, []))
    lines = [f"{i}. {_normalize_verification_text(item)}" for i, item in enumerate(items, 1)]
    return "\n".join(lines)


def _merge_speech_act_intent(runs: List[dict]) -> List[str]:
    seen: List[str] = []
    for run in runs:
        val = run.get("speech_act_intent", "")
        if val and val not in seen:
            seen.append(val)
    return seen


def consolidate_group(runs: List[dict], threshold: float) -> dict:
    runs = sorted(runs, key=lambda r: r.get("consistency_run_id", 1))
    run1 = runs[0]

    record: dict = {k: run1[k] for k in RUN1_FIELDS if k in run1}

    # speech_act_intent -> deduplicated list
    record["speech_act_intent"] = _merge_speech_act_intent(runs)

    # Checklist fields: semantic dedup
    merged: Dict[str, List[str]] = {}
    for field in CHECKLIST_FIELDS:
        merged[field] = _merge_list_field(runs, field, threshold)
    record.update(merged)

    # Anchors for context selection
    source_text = run1.get("source_text", "")
    source_vec = _embed([source_text])[0]
    checklist_vec = _checklist_anchor(merged)

    # conversation_context: closest to source, furthest from checklist
    record["conversation_context"] = _select_by_score(
        [r.get("conversation_context", "") for r in runs],
        source_vec,
        checklist_vec,
    )

    # user_b_context: same criterion
    record["user_b_context"] = _select_by_score(
        [r.get("user_b_context", "") for r in runs],
        source_vec,
        checklist_vec,
    )

    # verification_prompt: rebuilt from merged checklists
    record["verification_prompt"] = _build_verification_prompt(merged)

    record["n_consistency_runs"] = len(runs)

    return record


def consolidate_pair(pair: str, base_dir: Path, threshold: float) -> int:
    in_path = base_dir / pair / "augmented_consistency.jsonl"
    out_path = base_dir / pair / "consolidated.jsonl"

    if not in_path.exists():
        print(f"  [{pair}] {in_path} not found, skipping")
        return 0

    groups: dict = defaultdict(list)
    with in_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            groups[(r["segment_id"], r["direction"])].append(r)

    incomplete = [(k, len(v)) for k, v in groups.items() if len(v) != 3]
    if incomplete:
        print(f"  [{pair}] warning: {len(incomplete)} group(s) with != 3 runs")

    records = [consolidate_group(runs, threshold) for runs in groups.values()]
    records.sort(key=lambda r: (r.get("segment_id", 0), r.get("direction", "")))

    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"  [{pair}] {len(records)} records -> {out_path.name}")
    return len(records)


def main():
    parser = argparse.ArgumentParser(description="Consolidate self-consistency runs into canonical records")
    parser.add_argument("--pairs", nargs="+", default=PAIRS)
    parser.add_argument(
        "--base-dir",
        default="outputs/opensubs_augmented/top500",
    )
    parser.add_argument(
        "--dedup-threshold",
        type=float,
        default=DEDUP_THRESHOLD,
        help=f"Cosine similarity threshold for semantic dedup (default: {DEDUP_THRESHOLD})",
    )
    args = parser.parse_args()

    base_dir = Path(args.base_dir)

    print("Loading LaBSE ...")
    _load_labse()
    print("LaBSE ready.\n")

    total = 0
    for pair in args.pairs:
        print(f"  [{pair}] consolidating ...")
        total += consolidate_pair(pair, base_dir, args.dedup_threshold)

    print(f"\nDone. {total} consolidated records written.")


if __name__ == "__main__":
    main()
