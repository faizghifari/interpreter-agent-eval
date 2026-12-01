"""Shared helpers for the reproduction scripts in scripts/reproduce/.

The release layout (see scripts/reproduce/README.md):
  <data>/single_turn/<src>_<tgt>.jsonl     6,000 single-turn scenarios (12 directions x 500)
  <data>/multi_turn/conversations.jsonl    600 real six-turn dialogues
  <data>/subsets/*.json                    record-id lists for the subset experiments

The interpreter systems below are the paper's ten single-turn systems with the settings of the paper's run
(provider "minimal" thinking, or the closest setting the provider supports).
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

REPO = Path(__file__).resolve().parents[2]

# slug -> (provider, model, thinking level, extra run_pipeline.py translate args)
SYSTEMS: Dict[str, tuple] = {
    "gemini-pro": ("gemini", "gemini-3.1-pro-preview", "low", ["--backend", "batch"]),
    "deepseek-v4-pro": ("openrouter", "deepseek/deepseek-v4-pro", "minimal", ["--concurrency", "10"]),
    "qwen3.5-flash": ("openrouter", "qwen/qwen3.5-flash-02-23", "minimal", ["--concurrency", "10"]),
    "gemini-flash-lite": ("gemini", "gemini-3.1-flash-lite-preview", "minimal", ["--backend", "batch"]),
    "gpt-5.4-mini": ("openai", "gpt-5.4-mini", "none", ["--backend", "batch"]),
    "deepseek-v4-flash": ("openrouter", "deepseek/deepseek-v4-flash", "minimal", ["--concurrency", "10"]),
    "google-web": ("google", "google-web", "none", ["--concurrency", "5"]),
    "nllb-200-3.3B": ("nllb", "default", "none", []),
    "aya": ("aya", "default", "none", []),
    "seamless-m4t-v2-large": ("seamless", "default", "none", []),
}
MODEL_ORDER = tuple(SYSTEMS)  # paper order (also the order of every per-system table)
LLM_INTERPRETERS = ("gemini-pro", "deepseek-v4-pro", "gemini-flash-lite", "gpt-5.4-mini", "deepseek-v4-flash",
                    "qwen3.5-flash", "aya")
LANGS = ("arb", "ben", "ind", "kor")
LANG_NAME = {"arb": "Arabic", "ben": "Bengali", "ind": "Indonesian", "kor": "Korean"}

# The paper's judge settings.
GEMINI_JUDGE_MODEL = "gemini-3.1-pro-preview"
GEMINI_JUDGE_THINKING = "low"
CLEF_MODEL = "Cloudflare/clef"
CLEF_THRESHOLD = 0.5  # met = P(true) >= 0.5

LAYERS = ("layer_1", "layer_2", "layer_3")
LAYER_FIELDS = {
    "layer_1": "checklist_layer_1_semantic_core",
    "layer_2": "checklist_layer_2_pragmatic_function",
    "layer_3": "checklist_layer_3_cultural_social_constraints",
}
DEDUP_THRESHOLD = 0.80  # LaBSE cosine; greedy, first occurrence kept
BOOTSTRAP_SEED = 20_260_730


# --------------------------------------------------------------------------------------------------------- io
def read_jsonl(path: Path | str) -> Iterator[Dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc


def write_jsonl(path: Path | str, rows: Iterable[Dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def write_json(path: Path | str, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def single_turn_files(data_dir: Path | str) -> List[Path]:
    files = sorted((Path(data_dir) / "single_turn").glob("*.jsonl"))
    if not files:
        raise SystemExit(f"no single-turn files in {Path(data_dir) / 'single_turn'}")
    return files


def record_id(row: Dict[str, Any]) -> str:
    """The pipeline's key for a single-turn scenario (pipeline/io.record_id)."""
    return f"{row['segment_id']}_{row['direction']}"


def load_subset(data_dir: Path | str, name: str) -> List[str]:
    return list(json.loads((Path(data_dir) / "subsets" / f"{name}.json").read_text(encoding="utf-8"))["record_ids"])


# ---------------------------------------------------------------------------------------------- checklists
def norm_criterion(text: str) -> str:
    """Normalize only known production wording variation and typography (for matching judge output to items)."""
    value = unicodedata.normalize("NFKC", str(text))
    value = value.replace("‘", "'").replace("’", "'")
    value = value.replace("“", '"').replace("”", '"')
    value = re.sub(r"\bthe interpreter['’]s response\b", "the translation", value, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", value).strip().lower()


_NUMBERED = re.compile(r"^\s*(\d+)\.\s?(.*)$")


def parse_verification_prompt(prompt: str) -> List[str]:
    """Numbered checklist -> list of items, in order (continuation lines are joined to their item)."""
    items: List[str] = []
    for line in (prompt or "").split("\n"):
        m = _NUMBERED.match(line)
        if m and int(m.group(1)) == len(items) + 1:
            items.append(m.group(2).strip())
        elif line.strip() and items:
            items[-1] = (items[-1] + "\n" + line).strip()
    return items


def language_checks(rec: Dict[str, Any]) -> tuple[Optional[dict], Optional[dict], bool]:
    """(translation check, response check, passed) from a judged record; checks live at the top level in the
    pipeline's judge output and under `evaluation` in a consolidated results store."""
    ev = rec.get("evaluation") or {}
    tr = rec.get("translation_language_check") or ev.get("translation_language_check")
    rs = rec.get("response_language_check") or ev.get("response_language_check")
    passed = rec.get("language_check_passed")
    if passed is None:
        passed = ev.get("language_check_passed", True)
    return tr, rs, bool(passed)


# ----------------------------------------------------------------------------------------- LaBSE dedup
_LABSE = None


def labse():
    global _LABSE
    if _LABSE is None:
        from sentence_transformers import SentenceTransformer
        _LABSE = SentenceTransformer("sentence-transformers/LaBSE")
    return _LABSE


def dedup_keep_mask(vectors, threshold: float = DEDUP_THRESHOLD) -> List[bool]:
    """Greedy first-occurrence dedup over L2-normalized vectors: keep an item unless it is >= threshold cosine
    to an item already kept."""
    import numpy as np

    keep, kept = [], []
    for vec in vectors:
        if all(float(np.dot(vec, k)) < threshold for k in kept):
            keep.append(True)
            kept.append(vec)
        else:
            keep.append(False)
    return keep
