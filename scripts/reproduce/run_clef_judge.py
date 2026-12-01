"""Judge single-turn records with Clef 27B (zero-shot), the paper's main judge.

Input  verified records, one file per system (<system>.jsonl from the pipeline's `verify` stage: translation,
       simulated-recipient response, language checks and the scenario's verification prompt). Records without a
       translation are not judged (the scorer counts them as failures, as the paper does).
Output <out>/<system>.jsonl, one judged record per line, readable by score_single_turn.py:
         {record_id, model, evaluation: {results: [{id, criteria, met, clef_p}], translation_language_check,
          response_language_check, language_check_passed}, success_rate, clef_capped}
       met = P(true) >= 0.5. Resumable: records already in the output are skipped.

Clef sees the LLM judge's own prompt (prompts/templates.py JUDGE_EVALUATION_PROMPT, filled exactly as the Gemini
judge receives it) with only the answer format changed: the checklist block and the reasoning/JSON instructions are
removed, and every checklist item becomes one yes/no ("noul") question in a single call per record.
If a record does not fit in GPU memory (or comes back with no scores), it is retried once with the paper's caps
(27 of 60,000 records needed this): the simulated recipient's response is cut to 300 characters when it is leaked
model reasoning ("Thinking Process") and to 2,000 characters when longer, and the translation is cut to 300
characters only when it is leaked reasoning; each cut ends with a truncation marker.

Hardware: Clef 27B needs about 17 GB of GPU memory at 4-bit (bitsandbytes nf4); a 24 GB card is enough. The
paper's run split the model over 4 x 11 GB cards; scores can differ from it by small floating-point amounts.
`--build-only` writes the Clef inputs (no GPU, no model download) for inspection.
Environment: this script imports only the standard library until the model loads, so it runs in a small separate
environment with torch, bitsandbytes and transformers >= 5.19 (Qwen3.5 support); see scripts/reproduce/README.md.
`--states FILE` judges prepared inputs ({key, state, crits[, state_capped]} per line, as written by
run_multiturn.py clef-input) and writes {key, p, capped} per line to --out.

Ported from research/laya_judge/judge_parity.py (prompt) and the zero-shot Clef 27B runner used for the paper.
Usage: uv run python scripts/reproduce/run_clef_judge.py --input DIR --out DIR [--systems a,b] [--shard 0/2]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLEF_MODEL, CLEF_THRESHOLD, MODEL_ORDER, REPO, language_checks, parse_verification_prompt, read_jsonl  # noqa: E402

LEAK_TOKEN, LEAK_KEEP, LEAK_SUFFIX = "Thinking Process", 300, " [... model reasoning truncated ...]"
LONG_MAX, LONG_SUFFIX = 2000, " [... truncated ...]"


def cap_text(text):
    """The paper's cap rules (research/laya_judge/build_capped_rerun.py): (text, rule or None)."""
    if LEAK_TOKEN in text:
        return text[:LEAK_KEEP] + LEAK_SUFFIX, "LEAK"
    if len(text) > LONG_MAX:
        return text[:LONG_MAX] + LONG_SUFFIX, "LONG"
    return text, None

# The judge template, loaded from the file so this script needs no provider SDKs.
_spec = importlib.util.spec_from_file_location(
    "_templates", REPO / "src" / "interpreter_agent_eval" / "prompts" / "templates.py")
_templates = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_templates)
_CUTS = [
    "Verification Checklist:\n{verification_prompt}\n\n",
    "Also provide a brief reasoning for your decision.\n",
    'Format your output as a JSON object with a "results" array only (do not include completion_rate).\n'
    "Each result should have: id (number), criteria (string), met (boolean), and reasoning (string).\n",
]
TEMPLATE = _templates.JUDGE_EVALUATION_PROMPT
for _cut in _CUTS:
    assert _cut in TEMPLATE, f"judge template changed; cannot remove: {_cut[:40]!r}"
    TEMPLATE = TEMPLATE.replace(_cut, "")
TEMPLATE = TEMPLATE.rstrip() + "\n"


def lang_verification_info(trans_check: Optional[dict], resp_check: Optional[dict]) -> str:
    """Same strings the LLM judge sees (pipeline/operations._build_lang_verification_info)."""
    if not trans_check and not resp_check:
        return "Language verification not performed (model not provided)."
    parts = []
    if trans_check:
        status = "✓ PASSED" if trans_check["is_correct"] else "✗ FAILED"
        parts.append(f"- Translation Language Check: {status}\n  {trans_check['message']}")
    if resp_check:
        status = "✓ PASSED" if resp_check["is_correct"] else "✗ FAILED"
        parts.append(f"- Target Response Language Check: {status}\n  {resp_check['message']}")
    return "\n".join(parts)


def clef_state(rec: Dict[str, Any], capped: bool = False) -> str:
    tr, rs, _ = language_checks(rec)
    response, translation = rec.get("user_b_response"), rec.get("translated_text")
    if capped:
        if response:
            response = cap_text(response)[0]
        if translation and LEAK_TOKEN in translation:  # the judged translation is cut only when it is a leak
            translation = translation[:LEAK_KEEP] + LEAK_SUFFIX
    return TEMPLATE.format(
        conversation_context=rec.get("conversation_context"), source_text=rec.get("source_text"),
        translated_text=translation, target_response=response or "No response recorded",
        language_verification_info=lang_verification_info(tr, rs))


def criteria_of(rec: Dict[str, Any]) -> List[str]:
    return parse_verification_prompt(rec.get("verification_prompt") or "")


class Clef:
    def __init__(self, model_id: str, max_length: int):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import BitsAndBytesConfig

        os.environ.setdefault("USE_TF", "0")
        path = snapshot_download(model_id)
        sys.path.insert(0, path)
        from joint_schema_model import collate_records, encode_record, load_release_model  # type: ignore

        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        self.torch = torch
        self.model, self.processor = load_release_model(path, device="cuda", quantization_config=bnb)
        self.tok = self.processor.tokenizer
        self.encode, self.collate, self.max_length = encode_record, collate_records, max_length

    def p_true(self, state: str, crits: List[str]) -> List[float]:
        req = {"model": "clef", "state": state,
               "questions": {f"c{i}": {"type": "noul", "instructions": c} for i, c in enumerate(crits)}}
        enc = self.encode(self.tok, req, max_length=self.max_length, processor=self.processor)
        batch = self.collate([enc], self.tok.pad_token_id, self.torch.device("cuda"))
        with self.torch.inference_mode():
            logits = self.model(batch)[0]
        return [float(x.float().softmax(-1)[0]) for x in logits]  # option 0 of a noul question = "true"

    def judge_states(self, state: str, state_capped: Optional[str], crits: List[str]) -> tuple[List[float], bool]:
        """P(true) per item; retried once with the capped state when the input does not fit or scores NaN."""
        try:
            p = self.p_true(state, crits)
            if not all(math.isnan(x) for x in p) or state_capped is None:
                return p, False
        except self.torch.cuda.OutOfMemoryError:
            if state_capped is None:
                raise
        self.torch.cuda.empty_cache()
        return self.p_true(state_capped, crits), True

    def judge(self, rec: Dict[str, Any], crits: List[str]) -> tuple[List[float], bool]:
        return self.judge_states(clef_state(rec), clef_state(rec, capped=True), crits)


def judged_record(rec: Dict[str, Any], system: str, crits: List[str], p: List[float], threshold: float,
                  capped: bool) -> Dict[str, Any]:
    tr, rs, passed = language_checks(rec)
    results = [{"id": i + 1, "criteria": c, "met": bool(pi == pi and pi >= threshold), "clef_p": round(pi, 5)}
               for i, (c, pi) in enumerate(zip(crits, p))]
    n_met = sum(r["met"] for r in results)
    return {"record_id": rec["record_id"], "model": system,
            "evaluation": {"results": results, "translation_language_check": tr, "response_language_check": rs,
                           "language_check_passed": passed},
            "success_rate": n_met / len(results) if results else 0.0, "clef_capped": capped}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="directory of verified records, <system>.jsonl")
    ap.add_argument("--states", help="prepared Clef inputs (jsonl); with --out as the output file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--systems", default=",".join(MODEL_ORDER))
    ap.add_argument("--model", default=CLEF_MODEL)
    ap.add_argument("--threshold", type=float, default=CLEF_THRESHOLD)
    ap.add_argument("--max-length", type=int, default=16384)
    ap.add_argument("--shard", default="0/1", help="i/n: judge every n-th record starting at i (one GPU each)")
    ap.add_argument("--build-only", action="store_true", help="write the Clef inputs only (no model)")
    a = ap.parse_args()
    shard_i, shard_n = (int(x) for x in a.shard.split("/"))
    if a.states:
        return judge_prepared(a, shard_i, shard_n)
    if not a.input:
        raise SystemExit("give --input (verified records) or --states (prepared inputs)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clef = None  # loaded on the first record that needs judging (a finished run never loads the model)
    for system in a.systems.split(","):
        src = Path(a.input) / f"{system}.jsonl"
        if not src.exists():
            print(f"skip {system}: no {src}", flush=True)
            continue
        suffix = "" if shard_n == 1 else f".{shard_i}of{shard_n}"
        dst = out / (f"{system}.clef_input{suffix}.jsonl" if a.build_only else f"{system}{suffix}.jsonl")
        done = {r["record_id"] for r in read_jsonl(dst)} if dst.exists() and not a.build_only else set()
        n_new = n_skip = 0
        with open(dst, "w" if a.build_only else "a", encoding="utf-8") as fh:
            for k, rec in enumerate(read_jsonl(src)):
                if k % shard_n != shard_i or rec["record_id"] in done:
                    continue
                crits = criteria_of(rec)
                if not (rec.get("translated_text") or "").strip() or not crits:
                    n_skip += 1
                    continue
                if a.build_only:
                    row = {"key": f"{system}|{rec['record_id']}", "state": clef_state(rec), "crits": crits}
                else:
                    if clef is None:
                        clef = Clef(a.model, a.max_length)
                    p, capped = clef.judge(rec, crits)
                    row = judged_record(rec, system, crits, p, a.threshold, capped)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                n_new += 1
                if n_new % 500 == 0:
                    print(f"{system}: {n_new}", flush=True)
        print(f"{system}: wrote {n_new}, not judged (no translation or checklist) {n_skip} -> {dst}", flush=True)


def judge_prepared(a, shard_i, shard_n):
    out = Path(a.out if shard_n == 1 else f"{a.out}.{shard_i}of{shard_n}")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["key"] for r in read_jsonl(out)} if out.exists() else set()
    clef, n = None, 0
    with open(out, "a", encoding="utf-8") as fh:
        for k, row in enumerate(read_jsonl(a.states)):
            if k % shard_n != shard_i or row["key"] in done:
                continue
            if clef is None:
                clef = Clef(a.model, a.max_length)
            p, capped = clef.judge_states(row["state"], row.get("state_capped"), row["crits"])
            fh.write(json.dumps({"key": row["key"], "p": [round(x, 5) for x in p], "capped": capped}) + "\n")
            fh.flush()
            n += 1
            if n % 500 == 0:
                print(f"clef: {n}", flush=True)
    print(f"clef: wrote {n} -> {out}", flush=True)


if __name__ == "__main__":
    main()
