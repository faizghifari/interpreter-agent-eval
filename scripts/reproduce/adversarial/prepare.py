"""Build the adversarial-test sample manifests from the release and the main single-turn run.

The samples are the paper's (subsets/adversarial_samples.json): Test 1 and Test 2 take (system, scenario) units,
Test 4 also its targeted checklist item. Each manifest record is the main run's Gemini-judged record of that unit
(translation, recipient response, language checks, checklist, verdicts), as in the paper's suite.
Writes <ADVERSARIAL_OUT>/samples/{s1_test1,s2_test2,s4_test4}.jsonl.
Usage: ADVERSARIAL_OUT=runs/adversarial REPRO_DATA=DATA uv run python scripts/reproduce/adversarial/prepare.py \
           --single-turn-run runs/single_turn
Ported from research/judge_validation/build_samples.py (slim record format).
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adv_common as common  # noqa: E402


def slim(rec, extra=None):
    ev = rec.get("evaluation") or {}
    out = {k: rec.get(k) for k in ("record_id", "model", "source_lang", "target_lang", "conversation_context",
                                   "user_a_context", "user_b_context", "source_text", "translated_text",
                                   "user_b_response", "verification_prompt")}
    out["evaluation"] = {"results": ev.get("results"),
                         "translation_language_check": rec.get("translation_language_check") or ev.get("translation_language_check"),
                         "response_language_check": rec.get("response_language_check") or ev.get("response_language_check")}
    if extra:
        out.update(extra)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single-turn-run", required=True, help="main run with judge_gemini/<system>.jsonl")
    a = ap.parse_args()
    samples = json.loads((Path(common.DATA) / "subsets" / "adversarial_samples.json").read_text())
    want = {(u["system"], u["record_id"]) for name in ("s1_test1", "s2_test2", "s4_test4") for u in samples[name]}
    recs = {}
    for system in sorted({s for s, _ in want}):
        path =Path(a.single_turn_run) / "judge_gemini" / f"{system}.jsonl"
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if (system, r["record_id"]) in want and r.get("translated_text"):
                recs[(system, r["record_id"])] = dict(r, model=system)
    for name in ("s1_test1", "s2_test2", "s4_test4"):
        n = missing = 0
        with open(common.manifest_path(name), "w", encoding="utf-8") as fh:
            for u in samples[name]:
                r = recs.get((u["system"], u["record_id"]))
                if r is None:
                    missing += 1
                    continue
                extra = None
                if name == "s4_test4":
                    res = {str(c.get("id")): c for c in (r.get("evaluation") or {}).get("results") or []}
                    crit = res.get(str(u["target_criterion_id"]))
                    if crit is None:
                        missing += 1
                        continue
                    extra = {"target_category": u["target_category"], "target_criterion_id": str(u["target_criterion_id"]),
                             "target_criterion": crit.get("criteria"), "target_layer": u["target_layer"]}
                fh.write(json.dumps(slim(r, extra), ensure_ascii=False) + "\n")
                n += 1
        print(f"{name}: {n} units ({missing} without a translated, judged record in the main run)")


if __name__ == "__main__":
    main()
