"""Clef 27B on the adversarial tests: build its inputs from the same test units the LLM judges see, and turn its
probabilities into the suite's raw-verdict files.

  input    <ADVERSARIAL_OUT>/clef_input.jsonl: one line per unit and condition (Test 1: full, ablation_A, ablation_A2,
           ablation_B, ablation_C; Test 2: para1, para2, polarity; Test 4: original, perturbed). The state is the LLM
           judge's prompt with the same input lines removed for the ablation and only the answer format changed
           (as run_clef_judge.py); the checklist items become Clef's questions.
           Then, in the Clef environment:
           python scripts/reproduce/run_clef_judge.py --states <OUT>/clef_input.jsonl --out <OUT>/clef_p.jsonl
  collect  write raw/clef27__<test>__<condition>__rep{1,2}.jsonl (met = P >= 0.5; Clef is deterministic, so rep2
           repeats rep1) for analyze_test{1,2,4}.py --judge clef27
Ported from research/laya_judge/{build_validation_input.py, clef_validation_analyze.py}.
"""
import argparse
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import adv_common as common  # noqa: E402
import run_judge  # noqa: E402

CONDS = {"t1": ["full", "ablation_A", "ablation_A2", "ablation_B", "ablation_C"],
         "t2": ["para1", "para2", "polarity"], "t4": ["original", "perturbed"]}
ITEM = re.compile(r"^\s*(\d+)\.\s+(.*\S)\s*$")
JUDGE = "clef27"


_RCJ = None


def parity_prompt(rec, ablate):
    global _RCJ
    if _RCJ is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("_rcj", os.path.join(os.path.dirname(HERE), "run_clef_judge.py"))
        _RCJ = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_RCJ)
    rcj = _RCJ
    keys = [ablate] if isinstance(ablate, str) else (ablate or [])
    ev = rec.get("evaluation") or {}
    trans = None if "translation" in keys else ev.get("translation_language_check")
    resp = None if "response" in keys else ev.get("response_language_check")
    template = rcj.TEMPLATE
    for k in keys:
        line = common.TEMPLATE_LINES[k]
        assert line in template, f"cannot ablate {k}"
        template = template.replace(line, "")
    return template.format(conversation_context=rec.get("conversation_context"), source_text=rec.get("source_text"),
                           translated_text=rec.get("translated_text"),
                           target_response=rec.get("user_b_response") or "No response recorded",
                           language_verification_info=rcj.lang_verification_info(trans, resp))


def cmd_input():
    out = os.path.join(common.OUT, "clef_input.jsonl")
    n = 0
    with open(out, "w", encoding="utf-8") as fo:
        for test, conds in CONDS.items():
            for cond in conds:
                for u in run_judge.build_units(test, cond):
                    checklist = u["checklist_override"] if u["checklist_override"] is not None else u["rec"].get("verification_prompt")
                    items = [m for m in (ITEM.match(line) for line in (checklist or "").splitlines()) if m]
                    if not items:
                        continue
                    fo.write(json.dumps({"key": f"{test}|{cond}|{u['key']}", "state": parity_prompt(u["rec"], u["ablate"]),
                                         "crits": [m.group(2) for m in items], "ids": [m.group(1) for m in items]},
                                        ensure_ascii=False) + "\n")
                    n += 1
    print(f"wrote {n} Clef inputs -> {out}")


def cmd_collect(t=0.5):
    inp = {json.loads(l)["key"]: json.loads(l) for l in open(os.path.join(common.OUT, "clef_input.jsonl"), encoding="utf-8")}
    p = {}
    for f in glob.glob(os.path.join(common.OUT, "clef_p.jsonl*")):
        for line in open(f, encoding="utf-8"):
            o = json.loads(line)
            p[o["key"]] = o["p"]
    missing = [k for k in inp if k not in p]
    if missing:
        raise SystemExit(f"{len(missing)} units have no Clef output yet (e.g. {missing[:3]})")
    groups = {}
    for key in inp:
        test, cond, ukey = key.split("|", 2)
        groups.setdefault((test, cond), []).append(ukey)
    for (test, cond), ukeys in groups.items():
        units = {u["key"]: u for u in run_judge.build_units(test, cond)}
        rows = []
        for uk in ukeys:
            u, row_in, probs = units[uk], inp[f"{test}|{cond}|{uk}"], p[f"{test}|{cond}|{uk}"]
            assert len(probs) == len(row_in["ids"]), (test, cond, uk)
            verdicts = {i: bool(x >= t) for i, x in zip(row_in["ids"], probs) if x == x}
            rows.append({"key": uk, "judge": JUDGE, "test": test, "condition": cond, "rep": 1,
                         "record_id": u["rec"]["record_id"], "model": u["rec"]["model"],
                         "target_lang": u["rec"]["target_lang"], "ok": True, "n_items": len(verdicts),
                         "verdicts": verdicts, "criteria_text": dict(zip(row_in["ids"], row_in["crits"])),
                         "usage": None, "clef_p": dict(zip(row_in["ids"], probs)), **u["meta"]})
        for rep in (1, 2):
            with open(common.raw_path(JUDGE, test, cond, rep), "w", encoding="utf-8") as fo:
                for r in rows:
                    fo.write(json.dumps({**r, "rep": rep}, ensure_ascii=False) + "\n")
        print(f"{test} {cond}: {len(rows)} units")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["input", "collect"])
    cmd_input() if ap.parse_args().cmd == "input" else cmd_collect()
