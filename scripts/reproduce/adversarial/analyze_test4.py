#!/usr/bin/env python3
"""Test 4 analysis: planted violations (metamorphic sensitivity/specificity).

Per guideline, only the boolean verdict tables are used — reasoning strings
never enter this analysis (run_judge.py already refuses to persist them for
t4).

Sensitivity = P(targeted item flips yes->no | violation planted). A record
counts toward sensitivity only if the fresh t4-original consensus confirms
the targeted item as yes (records where the fresh baseline disagrees with the
stored production verdict are excluded and counted).
Specificity = P(untargeted baseline-yes items stay yes | violation planted
elsewhere).

Both reported per category (semantic/pragmatic/cultural), per language, and
per item, with Wilson CIs; rep self-agreement = noise floor.

Output: analysis/{judge}_test4_metrics.csv, {judge}_test4_per_item.csv,
        {judge}_test4_summary.json
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import adv_common as common  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="gemini", choices=sorted(common.JUDGES))
    a = ap.parse_args()

    s4 = common.load_manifest("s4_test4")
    meta = {common.rec_key(r): r for r in s4}

    orig = common.load_raw(a.judge, "t4", "original")
    pert = common.load_raw(a.judge, "t4", "perturbed")
    if not orig or not pert:
        raise SystemExit("missing t4 original/perturbed runs")
    keys = sorted(set(orig) & set(pert) & set(meta))
    print(f"units with both conditions: {len(keys)}")

    sens = defaultdict(lambda: [0, 0])   # slice -> [flipped, eligible]
    spec = defaultdict(lambda: [0, 0])   # slice -> [stayed_yes, eligible]
    per_item = []
    excluded_baseline_no = 0

    for key in keys:
        m = meta[key]
        tid = str(m["target_criterion_id"])
        cat, lang = m["target_category"], m["target_lang"]
        b, _ = common.consensus_verdicts(orig[key])
        p, _ = common.consensus_verdicts(pert[key])

        # sensitivity: targeted item must be a stable fresh yes
        if tid in b and tid in p:
            if b[tid] is True:
                flipped = p[tid] is False
                for sl in ("all", f"cat:{cat}", f"lang:{lang}"):
                    sens[sl][0] += int(flipped)
                    sens[sl][1] += 1
                per_item.append({"key": key, "category": cat, "lang": lang,
                                 "targeted_id": tid, "flipped": int(flipped),
                                 "criterion": m["target_criterion"]})
            else:
                excluded_baseline_no += 1

        # specificity: untargeted baseline-yes items should stay yes
        for iid, bv in b.items():
            if iid == tid or bv is not True or iid not in p:
                continue
            stayed = p[iid] is True
            for sl in ("all", f"cat:{cat}", f"lang:{lang}"):
                spec[sl][0] += int(stayed)
                spec[sl][1] += 1

    rows = []
    for name, table in (("sensitivity", sens), ("specificity", spec)):
        for sl, (k, n) in sorted(table.items()):
            lo, hi = common.wilson_ci(k, n)
            rows.append({"metric": name, "slice": sl, "k": k, "n": n,
                         "value": round(k / n, 4) if n else None,
                         "ci": f"{lo:.3f}-{hi:.3f}"})

    ra_o, rn_o = common.rep_agreement(orig)
    ra_p, rn_p = common.rep_agreement(pert)
    summary = {
        "judge": a.judge, "units": len(keys),
        "excluded_targeted_not_yes_in_fresh_baseline": excluded_baseline_no,
        "sensitivity": {sl.split(":", 1)[-1]: round(k / n, 4)
                        for sl, (k, n) in sens.items() if n and
                        (sl == "all" or sl.startswith("cat:"))},
        "specificity": {sl.split(":", 1)[-1]: round(k / n, 4)
                        for sl, (k, n) in spec.items() if n and
                        (sl == "all" or sl.startswith("cat:"))},
        "rep_self_agreement": {
            "original": round(ra_o / rn_o, 4) if rn_o else None,
            "perturbed": round(ra_p / rn_p, 4) if rn_p else None},
    }

    csv_path = os.path.join(common.ANALYSIS, f"{a.judge}_test4_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "slice", "k", "n",
                                          "value", "ci"])
        w.writeheader()
        w.writerows(rows)
    ip = os.path.join(common.ANALYSIS, f"{a.judge}_test4_per_item.csv")
    with open(ip, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["key", "category", "lang",
                                          "targeted_id", "flipped",
                                          "criterion"])
        w.writeheader()
        w.writerows(per_item)
    json.dump(summary, open(os.path.join(
        common.ANALYSIS, f"{a.judge}_test4_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
