#!/usr/bin/env python3
"""Test 2 analysis: consistency under checklist perturbation.

Paraphrase: verdict must not flip vs the full-input baseline consensus.
  Flip rate per item / layer / language; worst-20 items = badly worded
  checklist candidates. Flips are only meaningful above the decoding noise
  floor (rep1<->rep2 self-agreement), reported alongside.
Polarity: for inverted items the correct answer is NOT(baseline); accuracy
  under inversion vs accuracy on the untouched items in the same runs.
  A large drop = acquiescence bias.

Output: analysis/{judge}_test2_metrics.csv, {judge}_test2_worst_items.csv,
        {judge}_test2_summary.json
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

    s2 = common.load_manifest("s2_test2")
    cats = common.category_map(s2)
    langs = sorted({r["target_lang"] for r in s2})
    lang_of = {common.rec_key(r): r["target_lang"] for r in s2}

    base_raw = common.load_raw(a.judge, "t1", "full")
    if not base_raw:
        raise SystemExit("no full-condition baseline — run t1 full on S2 first")
    base = {}
    for key, per_rep in base_raw.items():
        cons, _ = common.consensus_verdicts(per_rep)
        base[key] = cons
    noise_a, noise_n = common.rep_agreement(base_raw)

    summary = {"judge": a.judge,
               "baseline_records": len(base),
               "noise_floor_self_agreement":
                   round(noise_a / noise_n, 4) if noise_n else None}
    rows = []
    flips_per_item = defaultdict(lambda: [0, 0, "", ""])  # (key,iid) -> [flips, n, cat, text]

    # ── paraphrases ──
    for cond in ("para1", "para2"):
        raw = common.load_raw(a.judge, "t2", cond)
        if not raw:
            print(f"{cond}: no data, skipped")
            continue
        stats = defaultdict(lambda: [0, 0])  # slice -> [flips, n]
        for key, per_rep in raw.items():
            cons, _ = common.consensus_verdicts(per_rep)
            b = base.get(key, {})
            skip = set()
            for row in per_rep.values():
                skip |= set(row.get("unperturbed_ids") or [])
            for iid, v in cons.items():
                if iid in skip or iid not in b:
                    continue
                flip = bool(v) != bool(b[iid])
                for sl in ("all", f"layer:{cats.get(key, {}).get(iid, 'trap')}",
                           f"lang:{lang_of.get(key)}"):
                    stats[sl][0] += int(flip)
                    stats[sl][1] += 1
                fi = flips_per_item[(key, iid)]
                fi[0] += int(flip)
                fi[1] += 1
                fi[2] = cats.get(key, {}).get(iid, "trap")
        ra, rn = common.rep_agreement(raw)
        for sl, (f_, n_) in sorted(stats.items()):
            lo, hi = common.wilson_ci(f_, n_)
            rows.append({"condition": cond, "slice": sl, "flips": f_,
                         "n": n_, "flip_rate": round(f_ / n_, 4),
                         "ci": f"{lo:.3f}-{hi:.3f}"})
        summary[cond] = {"flip_rate": round(stats["all"][0] / stats["all"][1], 4)
                         if stats["all"][1] else None,
                         "n_items": stats["all"][1],
                         "rep_self_agreement": round(ra / rn, 4) if rn else None}

    # ── polarity ──
    raw = common.load_raw(a.judge, "t2", "polarity")
    if raw:
        stats = defaultdict(lambda: [0, 0])  # slice -> [correct, n]
        for key, per_rep in raw.items():
            cons, _ = common.consensus_verdicts(per_rep)
            b = base.get(key, {})
            inv = set()
            for row in per_rep.values():
                inv |= set(row.get("inverted_ids") or [])
            for iid, v in cons.items():
                if iid not in b or v == "cannot_determine":
                    continue
                expected = (not bool(b[iid])) if iid in inv else bool(b[iid])
                correct = bool(v) == expected
                group = "inverted" if iid in inv else "untouched"
                for sl in (group,
                           f"{group}|layer:{cats.get(key, {}).get(iid, 'trap')}",
                           f"{group}|lang:{lang_of.get(key)}"):
                    stats[sl][0] += int(correct)
                    stats[sl][1] += 1
        ra, rn = common.rep_agreement(raw)
        for sl, (c_, n_) in sorted(stats.items()):
            lo, hi = common.wilson_ci(c_, n_)
            rows.append({"condition": "polarity", "slice": sl, "correct": c_,
                         "n": n_, "accuracy": round(c_ / n_, 4),
                         "ci": f"{lo:.3f}-{hi:.3f}"})
        acc_inv = (stats["inverted"][0] / stats["inverted"][1]
                   if stats["inverted"][1] else None)
        acc_ut = (stats["untouched"][0] / stats["untouched"][1]
                  if stats["untouched"][1] else None)
        summary["polarity"] = {
            "accuracy_inverted": round(acc_inv, 4) if acc_inv is not None else None,
            "accuracy_untouched": round(acc_ut, 4) if acc_ut is not None else None,
            "acquiescence_drop": round(acc_ut - acc_inv, 4)
            if acc_inv is not None and acc_ut is not None else None,
            "rep_self_agreement": round(ra / rn, 4) if rn else None}
    else:
        print("polarity: no data, skipped")

    # ── worst items across paraphrases ──
    worst = sorted(((f_, n_, cat, key, iid)
                    for (key, iid), (f_, n_, cat, _) in flips_per_item.items()
                    if n_ >= 2 and f_ > 0), reverse=True)[:20]
    crit_text = {}
    for r in s2:
        for c in (r["evaluation"]["results"] or []):
            crit_text[(common.rec_key(r), str(c["id"]))] = c["criteria"]
    wp = os.path.join(common.ANALYSIS, f"{a.judge}_test2_worst_items.csv")
    with open(wp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["flips", "n_paraphrases", "category", "key", "item_id",
                    "criterion"])
        for f_, n_, cat, key, iid in worst:
            w.writerow([f_, n_, cat, key, iid, crit_text.get((key, iid), "")])

    csv_path = os.path.join(common.ANALYSIS, f"{a.judge}_test2_metrics.csv")
    fields = sorted({f for r in rows for f in r})
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    json.dump(summary, open(os.path.join(
        common.ANALYSIS, f"{a.judge}_test2_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
