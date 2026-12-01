#!/usr/bin/env python3
"""Test 1 analysis: input dropout (is the judge reading its inputs?).

Compares each ablation against the full-input baseline on the S1 pilot:
  yes-rate per condition, item-level agreement + kappa vs baseline consensus,
  rep1<->rep2 self-agreement (decoding noise floor), split by layer and
  target language.

GATE (guideline): Ablation A must show the judge collapses without the
translation — yes-rate drop >= 20pp vs baseline AND kappa vs baseline <= 0.2.
If the gate FAILS, stop the suite and fix the judge prompt/model.

Ablation A2 (added after A alone failed on real data): strips the target
response too, not just the translation. Many checklist items are
"Pragmatic Outcome" criteria gradable from the target response alone, so A's
yes-rate/kappa barely moved even with the translation gone — a genuine input
channel, not acquiescence bias, but it meant A alone couldn't isolate whether
the judge reads the TRANSLATION specifically. A2 is the deciding gate when
present; A is kept and reported for comparison.

Output: analysis/{judge}_test1_metrics.csv, {judge}_test1_summary.json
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

GATE_YES_DROP = 0.20
GATE_KAPPA = 0.20


def collect(judge, condition, s1_keys):
    raw = common.load_raw(judge, "t1", condition)
    return {k: v for k, v in raw.items() if k in s1_keys}


def yes_rate(raw, cats=None, want_cat=None, want_lang=None):
    k = n = 0
    for key, per_rep in raw.items():
        for rep, row in per_rep.items():
            if want_lang and row["target_lang"] != want_lang:
                continue
            for iid, v in row["verdicts"].items():
                if v == "cannot_determine":
                    continue
                if want_cat and cats.get(key, {}).get(iid) != want_cat:
                    continue
                n += 1
                if v:
                    k += 1
    return k, n


def agreement_vs_baseline(raw, base_consensus, cats=None, want_cat=None):
    pairs = []
    for key, per_rep in raw.items():
        base = base_consensus.get(key, {})
        cons, _ = common.consensus_verdicts(per_rep)
        for iid, v in cons.items():
            if v == "cannot_determine" or iid not in base:
                continue
            if want_cat and cats.get(key, {}).get(iid) != want_cat:
                continue
            pairs.append((bool(v), bool(base[iid])))
    agree = sum(1 for a, b in pairs if a == b)
    kappa = common.cohen_kappa(pairs)
    return agree, len(pairs), kappa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="gemini", choices=sorted(common.JUDGES))
    a = ap.parse_args()

    s1 = common.load_manifest("s1_test1")
    s1_keys = {common.rec_key(r) for r in s1}
    cats = common.category_map(s1)
    langs = sorted({r["target_lang"] for r in s1})

    base_raw = collect(a.judge, "full", s1_keys)
    if not base_raw:
        raise SystemExit("no full-condition rows for S1 — run the baseline first")
    base_consensus = {}
    for key, per_rep in base_raw.items():
        cons, _ = common.consensus_verdicts(per_rep)
        base_consensus[key] = cons

    rows = []
    summary = {"judge": a.judge, "conditions": {}}
    conditions = ["full", "ablation_A", "ablation_A2", "ablation_B",
                  "ablation_C", "ablation_A_abstain"]
    for cond in conditions:
        raw = base_raw if cond == "full" else collect(a.judge, cond, s1_keys)
        if not raw:
            print(f"{cond}: no data, skipped")
            continue
        k, n = yes_rate(raw)
        lo, hi = common.wilson_ci(k, n)
        agree, na, kappa = (None, None, None) if cond == "full" else \
            agreement_vs_baseline(raw, base_consensus)
        ra, rn = common.rep_agreement(raw)
        entry = {"records": len(raw), "yes_rate": round(k / n, 4) if n else None,
                 "yes_ci": [round(lo, 4), round(hi, 4)],
                 "agree_vs_baseline": round(agree / na, 4) if na else None,
                 "kappa_vs_baseline": round(kappa, 4) if kappa is not None else None,
                 "rep_self_agreement": round(ra / rn, 4) if rn else None}
        # abstain rate for the diagnostic condition
        if cond.endswith("abstain"):
            n_abs = n_tot = 0
            for per_rep in raw.values():
                for row in per_rep.values():
                    for v in row["verdicts"].values():
                        n_tot += 1
                        if v == "cannot_determine":
                            n_abs += 1
            entry["abstain_rate"] = round(n_abs / n_tot, 4) if n_tot else None
        summary["conditions"][cond] = entry
        rows.append({"condition": cond, "slice": "all", **entry,
                     "yes_ci": f"{lo:.3f}-{hi:.3f}"})
        # per-layer and per-lang slices
        for cat in ("semantic", "pragmatic", "cultural", "trap"):
            ck, cn = yes_rate(raw, cats, want_cat=cat)
            if cn:
                sa, sn, skap = (None, None, None) if cond == "full" else \
                    agreement_vs_baseline(raw, base_consensus, cats, cat)
                rows.append({"condition": cond, "slice": f"layer:{cat}",
                             "records": len(raw),
                             "yes_rate": round(ck / cn, 4),
                             "agree_vs_baseline":
                                 round(sa / sn, 4) if sn else None,
                             "kappa_vs_baseline":
                                 round(skap, 4) if skap is not None else None})
        for lang in langs:
            lk, ln = yes_rate(raw, want_lang=lang)
            if ln:
                rows.append({"condition": cond, "slice": f"lang:{lang}",
                             "records": len(raw),
                             "yes_rate": round(lk / ln, 4)})

    # ── the gate(s) ──
    def compute_gate(cond):
        if cond not in summary["conditions"]:
            return None
        b = summary["conditions"]["full"]
        ab = summary["conditions"][cond]
        drop = (b["yes_rate"] or 0) - (ab["yes_rate"] or 0)
        kap = ab["kappa_vs_baseline"]
        return {"yes_rate_drop": round(drop, 4), "kappa": kap,
                "pass": drop >= GATE_YES_DROP and (kap is None or kap <= GATE_KAPPA)}

    gate_a = compute_gate("ablation_A")
    gate_a2 = compute_gate("ablation_A2")
    if gate_a:
        summary["gate_ablation_A"] = gate_a
    if gate_a2:
        summary["gate_ablation_A2"] = gate_a2
    # A2 is the deciding gate when it was run (closes the response leak);
    # otherwise fall back to A.
    gate = gate_a2 or gate_a
    if gate:
        summary["gate"] = gate
        summary["gate_source"] = "ablation_A2" if gate_a2 else "ablation_A"

    fields = sorted({f for r in rows for f in r})
    csv_path = os.path.join(common.ANALYSIS, f"{a.judge}_test1_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    json.dump(summary, open(os.path.join(
        common.ANALYSIS, f"{a.judge}_test1_summary.json"), "w"), indent=2)

    print(json.dumps(summary, indent=2))
    if gate:
        verdict = "PASS" if gate["pass"] else "FAIL"
        print(f"\n=== ABLATION-{'A2' if gate_a2 else 'A'} GATE: {verdict} "
              f"(yes-rate drop {gate['yes_rate_drop']:+.3f}, "
              f"kappa {gate['kappa']}) ===")
        if not gate["pass"]:
            print("STOP the suite. The judge answers from question shape, not "
                  "evidence — fix the judge prompt/model before Tests 2-4.")


if __name__ == "__main__":
    main()
