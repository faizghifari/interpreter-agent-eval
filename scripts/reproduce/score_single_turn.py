"""Score the single-turn experiment: canonical L1-L3 pass rate per (system, scenario), and the paper's tables.

Input
  --data     the release directory (single_turn/*.jsonl)
  --judged   a directory with one judged-record file per system, <system>.jsonl, e.g.
               the Gemini judge stage output   (scripts/run_pipeline.py judge, or run_single_turn.py)
               the Clef judge output           (scripts/reproduce/run_clef_judge.py)
             Each line needs record_id and evaluation.results = [{criteria, met}, ...] in checklist order, plus the
             language checks (top level or under evaluation). A scenario with no record for a system (translation
             failed) is scored as a failure, like the paper's synthetic fills.
  --out      output directory

Scoring (as in the paper)
  * The judge answers the whole verification prompt (mandatory-constraint items first, then L1, L2, L3). Only the
    L1-L3 items count: they are the last N judge results (exact normalized suffix match; positional if the judge
    copied typography differently; all failed if the judge returned no usable results).
  * Each scenario's L1-L3 items are deduplicated with LaBSE (cosine >= 0.80, greedy, first occurrence kept);
    the same keep-mask applies to every system.
  * canonical_rate = met / total over the kept items; canonical_lid_gated = 0 when a language check failed.
  * Tables: stratified paired bootstrap within direction (10,000 replicates, seed 20260730), layers, LID
    sensitivity, paired differences, and target/source-language effects (Friedman test, Kendall's W).

Outputs: scenario_scores.csv, headline.csv, layers.csv, lid_sensitivity.csv, paired_differences.csv,
         language_effects.csv, language_omnibus.json, summary.json, diagnostics.json

Ported from scripts/paper/build_canonical_results.py and scripts/paper/analyze_filtered_release.py
(analyze_single_turn, language_analysis, stratified_bootstrap), which produced the paper's numbers.
Usage: uv run python scripts/reproduce/score_single_turn.py --data DATA --judged DIR --out OUT [--bootstrap 10000]
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BOOTSTRAP_SEED, DEDUP_THRESHOLD, LAYER_FIELDS, LAYERS, LANGS, MODEL_ORDER,  # noqa: E402
                    dedup_keep_mask, labse, language_checks, norm_criterion, read_jsonl, record_id,
                    single_turn_files, write_json)

SCENARIO_FIELDS = [
    "model", "record_id", "direction", "source_lang", "target_lang", "synthetic_fill", "lid_passed",
    "translation_lid_passed", "response_lid_passed", "n_l1", "met_l1", "rate_l1", "n_l2", "met_l2", "rate_l2",
    "n_l3", "met_l3", "rate_l3", "n_total", "met_total", "canonical_rate", "canonical_lid_gated",
    "legacy_success_rate", "match_mode", "legacy_criteria_excluded",
]


# ------------------------------------------------------------------------------------------- scenarios
def load_scenarios(data_dir) -> Dict[str, Dict[str, Any]]:
    scenarios: Dict[str, Dict[str, Any]] = {}
    for path in single_turn_files(data_dir):
        for row in read_jsonl(path):
            rid = record_id(row)
            flat = []
            for layer in LAYERS:
                flat.extend((layer, str(x), norm_criterion(x)) for x in row.get(LAYER_FIELDS[layer], []))
            if rid in scenarios:
                raise ValueError(f"duplicate scenario {rid}")
            scenarios[rid] = {"record_id": rid, "direction": row["direction"],
                              "source_lang": row["source_language_code"], "target_lang": row["target_language_code"],
                              "flat": flat}
    return scenarios


def dedup_masks(scenarios, threshold: float) -> Dict[str, List[bool]]:
    """One keep-mask per scenario over its L1-L3 items (original text), from one batched LaBSE call."""
    ids = list(scenarios)
    texts, offsets = [], {}
    for rid in ids:
        start = len(texts)
        texts.extend(item[1] for item in scenarios[rid]["flat"])
        offsets[rid] = (start, len(texts))
    print(f"LaBSE dedup over {len(texts):,} checklist items ...", flush=True)
    vecs = labse().encode(texts, normalize_embeddings=True, show_progress_bar=True, batch_size=128)
    return {rid: dedup_keep_mask(vecs[a:b], threshold) for rid, (a, b) in offsets.items()}


def match_canonical(results, expected):
    """The canonical L1-L3 items are the last N judge results (see module docstring)."""
    exp_norm = [e[2] for e in expected]
    act_norm = [norm_criterion(r.get("criteria", "")) for r in results]
    n = len(exp_norm)
    if n and len(act_norm) >= n and act_norm[-n:] == exp_norm:
        sel = results[-n:]
        return [(expected[i][0], expected[i][1], bool(sel[i].get("met"))) for i in range(n)], "exact_suffix", len(act_norm) - n
    if n and len(results) >= n:
        sel = results[-n:]
        return [(expected[i][0], expected[i][1], bool(sel[i].get("met"))) for i in range(n)], "positional_suffix", len(results) - n
    return [(layer, text, False) for layer, text, _ in expected], "evaluation_failure_zero_fill", len(act_norm)


def rate(met: int, total: int) -> float:
    return met / total if total else math.nan


def scenario_scores(scenarios, masks, judged_dir: Path, systems) -> tuple[list, dict]:
    diag = {"matching": Counter(), "records": Counter(), "missing_filled": Counter(), "unknown_records": Counter(),
            "dedup_items_before": sum(len(m) for m in masks.values()),
            "dedup_items_after": sum(sum(m) for m in masks.values())}
    rows = []
    for model in systems:
        recs = {}
        for r in read_jsonl(judged_dir / f"{model}.jsonl"):
            rid = str(r.get("record_id"))
            if rid not in scenarios:
                diag["unknown_records"][model] += 1
                continue
            recs[rid] = r  # last record wins (resumed runs append)
        for rid, sc in scenarios.items():
            r = recs.get(rid)
            synthetic = r is None or bool(r.get("synthetic_fill"))
            if r is None:
                diag["missing_filled"][model] += 1
                r = {}
            results = [x for x in ((r.get("evaluation") or {}).get("results") or []) if x]
            matched, mode, legacy_n = match_canonical(results, sc["flat"])
            diag["matching"][mode] += 1
            diag["records"][model] += 1
            mask = masks.get(rid)
            if mask is not None and len(mask) == len(matched):
                matched = [m for m, keep in zip(matched, mask) if keep]
            counts = {layer: [0, 0] for layer in LAYERS}
            for layer, _, met in matched:
                counts[layer][1] += 1
                counts[layer][0] += int(met)
            met_total = sum(c[0] for c in counts.values())
            n_total = sum(c[1] for c in counts.values())
            tr, rs, lid_passed = language_checks(r)
            canonical = rate(met_total, n_total)
            rows.append({
                "model": model, "record_id": rid, "direction": sc["direction"], "source_lang": sc["source_lang"],
                "target_lang": sc["target_lang"], "synthetic_fill": int(synthetic), "lid_passed": int(lid_passed),
                "translation_lid_passed": int(bool((tr or {}).get("is_correct", True))),
                "response_lid_passed": int(bool((rs or {}).get("is_correct", True))),
                "n_l1": counts["layer_1"][1], "met_l1": counts["layer_1"][0], "rate_l1": rate(*counts["layer_1"]),
                "n_l2": counts["layer_2"][1], "met_l2": counts["layer_2"][0], "rate_l2": rate(*counts["layer_2"]),
                "n_l3": counts["layer_3"][1], "met_l3": counts["layer_3"][0], "rate_l3": rate(*counts["layer_3"]),
                "n_total": n_total, "met_total": met_total, "canonical_rate": canonical,
                "canonical_lid_gated": canonical if lid_passed else 0.0,
                "legacy_success_rate": float(r.get("success_rate") or 0.0), "match_mode": mode,
                "legacy_criteria_excluded": legacy_n,
            })
    return rows, {k: dict(v) if isinstance(v, Counter) else v for k, v in diag.items()}


# ----------------------------------------------------------------------------------------------- tables
def stratified_bootstrap(scores: pd.DataFrame, systems, n_boot: int, seed: int):
    """Paired bootstrap within direction; scenario-weighted and direction-balanced means per system."""
    directions = sorted(scores["direction"].unique())
    matrices = []
    for direction in directions:
        wide = scores[scores.direction == direction].pivot(index="record_id", columns="model", values="canonical_rate")
        if wide.isna().any().any() or set(wide.columns) != set(systems):
            raise ValueError(f"incomplete paired matrix for {direction}")
        matrices.append(wide.loc[:, list(systems)].to_numpy(dtype=float).T)
    rng = np.random.default_rng(seed)
    weighted, balanced = [], []
    for start in range(0, n_boot, 250):
        chunk = min(250, n_boot - start)
        wsum = np.zeros((chunk, len(systems)))
        dmeans = np.zeros((chunk, len(systems), len(matrices)))
        total = 0
        for di, m in enumerate(matrices):
            idx = rng.integers(0, m.shape[1], size=(chunk, m.shape[1]))
            sums = m[:, idx].sum(axis=2).T
            wsum += sums
            dmeans[:, :, di] = sums / m.shape[1]
            total += m.shape[1]
        weighted.append(wsum / total)
        balanced.append(dmeans.mean(axis=2))
    return np.concatenate(weighted), np.concatenate(balanced), directions


def language_analysis(scores: pd.DataFrame, systems, role: str, n_boot: int = 5_000, seed: int = BOOTSTRAP_SEED):
    key = "target_lang" if role == "target" else "source_lang"
    matrix = np.asarray([[scores[(scores.model == m) & (scores[key] == lang)]["canonical_rate"].mean()
                          for lang in LANGS] for m in systems])
    test = friedmanchisquare(*[matrix[:, i] for i in range(len(LANGS))])
    w = float(test.statistic / (len(systems) * (len(LANGS) - 1)))
    rng = np.random.default_rng(seed + (0 if role == "target" else 1))
    boot_w = []
    for _ in range(n_boot):
        sample = matrix[rng.integers(0, len(matrix), len(matrix))]
        stat = friedmanchisquare(*[sample[:, i] for i in range(len(LANGS))]).statistic
        if np.isfinite(stat):
            boot_w.append(stat / (len(sample) * (len(LANGS) - 1)))
    effects = matrix - matrix.mean(axis=1)[:, None]
    rows = []
    for i, lang in enumerate(LANGS):
        values = effects[:, i]
        boot = np.asarray([values[rng.integers(0, len(values), len(values))].mean() for _ in range(n_boot)])
        rows.append({"role": role, "language": lang, "mean_deviation_points": float(values.mean() * 100),
                     "ci_low_points": float(np.quantile(boot, 0.025) * 100),
                     "ci_high_points": float(np.quantile(boot, 0.975) * 100),
                     "systems_positive": int((values > 0).sum()), "systems_negative": int((values < 0).sum())})
    omnibus = {"role": role, "friedman_chi2": float(test.statistic), "df": len(LANGS) - 1,
               "p_value": float(test.pvalue), "kendall_w": w,
               "kendall_w_ci_low": float(np.quantile(boot_w, 0.025)),
               "kendall_w_ci_high": float(np.quantile(boot_w, 0.975)), "n_system_blocks": len(systems)}
    return omnibus, pd.DataFrame(rows)


def tables(scores: pd.DataFrame, systems, out: Path, n_boot: int) -> dict:
    boot_w, boot_b, directions = stratified_bootstrap(scores, systems, n_boot, BOOTSTRAP_SEED)
    pos = {m: i for i, m in enumerate(systems)}
    head = []
    for m in systems:
        rows = scores[scores.model == m]
        dmeans = rows.groupby("direction")["canonical_rate"].mean()
        head.append({
            "model": m, "n_scenarios": len(rows), "canonical_mean": float(rows.canonical_rate.mean()),
            "bootstrap_lo": float(np.quantile(boot_w[:, pos[m]], 0.025)),
            "bootstrap_hi": float(np.quantile(boot_w[:, pos[m]], 0.975)),
            "direction_balanced_mean": float(dmeans.mean()),
            "direction_balanced_lo": float(np.quantile(boot_b[:, pos[m]], 0.025)),
            "direction_balanced_hi": float(np.quantile(boot_b[:, pos[m]], 0.975)),
            "legacy_mean": float(rows.legacy_success_rate.mean()),
            "lid_gated_mean": float(rows.canonical_lid_gated.mean()),
            "lid_flag_rate": float(1 - rows.lid_passed.mean()),
            "synthetic_fill_n": int(rows.synthetic_fill.sum()),
        })
    headline = pd.DataFrame(head).sort_values("canonical_mean", ascending=False)
    headline.to_csv(out / "headline.csv", index=False)

    layer_rows = []
    for m in systems:
        rows = scores[scores.model == m]
        for k in (1, 2, 3):
            layer_rows.append({"model": m, "layer": f"L{k}", "n_scenarios": len(rows),
                               "mean_scenario_rate": float(rows[f"rate_l{k}"].mean()),
                               "n_criteria": int(rows[f"n_l{k}"].sum()),
                               "criterion_micro_rate": float(rows[f"met_l{k}"].sum() / rows[f"n_l{k}"].sum())})
    layers = pd.DataFrame(layer_rows)
    layers.to_csv(out / "layers.csv", index=False)

    lid_rows = []
    for gtype, key in (("model", "model"), ("target", "target_lang")):
        for group, rows in scores.groupby(key):
            lid_rows.append({
                "group_type": gtype, "group": group, "n": len(rows),
                "canonical_mean": float(rows.canonical_rate.mean()),
                "stored_lid_gated_mean": float(rows.canonical_lid_gated.mean()),
                "delta_gated_minus_canonical": float(rows.canonical_lid_gated.mean() - rows.canonical_rate.mean()),
                "any_lid_flag_rate": float(1 - rows.lid_passed.mean()),
                "translation_lid_flag_rate": float(1 - rows.translation_lid_passed.mean()),
                "response_lid_flag_rate": float(1 - rows.response_lid_passed.mean()),
            })
    pd.DataFrame(lid_rows).to_csv(out / "lid_sensitivity.csv", index=False)

    observed = dict(zip(headline.model, headline.canonical_mean))
    n_ids = scores.record_id.nunique()
    pairs = []
    for i, a in enumerate(systems):
        for j in range(i + 1, len(systems)):
            b = systems[j]
            v = boot_w[:, i] - boot_w[:, j]
            pairs.append({"model_a": a, "model_b": b, "delta_a_minus_b": observed[a] - observed[b],
                          "bootstrap_lo": float(np.quantile(v, 0.025)), "bootstrap_hi": float(np.quantile(v, 0.975)),
                          "n_scenarios_paired": n_ids, "bootstrap_replicates": n_boot, "seed": BOOTSTRAP_SEED})
    pd.DataFrame(pairs).to_csv(out / "paired_differences.csv", index=False)

    if len(systems) >= 3:  # the Friedman test treats systems as blocks
        t_omni, t_eff = language_analysis(scores, systems, "target")
        s_omni, s_eff = language_analysis(scores, systems, "source")
        pd.concat([t_eff, s_eff], ignore_index=True).to_csv(out / "language_effects.csv", index=False)
        write_json(out / "language_omnibus.json", {"target": t_omni, "source": s_omni})
    else:
        t_omni = s_omni = None
        print("note: language effects need at least 3 systems; skipped", flush=True)

    rep = scores[scores.model == systems[0]]
    monotonic = 0
    for m in systems:
        p = layers[layers.model == m].set_index("layer")["mean_scenario_rate"]
        monotonic += int(p["L1"] > p["L2"] > p["L3"])
    summary = {
        "directed_scenarios": int(n_ids), "model_scenario_rows": len(scores), "directions": len(directions),
        "direction_counts": {k: int(v) for k, v in rep.groupby("direction").size().sort_index().items()},
        "checklist_criteria_mean": float(rep.n_total.mean()), "checklist_criteria_min": int(rep.n_total.min()),
        "checklist_criteria_max": int(rep.n_total.max()), "canonical_criterion_verdicts": int(scores.n_total.sum()),
        "models_with_strict_L1_gt_L2_gt_L3": monotonic,
        "max_abs_scenario_vs_direction_balanced_points": float(
            (100 * (headline.canonical_mean - headline.direction_balanced_mean).abs()).max()),
        "target_language": t_omni, "source_language": s_omni,
    }
    write_json(out / "summary.json", summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--judged", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--systems", default=",".join(MODEL_ORDER), help="comma list (default: the ten paper systems)")
    ap.add_argument("--bootstrap", type=int, default=10_000)
    ap.add_argument("--dedup-threshold", type=float, default=DEDUP_THRESHOLD)
    a = ap.parse_args()
    systems = tuple(a.systems.split(","))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    judged = Path(a.judged)
    missing = [s for s in systems if not (judged / f"{s}.jsonl").exists()]
    if missing:
        raise SystemExit(f"no judged file for: {missing} in {judged}")

    scenarios = load_scenarios(a.data)
    masks = dedup_masks(scenarios, a.dedup_threshold)
    rows, diag = scenario_scores(scenarios, masks, judged, systems)
    with open(out / "scenario_scores.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SCENARIO_FIELDS)
        w.writeheader()
        w.writerows(rows)
    diag.update({"scenarios": len(scenarios), "systems": list(systems), "bootstrap_replicates": a.bootstrap,
                 "bootstrap_seed": BOOTSTRAP_SEED, "dedup_threshold": a.dedup_threshold})
    write_json(out / "diagnostics.json", diag)
    if diag["missing_filled"]:
        print(f"WARNING: scored as failures (no judged record): {diag['missing_filled']}", flush=True)
    summary = tables(pd.DataFrame(rows), systems, out, a.bootstrap)
    print(pd.read_csv(out / "headline.csv")[["model", "canonical_mean", "bootstrap_lo", "bootstrap_hi",
                                              "lid_gated_mean"]].to_string(index=False))
    if summary["target_language"]:
        print(f"target-language Kendall W {summary['target_language']['kendall_w']:.3f}; "
              f"source-language Kendall W {summary['source_language']['kendall_w']:.3f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
