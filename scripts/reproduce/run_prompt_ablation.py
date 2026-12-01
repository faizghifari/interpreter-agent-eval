"""Prompt ablation: seven LLM interpreters under six interpreter briefs, on the difficult subset.

Briefs (prompts/templates.py), all six reported in the paper
  cultural_context   the paper's main brief (taken from the main single-turn run, not re-run here)
  direct_no_context  "translate directly and literally", no scenario context
  direct_context     the same with the conversation context
  neutral            the direct brief without the literal-translation sentence, no scenario context
  neutral_context    neutral plus the conversation context
  spec_aware         an 8-field translation specification (Kayano & Sugawara, 2025)
Subset: subsets/prompt_ablation_difficult.json (1,116 scenarios). Judge: Clef 27B (the paper's), met = P >= 0.5.

Commands
  run    translate / respond / verify / Clef-judge every brief with run_single_turn.py:
           uv run python scripts/reproduce/run_prompt_ablation.py run --data DATA --run-dir runs/ablation
  score  the paper's tables from the judged records:
           uv run python scripts/reproduce/run_prompt_ablation.py score --data DATA --run-dir runs/ablation \
               --baseline runs/single_turn/judge_clef --out runs/ablation/scores
         --baseline is the main run's Clef-judged directory (cultural_context brief, and the dedicated MT systems).

Scoring
  * An output's score is its canonical rate, as in the main results (score_single_turn.py): the share of the
    scenario's L1-L3 items met, after the same LaBSE dedup (cosine >= 0.80); mandatory-constraint items do not
    count. No language-check gate is applied.
  * Six-brief table (the paper's ablation table): over the (system, scenario) pairs scored under all six briefs,
    pooled, per target language and per system; paired differences for the comparisons the paper cites, with a
    95% CI from 2,000 bootstrap resamples of scenarios (one random stream, seed 0). An untranslated output of a
    neutral brief scores 0.
  * Four-brief comparison (direct, direct + context, spec-aware, cultural; the earlier analysis): per system,
    only scenarios scored under all four are kept; deltas vs the cultural brief with a 95% bootstrap CI
    (10,000 resamples, seed 0). Each neutral brief is also compared with each of these four separately.
  * Dedicated MT (Google Translate, NLLB, SeamlessM4T) on the same scenarios: their main-run outputs (they take
    no brief), pooled and by target language.

Ported from research/prompt_ablation/analyze_ablation.py, research/laya_judge/clef_ablation_analyze.py (rescore,
mt_table) and research/rebuttal/neutral_analyze.py.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEDUP_THRESHOLD, LANGS, LLM_INTERPRETERS, load_subset, read_jsonl, write_json  # noqa: E402

SUBSET = "prompt_ablation_difficult"
MAIN_CONDS = ["direct_no_context", "direct_context", "spec_aware", "cultural_context"]
NEW_CONDS = ["direct_no_context", "direct_context", "spec_aware"]
EXTRA_CONDS = ["neutral", "neutral_context"]
SIX = ["direct_no_context", "direct_context", "neutral", "neutral_context", "spec_aware", "cultural_context"]
SIX_COMPARE = [("neutral", "direct_no_context"), ("neutral", "direct_context"), ("neutral_context", "neutral"),
               ("neutral_context", "direct_context"), ("spec_aware", "neutral_context"),
               ("cultural_context", "neutral_context"), ("spec_aware", "neutral"), ("cultural_context", "neutral")]
MT_SYSTEMS = ["google-web", "nllb-200-3.3B", "seamless-m4t-v2-large"]
ABLATION_SYSTEMS = sorted(LLM_INTERPRETERS)  # the analysis iterates systems alphabetically


# ----------------------------------------------------------------------------------------------- run
def cmd_run(a):
    here = Path(__file__).resolve().parent
    for cond in a.conditions.split(","):
        cmd = [sys.executable, str(here / "run_single_turn.py"), "--data", a.data,
               "--run-dir", str(Path(a.run_dir) / cond), "--subset", SUBSET, "--condition", cond,
               "--systems", ",".join(LLM_INTERPRETERS), "--stages", a.stages, "--gemini-keys", a.gemini_keys]
        if a.dry_run:
            cmd.append("--dry-run")
        print(f"== {cond}", flush=True)
        if subprocess.run(cmd).returncode != 0:
            raise SystemExit(f"{cond} failed")


# --------------------------------------------------------------------------------------------- score
_SCENARIOS: dict = {}
_MASKS: dict = {}


def init_scoring(data, ids: set):
    """Load the subset's L1-L3 items and their LaBSE keep-masks (the main results' item set)."""
    import score_single_turn as sst
    _SCENARIOS.clear()
    _SCENARIOS.update({rid: sc for rid, sc in sst.load_scenarios(data).items() if rid in ids})
    _MASKS.clear()
    _MASKS.update(sst.dedup_masks(_SCENARIOS, DEDUP_THRESHOLD))


def success_rate(rec) -> float:
    """Canonical rate: share of the scenario's deduplicated L1-L3 items met (score_single_turn.py)."""
    import score_single_turn as sst
    rid = str(rec["record_id"])
    res = [c for c in ((rec.get("evaluation") or {}).get("results") or []) if c]
    matched, _, _ = sst.match_canonical(res, _SCENARIOS[rid]["flat"])
    mask = _MASKS.get(rid)
    if mask is not None and len(mask) == len(matched):
        matched = [x for x, keep in zip(matched, mask) if keep]
    return sum(met for _, _, met in matched) / len(matched) if matched else 0.0


def lang_ok(rec):
    ev = rec.get("evaluation") or {}
    v = ev.get("language_check_passed", rec.get("language_check_passed"))
    return bool(v) if v is not None else None


def judged(dir_: Path, system: str, ids: set):
    out = {}
    path = dir_ / f"{system}.jsonl"
    if not path.exists():
        return out
    for r in read_jsonl(path):
        if r["record_id"] in ids:
            out[r["record_id"]] = r
    return out


def load_rows(run_dir: Path, baseline: Path, ids: set, langs: dict) -> pd.DataFrame:
    rows = []
    abl_ids = {}
    for m in ABLATION_SYSTEMS:
        per = {}
        for cond in NEW_CONDS:
            recs = judged(run_dir / cond / "judge_clef", m, ids)
            per[cond] = set(recs)
            for rid, r in recs.items():
                rows.append({"model": m, "condition": cond, "record_id": rid, "source_lang": langs[rid][0],
                             "target_lang": langs[rid][1], "success_rate": success_rate(r), "lang_ok": lang_ok(r)})
        abl_ids[m] = set.intersection(*per.values())
    for m in ABLATION_SYSTEMS:
        for rid, r in judged(baseline, m, abl_ids[m]).items():
            rows.append({"model": m, "condition": "cultural_context", "record_id": rid, "source_lang": langs[rid][0],
                         "target_lang": langs[rid][1], "success_rate": success_rate(r), "lang_ok": lang_ok(r)})
    return pd.DataFrame(rows)


def paired_frame(df: pd.DataFrame) -> pd.DataFrame:
    keep = []
    for _, g in df.groupby("model"):
        counts = g.groupby("record_id")["condition"].nunique()
        keep.append(g[g["record_id"].isin(set(counts[counts == len(MAIN_CONDS)].index))])
    return pd.concat(keep, ignore_index=True)


def bootstrap_delta_ci(a, b, n_boot=10_000, seed=0):
    d = a - b
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return d.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def four_brief(df: pd.DataFrame, out: Path) -> dict:
    p = paired_frame(df)
    p["direction"] = p["source_lang"] + "→" + p["target_lang"]
    rows = []
    for model, g in p.groupby("model"):
        wide = g.pivot_table(index="record_id", columns="condition", values="success_rate")
        for cond in MAIN_CONDS:
            row = {"model": model, "condition": cond, "n": len(wide), "mean_success": wide[cond].mean()}
            if cond != "cultural_context":
                d, lo, hi = bootstrap_delta_ci(wide[cond].to_numpy(), wide["cultural_context"].to_numpy())
                row.update(delta_vs_baseline=d, delta_ci_low=lo, delta_ci_high=hi, significant=(lo > 0) or (hi < 0))
            rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "summary_model_condition.csv", index=False)
    pooled_wide = p.pivot_table(index=["model", "record_id"], columns="condition", values="success_rate").dropna()
    pooled = {}
    for cond in MAIN_CONDS:
        pooled[cond] = {"mean": pooled_wide[cond].mean(), "n": len(pooled_wide)}
        if cond != "cultural_context":
            d, lo, hi = bootstrap_delta_ci(pooled_wide[cond].to_numpy(), pooled_wide["cultural_context"].to_numpy())
            pooled[cond].update(delta=d, ci=[lo, hi])
    (p.groupby(["target_lang", "condition"])["success_rate"].agg(["mean", "count"]).reset_index()
     .to_csv(out / "summary_lang_condition.csv", index=False))
    (p.groupby(["direction", "condition"])["success_rate"].agg(["mean", "count"]).reset_index()
     .to_csv(out / "summary_direction_condition.csv", index=False))
    lc = (p.dropna(subset=["lang_ok"]).groupby(["model", "condition"])["lang_ok"].agg(["mean", "count"])
          .reset_index().rename(columns={"mean": "lang_check_pass_rate"}))
    lc.to_csv(out / "langcheck_model_condition.csv", index=False)
    n_pairs = p[p.condition == "cultural_context"].groupby("model")["record_id"].count()
    summary = {"pooled": json.loads(json.dumps(pooled, default=float)),
               "n_paired_per_model": {k: int(v) for k, v in n_pairs.items()},
               "langcheck": json.loads(lc.to_json(orient="records"))}
    write_json(out / "summary.json", summary)
    return summary


def mt_table(baseline: Path, ids: set, langs: dict) -> pd.DataFrame:
    rows = []
    for m in MT_SYSTEMS:
        for rid, r in judged(baseline, m, ids).items():
            rows.append({"model": m, "target_lang": langs[rid][1], "success_rate": success_rate(r)})
    d = pd.DataFrame(rows)
    tab = d.groupby(["model", "target_lang"]).success_rate.mean().unstack()[list(LANGS)]
    tab.insert(0, "all", d.groupby("model").success_rate.mean())
    tab.insert(0, "n", d.groupby("model").size())
    return (100 * tab.drop(columns="n")).round(1).join(tab["n"])


def extra_brief(name: str, run_dir: Path, rows: pd.DataFrame, ids: set, out: Path):
    """Neutral-style brief vs each of the four briefs (paired outputs; untranslated outputs score 0)."""
    neu = {}
    for m in ABLATION_SYSTEMS:
        recs = judged(run_dir / name / "judge_clef", m, ids)
        units = run_dir / name / "00_units.jsonl"
        unit_ids = [u["record_id"] for u in read_jsonl(units)] if units.exists() else sorted(ids)
        for rid in unit_ids:
            neu[(m, rid)] = success_rate(recs[rid]) if rid in recs else 0.0
    other = {(r.model, r.condition, r.record_id): r.success_rate for r in rows.itertuples()}
    tl = {r.record_id: r.target_lang for r in rows.itertuples()}
    models = sorted({m for m, _ in neu})
    res = {"brief": name, "n_outputs": len(neu), "by_condition": {}}
    rng = random.Random(0)
    for c in MAIN_CONDS:
        pairs = [(m, rid, neu[(m, rid)], other[(m, c, rid)]) for (m, rid) in neu if (m, c, rid) in other]
        by_rid = defaultdict(list)
        for m, rid, x, y in pairs:
            by_rid[rid].append(x - y)
        rids = sorted(by_rid)

        def mean_diff(rs):
            xs = [x for r in rs for x in by_rid[r]]
            return 100 * sum(xs) / len(xs)

        obs = mean_diff(rids)
        boots = sorted(mean_diff([rng.choice(rids) for _ in rids]) for _ in range(2000))
        per_model = {}
        for m in models:
            pm = [(x, y) for mm, _, x, y in pairs if mm == m]
            per_model[m] = {name: 100 * sum(x for x, _ in pm) / len(pm), c: 100 * sum(y for _, y in pm) / len(pm),
                            "n": len(pm)}
        per_lang = {}
        for t in sorted({tl[r] for r in rids}):
            pl = [(x, y) for _, rid, x, y in pairs if tl[rid] == t]
            per_lang[t] = {name: 100 * sum(x for x, _ in pl) / len(pl), c: 100 * sum(y for _, y in pl) / len(pl)}
        res["by_condition"][c] = {
            "n_pairs": len(pairs), f"{name}_mean": 100 * sum(q[2] for q in pairs) / len(pairs),
            "cond_mean": 100 * sum(q[3] for q in pairs) / len(pairs), "diff": obs, "ci95": [boots[49], boots[1949]],
            f"n_models_{name}_higher": sum(v[name] > v[c] for v in per_model.values()),
            "per_model": per_model, "per_target_lang": per_lang}
    write_json(out / f"{name}_vs_briefs.json", res)
    return res


def neutral_scores(name, run_dir: Path, ids: set):
    """(system, record) -> score for a neutral brief; an output without a judged record scores 0."""
    out = {}
    for m in ABLATION_SYSTEMS:
        recs = judged(run_dir / name / "judge_clef", m, ids)
        units = run_dir / name / "00_units.jsonl"
        for rid in ([u["record_id"] for u in read_jsonl(units)] if units.exists() else sorted(ids)):
            out[(m, rid)] = success_rate(recs[rid]) if rid in recs else 0.0
    return out


def six_brief(run_dir: Path, rows: pd.DataFrame, ids: set, langs: dict, out: Path):
    """The paper's six-brief table and paired comparisons (research/rebuttal/neutral_context_analyze.py)."""
    S = {(r.model, r.condition, r.record_id): r.success_rate for r in rows.itertuples() if r.condition in MAIN_CONDS}
    for name in EXTRA_CONDS:
        for (m, rid), v in neutral_scores(name, run_dir, ids).items():
            S[(m, name, rid)] = v
    tl = {rid: langs[rid][1] for rid in ids}
    models = sorted({m for m, c, _ in S if c == "neutral"})
    keys = sorted(k for k in {(m, rid) for m, c, rid in S if c == "neutral_context"}
                  if all((k[0], c, k[1]) in S for c in SIX))
    mean = lambda xs: 100 * sum(xs) / len(xs)  # noqa: E731
    res = {"n_paired_all_six": len(keys), "n_scenarios": len({r for _, r in keys}), "pooled": {},
           "per_target_lang": {}, "per_model": {}, "compare": {}}
    for c in SIX:
        res["pooled"][c] = mean([S[(m, c, r)] for m, r in keys])
        res["per_target_lang"][c] = {t: mean([S[(m, c, r)] for m, r in keys if tl[r] == t])
                                     for t in sorted({tl[r] for _, r in keys})}
        res["per_model"][c] = {mm: mean([S[(m, c, r)] for m, r in keys if m == mm]) for mm in models}
    rng = random.Random(0)
    for x, y in SIX_COMPARE:
        by_rid = defaultdict(list)
        per_m = defaultdict(lambda: [[], []])
        for m, r in keys:
            by_rid[r].append(S[(m, x, r)] - S[(m, y, r)])
            per_m[m][0].append(S[(m, x, r)])
            per_m[m][1].append(S[(m, y, r)])
        rids = sorted(by_rid)

        def md(rs):
            return mean([v for r in rs for v in by_rid[r]])

        boots = sorted(md([rng.choice(rids) for _ in rids]) for _ in range(2000))
        res["compare"][f"{x}-{y}"] = {
            "n_pairs": sum(len(v) for v in by_rid.values()), "diff": md(rids), "ci95": [boots[49], boots[1949]],
            "n_models_a_higher": sum(mean(v[0]) > mean(v[1]) for v in per_m.values()), "n_models": len(per_m),
            "per_model": {m: [mean(v[0]), mean(v[1])] for m, v in per_m.items()}}
    write_json(out / "six_briefs.json", res)
    return res


def cmd_score(a):
    data, run_dir, baseline, out = a.data, Path(a.run_dir), Path(a.baseline), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = set(load_subset(data, SUBSET))
    init_scoring(data, ids)
    langs = {}
    for f in sorted((Path(data) / "single_turn").glob("*.jsonl")):
        for r in read_jsonl(f):
            langs[f"{r['segment_id']}_{r['direction']}"] = (r["source_language_code"], r["target_language_code"])
    rows = load_rows(run_dir, baseline, ids, langs)
    rows.to_csv(out / "rows.csv", index=False)
    summary = four_brief(rows, out)
    mt_table(baseline, ids, langs).to_csv(out / "mt_systems.csv")
    for name in EXTRA_CONDS:
        if (run_dir / name / "judge_clef").exists():
            r = extra_brief(name, run_dir, rows, ids, out)
            d = r["by_condition"]
            print(f"{name}: " + "; ".join(f"vs {c} {v['diff']:+.1f} [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}]"
                                         for c, v in d.items()))
    if all((run_dir / name / "judge_clef").exists() for name in EXTRA_CONDS):
        six = six_brief(run_dir, rows, ids, langs, out)
        print(f"six briefs ({six['n_paired_all_six']} paired outputs): "
              + ", ".join(f"{c} {v:.1f}" for c, v in six["pooled"].items()))
    print("pooled:", {c: round(100 * v["mean"], 1) for c, v in summary["pooled"].items()},
          "paired per system:", summary["n_paired_per_model"])
    print(pd.read_csv(out / "mt_systems.csv").to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--data", required=True)
    r.add_argument("--run-dir", required=True)
    r.add_argument("--conditions", default=",".join(NEW_CONDS + EXTRA_CONDS))
    r.add_argument("--stages", default="translate,respond,verify,clef")
    r.add_argument("--gemini-keys", default="GEMINI_API_KEY")
    r.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("--data", required=True)
    s.add_argument("--run-dir", required=True)
    s.add_argument("--baseline", required=True, help="main single-turn run's judge_clef directory")
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    cmd_run(a) if a.cmd == "run" else cmd_score(a)


if __name__ == "__main__":
    main()
