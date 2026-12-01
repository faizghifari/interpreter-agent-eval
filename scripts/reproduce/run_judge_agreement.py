"""Cross-judge agreement: Clef 27B against three LLM judges on a sample of single-turn outputs
(paper sections "Clef vs LLM Judges" and the judge-validation appendix).

Sample: subsets/judge_agreement_sample.json, (system, record) pairs of Gemini 3.1 Flash Lite and Qwen3.5 Flash
outputs. Judges: Clef 27B and Gemini 3.1 Pro (taken from the main single-turn run), GPT-5.4 and DeepSeek V4 Pro
(run here). Every judge answers the same judge prompt (pipeline/operations.build_judge_prompt) with the same
checklist; the LLM judges at reasoning effort low.

Commands
  run --judge gpt-5.4 --submit / --collect   GPT-5.4 (gpt-5.4-2026-03-05) through the OpenAI Batch API, JSON mode
  run --judge deepseek-v4-pro                DeepSeek V4 Pro through OpenRouter, temperature 0 (resumable)
  score                                      the paper's numbers:
      * per scope (all items, L1-L3, L1, L2, L3): Clef pass rate; per LLM judge its pass rate, Clef's AUROC (Clef
        P(true) as the score), Cohen's kappa and raw agreement of Clef's verdicts (P >= 0.5) with it; kappa between
        each pair of LLM judges
      * L1/L2/L3 pass rates per judge, pooled and per translating system
      * family preference: per system, Clef's L1-L3 pass rate minus the mean of the three LLM judges per record,
        with bootstrap CIs (4,000 resamples) and the Qwen-minus-Flash-Lite difference
Only items answered by all four judges count. Items are matched by their position in the scenario's checklist.

Example
  uv run python scripts/reproduce/run_judge_agreement.py run --judge gpt-5.4 --submit \
      --data DATA --single-turn-run runs/single_turn --out runs/judge_agreement
  uv run python scripts/reproduce/run_judge_agreement.py score --data DATA --single-turn-run runs/single_turn \
      --out runs/judge_agreement
Ported from research/laya_judge/clef_g2_numbers.py (cross_judge, family) and research/functions/judge_redo.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LAYER_FIELDS, LAYERS, REPO, load_subset, read_jsonl, single_turn_files, write_json  # noqa: E402

sys.path.insert(0, str(REPO / "src"))
LLM_JUDGES = ["gemini", "gpt-5.4", "deepseek-v4-pro"]
GPT_MODEL = "gpt-5.4-2026-03-05"
DEEPSEEK_MODEL = "deepseek/deepseek-v4-pro"
THRESHOLD = 0.5


def sample_pairs(data):
    raw = json.loads((Path(data) / "subsets" / "judge_agreement_sample.json").read_text())["pairs"]
    return [(p["system"], p["record_id"]) for p in raw]


def sample_records(data, run):
    want = defaultdict(set)
    for s, rid in sample_pairs(data):
        want[s].add(rid)
    out = []
    for s, ids in want.items():
        for r in read_jsonl(Path(run) / "verify" / f"{s}.jsonl"):
            if r["record_id"] in ids and (r.get("translated_text") or "").strip():
                out.append((s, r))
    return out


# --------------------------------------------------------------------------------------------------- run
def write_verdicts(out, judge, system, rec, ev):
    path = Path(out) / f"judge_{judge}" / f"{system}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"record_id": rec["record_id"], "model": system, "evaluation": {
            "results": [{"id": c.id, "criteria": c.criteria, "met": bool(c.met)} for c in ev.results]}},
            ensure_ascii=False) + "\n")


def done_keys(out, judge):
    d = Path(out) / f"judge_{judge}"
    return {(p.stem, r["record_id"]) for p in d.glob("*.jsonl") for r in read_jsonl(p)} if d.exists() else set()


def run_gpt(a, recs):
    from dotenv import load_dotenv
    from interpreter_agent_eval.pipeline import operations as ops
    from interpreter_agent_eval.pipeline.batch import COMPLETED, FAILED, BatchRequest, OpenAIBatchClient

    load_dotenv(REPO / ".env")
    client = OpenAIBatchClient(api_key=os.environ["OPENAI_API_KEY"])
    state_path = Path(a.out) / "judge_gpt-5.4" / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"jobs": []}
    by_cid = {f"{s}|{r['record_id']}": (s, r) for s, r in recs}
    req = lambda cid: BatchRequest(custom_id=cid, prompt=ops.build_judge_prompt(by_cid[cid][1]),  # noqa: E731
                                   config={"json": True, "reasoning_effort": "low"})
    done = done_keys(a.out, "gpt-5.4")
    if a.submit:
        flight = {c for j in state["jobs"] if not j.get("collected") for c in j["custom_ids"]}
        todo = [c for c, (s, r) in by_cid.items() if (s, r["record_id"]) not in done and c not in flight]
        for i in range(0, len(todo), 2000):
            chunk = todo[i:i + 2000]
            name = client.submit([req(c) for c in chunk], GPT_MODEL)
            state["jobs"].append({"name": name, "custom_ids": chunk})
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(json.dumps(state))
            print(f"submitted {name}: {len(chunk)}")
    if a.collect:
        for job in state["jobs"]:
            if job.get("collected"):
                continue
            st = client.poll(job["name"])
            if st not in (COMPLETED, FAILED):
                print(f"{job['name']}: {st}")
                continue
            if st == COMPLETED:
                for cid, text in client.collect(job["name"], [req(c) for c in job["custom_ids"]]).items():
                    s, r = by_cid[cid]
                    try:
                        write_verdicts(a.out, "gpt-5.4", s, r, ops._parse_judge_text(text or ""))
                    except Exception as e:  # noqa: BLE001
                        print(f"unparseable {cid}: {str(e)[:120]}")
            job["collected"] = True
            state_path.write_text(json.dumps(state))
    print(f"GPT-5.4 verdicts: {len(done_keys(a.out, 'gpt-5.4'))} of {len(recs)}")


def run_deepseek(a, recs):
    from dotenv import load_dotenv
    from openai import OpenAI
    from interpreter_agent_eval.pipeline import operations as ops

    load_dotenv(REPO / ".env")
    client = OpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1")
    done = done_keys(a.out, "deepseek-v4-pro")
    todo = [(s, r) for s, r in recs if (s, r["record_id"]) not in done]

    def one(item):
        s, r = item
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=DEEPSEEK_MODEL, messages=[{"role": "user", "content": ops.build_judge_prompt(r)}],
                    temperature=0, max_tokens=16000, response_format={"type": "json_object"},
                    extra_body={"reasoning": {"effort": "low"}}, timeout=240)
                return s, r, ops._parse_judge_text(resp.choices[0].message.content or "")
            except Exception:  # noqa: BLE001
                time.sleep(2 * (attempt + 1))
        return s, r, None

    with ThreadPoolExecutor(a.concurrency) as pool:
        for s, r, ev in pool.map(one, todo):
            if ev is not None:
                write_verdicts(a.out, "deepseek-v4-pro", s, r, ev)
    print(f"DeepSeek verdicts: {len(done_keys(a.out, 'deepseek-v4-pro'))} of {len(recs)}")


def cmd_run(a):
    recs = sample_records(a.data, a.single_turn_run)
    run_gpt(a, recs) if a.judge == "gpt-5.4" else run_deepseek(a, recs)


# ------------------------------------------------------------------------------------------------- score
def item_layers(data):
    """record_id -> layer of each checklist item in verification-prompt order (mcc first, then L1, L2, L3)."""
    out = {}
    for f in single_turn_files(data):
        for r in read_jsonl(f):
            lay = ["mcc"] * len(r["mandatory_cultural_constraints"])
            for layer in LAYERS:
                lay += [layer] * len(r[LAYER_FIELDS[layer]])
            out[f"{r['segment_id']}_{r['direction']}"] = lay
    return out


def long_table(data, run, out):
    """rows[(system, record, position)] = {judge: met}, meta[...] = layer, P[...] = Clef P(true)."""
    layers = item_layers(data)
    pairs = set(sample_pairs(data))
    srcs = {"gemini": Path(run) / "judge_gemini", "gpt-5.4": Path(out) / "judge_gpt-5.4",
            "deepseek-v4-pro": Path(out) / "judge_deepseek-v4-pro"}
    rows, meta, P = defaultdict(dict), {}, {}
    for judge, d in srcs.items():
        for p in d.glob("*.jsonl"):
            for r in read_jsonl(p):
                key = (p.stem, r["record_id"])
                res = [c for c in ((r.get("evaluation") or {}).get("results") or []) if c]
                lay = layers.get(r["record_id"])
                if key not in pairs or lay is None or len(res) != len(lay):
                    continue
                for i, c in enumerate(res):
                    rows[key + (i,)][judge] = bool(c.get("met"))
                    meta[key + (i,)] = lay[i]
    for p in (Path(run) / "judge_clef").glob("*.jsonl"):
        for r in read_jsonl(p):
            key = (p.stem, r["record_id"])
            res = (r.get("evaluation") or {}).get("results") or []
            if key in pairs and len(res) == len(layers.get(r["record_id"], [])):
                for i, c in enumerate(res):
                    P[key + (i,)] = c["clef_p"]
    return rows, meta, P


def kap(a, b):
    from sklearn.metrics import cohen_kappa_score
    return round(float(cohen_kappa_score(a, b)), 3)


def agree(a, b):
    return round(float(100 * (np.asarray(a) == np.asarray(b)).mean()), 1)


def cross_judge(P, rows, meta, t=THRESHOLD):
    from sklearn.metrics import roc_auc_score

    keys = [k for k in rows if all(j in rows[k] for j in LLM_JUDGES) and k in P and P[k] == P[k]]
    res = {"n_records": len({(k[0], k[1]) for k in keys}), "n_criteria": len(keys)}
    scopes = (("all", lambda lay: True), ("L1-L3", lambda lay: lay in LAYERS), ("L1", lambda lay: lay == "layer_1"),
              ("L2", lambda lay: lay == "layer_2"), ("L3", lambda lay: lay == "layer_3"))
    for scope, sel in scopes:
        ks = [k for k in keys if sel(meta[k])]
        p = np.array([P[k] for k in ks])
        c = p >= t
        d = {"n": len(ks), "clef_pass": round(float(100 * c.mean()), 1)}
        for j in LLM_JUDGES:
            y = np.array([rows[k][j] for k in ks])
            d[j] = {"auroc": round(float(roc_auc_score(y, p)), 3), "kappa": kap(y, c), "agree": agree(y, c),
                    "pass": round(float(100 * y.mean()), 1)}
        for x, y in (("gemini", "gpt-5.4"), ("gemini", "deepseek-v4-pro"), ("gpt-5.4", "deepseek-v4-pro")):
            d[f"{x}~{y}"] = kap([rows[k][x] for k in ks], [rows[k][y] for k in ks])
        res[scope] = d
    return res, keys


def layer_rates(P, rows, meta, keys, t=THRESHOLD):
    out = {}
    for scope in ["all"] + sorted({k[0] for k in keys}):
        ks = [k for k in keys if scope == "all" or k[0] == scope]
        d = {"n_records": len({(k[0], k[1]) for k in ks})}
        for lay in LAYERS:
            sel = [k for k in ks if meta[k] == lay]
            d[lay] = {"n": len(sel), "clef": round(100 * sum(P[k] >= t for k in sel) / len(sel), 1),
                      **{j: round(100 * sum(rows[k][j] for k in sel) / len(sel), 1) for j in LLM_JUDGES}}
        d["L1>L2>L3"] = {j: d["layer_1"][j] > d["layer_2"][j] > d["layer_3"][j] for j in ["clef"] + LLM_JUDGES}
        out[scope] = d
    return out


def family(P, rows, meta, keys, t=THRESHOLD, n_boot=4000, seed=20261015):
    ks = [k for k in keys if meta[k] in LAYERS]
    per = defaultdict(lambda: defaultdict(list))
    for k in ks:
        per[k[0]][k[1]].append((float(P[k] >= t), np.mean([rows[k][j] for j in LLM_JUDGES]),
                                *[float(rows[k][j]) for j in LLM_JUDGES]))
    rng = np.random.default_rng(seed)
    out, vecs = {}, {}
    for m, recs in per.items():
        r = list(recs.values())
        rec = np.array([[np.mean([x[0] for x in v]), np.mean([x[1] for x in v])]
                        + [np.mean([x[2 + i] for x in v]) for i in range(3)] for v in r])
        delta = rec[:, 0] - rec[:, 1]
        boots = [delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(n_boot)]
        out[m] = {"n_records": len(r), "clef": round(100 * rec[:, 0].mean(), 1),
                  "llm_mean": round(100 * rec[:, 1].mean(), 1), "gemini": round(100 * rec[:, 2].mean(), 1),
                  "gpt": round(100 * rec[:, 3].mean(), 1), "deepseek": round(100 * rec[:, 4].mean(), 1),
                  "delta": round(100 * delta.mean(), 2),
                  "ci": [round(100 * float(np.quantile(boots, .025)), 2), round(100 * float(np.quantile(boots, .975)), 2)]}
        vecs[m] = delta
    if {"qwen3.5-flash", "gemini-flash-lite"} <= set(vecs):
        a, b = vecs["qwen3.5-flash"], vecs["gemini-flash-lite"]
        diff = np.array([a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean()
                         for _ in range(n_boot)])
        p = 2 * min((diff <= 0).mean(), (diff >= 0).mean())
        out["qwen_minus_flashlite_delta"] = {
            "value": round(100 * (a.mean() - b.mean()), 2),
            "ci": [round(100 * float(np.quantile(diff, .025)), 2), round(100 * float(np.quantile(diff, .975)), 2)],
            "p_boot": round(float(max(p, 1 / n_boot)), 4)}
    return out


def analyze(P, rows, meta):
    cj, keys = cross_judge(P, rows, meta)
    return {"threshold": THRESHOLD, "cross_judge": cj, "layers": layer_rates(P, rows, meta, keys),
            "family": family(P, rows, meta, keys)}


def cmd_score(a):
    rows, meta, P = long_table(a.data, a.single_turn_run, a.out)
    res = analyze(P, rows, meta)
    write_json(Path(a.out) / "judge_agreement.json", res)
    cj = res["cross_judge"]
    print(f"{cj['n_records']} records judged by all four judges")
    for j in LLM_JUDGES:
        print(f"  Clef vs {j}: AUROC {cj['all'][j]['auroc']}, kappa {cj['all'][j]['kappa']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "score"):
        sp = sub.add_parser(name)
        sp.add_argument("--data", required=True)
        sp.add_argument("--single-turn-run", required=True, help="the main run (verify/, judge_gemini/, judge_clef/)")
        sp.add_argument("--out", required=True)
        if name == "run":
            sp.add_argument("--judge", required=True, choices=["gpt-5.4", "deepseek-v4-pro"])
            sp.add_argument("--submit", action="store_true")
            sp.add_argument("--collect", action="store_true")
            sp.add_argument("--concurrency", type=int, default=8)
    a = ap.parse_args()
    cmd_run(a) if a.cmd == "run" else cmd_score(a)


if __name__ == "__main__":
    main()
