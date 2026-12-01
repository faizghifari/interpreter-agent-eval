"""Checklist-generator test (paper section "Self- and Family-Preference Check"): do Gemini-written checklists favour
Gemini translations? GPT-5.4 writes a second checklist for each test scenario, and the same translations of all ten
systems are judged against both checklists.

Inputs
  <data>/generator_inputs/selfpref_scenarios.jsonl   the checklist generator's input for each test scenario
  --single-turn-run   the main run: verify/ (translations, replies, language checks), judge_clef/ (Clef verdicts on
                      the Gemini checklists)
Commands (resumable)
  generate --submit / --collect   GPT-5.4 (gpt-5.4-2026-03-05, reasoning high) writes one checklist per scenario
                                  with the paper's generator prompt, repair, validation and content-safety screen
                                  (scripts/augment_opensubs_maps.py), then near-duplicate items are removed (LaBSE
                                  cosine >= 0.80)                 -> <out>/gpt_checklists.jsonl
                                  (--sync calls the API directly instead of the batch API)
  clef-input                      Clef inputs for the ten systems' outputs against the GPT-5.4 checklists; then, in
                                  the Clef environment:
                                  run_clef_judge.py --states <out>/clef_input.jsonl --out <out>/clef_p.jsonl
  judge-gemini --condition gpt|gemini --submit / --collect
                                  optional: Gemini 3.1 Pro (thinking high, as in the paper's run) judges the same
                                  outputs against either checklist set (batch API)
  score                           the paper's numbers, per judge: system scores under each checklist set, shift with
                                  95% CI, ranks, Kendall tau, Pearson r, and Gemini 3.1 Pro's shift relative to the
                                  other nine systems (raw points, share of headroom closed, logit), bootstrap over
                                  scenarios (5,000 resamples, seed 0)
Score of an output = share of all its checklist items met (Clef: P(true) >= 0.5; NaN = not met); 0 when its
language check failed. Only scenarios scored for all ten systems under both checklists count.

Ported from research/selfpref/{gen_checklists.py, rejudge.py, analyze.py} and
research/laya_judge/{build_selfpref_input.py, clef_selfpref_analyze.py}.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import REPO, parse_verification_prompt, read_jsonl, write_json, write_jsonl  # noqa: E402

sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
GEN_MODEL, GEN_REASONING, GEN_MAX_TOKENS = "gpt-5.4-2026-03-05", "high", 32768
JUDGE_MODEL, JUDGE_THINKING = "gemini-3.1-pro-preview", "high"
SYSTEMS = ["gemini-pro", "gemini-flash-lite", "qwen3.5-flash", "deepseek-v4-flash", "deepseek-v4-pro",
           "gpt-5.4-mini", "aya", "nllb-200-3.3B", "google-web", "seamless-m4t-v2-large"]
GP, B, T = "gemini-pro", 5000, 0.5


def scenarios(data):
    return list(read_jsonl(Path(data) / "generator_inputs" / "selfpref_scenarios.jsonl"))


def load_env():
    from dotenv import load_dotenv
    load_dotenv(REPO / ".env")


# --------------------------------------------------------------------------------------------- generate
def render(s):
    import augment_opensubs_maps as aug
    src, tgt = s["direction"].split("_")
    return aug._render_prompt(row=s["input_row"], is_fwd=s["is_fwd"], src_lang_name=aug.LANGS[src]["name"],
                              tgt_lang_name=aug.LANGS[tgt]["name"], src_lang_code=src, tgt_lang_code=tgt,
                              cultural_context=aug.CULTURAL_CONTEXT[s["lang_pair"]])


def body(prompt):
    return {"model": GEN_MODEL, "messages": [{"role": "user", "content": prompt}], "reasoning_effort": GEN_REASONING,
            "max_completion_tokens": GEN_MAX_TOKENS, "response_format": {"type": "json_object"}}


def process(s, text):
    """The paper generator's post-processing (augment_opensubs_maps._execute_task). Raises on rejection."""
    import augment_opensubs_maps as aug
    from _content_safety import classify_value

    generated = aug._normalize_generated_fields(aug._extract_json(text or ""))
    generated = aug._repair_generated_sample(generated=generated, row=s["input_row"], is_fwd=s["is_fwd"])
    errors = aug._validate_generated_sample(generated, row=s["input_row"], is_fwd=s["is_fwd"])
    hard = [e for e in errors if "empty" in e or "at least" in e or "priority" in e or "should include" in e]
    if hard:
        raise ValueError("; ".join(hard))
    if classify_value(generated).blocked:
        raise ValueError("content safety (generated)")
    src_code, tgt_code = aug.PAIR_LANGS[s["lang_pair"]]
    rec = aug._build_output_record(row=s["input_row"], generated=generated, src_code=src_code, tgt_code=tgt_code,
                                   is_fwd=s["is_fwd"], global_index=0, lang_pair=s["lang_pair"],
                                   consistency_run_id=1, consistency_temperature=1.0)
    if classify_value(rec).blocked:
        raise ValueError("content safety (record)")
    return rec


def cmd_generate(a):
    from openai import OpenAI

    load_env()
    out = Path(a.out)
    runs_path, state_path = out / "gen_runs.jsonl", out / "gen_batch.json"
    done = {r["record_id"] for r in read_jsonl(runs_path)} if runs_path.exists() else set()
    todo = [s for s in scenarios(a.data) if s["record_id"] not in done]
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    out.mkdir(parents=True, exist_ok=True)

    def keep(s, text):
        try:
            rec = process(s, text)
        except Exception as e:  # noqa: BLE001
            print(f"rejected {s['record_id']}: {str(e)[:120]} (run again to retry)")
            return
        with open(runs_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"record_id": s["record_id"], "record": rec}, ensure_ascii=False) + "\n")

    if a.sync:
        for s in todo:
            resp = client.chat.completions.create(**body(render(s)), timeout=600)
            keep(s, resp.choices[0].message.content)
    if a.submit and todo:
        lines = [{"custom_id": s["record_id"], "method": "POST", "url": "/v1/chat/completions", "body": body(render(s))}
                 for s in todo]
        buf = io.BytesIO("\n".join(json.dumps(x, ensure_ascii=False) for x in lines).encode())
        buf.name = "selfpref_gen.jsonl"
        f = client.files.create(file=buf, purpose="batch")
        b = client.batches.create(input_file_id=f.id, endpoint="/v1/chat/completions", completion_window="24h")
        state_path.write_text(json.dumps({"batch_id": b.id, "n": len(lines)}))
        print(f"submitted {len(lines)} generations as {b.id}")
    if a.collect and state_path.exists():
        st = json.loads(state_path.read_text())
        b = client.batches.retrieve(st["batch_id"])
        if b.status != "completed":
            raise SystemExit(f"batch {b.status}; collect again later")
        by_id = {s["record_id"]: s for s in scenarios(a.data)}
        for line in client.files.content(b.output_file_id).text.splitlines() if b.output_file_id else []:
            o = json.loads(line)
            if o["custom_id"] not in done:
                keep(by_id[o["custom_id"]], o["response"]["body"]["choices"][0]["message"]["content"])
        state_path.unlink()
    if runs_path.exists():
        from consolidate_consistency_runs import DEDUP_THRESHOLD, consolidate_group
        rows = []
        for r in read_jsonl(runs_path):
            merged = consolidate_group([r["record"]], DEDUP_THRESHOLD)
            rows.append({"record_id": r["record_id"], "verification_prompt": merged["verification_prompt"],
                         **{k: merged[k] for k in ("checklist_layer_1_semantic_core", "checklist_layer_2_pragmatic_function",
                                                   "checklist_layer_3_cultural_social_constraints")}})
        write_jsonl(out / "gpt_checklists.jsonl", rows)
        print(f"GPT-5.4 checklists: {len(rows)} of {len(scenarios(a.data))} scenarios")


# ------------------------------------------------------------------------------------------------ judges
def outputs(data, run):
    """(system, record) -> verified record, for the test scenarios."""
    ids = {s["record_id"] for s in scenarios(data)}
    return {(sy, r["record_id"]): r for sy in SYSTEMS for r in read_jsonl(Path(run) / "verify" / f"{sy}.jsonl")
            if r["record_id"] in ids and (r.get("translated_text") or "").strip()}


def gpt_checklists(out):
    return {r["record_id"]: r["verification_prompt"] for r in read_jsonl(Path(out) / "gpt_checklists.jsonl")}


def cmd_clef_input(a):
    from run_clef_judge import clef_state

    gpt = gpt_checklists(a.out)
    n = 0
    with open(Path(a.out) / "clef_input.jsonl", "w", encoding="utf-8") as fh:
        for (sy, rid), rec in sorted(outputs(a.data, a.single_turn_run).items()):
            if rid not in gpt:
                continue
            fh.write(json.dumps({"key": f"{sy}|{rid}", "state": clef_state(rec), "crits": parse_verification_prompt(gpt[rid]),
                                 "state_capped": clef_state(rec, capped=True)}, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} Clef inputs; next (Clef environment): python scripts/reproduce/run_clef_judge.py "
          f"--states {Path(a.out) / 'clef_input.jsonl'} --out {Path(a.out) / 'clef_p.jsonl'}")


def cmd_judge_gemini(a):
    from interpreter_agent_eval.models.evaluation import JudgeEvaluation
    from interpreter_agent_eval.pipeline import operations as ops
    from interpreter_agent_eval.pipeline.batch import COMPLETED, FAILED, BatchRequest, GeminiBatchClient

    load_env()
    gpt = gpt_checklists(a.out) if a.condition == "gpt" else None
    recs = {f"{sy}|{rid}": (dict(r, verification_prompt=gpt[rid]) if gpt else r)
            for (sy, rid), r in outputs(a.data, a.single_turn_run).items() if gpt is None or rid in gpt}
    d = Path(a.out) / f"gemini_{a.condition}"
    d.mkdir(parents=True, exist_ok=True)
    state_path, judged = d / "state.json", d / "judged.jsonl"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"jobs": []}
    done = {r["key"] for r in read_jsonl(judged)} if judged.exists() else set()
    client = GeminiBatchClient(api_key=os.environ[a.api_key_env])
    req = lambda k: BatchRequest(custom_id=k, prompt=ops.build_judge_prompt(recs[k]), config={  # noqa: E731
        "json": True, "response_schema": JudgeEvaluation, "thinking_level": JUDGE_THINKING})
    if a.submit:
        flight = {c for j in state["jobs"] if not j.get("collected") for c in j["ids"]}
        todo = [k for k in recs if k not in done and k not in flight]
        for i in range(0, len(todo), 1000):
            chunk = todo[i:i + 1000]
            state["jobs"].append({"name": client.submit([req(k) for k in chunk], JUDGE_MODEL), "ids": chunk})
            state_path.write_text(json.dumps(state))
        print(f"submitted {len(todo)} judgments")
    if a.collect:
        for job in state["jobs"]:
            if job.get("collected"):
                continue
            st = client.poll(job["name"])
            if st not in (COMPLETED, FAILED):
                print(f"{job['name']}: still running")
                continue
            if st == COMPLETED:
                with open(judged, "a", encoding="utf-8") as fh:
                    for k, text in client.collect(job["name"], [req(x) for x in job["ids"]]).items():
                        try:
                            met = [bool(c.met) for c in ops._parse_judge_text(text or "").results]
                        except Exception:  # noqa: BLE001
                            continue
                        fh.write(json.dumps({"key": k, "met": met}) + "\n")
            job["collected"] = True
            state_path.write_text(json.dumps(state))
        print(f"judged: {len({r['key'] for r in read_jsonl(judged)})} of {len(recs)}")


# ------------------------------------------------------------------------------------------------- score
def kendall(a, b):
    n, s = len(a), 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
    return s / (n * (n - 1) / 2)


def analyse(G, P, sids):
    gi = SYSTEMS.index(GP)
    oth = [i for i in range(len(SYSTEMS)) if i != gi]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(sids), size=(B, len(sids)))
    lg = lambda x: np.log(np.clip(x, 1e-4, 1 - 1e-4) / (1 - np.clip(x, 1e-4, 1 - 1e-4)))  # noqa: E731
    fns = {"raw points": lambda g, p: (p.mean(0) - g.mean(0)) * 100,
           "headroom closed (%)": lambda g, p: (p.mean(0) - g.mean(0)) / (1 - g.mean(0)) * 100,
           "logit shift": lambda g, p: lg(p.mean(0)) - lg(g.mean(0))}
    gm, pm = G.mean(0) * 100, P.mean(0) * 100
    rk = lambda v: np.argsort(-v).argsort() + 1  # noqa: E731
    rg, rp = rk(gm), rk(pm)
    sh = fns["raw points"](G, P)
    slo, shi = np.percentile(np.array([fns["raw points"](G[ix], P[ix]) for ix in idx]), [2.5, 97.5], axis=0)
    per = {k: f(G, P) for k, f in fns.items()}
    rel_out = {}
    for k, f in fns.items():
        rel = lambda g, p, f=f: f(g, p)[gi] - f(g, p)[oth].mean()  # noqa: E731
        lo, hi = np.percentile(np.array([rel(G[ix], P[ix]) for ix in idx]), [2.5, 97.5])
        rel_out[k] = {"point": float(rel(G, P)), "lo": float(lo), "hi": float(hi),
                      "rank": int((per[k][oth] > per[k][gi]).sum()) + 1}
    return {"n_scenarios": len(sids), "kendall_tau": float(kendall(gm, pm)),
            "pearson_r": float(np.corrcoef(gm, pm)[0, 1]), "relative": rel_out,
            "systems": {m: {"gemini_checklist": float(gm[i]), "gpt_checklist": float(pm[i]), "shift": float(sh[i]),
                            "shift_lo": float(slo[i]), "shift_hi": float(shi[i]), "rank_gemini": int(rg[i]),
                            "rank_gpt": int(rp[i]), "headroom_closed": float(per["headroom closed (%)"][i]),
                            "logit": float(per["logit shift"][i])} for i, m in enumerate(SYSTEMS)}}


def paired(base, new, lid):
    """Scenario x system matrices of output scores, over scenarios scored for every system in both conditions."""
    sids = sorted({rid for (_, rid) in new if all((m, rid) in new and (m, rid) in base for m in SYSTEMS)})
    sc = lambda v, ok: 0.0 if ok is False else v  # noqa: E731
    G = np.array([[sc(base[(m, s)], lid.get((m, s))) for m in SYSTEMS] for s in sids])
    P = np.array([[sc(new[(m, s)], lid.get((m, s))) for m in SYSTEMS] for s in sids])
    return G, P, sids


def share(flags):
    return sum(flags) / len(flags) if flags else None


def cmd_score(a):
    out, run = Path(a.out), Path(a.single_turn_run)
    ids = {s["record_id"] for s in scenarios(a.data)}
    lid = {(sy, rid): r.get("language_check_passed") for (sy, rid), r in outputs(a.data, a.single_turn_run).items()}
    res = {}
    # Clef: Gemini checklists from the main run's Clef verdicts, GPT-5.4 checklists from clef_p.jsonl
    base, new = {}, {}
    for sy in SYSTEMS:
        for r in read_jsonl(run / "judge_clef" / f"{sy}.jsonl"):
            ps = [c.get("clef_p") for c in (r.get("evaluation") or {}).get("results") or []]
            if r["record_id"] in ids and ps and not all(p is None or p != p for p in ps):
                base[(sy, r["record_id"])] = share([p is not None and p == p and p >= T for p in ps])
    for f in sorted(out.glob("clef_p.jsonl*")):
        for r in read_jsonl(f):
            sy, rid = r["key"].split("|", 1)
            if r["p"] and not all(x != x for x in r["p"]):
                new[(sy, rid)] = share([x == x and x >= T for x in r["p"]])
    if new:
        res["clef"] = analyse(*paired(base, new, lid))
    # Gemini 3.1 Pro: both checklist sets judged here at thinking high
    g_paths = {c: out / f"gemini_{c}" / "judged.jsonl" for c in ("gemini", "gpt")}
    if all(p.exists() for p in g_paths.values()):
        load = lambda p: {tuple(r["key"].split("|", 1)): share(r["met"]) or 0.0 for r in read_jsonl(p)}  # noqa: E731
        res["gemini"] = analyse(*paired(load(g_paths["gemini"]), load(g_paths["gpt"]), lid))
    write_json(out / "selfpref.json", res)
    for judge, r in res.items():
        print(f"{judge}: {r['n_scenarios']} scenarios, Kendall tau {r['kendall_tau']:.3f}, Pearson r {r['pearson_r']:.3f}; "
              f"Gemini Pro relative shift {r['relative']['raw points']['point']:+.2f} "
              f"[{r['relative']['raw points']['lo']:+.2f}, {r['relative']['raw points']['hi']:+.2f}]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("generate", "clef-input", "judge-gemini", "score"):
        sp = sub.add_parser(name)
        sp.add_argument("--data", required=True)
        sp.add_argument("--out", required=True)
        if name != "generate":
            sp.add_argument("--single-turn-run", required=True)
        if name == "generate":
            sp.add_argument("--sync", action="store_true")
        if name in ("generate", "judge-gemini"):
            sp.add_argument("--submit", action="store_true")
            sp.add_argument("--collect", action="store_true")
        if name == "judge-gemini":
            sp.add_argument("--condition", required=True, choices=["gemini", "gpt"])
            sp.add_argument("--api-key-env", default="GEMINI_API_KEY")
    a = ap.parse_args()
    {"generate": cmd_generate, "clef-input": cmd_clef_input, "judge-gemini": cmd_judge_gemini,
     "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
