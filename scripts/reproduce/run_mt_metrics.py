"""MT-metric comparison: score the single-turn translations with four MT metrics and correlate them with the
checklist pass rate (paper section "Relationship to MT Metrics").

Metrics
  cometkiwi   CometKiwi QE (Unbabel/wmt22-cometkiwi-da; source + translation, no reference). Needs the
              `unbabel-comet` package (install it in a separate environment, e.g. `uv pip install unbabel-comet`;
              the model is gated on Hugging Face: accept its license and log in first).
  gemba       GEMBA-MQM with Gemini 3.1 Pro: MQM error annotation, score = severity-weighted sum clipped to
              [-25, 0], normalized to [0, 1].
  ape         MQM-APE stage 1: Gemini 3.1 Pro post-edits every translation that has GEMBA errors.
  qe          MQM-APE stage 2: CometKiwi on the original and the post-edit (unbabel-comet environment).
  finalize    MQM-APE score: GEMBA's errors are kept only when the post-edit improves CometKiwi; else no errors.
  rate        RATE-style agentic evaluation (0-4 SQM, normalized to [0, 1]): Gemini 3.1 Pro core agent with
              Gemini 3.1 Flash Lite evaluation / search (Google Search grounding) / comparison agents, up to 4
              rounds; comparison anchors = other systems' translations of the same source, binned by CometKiwi
              quintile within direction (run `cometkiwi` for every system first).
  analyze     Spearman correlation of each metric with the checklist score, pooled (1,000 bootstrap resamples)
              and within each system (400), and the blind-spot table for Gemini 3.1 Pro's translations
              (share of a metric's top quartile scoring <= 0.6 on the checklist, and of its bottom quartile >= 0.9).
              Checklist score = the LID-gated canonical L1-L3 rate (score_single_turn.py scenario_scores.csv,
              column canonical_lid_gated), as in the paper; translation-failure fills are excluded.

All LLM metrics use the Gemini Batch API (temperature 0, thinking low) and are resumable: a submitted batch is
recorded in a state file and collected on the next run. Inputs: --translations is a directory of per-system
records with record_id, source_lang, target_lang, source_text, translated_text (e.g. <single-turn run>/verify).
Outputs go to <out>/<system>/{cometkiwi,gemba,mqmape_stage1,qe,mqmape,rate}.jsonl.

Example (one system; repeat per system or pass --systems):
  uv run python scripts/reproduce/run_mt_metrics.py gemba --translations runs/single_turn/verify --out runs/mt_metrics \
      --systems gemini-pro
  uv run python scripts/reproduce/run_mt_metrics.py analyze --out runs/mt_metrics \
      --single-turn-scores runs/single_turn/scores_clef/scenario_scores.csv

Ported from research/mt_compare/{compute_comet.py, llm_metrics_batch2.py, batch2_common.py, compute_gemba.py,
compute_mqm_ape.py, compute_rate.py, rate_batch2.py, metric_coverage.py, analyze_llm_metrics_multimodel.py} and
scripts/paper/analyze_filtered_release.py (analyze_mt_metrics).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODEL_ORDER, REPO, read_jsonl, write_jsonl  # noqa: E402
import mt_metric_prompts as P  # noqa: E402

METRIC_MODEL = "gemini-3.1-pro-preview"
RATE_CORE_MODEL = "gemini-3.1-pro-preview"
RATE_WORKER_MODEL = "gemini-3.1-flash-lite-preview"
RATE_MAX_ROUNDS = 4
MAX_REQUESTS_PER_BATCH = 2000
TERMINAL = ("JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED",
            "JOB_STATE_EXPIRED")
FAILURE = ("JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED")
METRICS = {"cometkiwi_score": "CometKiwi (QE)", "gemba_norm": "GEMBA-MQM", "mqmape_norm": "MQM-APE",
           "rate_norm": "RATE"}


# ------------------------------------------------------------------------------------------------ inputs
def translations(tr_dir, system):
    """Records with a non-empty translation (failure fills and empty outputs are not scored)."""
    out = []
    for r in read_jsonl(Path(tr_dir) / f"{system}.jsonl"):
        hyp = r.get("translated_text") or ""
        if r.get("synthetic_fill") or not hyp.strip():
            continue
        out.append({"record_id": r["record_id"], "direction": f"{r['source_lang']}_{r['target_lang']}",
                    "source_lang": r["source_lang"], "target_lang": r["target_lang"],
                    "source_text": r.get("source_text") or "", "hypothesis": hyp})
    return out


def mdir(out, system) -> Path:
    d = Path(out) / system
    d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------------------------- CometKiwi
def cometkiwi_scores(pairs, batch_size=16, gpus=1):
    from comet import download_model, load_from_checkpoint

    model = load_from_checkpoint(download_model("Unbabel/wmt22-cometkiwi-da"))
    out = model.predict([{"src": s, "mt": t} for s, t in pairs], batch_size=batch_size, gpus=gpus)
    return [float(x) for x in out.scores]


def cmd_cometkiwi(a):
    for s in a.systems.split(","):
        items = translations(a.translations, s)
        scores = cometkiwi_scores([(i["source_text"], i["hypothesis"]) for i in items], a.batch_size)
        write_jsonl(mdir(a.out, s) / "cometkiwi.jsonl",
                    [{"record_id": i["record_id"], "direction": i["direction"], "cometkiwi_score": sc}
                     for i, sc in zip(items, scores)])
        print(f"{s}: CometKiwi for {len(items)} translations")


# ------------------------------------------------------------------------------------------ Gemini batch
def gemini_client(key_env):
    from dotenv import load_dotenv
    from google import genai

    load_dotenv(REPO / ".env")
    key = os.environ.get(key_env)
    if not key:
        raise SystemExit(f"{key_env} is not set (.env)")
    return genai.Client(api_key=key)


def _inlined(model, custom_id, prompt, system, max_toks=1024, tools=None):
    from google.genai import types

    kw = dict(system_instruction=system, temperature=0.0, max_output_tokens=max_toks,
              thinking_config=types.ThinkingConfig(thinking_level="low", include_thoughts=True))
    if tools:
        kw["tools"] = tools
    return types.InlinedRequest(model=model, contents=prompt, config=types.GenerateContentConfig(**kw),
                                metadata={"custom_id": custom_id})


def _collect(job):
    out = {}
    for resp in getattr(job.dest, "inlined_responses", None) or []:
        meta = getattr(resp, "metadata", None)
        cid = meta.get("custom_id") if isinstance(meta, dict) else None
        r = getattr(resp, "response", None)
        text = None
        if r is not None:
            try:
                text = r.text
            except Exception:  # noqa: BLE001
                text = None
        if cid is not None:
            out[cid] = text
    return out


def run_batch(client, model, items, system, label, state_path: Path, max_toks=1024, tools=None, poll_s=60):
    """items: [(custom_id, prompt)] -> {custom_id: text}. Chunks of <= 2,000 requests; job ids are persisted
    in state_path so an interrupted run resumes; a failed chunk yields no rows for its requests."""
    if not items:
        return {}
    if state_path.exists():
        jids = json.loads(state_path.read_text())["jobs"]
        print(f"[{label}] resuming {len(jids)} job(s)", flush=True)
    else:
        jids = []
        for i in range(0, len(items), MAX_REQUESTS_PER_BATCH):
            chunk = items[i:i + MAX_REQUESTS_PER_BATCH]
            job = client.batches.create(model=model, src=[_inlined(model, c, p, system, max_toks, tools) for c, p in chunk])
            jids.append(job.name)
            print(f"[{label}] submitted {job.name} ({len(chunk)} requests)", flush=True)
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps({"jobs": jids, "n": len(items)}))
    pending, done = set(jids), {}
    while pending:
        for jid in list(pending):
            job = client.batches.get(name=jid)
            st = getattr(job.state, "name", str(job.state))
            if st in TERMINAL:
                done[jid] = (job, st)
                pending.discard(jid)
        if pending:
            print(f"[{label}] {time.strftime('%H:%M:%S')} waiting on {len(pending)}/{len(jids)} job(s)", flush=True)
            time.sleep(poll_s)
    merged = {}
    for jid, (job, st) in done.items():
        if st in FAILURE:
            print(f"[{label}] {jid} ended {st}; its requests get no response", flush=True)
            continue
        merged.update(_collect(job))
    state_path.unlink(missing_ok=True)
    return merged


def parse_json_obj(raw):
    if not raw:
        return {}
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    brace = re.search(r"\{.*\}", text, re.DOTALL)
    if brace:
        text = brace.group(0)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return obj if isinstance(obj, dict) else {}


# ------------------------------------------------------------------------------------- GEMBA / MQM-APE
def parse_errors(raw):
    obj = parse_json_obj(raw)
    errs = obj.get("errors", []) if obj else []
    return errs if isinstance(errs, list) else []


def score_from_errors(errors):
    counts = {"critical": 0, "major": 0, "minor": 0}
    for e in errors:
        sev = str(e.get("severity", "")).lower().strip()
        if sev in counts:
            counts[sev] += 1
    raw = max(sum(P.SEVERITY_WEIGHTS[s] * n for s, n in counts.items()), -25.0)
    return raw, {"counts": counts, "gemba_norm": (raw + 25.0) / 25.0}


def lang(code):
    return P.LANG_NAMES.get(code, code)


def cmd_gemba(a):
    client = gemini_client(a.api_key_env)
    for s in a.systems.split(","):
        items = translations(a.translations, s)
        reqs = [(f"{s}|{i['record_id']}", P.GEMBA_TEMPLATE.format(src_lang=lang(i["source_lang"]),
                 tgt_lang=lang(i["target_lang"]), source=i["source_text"], hypothesis=i["hypothesis"])) for i in items]
        got = run_batch(client, METRIC_MODEL, reqs, P.GEMBA_SYSTEM, f"gemba:{s}", mdir(a.out, s) / "gemba.state.json",
                        max_toks=2048)
        rows = []
        for i in items:
            text = got.get(f"{s}|{i['record_id']}")
            errors = parse_errors(text) if text else []
            raw, extra = score_from_errors(errors)
            rows.append({**i, "gemba_raw": raw, "gemba_norm": extra["gemba_norm"], "gemba_error_counts": extra["counts"],
                         "gemba_n_errors": len(errors), "errors": errors, "responded": bool(text)})
        write_jsonl(mdir(a.out, s) / "gemba.jsonl", rows)
        print(f"{s}: GEMBA-MQM for {len(rows)} translations ({sum(r['responded'] for r in rows)} responded)")


def cmd_ape(a):
    client = gemini_client(a.api_key_env)
    for s in a.systems.split(","):
        rows = list(read_jsonl(mdir(a.out, s) / "gemba.jsonl"))
        reqs = []
        for r in rows:
            if not r.get("errors"):
                continue
            err_lines = "\n".join(f"- [{e.get('severity', '?')}] {e.get('category', '?')}: "
                                  f"{e.get('span', '')} — {e.get('explanation', '')}" for e in r["errors"])
            reqs.append((f"{s}|{r['record_id']}", P.APE_TEMPLATE.format(
                src_lang=lang(r["source_lang"]), tgt_lang=lang(r["target_lang"]), source=r["source_text"],
                hypothesis=r["hypothesis"], errors=err_lines)))
        got = run_batch(client, METRIC_MODEL, reqs, P.APE_SYSTEM, f"ape:{s}", mdir(a.out, s) / "ape.state.json",
                        max_toks=4096)
        out = []
        for r in rows:
            text = got.get(f"{s}|{r['record_id']}")
            out.append({"record_id": r["record_id"], "direction": r["direction"], "source_text": r["source_text"],
                        "hypothesis": r["hypothesis"], "post_edit": (text or "").strip() or r["hypothesis"],
                        "n_errors": r["gemba_n_errors"], "gemba_raw": r["gemba_raw"], "gemba_norm": r["gemba_norm"]})
        write_jsonl(mdir(a.out, s) / "mqmape_stage1.jsonl", out)
        print(f"{s}: post-edited {len(reqs)} of {len(rows)} translations")


def cmd_qe(a):
    for s in a.systems.split(","):
        rows = list(read_jsonl(mdir(a.out, s) / "mqmape_stage1.jsonl"))
        qo = cometkiwi_scores([(r["source_text"], r["hypothesis"]) for r in rows], batch_size=32)
        qp = cometkiwi_scores([(r["source_text"], r["post_edit"]) for r in rows], batch_size=32)
        write_jsonl(mdir(a.out, s) / "qe.jsonl", [{"record_id": r["record_id"], "qe_orig": o, "qe_postedit": p}
                                                  for r, o, p in zip(rows, qo, qp)])
        print(f"{s}: QE for {len(rows)} originals and post-edits")


def finalize_rows(stage1, qe, margin=0.0):
    out = []
    for s in stage1:
        n_err = s.get("n_errors", 0)
        qo, qp = qe.get(s["record_id"], (None, None))
        if n_err == 0:
            n_keep, raw, norm = 0, 0.0, 1.0
        elif qo is None or qp is None:
            n_keep, raw, norm = n_err, s.get("gemba_raw", 0.0), s.get("gemba_norm", 1.0)
        elif (qp - qo) > margin:
            n_keep, raw, norm = n_err, s.get("gemba_raw", 0.0), s.get("gemba_norm", 1.0)
        else:
            n_keep, raw, norm = 0, 0.0, 1.0
        out.append({"record_id": s["record_id"], "direction": s.get("direction"), "qe_orig": qo, "qe_postedit": qp,
                    "mqmape_n_errors_kept": n_keep, "mqmape_raw": raw, "mqmape_norm": norm})
    return out


def cmd_finalize(a):
    for s in a.systems.split(","):
        d = mdir(a.out, s)
        qe = {r["record_id"]: (r["qe_orig"], r["qe_postedit"]) for r in read_jsonl(d / "qe.jsonl")}
        rows = finalize_rows(list(read_jsonl(d / "mqmape_stage1.jsonl")), qe)
        write_jsonl(d / "mqmape.jsonl", rows)
        print(f"{s}: MQM-APE for {len(rows)} translations")


# --------------------------------------------------------------------------------------------------- RATE
def clamp_score(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(4.0, f))


def calibrate_delta(v1, v2, tentative, anchor_score):
    """Comparison-agent calibration table (RATE paper, Appendix B)."""
    pair = tuple(sorted((v1, v2)))
    if pair == ("win", "win"):
        return (1.0 if tentative <= anchor_score else 0.0), "win-win"
    if pair == ("tie", "win"):
        return (0.5 if tentative <= anchor_score else 0.0), "win-tie"
    if pair == ("tie", "tie"):
        return 0.0, "tie-tie"
    if pair == ("lose", "win"):
        return 0.0, "win-lose"
    if pair == ("lose", "tie"):
        return -0.5, "lose-tie"
    if pair == ("lose", "lose"):
        return -1.0, "lose-lose"
    return 0.0, "unknown"


def format_context(notes):
    if not notes:
        return ""
    joined = "\n".join(notes)
    return ("\nBackground knowledge retrieved by the Search Agent (use if relevant to "
            f"resolve slang/idioms/cultural references):\n{joined}\n")


def format_evidence(trace, tentative_score):
    lines = [f"Current tentative score: {tentative_score}/4"]
    for t in trace:
        if t["action"] in ("evaluate", "re-evaluate"):
            lines.append(f"- Evaluation: score={t.get('score')}, confidence={t.get('confidence')}, "
                         f"knowledge_gaps={t.get('knowledge_gaps') or []}")
        elif t["action"] == "search":
            lines.append(f"- Search resolved '{t.get('query')}': {t.get('summary')}")
        elif t["action"] == "compare":
            lines.append(f"- Comparison vs anchor (score {t.get('anchor_score')}): "
                         f"{t.get('decision')} -> score now {t.get('score_after')}")
    return "\n".join(lines)


def build_anchor_index(out, tr_dir, systems, record_ids):
    """record_id -> [(quality bin 0-4, text, system)]: the other systems' translations of the same source,
    binned by CometKiwi quintile within direction (bins pooled over all systems); one anchor per bin, ties
    broken by system name."""
    scores = {}
    for s in systems:
        p = Path(out) / s / "cometkiwi.jsonl"
        if p.exists():
            scores[s] = {r["record_id"]: (float(r["cometkiwi_score"]), r["direction"]) for r in read_jsonl(p)
                         if r["record_id"] in record_ids and r.get("cometkiwi_score") is not None}
    by_dir = {}
    for d in scores.values():
        for sc, direction in d.values():
            by_dir.setdefault(direction, []).append(sc)
    edges = {}
    for direction, vals in by_dir.items():
        vs = sorted(vals)
        n = len(vs)
        edges[direction] = [vs[max(0, min(n - 1, int(n * q)))] for q in (0.2, 0.4, 0.6, 0.8)]

    def to_bin(direction, score):
        return min(sum(score > e for e in edges.get(direction, [])), 4)

    hyps = {s: {i["record_id"]: i["hypothesis"] for i in translations(tr_dir, s)} for s in scores}
    index = {}
    for rid in record_ids:
        by_bin = {}
        for s in sorted(scores):
            entry = scores[s].get(rid)
            text = hyps.get(s, {}).get(rid)
            if entry is None or not text:
                continue
            by_bin.setdefault(to_bin(entry[1], entry[0]), (text, s))
        if by_bin:
            index[rid] = [(b, t, m) for b, (t, m) in sorted(by_bin.items())]
    return index


def rate_system(client, a, system, anchor_index):
    d = mdir(a.out, system)
    ckpt = d / "rate.checkpoint.json"
    if ckpt.exists():
        obj = json.loads(ckpt.read_text())
        segs, done_round = obj["segments"], obj["round_completed"]
    else:
        segs = {f"{system}|{i['record_id']}": {**i, "system": system, "status": "active", "score": None,
                "confidence": "low", "knowledge_gaps": [], "resolved_gaps": [], "context_notes": [],
                "compare_used": False, "search_used": False, "rounds_used": 0, "trace": []}
                for i in translations(a.translations, system)}
        done_round = -1

    def save(r):
        ckpt.write_text(json.dumps({"round_completed": r, "segments": segs}, ensure_ascii=False))

    def anchors_of(s):
        return [x for x in anchor_index.get(s["record_id"], []) if x[2] != s["system"]]

    def stage_eval(cids, context, label):
        items = [(c, P.EVAL_TEMPLATE.format(src_lang=lang(segs[c]["source_lang"]), tgt_lang=lang(segs[c]["target_lang"]),
                  source=segs[c]["source_text"], hypothesis=segs[c]["hypothesis"],
                  context_block=format_context(segs[c]["context_notes"]) if context else "", rubric=P.SQM_RUBRIC))
                 for c in cids]
        got = run_batch(client, RATE_WORKER_MODEL, items, P.EVAL_SYSTEM, label, d / f"rate.{label}.state.json")
        for c in cids:
            s = segs[c]
            obj = parse_json_obj(got.get(c) or "")
            score = clamp_score(obj.get("score"))
            conf = obj.get("confidence") if obj.get("confidence") in ("low", "medium", "high") else "low"
            gaps = [g for g in (obj.get("knowledge_gaps") or []) if g]
            if score is None and not context:
                s["status"] = "skip"
                continue
            if score is not None:
                s["score"] = score
            s["confidence"], s["knowledge_gaps"] = conf, gaps
            s["trace"].append({"round": s["rounds_used"], "action": "re-evaluate" if context else "evaluate",
                               "score": s["score"], "confidence": conf, "knowledge_gaps": gaps})

    if done_round < 0:
        stage_eval(list(segs), False, "eval")
        done_round = 0
        save(0)
    for rnd in range(done_round + 1, RATE_MAX_ROUNDS + 1):
        active = [c for c, s in segs.items() if s["status"] == "active"]
        if not active:
            break
        for c in active:
            segs[c]["rounds_used"] = rnd
        if rnd >= RATE_MAX_ROUNDS:
            for c in active:
                segs[c]["status"] = "done"
                segs[c]["trace"].append({"round": rnd, "action": "finalize", "reason": "max rounds reached"})
            save(rnd)
            break
        items = [(c, P.CORE_TEMPLATE.format(round_num=rnd, max_rounds=RATE_MAX_ROUNDS,
                  evidence=format_evidence(segs[c]["trace"], segs[c]["score"]))) for c in active]
        got = run_batch(client, RATE_CORE_MODEL, items, P.CORE_SYSTEM, f"core-r{rnd}", d / f"rate.core-r{rnd}.state.json",
                        max_toks=512)
        fin, search, compare = [], [], []
        for c in active:
            s = segs[c]
            action = parse_json_obj(got.get(c) or "").get("action")
            if action not in ("search", "compare", "finalize"):
                action = "finalize"
            unresolved = [g for g in s["knowledge_gaps"] if g not in s["resolved_gaps"]]
            if action == "search" and not unresolved:
                action = "compare" if (not s["compare_used"] and anchors_of(s)) else "finalize"
            if action == "compare" and (s["compare_used"] or not anchors_of(s)):
                action = "finalize"
            {"finalize": fin, "search": search, "compare": compare}[action].append(c)
        for c in fin:
            segs[c]["status"] = "done"
            segs[c]["trace"].append({"round": rnd, "action": "finalize", "reason": "core decision"})
        if search:
            from google.genai import types
            gap_of, items = {}, []
            for c in search:
                s = segs[c]
                unresolved = [g for g in s["knowledge_gaps"] if g not in s["resolved_gaps"]]
                gap_of[c] = unresolved[0] if unresolved else s["source_text"][:200]
                items.append((c, P.SEARCH_TEMPLATE.format(src_lang=lang(s["source_lang"]), source=s["source_text"],
                                                          query=gap_of[c])))
            got = run_batch(client, RATE_WORKER_MODEL, items, P.SEARCH_SYSTEM, f"search-r{rnd}",
                            d / f"rate.search-r{rnd}.state.json", tools=[types.Tool(google_search=types.GoogleSearch())])
            for c in search:
                s, summary = segs[c], (got.get(c) or "").strip()
                s["context_notes"].append(f"- {gap_of[c]}: {summary}")
                s["resolved_gaps"].append(gap_of[c])
                s["search_used"] = True
                s["trace"].append({"round": rnd, "action": "search", "query": gap_of[c], "summary": summary[:300]})
            stage_eval(search, True, f"re-eval-r{rnd}")
        if compare:
            items, anchor_of = [], {}
            for c in compare:
                s = segs[c]
                anchors = anchors_of(s)
                if not anchors:
                    continue
                anchor_of[c] = min(anchors, key=lambda x: abs(x[0] - s["score"]))
                items.append((c, P.COMPARE_TEMPLATE.format(src_lang=lang(s["source_lang"]), source=s["source_text"],
                              anchor_score=anchor_of[c][0], anchor_text=anchor_of[c][1], tentative_score=s["score"],
                              candidate_text=s["hypothesis"])))
            got = run_batch(client, RATE_WORKER_MODEL, items, P.COMPARE_SYSTEM, f"compare-r{rnd}",
                            d / f"rate.compare-r{rnd}.state.json", max_toks=512)
            for c, _ in items:
                s = segs[c]
                obj = parse_json_obj(got.get(c) or "")
                v1, v2 = obj.get("verdict_1"), obj.get("verdict_2")
                if v1 not in ("win", "tie", "lose") or v2 not in ("win", "tie", "lose"):
                    v1 = v2 = "tie"
                delta, decision = calibrate_delta(v1, v2, s["score"], anchor_of[c][0])
                s["score"] = max(0.0, min(4.0, s["score"] + delta))
                s["compare_used"] = True
                s["trace"].append({"round": rnd, "action": "compare", "anchor_score": anchor_of[c][0],
                                   "anchor_model": anchor_of[c][2], "verdicts": [v1, v2], "decision": decision,
                                   "score_after": s["score"]})
        save(rnd)
        print(f"{system} RATE round {rnd}: finalize {len(fin)}, search {len(search)}, compare {len(compare)}", flush=True)
    rows = [{"record_id": s["record_id"], "direction": s["direction"],
             "rate_score": s["score"] if s["score"] is not None else 0.0, "rate_norm": (s["score"] or 0.0) / 4.0,
             "rate_rounds": s["rounds_used"], "rate_search_used": s["search_used"],
             "rate_compare_used": s["compare_used"], "rate_trace": s["trace"]}
            for s in segs.values() if s["status"] != "skip"]
    write_jsonl(d / "rate.jsonl", rows)
    ckpt.unlink(missing_ok=True)
    print(f"{system}: RATE for {len(rows)} translations")


def cmd_rate(a):
    client = gemini_client(a.api_key_env)
    systems = a.systems.split(",")
    all_ids = {i["record_id"] for s in MODEL_ORDER if (Path(a.translations) / f"{s}.jsonl").exists()
               for i in translations(a.translations, s)}
    anchor_index = build_anchor_index(a.out, a.translations, MODEL_ORDER, all_ids)
    for s in systems:
        rate_system(client, a, s, anchor_index)


# ------------------------------------------------------------------------------------------------ analyze
def load_coverage(out, scores_csv, systems):
    """One row per (system, record) that has a metric score and a checklist score; sorted for determinism."""
    import pandas as pd

    strict = {}
    with open(scores_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["synthetic_fill"]):
                continue
            strict[(r["model"], r["record_id"])] = (float(r["canonical_lid_gated"]), r["direction"])
    files = {"cometkiwi_score": "cometkiwi.jsonl", "gemba_norm": "gemba.jsonl", "mqmape_norm": "mqmape.jsonl",
             "rate_norm": "rate.jsonl"}
    vals = {c: {} for c in files}
    for s in systems:
        for col, fn in files.items():
            p = Path(out) / s / fn
            if p.exists():
                for r in read_jsonl(p):
                    if r.get(col) is not None:
                        vals[col][(s, r["record_id"])] = r[col]
    keys = sorted(set().union(*[set(v) for v in vals.values()]) & set(strict))
    rows = [{"model": m, "record_id": rid, "direction": strict[(m, rid)][1], "strict_score": strict[(m, rid)][0],
             **{c: vals[c].get((m, rid)) for c in files}} for m, rid in keys]
    return pd.DataFrame(rows)


def boot_spear(x, y, n=1000, seed=0):
    from scipy.stats import spearmanr

    x, y = np.asarray(x, float), np.asarray(y, float)
    mask = (~np.isnan(x)) & (~np.isnan(y))
    x, y = x[mask], y[mask]
    if len(x) < 20:
        return None, None, None, len(x)
    pt = spearmanr(x, y).statistic
    rng = np.random.default_rng(seed)
    idx = np.arange(len(x))
    stats = [spearmanr(x[s], y[s]).statistic for s in (rng.choice(idx, len(idx), replace=True) for _ in range(n))]
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return pt, lo, hi, len(x)


def analyze_frame(frame, out: Path):
    import pandas as pd

    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "coverage.csv", index=False)
    pooled, per_model = [], []
    for col, label in METRICS.items():
        r, lo, hi, n = boot_spear(frame[col], frame.strict_score, n=1_000)
        pooled.append({"metric": label, "metric_col": col, "spearman": r, "ci_lo": lo, "ci_hi": hi, "n": n})
    for model, g in frame.groupby("model"):
        for col, label in METRICS.items():
            r, lo, hi, n = boot_spear(g[col], g.strict_score, n=400)
            per_model.append({"model": model, "metric": label, "metric_col": col,
                              "mean_strict": float(g.strict_score.mean()), "spearman": r, "ci_lo": lo, "ci_hi": hi,
                              "n": n})
    pd.DataFrame(pooled).to_csv(out / "pooled.csv", index=False)
    pd.DataFrame(per_model).to_csv(out / "per_system.csv", index=False)
    frame.groupby("model").agg(n=("record_id", "size"), strict=("strict_score", "mean"),
                               cometkiwi=("cometkiwi_score", "mean"), gemba=("gemba_norm", "mean"),
                               mqmape=("mqmape_norm", "mean"), rate=("rate_norm", "mean")).to_csv(out / "means.csv")
    gp = frame[frame.model == "gemini-pro"]
    blind = []
    for col, label in METRICS.items():
        sub = gp[[col, "strict_score"]].dropna()
        if sub.empty:
            continue
        top_cut, bottom_cut = sub[col].quantile(0.75), sub[col].quantile(0.25)
        top, bottom = sub[sub[col] >= top_cut], sub[sub[col] <= bottom_cut]
        blind.append({"metric": label, "n": len(sub), "top_threshold": float(top_cut),
                      "bottom_threshold": float(bottom_cut),
                      "top_rated_outputs_failing_pct": float(100 * (top.strict_score <= 0.6).mean()),
                      "bottom_rated_outputs_passing_pct": float(100 * (bottom.strict_score >= 0.9).mean()),
                      "n_top_with_ties": len(top), "n_bottom_with_ties": len(bottom)})
    pd.DataFrame(blind).to_csv(out / "blindspots_gemini_pro.csv", index=False)


def cmd_analyze(a):
    import pandas as pd

    frame = load_coverage(a.out, a.single_turn_scores, a.systems.split(","))
    dst = Path(a.analysis_out or Path(a.out) / "analysis")
    analyze_frame(frame, dst)
    ps = pd.read_csv(dst / "per_system.csv")
    print(ps.pivot(index="model", columns="metric", values="spearman").round(3).to_string())
    print(pd.read_csv(dst / "blindspots_gemini_pro.csv")[["metric", "top_rated_outputs_failing_pct",
                                                           "bottom_rated_outputs_passing_pct"]].round(1).to_string(index=False))
    print(f"wrote {dst}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("cometkiwi", "gemba", "ape", "qe", "finalize", "rate", "analyze"):
        sp = sub.add_parser(name)
        sp.add_argument("--out", required=True, help="metric directory (<out>/<system>/...)")
        sp.add_argument("--systems", default=",".join(MODEL_ORDER))
        if name in ("cometkiwi", "gemba", "rate"):
            sp.add_argument("--translations", required=True, help="per-system records, e.g. <single-turn run>/verify")
        if name in ("gemba", "ape", "rate"):
            sp.add_argument("--api-key-env", default="GEMINI_API_KEY")
        if name == "cometkiwi":
            sp.add_argument("--batch-size", type=int, default=16)
        if name == "analyze":
            sp.add_argument("--single-turn-scores", required=True)
            sp.add_argument("--analysis-out", default=None)
    a = ap.parse_args()
    {"cometkiwi": cmd_cometkiwi, "gemba": cmd_gemba, "ape": cmd_ape, "qe": cmd_qe, "finalize": cmd_finalize,
     "rate": cmd_rate, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
