"""Multi-turn experiment (scripted mode): 600 real six-turn OpenSubtitles dialogues, five interpreter configurations.

Systems (paper section "Interactive Multi-Turn Evaluation")
  flashlite_ctx    Gemini 3.1 Flash Lite, sees the translated conversation so far (transcript)
  flashlite_noctx  Gemini 3.1 Flash Lite, no history
  qwen35flash      Qwen3.5 Flash (OpenRouter), transcript
  nllb             NLLB-200 3.3B (local GPU), no history
  aya_ctx          Tiny Aya (local GPU), transcript

Commands (all resumable)
  run           prepare + translate + GlotLID verify     -> <run>/<system>/{01_translated,03_verified}.jsonl
  judge-gemini  Gemini 3.1 Pro judge (thinking low) through the batch API, turn and conversation level:
                  --submit   send every outstanding judgment (chunks spread over --gemini-keys)
                  --collect  fetch finished jobs into <run>/judge_gemini/judged.jsonl (repeat until none missing)
  clef-input    write the Clef 27B inputs                 -> <run>/judge_clef/clef_input.jsonl; then, in the Clef
                environment: run_clef_judge.py --states <that file> --out <run>/judge_clef/clef_p.jsonl
  clef-collect  Clef probabilities -> <run>/judge_clef/judged.jsonl
  score         the paper's multi-turn numbers for one judge:
                  uv run python scripts/reproduce/run_multiturn.py score --data DATA --run-dir runs/multiturn \
                      --judge clef --single-turn-scores runs/single_turn/scores_clef/scenario_scores.csv

Judging (as in the paper)
  * Turn level: the multi-turn turn-judge prompt (prompts/templates.py MULTITURN_JUDGE_TURN_PROMPT, transcript
    so far included) with the turn's checklist; conversation level: MULTITURN_JUDGE_CONVERSATION_PROMPT with the
    conversation checklist. Checklists come from the release, verbatim.
  * Clef sees the same prompt with only the answer format removed (checklist block, reasoning and JSON
    instructions); every checklist item is one yes/no question; met = P(true) >= 0.5. An input that does not fit in
    GPU memory is retried with the paper's caps: leaked model reasoning ("Thinking Process") cut to 300 characters
    and any other string of the conversation over 2,000 characters cut to 2,000 (the judged turn's translation is
    cut only when it is leaked reasoning).
Scoring (as in the paper)
  * Turn score = share of L1-L3 items met (the mandatory-constraint items are judged but not scored). A turn the
    system never translated scores 0; a translated turn without a judgment is dropped (reported).
  * System score = mean turn score; gap vs single-turn = mean over directions of (multi-turn mean minus the same
    judge's single-turn L1-L3 mean in that direction); 95% CIs from 2,000 bootstraps over conversations within pair.
  * Conversation score = share of L1-L3 conversation items met; compared with the mean turn score of the same
    conversations. History effect = flashlite_ctx minus flashlite_noctx on matched turns, per pair (Holm) and pooled.

Ported from research/multiturn/stage4_real_dialogue/{run_translate.sh, judge.py, clef_mt_input.py,
analyze_judge.py} and research/laya_judge/{clef_mt_extras.py (history effect), build_capped_rerun.py (caps)}.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (CLEF_THRESHOLD, GEMINI_JUDGE_MODEL, GEMINI_JUDGE_THINKING, REPO,  # noqa: E402
                    read_jsonl, write_json)

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

# name -> (provider, model or None for the provider default, thinking, context mode, extra translate args)
SYSTEMS = {
    "flashlite_ctx": ("gemini", "gemini-3.1-flash-lite-preview", "minimal", "transcript", ["--backend", "batch"]),
    "flashlite_noctx": ("gemini", "gemini-3.1-flash-lite-preview", "minimal", "none", ["--backend", "batch"]),
    "qwen35flash": ("openrouter", "qwen/qwen3.5-flash-02-23", "minimal", "transcript", ["--concurrency", "8"]),
    "nllb": ("nllb", None, "minimal", "none", []),
    "aya_ctx": ("aya", None, "minimal", "transcript", []),
}
RSYS = list(SYSTEMS)
SLUG = {"flashlite_ctx": "gemini-flash-lite", "flashlite_noctx": "gemini-flash-lite", "qwen35flash": "qwen3.5-flash",
        "nllb": "nllb-200-3.3B", "aya_ctx": "aya"}
PAIRS = ["arbn", "arid", "arko", "bnid", "bnko", "idko"]
L = ["layer_1", "layer_2", "layer_3"]
NB = 2000  # bootstrap resamples (the paper's run used 2,000; analyze_judge.py's own default was 4,000)
SEED = 20261015
CHUNK = 1000
PIPE = REPO / "scripts" / "run_multiturn_pipeline.py"


def conv_file(data) -> Path:
    return Path(data) / "multi_turn" / "conversations.jsonl"


def load_conversations(data):
    return {c["conversation_id"]: c for c in read_jsonl(conv_file(data))}


def pair_of(conv_id: str) -> str:
    return conv_id.split("_")[3]  # <src><tgt>_mts_real_<pair>_<n>


# ------------------------------------------------------------------------------------------------- run
def cmd_run(a):
    run = Path(a.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    units = run / "00_units.jsonl"

    def sh(cmd, log):
        print("$ " + " ".join(str(c) for c in cmd), flush=True)
        if a.dry_run:
            return
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", encoding="utf-8") as fh:
            if subprocess.run([str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT).returncode:
                raise SystemExit(f"failed; see {log}")

    if not units.exists():
        sh([sys.executable, PIPE, "prepare", "--data", conv_file(a.data), "--output", units], run / "prepare.log")
    keys = a.gemini_keys.split(",")
    for i, s in enumerate(a.systems.split(",")):
        prov, model, th, ctx, extra = SYSTEMS[s]
        d = run / s
        cmd = [sys.executable, PIPE, "translate", "--input", units, "--output", d / "01_translated.jsonl",
               "--provider", prov, "--thinking-level", th, "--context-mode", ctx, *extra]
        if model:
            cmd += ["--model", model]
        if prov == "gemini":
            cmd += ["--api-key-env", keys[i % len(keys)]]
        sh(cmd, d / "translate.log")
        sh([sys.executable, PIPE, "verify", "--input", d / "01_translated.jsonl", "--output", d / "03_verified.jsonl"],
           d / "verify.log")


# ------------------------------------------------------------------------------------------------ jobs
def jobs(data, run: Path, systems=RSYS):
    """[(custom_id, kind, system, uid, prompt, layers, records)] for every judgment (judge.py jobs(), real part)."""
    from interpreter_agent_eval.pipeline.multiturn import operations as mt_ops

    convs = load_conversations(data)
    out = []
    for s in systems:
        path = run / s / "03_verified.jsonl"
        if not path.exists():
            continue
        by_conv = defaultdict(list)
        for r in read_jsonl(path):
            by_conv[r["conversation_id"]].append(r)
        for conv, rs in sorted(by_conv.items()):
            if conv not in convs:
                continue
            c = convs[conv]
            rs.sort(key=lambda r: int(r["turn_index"]))
            turn_ck = {int(t["turn_index"]): t for t in c["turns"]}
            for r in rs:
                t = turn_ck[int(r["turn_index"])]
                if not r.get("translated_text"):
                    continue
                rec = dict(r, verification_prompt=t["verification_prompt"])
                out.append((f"rt__{s}__{conv}@t{r['turn_index']}", "rt", s, f"{conv}@t{r['turn_index']}",
                            mt_ops.build_turn_judge_prompt(rec), t["checklist_layers"], [rec]))
            unit = {"conversation_context": rs[0]["conversation_context"],
                    "conversation_verification_prompt": c["conversation_verification_prompt"]}
            out.append((f"rc__{s}__{conv}", "rc", s, conv, mt_ops.build_conversation_judge_prompt(unit, rs),
                        c["conversation_checklist_layers"], rs))
    return out


def done_ids(path: Path):
    return {r["custom_id"] for r in read_jsonl(path)} if path.exists() else set()


def append(path: Path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------------------------------ Gemini judge
def cmd_judge_gemini(a):
    import os

    from dotenv import load_dotenv
    from interpreter_agent_eval.models.evaluation import JudgeEvaluation
    from interpreter_agent_eval.pipeline import operations as st_ops
    from interpreter_agent_eval.pipeline.batch import COMPLETED, FAILED, BatchRequest, GeminiBatchClient

    load_dotenv(REPO / ".env")
    out = Path(a.run_dir) / "judge_gemini"
    judged, state_path = out / "judged.jsonl", out / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"jobs": []}
    keys = a.gemini_keys.split(",")
    clients = {}

    def client(k):
        if k not in clients:
            clients[k] = GeminiBatchClient(api_key=os.environ[keys[k]])
        return clients[k]

    js = {j[0]: j for j in jobs(a.data, Path(a.run_dir))}
    done = done_ids(judged)
    req = lambda j: BatchRequest(custom_id=j[0], prompt=j[4], config={  # noqa: E731
        "json": True, "response_schema": JudgeEvaluation, "thinking_level": GEMINI_JUDGE_THINKING})
    if a.submit:
        in_flight = {c for j in state["jobs"] if not j.get("collected") for c in j["custom_ids"]}
        todo = [req(j) for cid, j in js.items() if cid not in done and cid not in in_flight]
        for i in range(0, len(todo), CHUNK):
            chunk, k = todo[i:i + CHUNK], len(state["jobs"]) % len(keys)
            name = client(k).submit(chunk, GEMINI_JUDGE_MODEL)
            state["jobs"].append({"name": name, "key_idx": k, "custom_ids": [r.custom_id for r in chunk]})
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(json.dumps(state))
            print(f"submitted {name}: {len(chunk)} requests (key {keys[k]})", flush=True)
        print(f"outstanding before submit: {len(todo)}")
    if a.collect:
        while True:
            pending = 0
            for job in state["jobs"]:
                if job.get("collected"):
                    continue
                st = client(job["key_idx"]).poll(job["name"])
                if st == FAILED:
                    job["collected"] = True
                    print(f"{job['name']} failed; run --submit again for its requests", flush=True)
                    continue
                if st != COMPLETED:
                    pending += 1
                    continue
                reqs = [req(js[c]) for c in job["custom_ids"] if c in js]
                for cid, text in client(job["key_idx"]).collect(job["name"], reqs).items():
                    if cid in done or cid not in js:
                        continue
                    j = js[cid]
                    try:
                        met = [bool(x.met) for x in st_ops._parse_judge_text(text or "").results]
                        if len(met) != len(j[5]):
                            raise ValueError(f"{len(met)} verdicts for {len(j[5])} items")
                    except Exception as e:  # noqa: BLE001
                        append(out / "judge_failures.jsonl", {"custom_id": cid, "error": str(e)[:300]})
                        continue
                    append(judged, {"custom_id": cid, "kind": j[1], "system": j[2], "uid": j[3], "met": met,
                                    "layers": j[5]})
                    done.add(cid)
                job["collected"] = True
                state_path.write_text(json.dumps(state))
            missing = len(set(js) - done)
            print(f"jobs still running: {pending}; judgments missing: {missing}", flush=True)
            if not pending or not a.wait:
                break
            time.sleep(a.poll_interval)


# -------------------------------------------------------------------------------------------- Clef judge
BLOCK = re.compile(r"Verification Checklist \([^\n]*\):\n(?P<vp>.*?)\n\n(?=For each item in the verification checklist)", re.S)
REASON = re.compile(r"Also provide a brief reasoning for your decision[^\n]*\n")
FORMAT = re.compile(r'Format your output as a JSON object with a "results" array only[^\n]*\n'
                    r"Each result should have: id \(number\), criteria \(string\), met \(boolean\), and reasoning \(string\)\.\n?")
NUM = re.compile(r"^\s*\d+[\.\)]\s*")
LEAK_TOKEN, LEAK_KEEP, LEAK_SUFFIX = "Thinking Process", 300, " [... model reasoning truncated ...]"
LONG_MAX, LONG_SUFFIX = 2000, " [... truncated ...]"


def parity(prompt: str, n_items: int):
    """The judge prompt without its answer-format parts, and the checklist items (clef_mt_input.parity)."""
    m = BLOCK.search(prompt)
    assert m, "checklist block not found"
    crits = [NUM.sub("", line).strip() for line in m.group("vp").split("\n") if line.strip()]
    assert len(crits) == n_items, (len(crits), n_items)
    out = prompt[:m.start()] + prompt[m.end():]
    out, n1 = REASON.subn("", out)
    out, n2 = FORMAT.subn("", out)
    assert n1 == 1 and n2 == 1, (n1, n2)
    return out.rstrip() + "\n", crits


def _walk(obj):
    if isinstance(obj, str):
        yield "", obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            for p, x in _walk(v):
                yield (f"{k}.{p}" if p else k), x
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v)


def cap_state(state, kind, conv_rows, judged_turn, leak_texts):
    """The paper's caps for a multi-turn Clef input that does not fit in GPU memory
    (research/laya_judge/build_capped_rerun.py, set B, scripted part): (1) every leaked-reasoning translation of
    the system that occurs in the state is cut to 300 characters; (2) every other string of the conversation's
    records longer than 2,000 characters is cut to 2,000, except the judged turn's own translation."""
    for text in sorted(leak_texts, key=len, reverse=True):
        if text in state:
            state = state.replace(text, text[:LEAK_KEEP] + LEAK_SUFFIX)
    judged = next((r for r in conv_rows if kind == "rt" and int(r["turn_index"]) == judged_turn), None)
    cands = set()
    for row in conv_rows:
        for path, x in _walk(row):
            if len(x) <= LONG_MAX or (row is judged and path == "translated_text"):
                continue
            cands.add(x)
    for x in sorted(cands, key=len, reverse=True):
        if x in state and LEAK_TOKEN not in x:
            state = state.replace(x, x[:LONG_MAX] + LONG_SUFFIX)
    return state


def cmd_clef_input(a):
    """Write the Clef inputs (state, capped state, items) for every outstanding judgment."""
    run = Path(a.run_dir)
    out = run / "judge_clef" / "clef_input.jsonl"
    done = done_ids(run / "judge_clef" / "judged.jsonl")
    rows_by = {}
    for s in RSYS:
        path = run / s / "03_verified.jsonl"
        if path.exists():
            rs = list(read_jsonl(path))
            conv = defaultdict(list)
            for r in rs:
                conv[r["conversation_id"]].append(r)
            leaks = {r["translated_text"] for r in rs if LEAK_TOKEN in (r.get("translated_text") or "")}
            rows_by[s] = (conv, leaks)
    n = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for cid, kind, system, uid, prompt, layers, _ in jobs(a.data, run):
            if cid in done:
                continue
            state, crits = parity(prompt, len(layers))
            conv_id, _, t = uid.partition("@t")
            conv_rows, leaks = rows_by[system][0][conv_id], rows_by[system][1]
            capped = cap_state(state, kind, conv_rows, int(t) if t else None, leaks)
            fh.write(json.dumps({"key": cid, "state": state, "crits": crits,
                                 "state_capped": capped if capped != state else None}, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} Clef inputs -> {out}\nnext (Clef environment): python scripts/reproduce/run_clef_judge.py "
          f"--states {out} --out {run / 'judge_clef' / 'clef_p.jsonl'}\nthen: run_multiturn.py clef-collect")


def cmd_clef_collect(a):
    """Turn Clef probabilities into judged records (met = P >= threshold; NaN = not met)."""
    run = Path(a.run_dir)
    js = {j[0]: j for j in jobs(a.data, run)}
    out = run / "judge_clef" / "judged.jsonl"
    done = done_ids(out)
    n = 0
    for f in sorted((run / "judge_clef").glob("clef_p.jsonl*")):
        for r in read_jsonl(f):
            j = js.get(r["key"])
            if j is None or r["key"] in done or len(r["p"]) != len(j[5]):
                continue
            append(out, {"custom_id": j[0], "kind": j[1], "system": j[2], "uid": j[3],
                         "met": [bool(x == x and x >= a.threshold) for x in r["p"]], "layers": j[5],
                         "clef_p": r["p"], "capped": r.get("capped", False)})
            done.add(r["key"])
            n += 1
    print(f"collected {n}; judgments still missing: {len(set(js) - done)}")


# ------------------------------------------------------------------------------------------------ score
def rates(j):
    n = [sum(t == lay for t in j["layers"]) for lay in L]
    m = [sum(x for x, t in zip(j["met"], j["layers"]) if t == lay) for lay in L]
    return m, n


def score(j):
    m, n = rates(j)
    return sum(m) / sum(n) if sum(n) else None


def load_units(data, run: Path, judged_path: Path):
    judged = {r["custom_id"]: r for r in read_jsonl(judged_path)}
    convs = load_conversations(data)
    turns, drop = [], defaultdict(int)
    for s in RSYS:
        path = run / s / "03_verified.jsonl"
        if not path.exists():
            continue
        for r in read_jsonl(path):
            conv, k = r["conversation_id"], int(r["turn_index"])
            if conv not in convs:
                continue
            u = {"system": s, "pair": pair_of(conv), "conv": conv, "turn": k,
                 "dir": f"{r['source_lang']}-{r['target_lang']}", "lid_ok": r.get("language_check_passed") is not False}
            if not r.get("translated_text"):
                u.update(rate=0.0, lay=None)
            else:
                j = judged.get(f"rt__{s}__{conv}@t{k}")
                if j is None:
                    drop[s] += 1
                    continue
                u.update(rate=score(j), lay=rates(j))
            turns.append(u)
    conv_rows = [{"system": r["system"], "uid": r["uid"], "rate": score(r), "lay": rates(r)}
                 for r in judged.values() if r["kind"] == "rc" and r["uid"] in convs]
    return turns, conv_rows, drop


def single_turn_means(path):
    acc = defaultdict(lambda: [0.0, 0])
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k = (r["model"], f"{r['source_lang']}-{r['target_lang']}")
            acc[k][0] += float(r["canonical_rate"])
            acc[k][1] += 1
    return {k: s / n for k, (s, n) in acc.items()}


class Boot:
    """Bootstrap over conversations within pair for the gap vs single-turn and the mean (analyze_judge.Boot)."""

    def __init__(self, units, st, slug, rng):
        self.rng = rng
        self.dirs = sorted({u["dir"] for u in units})
        by = defaultdict(lambda: defaultdict(list))
        for u in units:
            by[u["pair"]][u["conv"]].append(u)
        self.pairs = []
        for _, cs in by.items():
            S = np.zeros((len(cs), len(self.dirs)))
            N = np.zeros_like(S)
            for i, us in enumerate(cs.values()):
                for u in us:
                    d = self.dirs.index(u["dir"])
                    S[i, d] += u["rate"]
                    N[i, d] += 1
            self.pairs.append((S, N))
        self.st = np.array([st.get((slug, d), np.nan) for d in self.dirs])

    def stat(self, S, N):
        mean_d = np.where(N > 0, S / np.maximum(N, 1), np.nan)
        return float(np.nanmean(mean_d - self.st)), float(S.sum() / N.sum())

    def run(self):
        gap, level = self.stat(sum(p[0].sum(0) for p in self.pairs), sum(p[1].sum(0) for p in self.pairs))
        gs, ls = [], []
        for _ in range(NB):
            Sb, Nb = np.zeros(len(self.dirs)), np.zeros(len(self.dirs))
            for s, n in self.pairs:
                idx = self.rng.integers(0, len(s), len(s))
                Sb += s[idx].sum(0)
                Nb += n[idx].sum(0)
            g, lv = self.stat(Sb, Nb)
            gs.append(g)
            ls.append(lv)
        return gap, level, np.percentile(gs, [2.5, 97.5]), np.percentile(ls, [2.5, 97.5])


def paired_boot(units, fn, rng):
    by = defaultdict(lambda: defaultdict(list))
    for u in units:
        by[u["pair"]][u["conv"]].append(u)
    vals = []
    for _ in range(NB):
        s = []
        for cs in by.values():
            keys = list(cs)
            for i in rng.integers(0, len(keys), len(keys)):
                s += cs[keys[i]]
        vals.append(fn(s))
    return np.percentile(vals, [2.5, 97.5])


def history_effect(turns):
    """flashlite_ctx minus flashlite_noctx on matched (conversation, turn) units, per pair (Holm) and pooled."""
    from eval_utils import bootstrap_paired_test, holm_correction

    ctx = {(u["conv"], u["turn"]): u for u in turns if u["system"] == "flashlite_ctx"}
    noctx = {(u["conv"], u["turn"]): u for u in turns if u["system"] == "flashlite_noctx"}
    keys = sorted(set(ctx) & set(noctx))
    per_conv = defaultdict(list)
    for k in keys:
        per_conv[k[0]].append(k)
    conv_pair = {c: ctx[ks[0]]["pair"] for c, ks in per_conv.items()}
    conv_diff = {c: float(np.mean([ctx[k]["rate"] - noctx[k]["rate"] for k in ks])) for c, ks in per_conv.items()}

    def stats(label, sel):
        ks = [k for c in sel for k in per_conv[c]]
        d, lo, hi, p = bootstrap_paired_test([conv_diff[c] for c in sel])
        cm, nm = float(np.mean([ctx[k]["rate"] for k in ks])), float(np.mean([noctx[k]["rate"] for k in ks]))
        return {"pair": label, "n_conv": len(sel), "n_turns_matched": len(ks), "ctx_mean": cm, "noctx_mean": nm,
                "delta": d, "ci_low": lo, "ci_high": hi, "p": p, "turn_mean_delta": cm - nm}

    rows = [stats(p, sorted(c for c in per_conv if conv_pair[c] == p)) for p in PAIRS]
    for r, ph in zip(rows, holm_correction([r["p"] for r in rows])):
        r["p_holm"] = ph
    pooled = stats("all", sorted(per_conv))
    pooled["p_holm"] = float("nan")
    return rows + [pooled]


def cmd_score(a):
    run, out = Path(a.run_dir), Path(a.out or Path(a.run_dir) / f"scores_{a.judge}")
    out.mkdir(parents=True, exist_ok=True)
    judged_path = Path(a.judged) if a.judged else run / f"judge_{a.judge}" / "judged.jsonl"
    rng = np.random.default_rng(SEED)
    st = single_turn_means(a.single_turn_scores)
    turns, convs, drop = load_units(a.data, run, judged_path)
    real = defaultdict(list)
    for u in turns:
        real[u["system"]].append(u)
    rows, report = [], {"judge": a.judge, "dropped_no_judgment": dict(drop)}

    def mean(us, key="rate"):
        return float(np.mean([u[key] for u in us]))

    for s in RSYS:  # 1. turn level, pooled
        us = real[s]
        if not us:
            continue
        gap, level, gci, lci = Boot(us, st, SLUG[s], rng).run()
        gated = float(np.mean([u["rate"] if u["lid_ok"] else 0.0 for u in us]))
        single = float(np.mean([st[(SLUG[s], d)] for d in {u["dir"] for u in us}]))
        lay = [sum(u["lay"][0][i] for u in us if u["lay"]) / max(1, sum(u["lay"][1][i] for u in us if u["lay"]))
               for i in range(3)]
        rows.append({"table": "real_turn", "system": s, "pair": "all", "n": len(us), "score": level,
                     "score_lo": lci[0], "score_hi": lci[1], "gated": gated, "single": single, "gap": gap,
                     "gap_lo": gci[0], "gap_hi": gci[1], "l1": lay[0], "l2": lay[1], "l3": lay[2]})
    for p in PAIRS:  # per pair
        for s in RSYS:
            us = [u for u in real[s] if u["pair"] == p]
            if not us:
                continue
            by = defaultdict(list)
            for u in us:
                by[u["dir"]].append(u["rate"])
            g = float(np.mean([np.mean(v) - st[(SLUG[s], d)] for d, v in by.items()]))
            rows.append({"table": "real_turn_pair", "system": s, "pair": p, "n": len(us), "score": mean(us), "gap": g})
    report["turn_position"] = {s: [mean([u for u in real[s] if u["turn"] == k]) for k in range(6)]
                               for s in RSYS if real[s]}
    a_ = {(u["conv"], u["turn"]): u["rate"] for u in real["flashlite_ctx"]}
    b_ = {(u["conv"], u["turn"]): u["rate"] for u in real["flashlite_noctx"]}
    keys = sorted(set(a_) & set(b_))
    if keys:  # context effect on matched turns (conversation-cluster CI)
        pu = [{"pair": pair_of(k[0]), "conv": k[0], "rate": a_[k] - b_[k]} for k in keys]
        ci = paired_boot(pu, lambda x: np.mean([u["rate"] for u in x]), rng)
        report["context_effect"] = {"matched_turns": len(keys), "delta": mean(pu), "ci": list(ci)}
    rc = defaultdict(list)  # 2. conversation level
    for c in convs:
        rc[c["system"]].append(c)
    report["conversation_minus_turn"] = {}
    for s in RSYS:
        cs = rc[s]
        if not cs:
            continue
        tl = defaultdict(list)
        for u in real[s]:
            tl[u["conv"]].append(u["rate"])
        pairs = [(c["rate"], float(np.mean(tl[c["uid"]]))) for c in cs if c["uid"] in tl]
        d = np.array([x - y for x, y in pairs])
        pu = [{"pair": pair_of(c["uid"]), "conv": c["uid"], "rate": c["rate"] - float(np.mean(tl[c["uid"]]))}
              for c in cs if c["uid"] in tl]
        ci = paired_boot(pu, lambda x: np.mean([u["rate"] for u in x]), rng)
        lay = [sum(c["lay"][0][i] for c in cs) / max(1, sum(c["lay"][1][i] for c in cs)) for i in range(3)]
        rows.append({"table": "real_conv", "system": s, "pair": "all", "n": len(cs),
                     "score": float(np.mean([x for x, _ in pairs])), "turn_mean": float(np.mean([y for _, y in pairs])),
                     "l1": lay[0], "l2": lay[1], "l3": lay[2]})
        report["conversation_minus_turn"][s] = {"delta": float(d.mean()), "ci": list(ci), "conversations": len(cs)}
    for p in PAIRS:
        for s in RSYS:
            v = [c["rate"] for c in rc[s] if pair_of(c["uid"]) == p]
            if v:
                rows.append({"table": "real_conv_pair", "system": s, "pair": p, "n": len(v), "score": float(np.mean(v))})
    hist = history_effect(turns) if keys else []
    fields = sorted({k for r in rows for k in r})
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    if hist:
        with open(out / "history_by_pair.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(hist[0]))
            w.writeheader()
            w.writerows(hist)
    write_json(out / "report.json", report)
    for r in rows:
        if r["table"] in ("real_turn", "real_conv"):
            extra = f"gap {100 * r['gap']:+.1f} [{100 * r['gap_lo']:+.1f}, {100 * r['gap_hi']:+.1f}]" \
                if r["table"] == "real_turn" else f"turn mean {100 * r['turn_mean']:.1f}"
            print(f"{r['table']:10s} {r['system']:16s} {100 * r['score']:.1f}  {extra}")
    if hist:
        print("history effect:", ", ".join(f"{h['pair']} {100 * h['delta']:+.1f}" for h in hist))
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "judge-gemini", "clef-input", "clef-collect", "score"):
        sp = sub.add_parser(name)
        sp.add_argument("--data", required=True, help="release directory")
        sp.add_argument("--run-dir", required=True)
        if name in ("run", "judge-gemini"):
            sp.add_argument("--gemini-keys", default="GEMINI_API_KEY")
        if name == "run":
            sp.add_argument("--systems", default=",".join(RSYS))
            sp.add_argument("--dry-run", action="store_true")
        if name == "judge-gemini":
            sp.add_argument("--submit", action="store_true")
            sp.add_argument("--collect", action="store_true")
            sp.add_argument("--wait", action="store_true", help="with --collect: poll until every job finished")
            sp.add_argument("--poll-interval", type=float, default=120)
        if name == "clef-collect":
            sp.add_argument("--threshold", type=float, default=CLEF_THRESHOLD)
        if name == "score":
            sp.add_argument("--judge", choices=["gemini", "clef"], required=True)
            sp.add_argument("--single-turn-scores", required=True,
                            help="the same judge's single-turn scenario_scores.csv (score_single_turn.py)")
            sp.add_argument("--judged", default=None, help="default <run>/judge_<judge>/judged.jsonl")
            sp.add_argument("--out", default=None)
    a = ap.parse_args()
    {"run": cmd_run, "judge-gemini": cmd_judge_gemini, "clef-input": cmd_clef_input, "clef-collect": cmd_clef_collect,
     "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
