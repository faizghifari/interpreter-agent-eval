#!/usr/bin/env python3
"""Test 2 checklist perturbations: 2 paraphrases + 1 polarity inversion per item.

Generator: gemini-3.5-flash (Google AI, temp 0). NOTE: this shares a family
with the production judge (gemini-3.1-pro-preview) — the original design used
a different-family generator (qwen3.7-max) specifically so the judge wasn't
grading its own family's rewordings. That safeguard is traded away here per
explicit user preference for a Google-based supportive model; keep in mind
when interpreting flip rates.

QC: LaBSE cos(original, paraphrase) >= 0.85; failing items are flagged
(para{1,2}_ok=False) and excluded from Test 2 metrics, not auto-regenerated.
Inversions get a 10% manual spot-check CSV that must be reviewed before any
judge run.

Also assigns a per-record-seeded ~50% of items to invert for the `polarity`
condition (a fully inverted checklist would let the judge infer a global
flip). Seeded per record (not a shared draw sequence) so the assignment is
identical regardless of sync/batch mode or resume order.

--backend: batch (Gemini Batch API, used automatically above
common.BATCH_THRESHOLD records — S2 is 120) or sync (threaded per-record
calls). Output: perturbations/test2_checklists.jsonl,
test2_spotcheck_inversions.csv. Resumable: reruns skip records already
generated.
"""
import argparse
import csv
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import adv_common as common  # noqa: E402

OUT_FILE = os.path.join(common.PERTURB, "test2_checklists.jsonl")
SPOTCHECK = os.path.join(common.PERTURB, "test2_spotcheck_inversions.csv")
SIM_MIN = 0.85
POLARITY_SEED = 20260713

PROMPT = """You are helping build a robustness test for a translation-evaluation checklist.
For each numbered checklist item below, produce:
- "paraphrase_1" and "paraphrase_2": two meaning-preserving rewordings. Same yes/no polarity, same evaluation target, different surface wording. Keep any quoted words, examples, or non-English text EXACTLY as they appear.
- "inverted": a polarity-inverted version, so that the correct answer flips (an item currently satisfied with "yes" must become one correctly answered "no", e.g. "Does the translation preserve X?" -> "Does the translation fail to preserve X?" or "Does the translation drop X?"). Invert the polarity ONLY — do not change what is being checked. Keep quoted words/examples exactly.

Checklist items:
{items}

Return ONLY a JSON object: {{"items": [{{"id": <number>, "paraphrase_1": "...", "paraphrase_2": "...", "inverted": "..."}}, ...]}} with one entry per input item, same ids.
"""


def _strip_fences(t):
    t = t.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        t = t.rsplit("```", 1)[0]
    s, e = t.find("{"), t.rfind("}")
    return t[s:e + 1] if s != -1 and e != -1 else t


def build_prompt_for(rec):
    items = common.parse_checklist(rec["verification_prompt"])
    if not items:
        return None, None
    return PROMPT.format(items=common.render_checklist(items)), items


def parse_response(items, text):
    """items: [(id, orig_text)] from build_prompt_for. Returns out_items list."""
    obj = json.loads(_strip_fences(text))
    by_id = {str(it["id"]): it for it in obj.get("items", [])}
    out_items = []
    for iid, orig in items:
        g = by_id.get(iid, {})
        out_items.append({
            "id": iid, "original": orig,
            "para1": g.get("paraphrase_1"), "para2": g.get("paraphrase_2"),
            "inverted": g.get("inverted"),
        })
    return out_items


def polarity_ids(key, ids):
    rng = random.Random(f"{POLARITY_SEED}-{key}")
    n_inv = max(1, len(ids) // 2)
    return sorted(rng.sample(ids, n_inv), key=int)


def gen_record_sync(rec):
    prompt, items = build_prompt_for(rec)
    if prompt is None:
        return None
    text = common.generator_call(prompt)
    return parse_response(items, text)


def qc_paraphrases(rows):
    """Attach LaBSE sims; a failing item is flagged, not regenerated."""
    pairs_a, pairs_b, refs = [], [], []
    for row in rows:
        for it in row.get("items", []):
            for k in ("para1", "para2"):
                if it.get(k):
                    pairs_a.append(it["original"])
                    pairs_b.append(it[k])
                    refs.append((it, k))
    if not pairs_a:
        return
    sims = common.labse_sim(pairs_a, pairs_b)
    for (it, k), s in zip(refs, sims):
        it[f"{k}_sim"] = round(s, 4)
        it[f"{k}_ok"] = s >= SIM_MIN


def run_sync(sample, done, out_path, limit):
    todo = [r for r in sample if common.rec_key(r) not in done]
    if limit:
        todo = todo[:limit]
    with open(out_path, "a", encoding="utf-8") as out:
        for i, rec in enumerate(todo):
            key = common.rec_key(rec)
            try:
                items = gen_record_sync(rec)
            except Exception as e:  # noqa: BLE001
                print(f"ERROR {key}: {e}")
                continue
            if not items:
                print(f"SKIP {key}: unparseable checklist")
                continue
            row = {"key": key, "record_id": rec["record_id"],
                   "model": rec["model"], "target_lang": rec["target_lang"],
                   "items": items,
                   "polarity_inverted_ids": polarity_ids(
                       key, [it["id"] for it in items])}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{i + 1}/{len(todo)} {key}: {len(items)} items")


def run_batch_gen(sample, out_path, poll_interval, timeout):
    units = []
    for rec in sample:
        u = dict(rec)
        u["key"] = common.rec_key(rec)
        units.append(u)

    def build_request(u):
        prompt, items = build_prompt_for(u)
        if prompt is None:
            return None
        return common.BatchRequest(
            custom_id=u["key"], prompt=prompt,
            config={"temperature": 0,
                    "thinking_level": common.GENERATOR_THINKING_LEVEL})

    def apply_response(u, text):
        key = u["key"]
        _, items = build_prompt_for(u)
        if text is None:
            return {"key": key, "record_id": u["record_id"],
                    "model": u["model"], "target_lang": u["target_lang"],
                    "items": [], "polarity_inverted_ids": [],
                    "error": "no batch response"}
        try:
            out_items = parse_response(items, text)
        except Exception as e:  # noqa: BLE001
            return {"key": key, "record_id": u["record_id"],
                    "model": u["model"], "target_lang": u["target_lang"],
                    "items": [], "polarity_inverted_ids": [],
                    "error": str(e)[:500]}
        return {"key": key, "record_id": u["record_id"], "model": u["model"],
                "target_lang": u["target_lang"], "items": out_items,
                "polarity_inverted_ids": polarity_ids(
                    key, [it["id"] for it in out_items])}

    common.run_batch(units, out_path, build_request, apply_response,
                     model=common.GENERATOR_MODEL,
                     poll_interval=poll_interval, timeout=timeout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--backend", choices=["auto", "sync", "batch"],
                    default="auto")
    ap.add_argument("--poll-interval", type=float, default=30.0)
    ap.add_argument("--batch-timeout", type=float, default=None)
    a = ap.parse_args()

    sample = common.load_manifest("s2_test2")
    if a.dry_run:
        prompt, _ = build_prompt_for(sample[0])
        print(prompt)
        return

    done = set()
    if os.path.exists(OUT_FILE):
        done = {json.loads(l)["key"] for l in open(OUT_FILE, encoding="utf-8")
                if l.strip()}

    use_batch = (a.backend == "batch" or
                 (a.backend == "auto" and not a.limit and
                  len(sample) - len(done) > common.BATCH_THRESHOLD))
    if use_batch:
        run_batch_gen(sample, OUT_FILE, a.poll_interval, a.batch_timeout)
    else:
        run_sync(sample, done, OUT_FILE, a.limit)

    # QC pass over everything (cheap, local)
    all_rows = [json.loads(l) for l in open(OUT_FILE, encoding="utf-8")
                if l.strip()]
    qc_paraphrases(all_rows)
    missing = sum(1 for r in all_rows for it in r.get("items", [])
                  if not (it.get("para1") and it.get("para2") and it.get("inverted")))
    bad_sim = sum(1 for r in all_rows for it in r.get("items", [])
                  if it.get("para1_ok") is False or it.get("para2_ok") is False)
    total = sum(len(r.get("items", [])) for r in all_rows)
    with open(OUT_FILE, "w", encoding="utf-8") as out:
        for r in all_rows:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nrecords={len(all_rows)} items={total} incomplete={missing} "
          f"paraphrase_sim<{SIM_MIN}={bad_sim}")

    # 10% inversion spot-check CSV
    inv = [(r["key"], it["id"], it["original"], it["inverted"])
           for r in all_rows for it in r.get("items", []) if it.get("inverted")]
    spot_rng = random.Random(POLARITY_SEED)
    spot = spot_rng.sample(inv, min(len(inv), max(30, len(inv) // 10)))
    with open(SPOTCHECK, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["key", "item_id", "original", "inverted",
                    "inversion_ok? (Y/N)", "notes"])
        for row in spot:
            w.writerow(list(row) + ["", ""])
    print(f"spot-check CSV ({len(spot)} inversions): {SPOTCHECK}")
    print("REVIEW the spot-check before running Test 2 judge conditions.")


if __name__ == "__main__":
    main()
