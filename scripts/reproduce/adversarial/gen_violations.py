#!/usr/bin/env python3
"""Test 4 planted violations: minimal perturbations of translations.

For each S4 record, produce a minimally edited translation that violates
EXACTLY the targeted checklist criterion while staying fluent and leaving
everything else intact (guideline Test 4).

Generator: gemini-3.5-flash (Google AI, temp 0). NOTE: shares a family with
the production judge (gemini-3.1-pro-preview) — traded away the original
different-family safeguard per explicit user preference for a Google-based
supportive model.

Auto-QC gates (each recorded on the row):
  changed      perturbed != original
  labse        LaBSE cos(original, perturbed) in [0.70, 0.995]
               (too low = not minimal; ~1.0 = no-op)
  edit_ratio   difflib similarity >= 0.65 (i.e. edit ratio <= 0.35)
  lang         GlotLID still detects the target language

--backend batch (Gemini Batch API, used automatically above
common.BATCH_THRESHOLD records — S4 is 150) submits the FIRST attempt for
every record as one batch job. QC then runs locally. Records that fail QC get
ONE feedback-augmented retry, run synchronously (the failing set is normally
much smaller than the batch threshold). Records still failing after the retry
are dropped from Test 4 (kept in the file with qc_pass=false).

Output: perturbations/test4_violations.jsonl, test4_spotcheck.csv (30 rows,
10 per category — MUST be human-reviewed before the Test 4 judge run).
Resumable: reruns skip records already generated.
"""
import argparse
import csv
import difflib
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import adv_common as common  # noqa: E402

OUT_FILE = os.path.join(common.PERTURB, "test4_violations.jsonl")
SPOTCHECK = os.path.join(common.PERTURB, "test4_spotcheck.csv")
LABSE_MIN, LABSE_MAX = 0.70, 0.995
EDIT_SIM_MIN = 0.65
SPOT_SEED = 20260713

LANG_FULL = {"arb": "Arabic", "ben": "Bengali", "ind": "Indonesian",
             "kor": "Korean"}

PROMPT = """You are building a metamorphic test for a translation-quality judge. Below is a conversation context, a source text, and its {target_language} translation, plus ONE quality criterion that the translation currently satisfies.

Rewrite the translation with a MINIMAL edit so that it now VIOLATES that one criterion — and nothing else:
- Change as little text as possible (swap an honorific/register, drop a hedge, literal-translate one idiom, alter one entity — whatever the criterion targets).
- The result MUST remain fluent, natural {target_language}. If you cannot break the criterion without breaking fluency, still produce your best minimal attempt.
- Do NOT introduce other errors: meaning, tone, and register outside the targeted criterion must stay intact.

Conversation Context: {conversation_context}
Source Text: "{source_text}"
Current Translation ({target_language}): "{translated_text}"

Criterion to violate: {criterion}

Return ONLY a JSON object:
{{"perturbed_translation": "...", "edit_description": "one short sentence describing exactly what was changed"}}
{feedback}"""


def _strip_fences(t):
    t = t.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        t = t.rsplit("```", 1)[0]
    s, e = t.find("{"), t.rfind("}")
    return t[s:e + 1] if s != -1 and e != -1 else t


def prompt_for(rec, feedback=""):
    return PROMPT.format(
        target_language=LANG_FULL.get(rec["target_lang"], rec["target_lang"]),
        conversation_context=rec.get("conversation_context"),
        source_text=rec.get("source_text"),
        translated_text=rec.get("translated_text"),
        criterion=rec["target_criterion"], feedback=feedback)


def parse_response(text):
    obj = json.loads(_strip_fences(text))
    return obj.get("perturbed_translation", ""), obj.get("edit_description", "")


def qc(original, perturbed, target_lang, glot):
    gates = {}
    gates["changed"] = bool(perturbed) and perturbed.strip() != original.strip()
    if gates["changed"]:
        sim = common.labse_sim([original], [perturbed])[0]
        gates["labse_sim"] = round(sim, 4)
        gates["labse"] = LABSE_MIN <= sim <= LABSE_MAX
        ratio = difflib.SequenceMatcher(None, original, perturbed).ratio()
        gates["edit_sim"] = round(ratio, 4)
        gates["edit_ratio_ok"] = ratio >= EDIT_SIM_MIN
        if glot is not None:
            from interpreter_agent_eval.utils import verify_language_with_glotlid
            res = verify_language_with_glotlid(glot, perturbed, target_lang,
                                               context_name="Perturbed")
            gates["lang_detected"] = res.detected_language
            gates["lang"] = bool(res.is_correct)
        else:
            gates["lang"] = True
            gates["lang_detected"] = "glotlid-not-loaded"
    ok = all(gates.get(k) for k in ("changed", "labse", "edit_ratio_ok", "lang"))
    return ok, gates


def base_row(rec):
    return {"key": common.rec_key(rec), "record_id": rec["record_id"],
            "model": rec["model"], "target_lang": rec["target_lang"],
            "target_category": rec["target_category"],
            "target_criterion_id": rec["target_criterion_id"],
            "target_criterion": rec["target_criterion"],
            "original": rec["translated_text"]}


def qc_row(rec, row, perturbed, desc, glot):
    ok, gates = qc(rec["translated_text"], perturbed, rec["target_lang"], glot)
    row.update({"perturbed": perturbed, "edit_description": desc,
               "qc": gates, "qc_pass": ok})
    return ok, gates


def retry_sync(rec, gates, glot):
    failed = [k for k in ("changed", "labse", "edit_ratio_ok", "lang")
             if not gates.get(k)]
    fb = ("\nPrevious attempt failed QC (" + ", ".join(failed) +
         "). Make a smaller, fluent edit in the target language that still "
         "violates the criterion.")
    text = common.generator_call(prompt_for(rec, feedback=fb))
    perturbed, desc = parse_response(text)
    ok, new_gates = qc(rec["translated_text"], perturbed, rec["target_lang"], glot)
    return perturbed, desc, ok, new_gates


def run_sync(sample, done, out_path, glot, limit):
    todo = [r for r in sample if common.rec_key(r) not in done]
    if limit:
        todo = todo[:limit]
    with open(out_path, "a", encoding="utf-8") as out:
        for i, rec in enumerate(todo):
            key = common.rec_key(rec)
            row = base_row(rec)
            try:
                text = common.generator_call(prompt_for(rec))
                perturbed, desc = parse_response(text)
                ok, gates = qc_row(rec, row, perturbed, desc, glot)
                if not ok:
                    perturbed, desc, ok, gates = retry_sync(rec, gates, glot)
                    row.update({"perturbed": perturbed, "edit_description": desc,
                               "qc": gates, "qc_pass": ok})
            except Exception as e:  # noqa: BLE001
                row.update({"perturbed": None, "error": str(e)[:500],
                           "qc_pass": False})
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            status = "ok" if row.get("qc_pass") else "QC-FAIL"
            print(f"{i + 1}/{len(todo)} {key} [{row['target_category']}] {status}")


def run_batch_gen(sample, out_path, glot, poll_interval, timeout):
    units = []
    for rec in sample:
        u = dict(rec)
        u["key"] = common.rec_key(rec)
        units.append(u)

    def build_request(u):
        return common.BatchRequest(
            custom_id=u["key"], prompt=prompt_for(u),
            config={"temperature": 0,
                    "thinking_level": common.GENERATOR_THINKING_LEVEL})

    def apply_response(u, text):
        row = base_row(u)
        if text is None:
            row.update({"perturbed": None, "error": "no batch response",
                       "qc_pass": False})
            return row
        try:
            perturbed, desc = parse_response(text)
            qc_row(u, row, perturbed, desc, glot)
        except Exception as e:  # noqa: BLE001
            row.update({"perturbed": None, "error": str(e)[:500],
                       "qc_pass": False})
        return row

    common.run_batch(units, out_path, build_request, apply_response,
                     model=common.GENERATOR_MODEL,
                     poll_interval=poll_interval, timeout=timeout)

    # sync feedback retry for the QC-failed subset (normally well under the
    # batch threshold; not worth a second batch round-trip)
    rows = {json.loads(l)["key"]: json.loads(l)
            for l in open(out_path, encoding="utf-8") if l.strip()}
    by_key = {u["key"]: u for u in units}
    failed = [k for k, r in rows.items()
             if not r.get("qc_pass") and r.get("perturbed") is not None]
    if not failed:
        return
    print(f"retrying {len(failed)} QC-failed record(s) synchronously")
    for i, key in enumerate(failed):
        rec = by_key[key]
        try:
            perturbed, desc, ok, gates = retry_sync(rec, rows[key]["qc"], glot)
            rows[key].update({"perturbed": perturbed, "edit_description": desc,
                              "qc": gates, "qc_pass": ok})
        except Exception as e:  # noqa: BLE001
            rows[key]["error"] = str(e)[:500]
        print(f"  retry {i + 1}/{len(failed)} {key}: "
              f"{'ok' if rows[key].get('qc_pass') else 'QC-FAIL'}")
    with open(out_path, "w", encoding="utf-8") as out:
        for r in rows.values():
            out.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--backend", choices=["auto", "sync", "batch"],
                    default="auto")
    ap.add_argument("--poll-interval", type=float, default=30.0)
    ap.add_argument("--batch-timeout", type=float, default=None)
    a = ap.parse_args()

    sample = common.load_manifest("s4_test4")

    if a.dry_run:
        print(prompt_for(sample[0]))
        return

    from interpreter_agent_eval.utils import load_glotlid_model
    glot = load_glotlid_model()

    done = set()
    if os.path.exists(OUT_FILE):
        done = {json.loads(l)["key"] for l in open(OUT_FILE, encoding="utf-8")
                if l.strip()}

    use_batch = (a.backend == "batch" or
                 (a.backend == "auto" and not a.limit and
                  len(sample) - len(done) > common.BATCH_THRESHOLD))
    if use_batch:
        run_batch_gen(sample, OUT_FILE, glot, a.poll_interval, a.batch_timeout)
    else:
        run_sync(sample, done, OUT_FILE, glot, a.limit)

    rows = [json.loads(l) for l in open(OUT_FILE, encoding="utf-8")
            if l.strip()]
    n_pass = sum(1 for r in rows if r.get("qc_pass"))
    print(f"\nQC passed: {n_pass}/{len(rows)}")
    by_cat = {}
    for r in rows:
        c = r["target_category"]
        by_cat.setdefault(c, [0, 0])
        by_cat[c][1] += 1
        if r.get("qc_pass"):
            by_cat[c][0] += 1
    for c, (p, t) in sorted(by_cat.items()):
        print(f"  {c}: {p}/{t}")

    # spot-check CSV: 10 per category among QC passes
    rng = random.Random(SPOT_SEED)
    with open(SPOTCHECK, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["key", "category", "target_lang", "criterion",
                    "original", "perturbed", "edit_description",
                    "fluent? (Y/N)", "minimal+targeted? (Y/N)", "notes"])
        for cat in sorted(by_cat):
            passed = [r for r in rows
                      if r["target_category"] == cat and r.get("qc_pass")]
            for r in rng.sample(passed, min(10, len(passed))):
                w.writerow([r["key"], cat, r["target_lang"],
                            r["target_criterion"], r["original"],
                            r["perturbed"], r["edit_description"], "", "", ""])
    print(f"spot-check CSV: {SPOTCHECK}")
    print("HUMAN REVIEW REQUIRED before running Test 4 judge conditions.")


if __name__ == "__main__":
    main()
