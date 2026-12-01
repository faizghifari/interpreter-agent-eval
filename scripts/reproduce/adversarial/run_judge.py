#!/usr/bin/env python3
"""Generic judge runner for the validation suite (Tests 1, 2, 4).

Every condition runs at temperature 0 with reasoning/thinking effort "low",
2 reps (no seed support anywhere → rep disagreement = decoding noise floor).
Raw verdicts land in raw/{judge}__{test}__{condition}__rep{n}.jsonl and reruns
resume (done keys are skipped).

--backend controls sync (threaded, one call per record) vs batch (native
Gemini or OpenAI batch API: submit -> poll -> collect, ~50% cost discount,
blocks until the job finishes). "auto" (default) uses batch whenever the
judge's backend is batchable (gemini, openai — common.BATCHABLE_BACKENDS)
and the condition has more than common.BATCH_THRESHOLD (100) units.
deepseek-v4-pro runs via OpenRouter, which has no batch API in this repo —
always sync regardless of --backend.

Conditions:
  t1  full            S2 baseline (S1 ⊂ S2 serves Test 1; also Test 2 baseline)
      ablation_A      S1, translation removed        (guideline gate)
      ablation_A2     S1, translation AND target response removed — stricter
                      gate added after ablation_A alone failed to collapse
                      (the judge could still answer many outcome-style items
                      from the target response without seeing the translation)
      ablation_B      S1, conversation context removed
      ablation_C      S1, source text removed
      ablation_A_abstain  S1, ablation_A + cannot_determine option (diagnostic)
  t2  para1, para2    S2, checklist replaced by paraphrase set
      polarity        S2, seeded ~50% of items polarity-inverted
  t4  original        S4, unmodified record (Test 4 baseline)
      perturbed       S4, translation replaced by the planted violation

Examples:
  run_judge.py --test t1 --condition full --rep 1 --limit 3 --dry-run
  run_judge.py --test t1 --condition ablation_A --rep 1
  run_judge.py --test t4 --condition perturbed --rep 2 --judge gpt-5.4
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import adv_common as common  # noqa: E402

CONDITIONS = {
    "t1": ["full", "ablation_A", "ablation_A2", "ablation_B", "ablation_C",
           "ablation_A_abstain"],
    "t2": ["para1", "para2", "polarity"],
    "t4": ["original", "perturbed"],
}


def load_perturbations():
    fp = os.path.join(common.PERTURB, "test2_checklists.jsonl")
    if not os.path.exists(fp):
        raise SystemExit(f"{fp} missing — run gen_perturbations.py first")
    return {r["key"]: r for r in
            (json.loads(l) for l in open(fp, encoding="utf-8") if l.strip())}


def load_violations():
    fp = os.path.join(common.PERTURB, "test4_violations.jsonl")
    if not os.path.exists(fp):
        raise SystemExit(f"{fp} missing — run gen_violations.py first")
    return {r["key"]: r for r in
            (json.loads(l) for l in open(fp, encoding="utf-8") if l.strip())
            if r.get("qc_pass")}


def build_units(test, condition):
    """[{key, rec, checklist_override, ablate, abstain, meta}] per condition."""
    units = []

    if test == "t1":
        sample = common.load_manifest("s2_test2" if condition == "full"
                                      else "s1_test1")
        ablate = {"ablation_A": "translation", "ablation_A_abstain": "translation",
                  "ablation_A2": ["translation", "response"],
                  "ablation_B": "context", "ablation_C": "source"}.get(condition)
        abstain = condition.endswith("_abstain")
        for rec in sample:
            units.append({"key": common.rec_key(rec), "rec": rec,
                          "checklist_override": None, "ablate": ablate,
                          "abstain": abstain, "meta": {}})
        return units

    if test == "t2":
        perturb = load_perturbations()
        for rec in common.load_manifest("s2_test2"):
            key = common.rec_key(rec)
            p = perturb.get(key)
            if not p:
                continue
            items, unperturbed = [], []
            if condition in ("para1", "para2"):
                field, okf = (("para1", "para1_ok") if condition == "para1"
                              else ("para2", "para2_ok"))
                for it in p["items"]:
                    if it.get(field) and it.get(okf):
                        items.append((it["id"], it[field]))
                    else:
                        items.append((it["id"], it["original"]))
                        unperturbed.append(it["id"])
            elif condition == "polarity":
                inv_ids = set(p["polarity_inverted_ids"])
                applied = []
                for it in p["items"]:
                    if it["id"] in inv_ids and it.get("inverted"):
                        items.append((it["id"], it["inverted"]))
                        applied.append(it["id"])
                    else:
                        items.append((it["id"], it["original"]))
                units.append({"key": key, "rec": rec,
                              "checklist_override": common.render_checklist(items),
                              "ablate": None, "abstain": False,
                              "meta": {"inverted_ids": applied}})
                continue
            units.append({"key": key, "rec": rec,
                          "checklist_override": common.render_checklist(items),
                          "ablate": None, "abstain": False,
                          "meta": {"unperturbed_ids": unperturbed}})
        return units

    if test == "t4":
        violations = load_violations() if condition == "perturbed" else None
        for rec in common.load_manifest("s4_test4"):
            key = common.rec_key(rec)
            r = rec
            meta = {"target_category": rec["target_category"],
                    "target_criterion_id": rec["target_criterion_id"]}
            if condition == "perturbed":
                v = violations.get(key)
                if not v:
                    continue  # QC-failed violations are excluded from Test 4
                r = dict(rec)
                r["translated_text"] = v["perturbed"]
            units.append({"key": key, "rec": r, "checklist_override": None,
                          "ablate": None, "abstain": False, "meta": meta})
        return units

    raise SystemExit(f"unknown test {test}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="gemini", choices=sorted(common.JUDGES))
    ap.add_argument("--test", required=True, choices=sorted(CONDITIONS))
    ap.add_argument("--condition", required=True)
    ap.add_argument("--rep", type=int, required=True, choices=[1, 2])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--backend", choices=["auto", "sync", "batch"],
                    default="auto",
                    help="auto = batch when judge=gemini and unit count "
                         "> %d, else sync. Only gemini supports batch "
                         "(no OpenRouter batch client in this repo)."
                         % common.BATCH_THRESHOLD)
    ap.add_argument("--poll-interval", type=float, default=30.0)
    ap.add_argument("--batch-timeout", type=float, default=None)
    a = ap.parse_args()
    if a.condition not in CONDITIONS[a.test]:
        raise SystemExit(f"condition for {a.test} must be one of "
                         f"{CONDITIONS[a.test]}")

    units = build_units(a.test, a.condition)
    keep_reasoning = a.test in ("t1", "t2")  # guideline: never for Test 4

    if a.dry_run:
        u = units[0]
        prompt = common.build_prompt(u["rec"], u["checklist_override"],
                                     u["ablate"], u["abstain"])
        print(prompt)
        print(f"\n--- {len(units)} units total; judge={a.judge} "
              f"condition={a.condition} rep={a.rep}")
        return

    out_path = common.raw_path(a.judge, a.test, a.condition, a.rep)
    judge_backend, judge_model, judge_effort = common.JUDGES[a.judge]
    if judge_backend == "local":
        raise SystemExit("Clef runs through clef.py (input -> run_clef_judge.py --states -> collect)")

    def build_row(u, text, usage=None):
        if text is None:
            return {"key": u["key"], "judge": a.judge, "test": a.test,
                    "condition": a.condition, "rep": a.rep, "ok": False,
                    "error": "no batch response", **u["meta"]}
        verdicts, criteria, reasoning = common.parse_verdicts(
            text, allow_abstain=u["abstain"])
        row = {"key": u["key"], "judge": a.judge, "test": a.test,
               "condition": a.condition, "rep": a.rep,
               "record_id": u["rec"]["record_id"], "model": u["rec"]["model"],
               "target_lang": u["rec"]["target_lang"], "ok": True,
               "n_items": len(verdicts), "verdicts": verdicts,
               "criteria_text": criteria, "usage": usage, **u["meta"]}
        if keep_reasoning:
            row["reasoning"] = reasoning
        return row

    if a.limit:
        units = units[:a.limit]

    use_batch = (a.backend == "batch" or
                 (a.backend == "auto" and not a.limit and
                  judge_backend in common.BATCHABLE_BACKENDS and
                  len(units) > common.BATCH_THRESHOLD))
    if a.backend == "batch" and judge_backend not in common.BATCHABLE_BACKENDS:
        raise SystemExit(f"--backend batch requires a gemini or openai "
                         f"judge (got {a.judge}, backend={judge_backend})")

    if use_batch:
        if judge_backend == "gemini":
            req_config = {"temperature": 0, "thinking_level": judge_effort}
        else:  # openai — no temperature param for reasoning models
            req_config = {"reasoning_effort": judge_effort, "json": True}

        def build_request(u):
            prompt = common.build_prompt(u["rec"], u["checklist_override"],
                                         u["ablate"], u["abstain"])
            return common.BatchRequest(
                custom_id=u["key"], prompt=prompt, config=dict(req_config))

        def apply_response(u, text):
            try:
                return build_row(u, text)
            except Exception as e:  # noqa: BLE001
                return {"key": u["key"], "judge": a.judge, "test": a.test,
                        "condition": a.condition, "rep": a.rep, "ok": False,
                        "error": str(e)[:500], **u["meta"]}

        common.run_batch(units, out_path, build_request, apply_response,
                         model=judge_model, provider_type=judge_backend,
                         poll_interval=a.poll_interval,
                         timeout=a.batch_timeout)
        return

    # abstain condition must not use the structured schema (it forces bool met)
    caller = common.build_judge_caller(
        a.judge, structured=not a.condition.endswith("_abstain"))

    def work(u):
        prompt = common.build_prompt(u["rec"], u["checklist_override"],
                                     u["ablate"], u["abstain"])
        text, usage = common.call_with_retries(caller, prompt)
        return build_row(u, text, usage)

    common.run_condition(units, out_path, work, workers=a.workers)


if __name__ == "__main__":
    main()
