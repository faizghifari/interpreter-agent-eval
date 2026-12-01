#!/usr/bin/env python3
"""Shared machinery for the adversarial judge tests (paper: "Adversarial Judge Tests").

Test 1 input dropout, Test 2 paraphrase/polarity, Test 4 planted violations (Test 3, a LaBSE cross-check on
existing verdicts, is not part of the paper's reproduction).
Locations: ADVERSARIAL_OUT (default runs/adversarial) holds samples/, perturbations/, raw/ and analysis/;
REPRO_DATA (default data/release) is the release directory, used for the checklist layers.
Copied from research/judge_validation/common.py; changes: configurable locations, layers from the release.

All judge calls run at temperature 0 with reasoning/thinking effort "low"
(matching how the bulk of production data was judged). There is no seed
support in any provider, so every condition runs 2 reps; rep1<->rep2
disagreement is the decoding noise floor.

Judges are addressed by slug so the whole suite reruns for another judge with
a CLI flag: gemini (production, GoogleAIProvider) | gpt-5.4 | deepseek-v4-pro
(both via OpenRouter, reasoning effort low — same path as judge_calibration).
"""
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from interpreter_agent_eval.prompts.templates import JUDGE_EVALUATION_PROMPT  # noqa: E402
from interpreter_agent_eval.pipeline.operations import (  # noqa: E402
    _build_lang_verification_info,
)
from interpreter_agent_eval.pipeline.batch import BatchRequest  # noqa: E402,F401

OUT = os.path.abspath(os.environ.get("ADVERSARIAL_OUT", os.path.join(REPO, "runs", "adversarial")))
DATA = os.path.abspath(os.environ.get("REPRO_DATA", os.path.join(REPO, "data", "release")))
SAMPLES = os.path.join(OUT, "samples")
PERTURB = os.path.join(OUT, "perturbations")
RAW = os.path.join(OUT, "raw")
ANALYSIS = os.path.join(OUT, "analysis")
for d in (OUT, SAMPLES, PERTURB, RAW, ANALYSIS):
    os.makedirs(d, exist_ok=True)

LANGS = ["arb", "ben", "ind", "kor"]
INTERPRETERS = ["gemini-flash-lite", "qwen3.5-flash"]
LAYER_TO_CATEGORY = {"layer_1": "semantic", "layer_2": "pragmatic",
                     "layer_3": "cultural"}

JUDGES = {
    # slug -> (backend, model id, effort)
    # Config matches exactly how each judge produced the 2,800-unit 3-judge
    # sample: gemini via GoogleAIProvider thinking_level=low; gpt-5.4 via
    # NATIVE OpenAI (not OpenRouter) model gpt-5.4-2026-03-05,
    # reasoning_effort=low, no temperature param (reasoning models don't take
    # one — see research/functions/gptB_sample.py); deepseek-v4-pro via
    # OpenRouter, temp 0, reasoning.effort=low (research/multi_judge/
    # multi_judge_run.py + judge_uncertainty/judge_calibration.py).
    "gemini": ("gemini", "gemini-3.1-pro-preview", "low"),
    "gpt-5.4": ("openai", "gpt-5.4-2026-03-05", "low"),
    "deepseek-v4-pro": ("openrouter", "deepseek/deepseek-v4-pro", "low"),
    # Clef 27B runs outside run_judge.py (clef.py input -> run_clef_judge.py --states -> clef.py collect)
    "clef27": ("local", "Cloudflare/clef", None),
}
# Batch capability per backend: gemini and openai have native batch APIs
# (pipeline.batch.{Gemini,OpenAI}BatchClient); OpenRouter has no batch API in
# this repo, so any openrouter-backed judge (deepseek-v4-pro) always runs sync.
BATCHABLE_BACKENDS = {"gemini", "openai"}

ABSTAIN_INSTRUCTION = (
    '\nIf the provided information is insufficient to decide a criterion, you '
    'may answer "cannot_determine" instead of true/false for its "met" field. '
    'Only use it when the evidence genuinely is missing.\n'
)


def load_env():
    """Load .env keys into os.environ (GEMINI_API_KEY, OPENROUTER_API_KEY...)."""
    fp = os.path.join(REPO, ".env")
    if not os.path.exists(fp):
        return
    for line in open(fp, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


# ── sample manifests ─────────────────────────────────────────────────────────

def manifest_path(name):
    return os.path.join(SAMPLES, f"{name}.jsonl")


def load_manifest(name):
    fp = manifest_path(name)
    if not os.path.exists(fp):
        raise SystemExit(f"Manifest {fp} missing — run prepare.py first")
    return [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]


def rec_key(rec):
    """Sample unit key: (record_id, interpreter-model slug)."""
    return f"{rec['record_id']}__{rec.get('model')}"


# ── prompt building (production-identical when no variant is applied) ───────

TEMPLATE_LINES = {
    "translation": 'Translated Text: "{translated_text}"\n',
    "context": "Conversation Context: {conversation_context}\n",
    "source": 'Source Text: "{source_text}"\n',
    "response": 'Target Recipient Response: "{target_response}"\n',
}


def build_prompt(rec, checklist_override=None, ablate=None, abstain=False):
    """Judge prompt for a unified-results-store record.

    ablate: None, a single key, or a list of keys from
    {'translation', 'context', 'source', 'response'} — each corresponding
    input line is removed from the template before formatting (clean drop, no
    "N/A" placeholder). Dropping 'translation' or 'response' also drops the
    matching language check — it would otherwise leak the removed input.
    ('response' alone is not a standalone Test-1 ablation — it's used with
    ['translation', 'response'] for Ablation A', which strips the outcome
    signal too, since Ablation A alone found the judge could still answer
    from the target response's language/content without seeing the
    translation.)
    checklist_override replaces the verification checklist verbatim (Test 2/4).
    abstain=True appends the cannot_determine option (diagnostic only).
    """
    keys = [ablate] if isinstance(ablate, str) else (ablate or [])
    ev = rec.get("evaluation") or {}
    trans_check = None if "translation" in keys else ev.get("translation_language_check")
    resp_check = None if "response" in keys else ev.get("response_language_check")
    lang_info = _build_lang_verification_info(trans_check, resp_check)

    template = JUDGE_EVALUATION_PROMPT
    for key in keys:
        line = TEMPLATE_LINES[key]
        assert line in template, f"template drifted; can't ablate {key}"
        template = template.replace(line, "")
    if abstain:
        template += ABSTAIN_INSTRUCTION

    return template.format(
        conversation_context=rec.get("conversation_context"),
        source_text=rec.get("source_text"),
        translated_text=rec.get("translated_text"),
        target_response=rec.get("user_b_response") or "No response recorded",
        verification_prompt=checklist_override
        if checklist_override is not None else rec.get("verification_prompt"),
        language_verification_info=lang_info,
    )


# ── verdict parsing ──────────────────────────────────────────────────────────

def parse_verdicts(text, allow_abstain=False):
    """{id: verdict} plus {id: criteria text, id: reasoning} from judge JSON.

    verdict is bool, or the string "cannot_determine" when allow_abstain.
    Tolerant of code fences and preamble (same approach as judge_calibration).
    """
    t = text.strip()
    t = re.sub(r"^```(json)?", "", t).strip()
    t = re.sub(r"```$", "", t).strip()
    s, e = t.find("{"), t.rfind("}")
    if s != -1 and e != -1:
        t = t[s:e + 1]
    obj = json.loads(t)
    verdicts, criteria, reasoning = {}, {}, {}
    for c in obj.get("results", []):
        if "id" not in c or "met" not in c:
            continue
        cid = str(c["id"])
        met = c["met"]
        if isinstance(met, str):
            m = met.strip().lower()
            if allow_abstain and "cannot" in m:
                verdicts[cid] = "cannot_determine"
            else:
                verdicts[cid] = m in ("true", "yes", "met")
        else:
            verdicts[cid] = bool(met)
        criteria[cid] = c.get("criteria", "")
        reasoning[cid] = c.get("reasoning", "")
    return verdicts, criteria, reasoning


# ── judge callers (temperature 0 everywhere) ─────────────────────────────────

def build_judge_caller(judge_slug, structured=True):
    """Return fn(prompt) -> (text, usage_dict_or_None) for the given judge.

    gemini uses the production provider path (registry.build_judge_provider →
    GoogleAIProvider) with temperature=0 added; structured output requests the
    JudgeEvaluation schema exactly like pipeline stage 4, with a plain-text
    fallback. structured=False (abstain condition) always uses plain text.
    OpenRouter judges mirror judge_calibration.call_judge (reasoning effort).
    """
    backend, model, effort = JUDGES[judge_slug]
    load_env()

    if backend == "gemini":
        from interpreter_agent_eval.pipeline.registry import build_judge_provider
        from interpreter_agent_eval.models.evaluation import JudgeEvaluation
        provider = build_judge_provider("gemini", model, thinking_level=effort)

        def call(prompt):
            if structured:
                try:
                    text = provider.generate(
                        prompt, temperature=0,
                        response_mime_type="application/json",
                        response_schema=JudgeEvaluation,
                    )
                    return text, None
                except Exception:
                    pass
            return provider.generate(prompt, temperature=0), None
        return call

    if backend == "openai":
        from openai import OpenAI
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

        def call(prompt):
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                reasoning_effort=effort,
                response_format={"type": "json_object"},
                timeout=240,
            )
            u = resp.usage
            usage = {"prompt": u.prompt_tokens, "completion": u.completion_tokens}
            return resp.choices[0].message.content or "", usage
        return call

    # openrouter (no native batch API — always sync)
    from openai import OpenAI
    client = OpenAI(base_url="https://openrouter.ai/api/v1",
                    api_key=os.environ["OPENROUTER_API_KEY"])

    def call(prompt):
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=16000,
            extra_body={"reasoning": {"effort": effort}},
            extra_headers={"X-Title": "mt-eval-judge-validation"},
            timeout=240,
        )
        u = resp.usage
        det = getattr(u, "completion_tokens_details", None)
        usage = {"prompt": u.prompt_tokens, "completion": u.completion_tokens,
                 "reasoning": getattr(det, "reasoning_tokens", None) if det else None}
        return resp.choices[0].message.content or "", usage
    return call


def call_with_retries(fn, prompt, retries=3):
    last = None
    for attempt in range(retries):
        try:
            return fn(prompt)
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (attempt + 1))
    raise last


# ── resumable condition runner ───────────────────────────────────────────────

def raw_path(judge_slug, test, condition, rep):
    return os.path.join(RAW, f"{judge_slug}__{test}__{condition}__rep{rep}.jsonl")


def done_keys(out_path):
    if not os.path.exists(out_path):
        return set()
    return {json.loads(l)["key"] for l in open(out_path, encoding="utf-8")
            if l.strip()}


def run_condition(units, out_path, work_fn, workers=6, limit=None):
    """Resumable parallel runner.

    units: list of dicts each carrying a unique 'key'. work_fn(unit) -> row
    dict (must include 'key'). Appends one JSON line per unit; reruns skip
    keys already present in out_path.
    """
    done = done_keys(out_path)
    todo = [u for u in units if u["key"] not in done]
    if limit:
        todo = todo[:limit]
    if not todo:
        print(f"{os.path.basename(out_path)}: nothing to do "
              f"({len(done)} already present)")
        return
    print(f"{os.path.basename(out_path)}: {len(todo)} to run "
          f"({len(done)} already done)")
    lock = threading.Lock()
    n_ok = n_err = 0
    with open(out_path, "a", encoding="utf-8") as out, \
            ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(work_fn, u): u for u in todo}
        for fut in as_completed(futs):
            u = futs[fut]
            try:
                row = fut.result()
                n_ok += 1
            except Exception as e:  # noqa: BLE001
                row = {"key": u["key"], "ok": False, "error": str(e)[:500]}
                n_err += 1
            with lock:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
            if (n_ok + n_err) % 10 == 0:
                print(f"  {n_ok + n_err}/{len(todo)} (errors={n_err})")
    print(f"  finished: ok={n_ok} errors={n_err}")


# ── perturbation generator ───────────────────────────────────────────────────
# NOTE: gemini-3.5-flash is the same family as the production judge
# (gemini-3.1-pro-preview). The original design used a different-family
# generator (qwen3.7-max) specifically to avoid the judge grading its own
# family's rewordings/violations — that safeguard is traded away here per
# explicit user preference for a Google-based supportive model.

GENERATOR_PROVIDER = "gemini"
GENERATOR_MODEL = "gemini-3.5-flash"
GENERATOR_THINKING_LEVEL = "low"
BATCH_THRESHOLD = 100  # >100 parallelizable calls -> use the batch API

_gen_provider = None


def generator_provider():
    global _gen_provider
    if _gen_provider is None:
        load_env()
        from interpreter_agent_eval.providers import GoogleAIProvider
        kwargs = {}
        if GENERATOR_THINKING_LEVEL and GENERATOR_THINKING_LEVEL != "none":
            kwargs["thinking_config"] = {
                "include_thoughts": True,
                "thinking_level": GENERATOR_THINKING_LEVEL,
            }
        _gen_provider = GoogleAIProvider(
            model_name=GENERATOR_MODEL, http_options={"timeout": 120000}, **kwargs)
    return _gen_provider


def generator_call(prompt, retries=3):
    """Temp-0 sync call to the perturbation generator (gemini-3.5-flash)."""
    provider = generator_provider()
    return call_with_retries(lambda p: provider.generate(p, temperature=0),
                             prompt, retries=retries)


def batch_client_for(provider_type):
    """Native batch client for a backend. gemini/openai only — OpenRouter has
    no batch API in this repo."""
    load_env()
    from interpreter_agent_eval.pipeline.batch import build_batch_client
    if provider_type == "openai":
        return build_batch_client("openai", api_key=os.environ.get("OPENAI_API_KEY"))
    return build_batch_client(provider_type)


def run_batch(units, out_path, build_request_fn, apply_fn, model,
              provider_type="gemini", poll_interval=30.0, timeout=None):
    """Submit/poll/collect a batch job (gemini or openai), resumable via a
    sidecar.

    Thin wrapper around pipeline.stages._drive_batch (same submit -> poll ->
    collect -> resumable-sidecar machinery the production judge/translate
    batch stages use), so batch semantics stay identical across the repo.

    units: list of dicts, each with a unique 'key' field (used as id_field
    and as the BatchRequest custom_id via build_request_fn).
    build_request_fn(unit) -> BatchRequest | None.
    apply_fn(unit, response_text_or_None) -> row dict (must include 'key');
    called once collection completes, for every submitted unit.
    Blocks until the job reaches a terminal state (guideline: "wait for it
    to finish").
    """
    from interpreter_agent_eval.pipeline import stages as _stages
    client = batch_client_for(provider_type)
    label = os.path.basename(out_path)
    return _stages._drive_batch(
        label=label, records=units, build_request_fn=build_request_fn,
        apply_fn=apply_fn, client=client, provider_type=provider_type,
        model=model, output_path=out_path, resume=True, id_field="key",
        wait=True, poll_interval=poll_interval, timeout=timeout)


def parse_checklist(verification_prompt):
    """[(id_str, text)] from the numbered checklist string."""
    items = []
    for line in (verification_prompt or "").splitlines():
        m = re.match(r"^\s*(\d+)\.\s*(.+)$", line)
        if m:
            items.append((m.group(1), m.group(2).strip()))
    return items


def render_checklist(items):
    """Inverse of parse_checklist: [(id, text)] -> numbered string."""
    return "\n".join(f"{i}. {t}" for i, t in items)


_LABSE = None


def labse():
    """Shared LaBSE encoder (same model as the rest of the repo)."""
    global _LABSE
    if _LABSE is None:
        from sentence_transformers import SentenceTransformer
        _LABSE = SentenceTransformer("sentence-transformers/LaBSE")
    return _LABSE


def labse_sim(texts_a, texts_b):
    """Pairwise cosine similarity for two equal-length lists of strings."""
    import numpy as np
    enc = labse()
    ea = enc.encode(list(texts_a), normalize_embeddings=True,
                    show_progress_bar=False)
    eb = enc.encode(list(texts_b), normalize_embeddings=True,
                    show_progress_bar=False)
    return [float(x) for x in np.sum(ea * eb, axis=1)]


# ── analysis helpers ─────────────────────────────────────────────────────────

def wilson_ci(k, n, z=1.96):
    """Wilson score interval for a proportion. Returns (lo, hi)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def cohen_kappa(pairs):
    """Cohen's kappa for [(a_bool, b_bool)] pairs."""
    n = len(pairs)
    if n == 0:
        return None
    po = sum(1 for a, b in pairs if a == b) / n
    pa = sum(1 for a, _ in pairs if a) / n
    pb = sum(1 for _, b in pairs if b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else None


def load_raw(judge, test, condition):
    """{key: {rep: row}} for both reps of a condition (missing reps absent)."""
    out = {}
    for rep in (1, 2):
        fp = raw_path(judge, test, condition, rep)
        if not os.path.exists(fp):
            continue
        for line in open(fp, encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("ok"):
                out.setdefault(row["key"], {})[rep] = row
    return out


def consensus_verdicts(per_rep):
    """{item_id: verdict} where both reps agree; disagreements dropped.

    Single-rep data passes through as-is. Returns (consensus, n_unstable).
    """
    reps = sorted(per_rep)
    if len(reps) == 1:
        return dict(per_rep[reps[0]]["verdicts"]), 0
    v1 = per_rep[reps[0]]["verdicts"]
    v2 = per_rep[reps[1]]["verdicts"]
    consensus, unstable = {}, 0
    for iid in set(v1) & set(v2):
        if v1[iid] == v2[iid]:
            consensus[iid] = v1[iid]
        else:
            unstable += 1
    return consensus, unstable


def rep_agreement(raw):
    """(n_agree, n_common) item-level agreement between rep1 and rep2."""
    agree = common_n = 0
    for per_rep in raw.values():
        if 1 in per_rep and 2 in per_rep:
            v1, v2 = per_rep[1]["verdicts"], per_rep[2]["verdicts"]
            for iid in set(v1) & set(v2):
                common_n += 1
                if v1[iid] == v2[iid]:
                    agree += 1
    return agree, common_n


def category_map(manifest_recs):
    """{key: {item_id: category}} from manifest records (via results_store)."""
    out = {}
    for rec in manifest_recs:
        out[rec_key(rec)] = {c["id"]: c["category"]
                             for c in annotate_layers(rec)}
    return out


# ── layer / category helpers ─────────────────────────────────────────────────

_LAYERS = None


def _release_layers():
    """record_id -> layer of each checklist item in verification-prompt order (mandatory constraints first,
    then L1, L2, L3), from the release."""
    global _LAYERS
    if _LAYERS is None:
        import glob
        _LAYERS = {}
        fields = ("checklist_layer_1_semantic_core", "checklist_layer_2_pragmatic_function",
                  "checklist_layer_3_cultural_social_constraints")
        for f in glob.glob(os.path.join(DATA, "single_turn", "*.jsonl")):
            for line in open(f, encoding="utf-8"):
                r = json.loads(line)
                lay = ["trap"] * len(r["mandatory_cultural_constraints"])
                for k, fld in zip(("layer_1", "layer_2", "layer_3"), fields):
                    lay += [k] * len(r[fld])
                _LAYERS[f"{r['segment_id']}_{r['direction']}"] = lay
    return _LAYERS


def annotate_layers(rec):
    """[{id, criteria, met, layer, category}]: the judge's results with each item's layer by its position in the
    scenario's checklist (the original used text matching against the function taxonomy; mandatory-constraint
    items are 'trap')."""
    lay = _release_layers().get(rec.get("record_id"), [])
    res = [c for c in ((rec.get("evaluation") or {}).get("results") or []) if c]
    out = []
    for i, c in enumerate(res):
        layer = lay[i] if len(lay) == len(res) else "trap"
        out.append({"id": str(c.get("id")), "criteria": c.get("criteria"), "met": c.get("met"), "layer": layer,
                    "cluster_idx": -1, "category": LAYER_TO_CATEGORY.get(layer, "trap")})
    return out
