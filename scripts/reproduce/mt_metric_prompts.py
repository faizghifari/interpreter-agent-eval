"""Prompts of the LLM-based MT metrics compared in the paper (verbatim from the paper's run).

GEMBA-MQM (Kocmi & Federmann, 2023), MQM-APE (post-edit stage), and a RATE-style agentic evaluator
(Tian et al., 2026). Copied from research/mt_compare/{compute_gemba.py, compute_mqm_ape.py, compute_rate.py}.
"""

LANG_NAMES = {
    "arb": "Arabic", "ben": "Bengali", "ind": "Indonesian", "kor": "Korean",
    "eng": "English",
}

# --------------------------------------------------------------------------------------- GEMBA-MQM
# Severity weights (Kocmi & Federmann 2023). Score is clipped to [-25, 0].
SEVERITY_WEIGHTS = {"critical": -25, "major": -5, "minor": -1}

GEMBA_SYSTEM = (
    "You are an expert annotator of machine-translation quality using the MQM "
    "(Multidimensional Quality Metrics) error typology. You identify translation errors, "
    "classify each by category and severity, and you do NOT rewrite the translation."
)

GEMBA_TEMPLATE = """\
{src_lang} source:
```
{source}
```

{tgt_lang} translation:
```
{hypothesis}
```

Based on the source segment and the translation, identify ALL errors in the translation.
Use the MQM error categories (accuracy, fluency, terminology, style, locale-convention,
other) and classify the severity of each error as one of:
  - "critical": error that may carry health, safety, legal, or financial implications, or
    that inverts/breaks the core meaning.
  - "major": actual translation or grammar error that impacts meaning or usability.
  - "minor": stylistic/awkward but meaning is preserved.

If the translation is perfect, return an empty list.

Respond with ONLY a JSON object of this exact shape (no prose, no markdown fence):
{{"errors": [{{"category": "<mqm category>", "severity": "<critical|major|minor>", "span": "<the erroneous text>", "explanation": "<short>"}}]}}
"""

# ------------------------------------------------------------------------------------------ MQM-APE
APE_SYSTEM = (
    "You are an expert translator performing minimal, targeted post-editing. You fix only the "
    "specific errors you are told about, preserving everything else, and you output ONLY the "
    "corrected translation text."
)

APE_TEMPLATE = """\
{src_lang} source:
```
{source}
```

Current {tgt_lang} translation:
```
{hypothesis}
```

Identified errors to fix:
{errors}

Produce a corrected {tgt_lang} translation that fixes ONLY these errors while keeping the rest
faithful and natural. Output ONLY the corrected translation text, with no explanation.
"""

# --------------------------------------------------------------------------------------------- RATE
SQM_RUBRIC = """\
  0 = Severe Knowledge Failure / Nonsense: the translation contains severe errors or
      omissions in understanding and translating the knowledge in the source text.
  1 = Partial Severe Error: the translation contains severe errors or omissions in PARTS
      of the knowledge understanding and translation.
  2 = Comprehensible but Biased/Literal: understanding and translation have deviations
      (bias) or rely on literal translation, but the content remains generally
      understandable.
  3 = Accurate but Unfluent: understanding and translation are entirely correct
      (including slang/idioms), but the translation is not fluent or has minor
      grammatical/register errors.
  4 = Excellent / Culturally Adaptive: understanding and translation are entirely
      correct, AND the expression is fluent and authentic."""

EVAL_SYSTEM = (
    "You are the Evaluation Agent in a translation-quality assessment pipeline. You "
    "assess a single translation's accuracy AND fluency using a 0-4 SQM rubric, and you "
    "are especially attentive to slang, idioms, humor, wordplay, and cultural or "
    "historical references that a literal translation would miss. You do NOT rewrite the "
    "translation, and you flag anything you are not fully confident about as a knowledge "
    "gap rather than guessing."
)

EVAL_TEMPLATE = """\
{src_lang} source:
```
{source}
```

{tgt_lang} translation:
```
{hypothesis}
```
{context_block}
Rate the translation on this 0-4 scale:
{rubric}

Respond with ONLY a JSON object (no prose, no markdown fence):
{{"score": <0-4 integer>, "confidence": "<low|medium|high>", "error_spans": ["<short phrase>", ...], "knowledge_gaps": ["<short description of a specific slang/idiom/reference/entity you are NOT confident about>", ...]}}
"""

CORE_SYSTEM = (
    "You are the Core Agent orchestrating a reflective translation-quality evaluation "
    "loop. You do not score translations yourself. Given the evidence gathered so far, "
    "you decide the single next best action."
)

CORE_TEMPLATE = """\
Evidence gathered so far (round {round_num} of {max_rounds}):
{evidence}

Choose exactly one next action:
  - "search": invoke the Search Agent to resolve a specific, still-UNRESOLVED knowledge
    gap (slang, idiom, cultural/historical reference, ambiguous entity) flagged by the
    Evaluation Agent. Only choose this if such a gap exists and has not already been
    searched.
  - "compare": invoke the Comparison Agent to calibrate the tentative score against
    anchor translations of the same source with known scores. Choose this if your
    confidence in the tentative score is not "high", and comparison has not already been
    used in this evaluation.
  - "finalize": stop and accept the current tentative score as final. Choose this once
    you are confident in the score, or once search/compare are not applicable or have
    already been used.

Respond with ONLY a JSON object (no prose, no markdown fence):
{{"action": "<search|compare|finalize>", "reason": "<one short sentence>"}}
"""

SEARCH_SYSTEM = (
    "You are the Search Agent. You have live web search available. Resolve the specific "
    "knowledge gap you are given -- a piece of slang, an idiom, a cultural or historical "
    "reference, or an ambiguous entity in the source text -- using the internet, then "
    "report a short, factual summary. Do not evaluate or comment on translation quality."
)

SEARCH_TEMPLATE = """\
{src_lang} source sentence (for context only):
```
{source}
```

Knowledge gap to resolve: {query}

Search the web and report a short (2-4 sentence) factual summary explaining this term,
reference, or idiom, and its most likely intended meaning in this context.
"""

COMPARE_SYSTEM = (
    "You are the Comparison Agent. You calibrate a tentative translation-quality score "
    "by comparing a candidate translation against an anchor translation of the SAME "
    "source sentence whose quality score is already known. You judge the candidate's "
    "quality relative to the anchor only -- you do not assign an absolute score."
)

COMPARE_TEMPLATE = """\
{src_lang} source:
```
{source}
```

Anchor translation (known quality score: {anchor_score}/4):
```
{anchor_text}
```

Candidate translation (tentative score: {tentative_score}/4):
```
{candidate_text}
```

Judge the candidate against the anchor TWICE, independently, as if seeing them presented
in a different order each time (to avoid position bias). For each judgment, decide
whether the CANDIDATE is "win" (candidate is better), "tie" (equal quality), or "lose"
(candidate is worse) relative to the anchor.

Respond with ONLY a JSON object (no prose, no markdown fence):
{{"verdict_1": "<win|tie|lose>", "verdict_2": "<win|tie|lose>", "reason": "<one short sentence>"}}
"""
