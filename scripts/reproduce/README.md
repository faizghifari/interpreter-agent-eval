# Reproducing the paper's experiments

These scripts rerun the experiments of *Evaluating Communicative Success in Machine-Translated Conversation*
from the released data: the scenarios and dialogues with their checklists. The release contains inputs only:
no system translations, judge verdicts or scores. Every number is produced again by the scripts below.

## Data

Download the release from Hugging Face, [`haznitrama/conversation-mt-eval-checklist`](https://huggingface.co/datasets/haznitrama/conversation-mt-eval-checklist), and pass its
directory as `--data`:

```bash
uv run python -c "from huggingface_hub import snapshot_download; \
  snapshot_download('haznitrama/conversation-mt-eval-checklist', repo_type='dataset', local_dir='data/release')"
```

The release layout:

```
<data>/single_turn/<src>_<tgt>.jsonl   6,000 scenarios, 12 directions x 500 (Arabic, Bengali, Indonesian, Korean)
<data>/multi_turn/conversations.jsonl  600 real six-turn OpenSubtitles dialogues, 50 per direction
<data>/subsets/prompt_ablation_difficult.json   the 1,116 difficult scenarios of the prompt ablation
<data>/subsets/judge_agreement_sample.json      (system, scenario) pairs of the cross-judge sample
<data>/subsets/adversarial_samples.json         the adversarial-test samples (Test 4 with its targeted item)
<data>/generator_inputs/selfpref_scenarios.jsonl  the checklist generator's input for the generator test
```

Single-turn records keep the field names the pipeline reads (`scripts/run_pipeline.py prepare --data` accepts the
files unchanged). Each scenario holds the source line, the reference line, the conversation context, both users'
context, and the checklist: mandatory cultural constraints plus layers L1 (semantic core), L2 (pragmatic
function) and L3 (cultural-social constraints). `verification_prompt` is the numbered checklist the judges see.
`reasons` (the difficulty features that fired) and `source_row` (worthiness, quality and alignment-risk scores)
record how each segment was selected. Multi-turn records hold six turns with their reference lines, a checklist
per turn, and a conversation-level checklist, each with its layer labels.

## Setup

```bash
uv sync
cp .env.example .env   # GEMINI_API_KEY (more keys: GEMINI_API_KEY_3, ...), OPENAI_API_KEY, OPENROUTER_API_KEY,
                       # LM_STUDIO_BASE_URL and LM_STUDIO_{ID,KR,AR,BN}_MODEL for the simulated recipients
```

| Component | Needed for | Requirement |
|---|---|---|
| Gemini, OpenAI, OpenRouter APIs | API interpreters, Gemini judge, LLM-based MT metrics | keys in `.env`; Gemini and OpenAI calls use the batch APIs |
| Local GPU | NLLB-200 3.3B, SeamlessM4T v2, Tiny Aya | one GPU, models load one at a time |
| Local GPU, 24 GB | Clef 27B judge (4-bit) | a separate environment (below); the model downloads from `Cloudflare/clef` |
| LM Studio | simulated recipients (single turn) | one model per target language: Indonesian `qwen-sea-lion-v4-8b-vl`, Korean `exaone-3.5-7.8b-instruct`, Arabic `c4ai-command-r7b-arabic-02-2025`, Bengali `tigerllm-9b-it` |
| `unbabel-comet` | CometKiwi, MQM-APE QE step | a separate environment (`uv pip install unbabel-comet`); accept the CometKiwi license on Hugging Face |

Clef 27B needs `transformers` >= 5.19 (Qwen3.5) and `bitsandbytes`, newer than the project pins, so it runs in its
own environment. `run_clef_judge.py` imports nothing from the project:

```bash
uv venv .venv-clef --python 3.11
uv pip install --python .venv-clef torch bitsandbytes "transformers>=5.19" accelerate safetensors huggingface_hub
```

## Paper results and commands

`DATA` is the release directory; `runs/` is any output directory. Each command is resumable.

| Paper result | Command |
|---|---|
| Single-turn pass rates, layers, target and source language effects, LID gating (Results; appendices on scoring and on language and LID diagnostics) | `run_single_turn.py --data DATA --run-dir runs/single_turn --clef-python .venv-clef/bin/python` (translate, respond, verify, Gemini judge, Clef judge, score) |
| Same tables from existing judged records | `score_single_turn.py --data DATA --judged runs/single_turn/judge_clef --out runs/single_turn/scores_clef` |
| Multi-turn turn and conversation level, gaps to single turn, history effect (Interactive Multi-Turn Evaluation; multi-turn appendix) | `run_multiturn.py run`; `judge-gemini --submit`, then `--collect`; `clef-input`, then `.venv-clef/bin/python run_clef_judge.py --states runs/multiturn/judge_clef/clef_input.jsonl --out runs/multiturn/judge_clef/clef_p.jsonl`, then `clef-collect`; finally `score --judge clef --single-turn-scores runs/single_turn/scores_clef/scenario_scores.csv` |
| MT-metric correlations and blind spots (Relationship to MT Metrics; metric-correlation appendix) | `run_mt_metrics.py cometkiwi`, `gemba`, `ape`, `qe`, `finalize`, `rate`, then `analyze --single-turn-scores runs/single_turn/scores_clef/scenario_scores.csv` |
| Prompt ablation, six briefs (Context and Structured Prompting; prompt-ablation appendix) | `run_prompt_ablation.py run --data DATA --run-dir runs/ablation`, then `score --baseline runs/single_turn/judge_clef --out runs/ablation/scores` |
| Clef vs LLM judges: AUROC, kappa, per-layer pass rates, family preference (Checklist and Judge Validation; judge appendix) | `run_judge_agreement.py run --judge gpt-5.4 --submit` / `--collect`, `run --judge deepseek-v4-pro`, then `score` (all with `--data DATA --single-turn-run runs/single_turn --out runs/judge_agreement`) |
| Checklist-generator (self-preference) test | `run_selfpref.py generate --submit` / `--collect`, `clef-input`, then `run_clef_judge.py --states ...` in the Clef environment, optionally `judge-gemini --condition gemini` and `--condition gpt`, then `score` |
| Adversarial judge tests 1, 2, 4 and the sensitivity figure | `adversarial/` (below) |

All scripts take `--help`. `run_single_turn.py --dry-run` prints every command without running it.

### Adversarial judge tests

Set `ADVERSARIAL_OUT=runs/adversarial` and `REPRO_DATA=DATA`, then from `scripts/reproduce/adversarial/`:

1. `prepare.py --single-turn-run runs/single_turn`: the paper's samples, with the main run's Gemini-judged records
2. `gen_perturbations.py` (Test 2: two paraphrases and one polarity inversion per checklist item) and
   `gen_violations.py` (Test 4: a minimal edit of the translation that violates the targeted item), both with
   Gemini 3.5 Flash. Each writes a spot-check CSV; review it before judging, as the paper did.
3. `run_judge.py --test t1|t2|t4 --condition ... --rep 1|2 --judge gemini|gpt-5.4|deepseek-v4-pro` (conditions in
   its `--help`), and for Clef: `clef.py input`, `run_clef_judge.py --states $ADVERSARIAL_OUT/clef_input.jsonl
   --out $ADVERSARIAL_OUT/clef_p.jsonl` in the Clef environment, `clef.py collect`
4. `analyze_test1.py`, `analyze_test2.py`, `analyze_test4.py --judge <judge>` for each judge

Checklist items get their layer from their position in the scenario's checklist. The paper's run assigned layers
by matching item text against the function taxonomy; this changes only the per-layer breakdown rows of Tests 1
and 2 (by up to about 1.5 points), not the test summaries or Test 4.

### Settings fixed by the scripts

- **Interpreters** (`common.SYSTEMS`): Gemini 3.1 Pro (thinking low), Gemini 3.1 Flash Lite, GPT-5.4 mini, Qwen3.5
  Flash, DeepSeek V4 Pro and Flash at minimal thinking or the closest setting each provider supports; Google
  Translate (web endpoint); NLLB-200 3.3B, SeamlessM4T v2 and Tiny Aya on a local GPU. The main brief is
  `cultural_context`.
- **Judges**: Clef 27B zero-shot, a criterion counts as met when P(true) >= 0.5 (the paper's main judge), and
  Gemini 3.1 Pro with thinking low.
- **Single-turn score**: the share of L1-L3 items met, after removing near-duplicate items within a scenario
  (LaBSE cosine >= 0.80). The judge also answers the mandatory-constraint items; they are not scored.
  The LID-gated score sets an output to 0 when its language check failed.
- **Multi-turn score**: the share of L1-L3 items met per turn (and per conversation); a turn the system did not
  translate scores 0.
- **Prompt ablation score**: the single-turn score above (deduplicated L1-L3 items), without the LID gate.
- **Bootstraps**: seeds and resample counts are the paper's (single turn 10,000 within direction; multi-turn
  2,000 over conversations within pair; ablation 10,000 and 2,000; MT metrics 1,000 pooled and 400 per system).

## How the scripts were checked

Each scorer was run on the paper's stored translations and verdicts and compared with the paper's numbers.

| Script | Check | Result |
|---|---|---|
| `score_single_turn.py` | all single-turn tables, both judges | Clef: every number identical. Gemini: identical except one never-judged Qwen3.5 Flash record, now counted as a language-check flag (flag rate 2.483% -> 2.500%; no pass rate changes) |
| `run_clef_judge.py` | Clef input text vs the paper's run (8,196 records); the capped retry inputs (27 single-turn, 5 scripted multi-turn) | prompt state identical for all, capped states identical; 74 records differ in criterion wording because the paper's run used the Gemini judge's echoed copies, while the script reads the scenario's checklist |
| `run_multiturn.py` | 21,000 judge prompts; all multi-turn numbers, both judges | prompts identical; every number identical |
| `run_prompt_ablation.py` | six-brief table, four-brief comparison, dedicated-MT row | same outputs and pairs as the paper's run; per-output scores equal the main results' canonical rate for every cultural-brief and dedicated-MT output |
| `run_mt_metrics.py` | prompts, GEMBA and MQM-APE scoring, CometKiwi on a sample, the correlation tables | identical; with rows sorted (the paper's run used an arbitrary row order) bootstrap CI endpoints move by at most 0.006 |
| `run_judge_agreement.py` | cross-judge agreement, per-layer pass rates, family preference | identical |
| `run_selfpref.py` | the generator test under Clef; generator prompt rendering | identical |
| `adversarial/` | tests 1, 2, 4 for all four judges; Clef inputs (788 units) | identical with the paper's layer assignment (see above); Clef inputs identical except where the paper's run used language checks that were later corrected |

The validation numbers are those on released scenarios only. The paper's original validation samples also held
scenarios that were later removed by the content-safety filter, and its numbers were recomputed without them.

The Clef 27B code path was smoke-tested with Clef-Flash (same model interface) on a 16 GB GPU; the 27B model
itself was not run on this machine.

LLM outputs are not deterministic, the preview models will be retired, and Google Translate output changes over
time, so a full rerun gives close but not identical numbers.

## Cost

Judging is the largest API cost. The paper's neutral-brief runs (6,412 single-turn outputs) cost $99.8 for the
Gemini 3.1 Pro judge at batch rates, about $0.016 per judged output, so the full single-turn grid (60,000 outputs)
is about $930 for that judge alone. Clef 27B runs locally. Translation and MT-metric costs are not estimated here.

## Not covered by these scripts

- Function-level results and the checklist-function construction.
- Dynamic multi-turn mode: conversations generated live by two simulated users through the interpreter. The
  pipeline supports it (`scripts/run_multiturn_pipeline.py converse`, then the same verify and judge stages), so
  it can be run on new scenarios; the paper's dynamic-mode numbers are not reproduced.
- Human calibration: the annotations are not released.
- Dataset construction from the raw OpenSubtitles corpus: `scripts/opensubs_pipeline.py` and
  `scripts/augment_opensubs_maps.py` hold the selection and checklist-generation code; the raw subtitle windows
  are released only for the generator-test scenarios.
