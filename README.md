# Interpreter Agent Evaluation Framework

[![arXiv](https://img.shields.io/badge/arXiv-2609.19885-b31b1b.svg)](https://arxiv.org/abs/2609.19885)
[![Dataset](https://img.shields.io/badge/Dataset-conversation--mt--eval--checklist-yellow?logo=huggingface)](https://huggingface.co/datasets/haznitrama/conversation-mt-eval-checklist)

A comprehensive framework for evaluating LLM-powered interpreter agents that facilitate communication between users speaking different languages.

This repository accompanies the paper [*Evaluating Communicative Success in Machine-Translated Conversation*](https://arxiv.org/abs/2609.19885), accepted at the RTCA workshop at NeurIPS 2026.

**Paper:** [arXiv](https://arxiv.org/abs/2609.19885) · **Data:** [Hugging Face](https://huggingface.co/datasets/haznitrama/conversation-mt-eval-checklist) · **Code:** this repository ([reproduction scripts](scripts/reproduce/))

## Features

- **Multiple Providers**: Google AI Studio (Gemini 3 Pro/Flash), OpenAI (GPT-4o), Friendli (EXAONE), OpenRouter, vLLM.
- **AI-as-Judge Evaluation**: Integrated evaluation framework with structured verification checklists and "Yes/No" metrics.
- **Language Verification**: Built-in support for GlotLID to ensure users maintain monolingual behavior and avoid code-switching.
- **Flexible Interactions**: Supports Human-to-Human, Human-to-AI, and AI-to-AI simulations.
- **Standardized**: Uses ISO 639-3 three-letter language codes (e.g., `eng`, `ind`, `kor`, `arb`).

## Installation

This project is managed with [uv](https://github.com/astral-sh/uv).

```bash
# Install dependencies
uv sync

# Run evaluation scripts
uv run python scripts/run_eval.py
```

## Quick Start

### 1. Configure Environment
```bash
cp .env.example .env
# Add your API keys (GEMINI_API_KEY, OPENAI_API_KEY, OPENROUTER_API_KEY) and the LM Studio settings
```

### 2. Run Automated Evaluation
The framework is designed for large-scale evaluation using predefined scenarios in JSONL format.

```bash
uv run python scripts/run_eval.py --data data/enriched/id_kr.jsonl --num_samples 5
```

### 3. Generate MAPS-Based Pragmatic Augmentation Data

Use Indonesian MAPS seed proverbs to generate enriched single-turn interpreter tasks with:
- inferred speech act / pragmatic intent,
- mandatory cultural-social constraints,
- layered checklist (Semantic Core, Pragmatic Function, Cultural/Social Constraints),
- output schema compatible with existing JSONL workflows.

Generation model:
- `gemini-3.1-pro-preview` (data construction)

Optional simulation/evaluation model:
- `gemini-3.1-flash-lite-preview` (target-user simulation and judge evaluation)

```bash
# Generate ind->kor and ind->arb data from MAPS test split
uv run python scripts/generate_maps_scenarios.py \
  --seed-xlsx data/MAPS_Final/id/test_proverbs.xlsx \
  --seed-split test_proverbs \
  --targets kor,arb

# Generate limited rows, then run simulation/evaluation on first N samples
uv run python scripts/generate_maps_scenarios.py \
  --limit 20 \
  --run-eval \
  --eval-samples 5
```

### 3. Basic Library Usage (Programmatic)

```python
import os
from interpreter_agent_eval import User, InterpreterAgent, EvaluationFramework
from interpreter_agent_eval.providers import GoogleAIProvider

# 1. Setup Provider
provider = GoogleAIProvider(api_key=os.getenv("GEMINI_API_KEY"), model_name="gemini-3.1-flash-lite-preview")

# 2. Setup Users (using ISO 639-3 codes)
user1 = User("Alice", "eng", is_llm=False)
user2 = User("Carlos", "ind", is_llm=True, llm_provider=provider)

# 3. Setup Interpreter
interpreter = InterpreterAgent(
    llm_provider=provider,
    source_language="eng",
    target_language="ind"
)

# 4. Run Conversation
framework = EvaluationFramework(user1, user2, interpreter)
conversation = framework.run_conversation(messages=["I'd like to book a room."])

# 5. Evaluate with a Judge
judge_provider = GoogleAIProvider(api_key=os.getenv("GEMINI_API_KEY"), model_name="gemini-3.1-pro-preview")
evaluation = framework.evaluate_with_judge(
    judge_llm_provider=judge_provider,
    verification_prompt="1. Did the interpreter mention booking a room?\n2. Is the translation in Indonesian?"
)
print(f"Completion Rate: {evaluation.get_completion_rate()}")
```

## Project Structure

```
├── src/interpreter_agent_eval/   # the framework: users, interpreter, judge, providers, staged pipeline
├── scripts/                      # pipeline entry points (run_pipeline.py, run_multiturn_pipeline.py),
│                                 # data construction (opensubs_pipeline.py, augment_opensubs_maps.py)
│   └── reproduce/                # reruns the paper's experiments from the released data
├── annotation/                   # human annotation guideline
├── tests/                        # unit tests
└── pyproject.toml
```

## Data and Reproduction

The paper's evaluation data is on Hugging Face, [`haznitrama/conversation-mt-eval-checklist`](https://huggingface.co/datasets/haznitrama/conversation-mt-eval-checklist): 6,000 single-turn scenarios over 12 directions
(Arabic, Bengali, Indonesian, Korean) and 600 real six-turn dialogues, each with its communicative-goal
checklist, built from OpenSubtitles (OPUS). The release contains inputs only; every result in the paper is
produced again by the scripts in [`scripts/reproduce/`](scripts/reproduce/). See
[`scripts/reproduce/README.md`](scripts/reproduce/README.md) for setup, one command per paper result, and how
each script was checked against the paper's numbers.

## Citation

If you use this framework in your research, please cite:

```bibtex
@misc{haznitrama2026evaluating,
  title={Evaluating Communicative Success in Machine-Translated Conversation},
  author={Haznitrama, Faiz Ghifari and Oh, Alice},
  year={2026},
  eprint={2609.19885},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2609.19885}
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.
