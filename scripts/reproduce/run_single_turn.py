"""Run the single-turn experiment end to end from the released scenarios.

Stages (each resumable; re-running skips finished records):
  translate  the interpreter system translates each scenario    scripts/run_pipeline.py translate
  respond    the simulated recipient (local LM Studio model for the target language) replies
  verify     GlotLID checks that translation and reply are in the target language
  judge      Gemini 3.1 Pro judge (thinking low, batch API)       -> <run>/judge_gemini/<system>.jsonl
  clef       Clef 27B judge (local GPU, scripts/reproduce/run_clef_judge.py) -> <run>/judge_clef/<system>.jsonl
  score      scripts/reproduce/score_single_turn.py for each judge -> <run>/scores_{gemini,clef}/

Systems and settings are the paper's (common.SYSTEMS): API LLMs at minimal thinking or the closest supported
setting, NLLB-200 3.3B / SeamlessM4T v2 / Tiny Aya on a local GPU, Google Translate through its web endpoint.
The simulated recipients are served by LM Studio (LM_STUDIO_BASE_URL, LM_STUDIO_{ID,KR,AR,BN}_MODEL; see
.env.example). API keys come from .env (GEMINI_API_KEY, OPENAI_API_KEY, OPENROUTER_API_KEY).

Examples
  # everything for all ten systems (long: API batches, local GPU models, LM Studio replies)
  uv run python scripts/reproduce/run_single_turn.py --data DATA --run-dir runs/single_turn
  # one system, translation only; print the commands without running them
  uv run python scripts/reproduce/run_single_turn.py --data DATA --run-dir runs/single_turn \
      --systems gemini-flash-lite --stages translate --dry-run
  # the prompt ablation uses the same driver on a subset with another brief (see run_prompt_ablation.py)
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (GEMINI_JUDGE_MODEL, GEMINI_JUDGE_THINKING, LANGS, MODEL_ORDER, REPO, SYSTEMS,  # noqa: E402
                    load_subset, read_jsonl, record_id, single_turn_files, write_jsonl)

PY = [sys.executable]
PIPE = str(REPO / "scripts" / "run_pipeline.py")
HERE = Path(__file__).resolve().parent
STAGES = ("translate", "respond", "verify", "judge", "clef", "score")


class Runner:
    def __init__(self, dry_run: bool):
        self.dry_run = dry_run

    def __call__(self, cmd, log: Path | None = None):
        print("$ " + " ".join(shlex.quote(str(c)) for c in cmd) + (f"  > {log}" if log else ""), flush=True)
        if self.dry_run:
            return
        if log:
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, "a", encoding="utf-8") as fh:
                rc = subprocess.run([str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT).returncode
        else:
            rc = subprocess.run([str(c) for c in cmd]).returncode
        if rc != 0:
            raise SystemExit(f"command failed (exit {rc}){f'; see {log}' if log else ''}")


def prepare(data: str, run: Path, subset: str | None, run_cmd: Runner) -> Path:
    """00_units.jsonl for the run (all scenarios, or a subset)."""
    units = run / "00_units.jsonl"
    files = [str(p) for p in single_turn_files(data)]
    if subset:
        keep = set(load_subset(data, subset))
        rows = [r for f in files for r in read_jsonl(f) if record_id(r) in keep]
        missing = keep - {record_id(r) for r in rows}
        if missing:
            raise SystemExit(f"subset {subset}: {len(missing)} ids not in the data")
        sub_file = run / f"data_{subset}.jsonl"
        if not run_cmd.dry_run:
            write_jsonl(sub_file, rows)
        files = [str(sub_file)]
    if not units.exists():
        run_cmd(PY + [PIPE, "prepare", "--data", *files, "--output", units])
    return units


def translate(system: str, units: Path, run: Path, condition: str, run_cmd: Runner, key_env: str | None):
    provider, model, thinking, extra = SYSTEMS[system]
    cmd = PY + [PIPE, "translate", "--input", units, "--output", run / "translate" / f"{system}.jsonl",
                "--provider", provider, "--model", model, "--thinking-level", thinking, "--condition", condition, *extra]
    if key_env and provider == "gemini":
        cmd += ["--api-key-env", key_env]
    run_cmd(cmd, run / "logs" / f"translate.{system}.log")


def respond(system: str, run: Path, concurrency: int, run_cmd: Runner):
    """One respond run per target language (one LM Studio model each), then merged in translation order."""
    src = run / "translate" / f"{system}.jsonl"
    parts = []
    for lang in LANGS:
        part_in = run / "respond" / f"{system}.in_{lang}.jsonl"
        part_out = run / "respond" / f"{system}.out_{lang}.jsonl"
        if not run_cmd.dry_run:
            rows = [r for r in read_jsonl(src) if r.get("target_lang") == lang]
            if not rows:
                continue
            write_jsonl(part_in, rows)
        run_cmd(PY + [PIPE, "respond", "--input", part_in, "--output", part_out, "--concurrency", str(concurrency)],
                run / "logs" / f"respond.{system}.{lang}.log")
        parts.append(part_out)
    if not run_cmd.dry_run:
        by_id = {r["record_id"]: r for p in parts if p.exists() for r in read_jsonl(p)}
        order = [r["record_id"] for r in read_jsonl(src)]
        write_jsonl(run / "respond" / f"{system}.jsonl", [by_id[i] for i in order if i in by_id])


def verify(system: str, run: Path, run_cmd: Runner):
    run_cmd(PY + [PIPE, "verify", "--input", run / "respond" / f"{system}.jsonl",
                  "--output", run / "verify" / f"{system}.jsonl"], run / "logs" / f"verify.{system}.log")


def judge(system: str, run: Path, run_cmd: Runner, key_env: str | None):
    cmd = PY + [PIPE, "judge", "--input", run / "verify" / f"{system}.jsonl",
                "--output", run / "judge_gemini" / f"{system}.jsonl", "--provider", "gemini",
                "--model", GEMINI_JUDGE_MODEL, "--thinking-level", GEMINI_JUDGE_THINKING, "--backend", "batch"]
    if key_env:
        cmd += ["--api-key-env", key_env]
    run_cmd(cmd, run / "logs" / f"judge.{system}.log")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="release directory")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--systems", default=",".join(MODEL_ORDER))
    ap.add_argument("--stages", default=",".join(STAGES), help=f"comma list from {STAGES}")
    ap.add_argument("--subset", default=None, help="name of a subsets/<name>.json id list (default: all scenarios)")
    ap.add_argument("--condition", default="cultural_context",
                    help="interpreter brief (cultural_context is the paper's main setting)")
    ap.add_argument("--respond-concurrency", type=int, default=4)
    ap.add_argument("--gemini-keys", default="GEMINI_API_KEY",
                    help="comma list of env vars with Gemini keys; batch jobs are spread over them round-robin")
    ap.add_argument("--clef-shard", default="0/1")
    ap.add_argument("--clef-python", default=sys.executable,
                    help="Python of the Clef environment (torch, bitsandbytes, transformers>=5.19); see README")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    a = ap.parse_args()
    systems = a.systems.split(",")
    unknown = [s for s in systems if s not in SYSTEMS]
    if unknown:
        raise SystemExit(f"unknown system(s) {unknown}; choose from {list(SYSTEMS)}")
    stages = a.stages.split(",")
    keys = a.gemini_keys.split(",")
    run = Path(a.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    run_cmd = Runner(a.dry_run)
    (run / "run_config.json").write_text(json.dumps(vars(a), indent=1), encoding="utf-8")

    units = prepare(a.data, run, a.subset, run_cmd)
    for i, system in enumerate(systems):
        key = keys[i % len(keys)]
        if "translate" in stages:
            translate(system, units, run, a.condition, run_cmd, key)
        if "respond" in stages:
            respond(system, run, a.respond_concurrency, run_cmd)
        if "verify" in stages:
            verify(system, run, run_cmd)
        if "judge" in stages:
            judge(system, run, run_cmd, key)
    if "clef" in stages:
        run_cmd([a.clef_python, HERE / "run_clef_judge.py", "--input", run / "verify", "--out", run / "judge_clef",
                      "--systems", ",".join(systems), "--shard", a.clef_shard], run / "logs" / "clef.log")
    if "score" in stages:
        for judge_name in ("gemini", "clef"):
            jdir = run / f"judge_{judge_name}"
            if a.dry_run or all((jdir / f"{s}.jsonl").exists() for s in systems):
                cmd = PY + [HERE / "score_single_turn.py", "--data", a.data, "--judged", jdir,
                            "--out", run / f"scores_{judge_name}", "--systems", ",".join(systems)]
                if a.subset:
                    print("note: the paper's single-turn tables are over all 6,000 scenarios; "
                          "for a subset use run_prompt_ablation.py's scoring", flush=True)
                else:
                    run_cmd(cmd, run / "logs" / f"score.{judge_name}.log")


if __name__ == "__main__":
    main()
