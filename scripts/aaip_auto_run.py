#!/usr/bin/env python3
"""AAIP — ONE COMMAND, fully automatic CPU run (no arguments, no notebook).

    python3 scripts/aaip_auto_run.py

It performs, in order, and reports a single summary at the end:
  1. pull the latest repo (fast-forward only, local notebook edits are discarded safely)
  2. build the Phase-5 dataset (with Phase-1 Persian replay if present)
  3. retrain Phase 6 with the frozen tool schemas advertised (backup + stamp, skipped if stamped)
  4. export the 32-bit GGUF (Q4_K_M / Q8_0) and rebuild it only if the model is newer
  5. Phase-7 SFT -> DPO -> GGUF-LoRA  (skippable with AAIP_SKIP_PHASE7=1)
  6. Golden-250 release gate through a real llama-server (AAIP_EVAL_LIMIT, default 50)
  7. optional private HF upload (set HF_TOKEN) and a final pass/fail summary

Everything is logged to outputs/AAIP_Epistemic_CPU_v2/auto_run.log and every step is resumable.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("AAIP_WORK_ROOT", REPO_ROOT / "outputs" / "AAIP_Epistemic_CPU_v2"))
LOG = WORK / "auto_run.log"
AUTO_TAG = "2026-11-30-auto-cycle36"

EVAL_LIMIT = os.environ.get("AAIP_EVAL_LIMIT", "50")
SKIP_PHASE7 = os.environ.get("AAIP_SKIP_PHASE7", "0").lower() in ("1", "true", "yes")
FORCE_RETRAIN = os.environ.get("AAIP_FORCE_RETRAIN", "0").lower() in ("1", "true", "yes")
SKIP_PULL = os.environ.get("AAIP_SKIP_PULL", "0").lower() in ("1", "true", "yes")


class Tee:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = path.open("a", encoding="utf-8")

    def write(self, data: str) -> None:
        sys.__stdout__.write(data)
        sys.__stdout__.flush()
        self.fh.write(data)
        self.fh.flush()

    def flush(self) -> None:  # pragma: no cover - protocol method
        self.fh.flush()


def run(cmd: list[str], *, check: bool = True, label: str = "") -> int:
    if label:
        print(f"\n{'=' * 78}\n▶ {label}\n{'=' * 78}", flush=True)
    print(">>> " + " ".join(str(c) for c in cmd), flush=True)
    proc = subprocess.Popen(
        [str(c) for c in cmd],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0 and check:
        raise SystemExit(f"❌ step failed (exit {rc}): {' '.join(map(str, cmd))}")
    return rc


def step_pull() -> str:
    if SKIP_PULL:
        return "skipped (AAIP_SKIP_PULL=1)"
    # Local notebook outputs must never block a fast-forward; they are not part of the build.
    subprocess.run(["git", "-C", str(REPO_ROOT), "checkout", "--", "notebooks"],
                   capture_output=True, text=True)
    res = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "pull", "--ff-only"],
        capture_output=True, text=True,
    )
    out = (res.stdout + res.stderr).strip().splitlines()
    return out[-1] if out else "up to date"


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    tee = Tee(LOG)
    sys.stdout = tee  # type: ignore[assignment]
    sys.stderr = tee  # type: ignore[assignment]

    started = time.time()
    print(f"\n🏷️ AAIP auto-run build: {AUTO_TAG}")
    print(f"📄 script: {Path(__file__).resolve()}")
    print(f"📁 work root: {WORK}")
    print(f"⚙️ eval_limit={EVAL_LIMIT} skip_phase7={SKIP_PHASE7} force_retrain={FORCE_RETRAIN}")
    head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    lane = subprocess.run(["nproc"], capture_output=True, text=True).stdout.strip()
    print(f"📌 repo HEAD: {head or 'unknown'} | cpu cores: {lane}")

    results: list[tuple[str, str]] = []

    results.append(("git pull", step_pull()))

    pipe = [sys.executable, str(REPO_ROOT / "scripts" / "aaip_cpu_full_pipeline.py"),
            "--work-root", str(WORK)]

    run(pipe + ["--stage", "data"], label="1/5 Phase-5 dataset")
    results.append(("dataset", "ok"))

    train_cmd = pipe + ["--stage", "train"] + (["--force-retrain"] if FORCE_RETRAIN else [])
    run(train_cmd, label="2/5 Phase-6 SFT (tool schemas) + merge")
    results.append(("phase6", "ok"))

    run(pipe + ["--stage", "gguf"], label="3/5 32-bit GGUF export")
    results.append(("gguf", "ok"))

    if SKIP_PHASE7:
        results.append(("phase7", "skipped"))
    else:
        rc = run(pipe + ["--stage", "phase7"], check=False, label="4/5 Phase-7 SFT + DPO + GGUF-LoRA")
        results.append(("phase7", "ok" if rc == 0 else f"partial (exit {rc}, SFT anchor kept)"))

    # Fast routing probe first (10 tool prompts, ~1 min) so a broken model is obvious immediately.
    run(pipe + ["--stage", "eval", "--limit", "10", "--buckets", "multi_engine_and_bash"],
        check=False, label="5/5a Golden-250 routing probe (10 prompts)")
    run(pipe + ["--stage", "eval", "--limit", str(EVAL_LIMIT)],
        check=False, label=f"5/5b Golden-250 release gate (limit={EVAL_LIMIT})")
    if not SKIP_PHASE7:
        run(pipe + ["--stage", "eval", "--limit", str(EVAL_LIMIT),
                    "--eval-stage", "phase7_adversarial", "--lora"],
            check=False, label="5/5c Phase-7 gate with GGUF-LoRA")
    results.append(("eval", "see reports"))

    if os.environ.get("HF_TOKEN"):
        run(pipe + ["--stage", "upload"], check=False, label="extra: private HF upload")
        results.append(("upload", "attempted"))

    elapsed = time.time() - started
    print(f"\n{'=' * 78}\n📋 SUMMARY ({elapsed / 60:.1f} min)\n{'=' * 78}")
    for name, value in results:
        print(f"  • {name:10s} {value}")
    print(f"\n📄 full log: {LOG}")
    for rep in sorted(WORK.glob("eval_*/golden_250_report.md")):
        print(f"📊 report: {rep}")
    print("\n✅ auto-run finished. Send the SUMMARY block above if anything looks off.\n")


if __name__ == "__main__":
    main()
