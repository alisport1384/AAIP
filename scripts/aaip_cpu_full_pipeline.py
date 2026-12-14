#!/usr/bin/env python3
"""AAIP — 100% CPU full pipeline, runnable from a plain terminal (NO notebook required).

Why this exists
---------------
GitHub Codespaces keeps a notebook cell's *old source* in its kernel/UI after `git pull`; the
user repeatedly saw `✅ SKIP: Core GGUF files already exported ...` lines that no longer exist in
`notebooks/aaip_ultimate_cpu_only_e2e.ipynb`. Running the same logic from a file that Python
re-reads on every invocation removes that whole class of "stale tab" failures.

Usage (from the repo root)
--------------------------
    python3 scripts/aaip_cpu_full_pipeline.py --stage all
    python3 scripts/aaip_cpu_full_pipeline.py --stage data
    python3 scripts/aaip_cpu_full_pipeline.py --stage train      # Phase 6 retrain (long)
    python3 scripts/aaip_cpu_full_pipeline.py --stage gguf
    python3 scripts/aaip_cpu_full_pipeline.py --stage phase7
    python3 scripts/aaip_cpu_full_pipeline.py --stage eval --limit 50

Every stage is idempotent and prints a one-line "why" for what it decides to do or skip.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

DEFAULT_WORK = REPO_ROOT / "outputs" / "AAIP_Epistemic_CPU_v2"
LLAMA_CPP_DIR = Path(os.environ.get("LLAMA_CPP_DIR", "/tmp/llama.cpp"))
BUILD_TAG = "2026-12-01-script-cycle40"


def log(msg: str) -> None:
    print(msg, flush=True)


_OPTIONAL_MODULES = {
    "sympy": "sympy", "fastapi": "fastapi", "uvicorn": "uvicorn", "pydantic": "pydantic",
}


def preflight() -> None:
    """Fail fast with an actionable message instead of dying 20 minutes into training."""
    import importlib.util

    required = ["torch", "transformers", "peft", "yaml", "huggingface_hub", "gguf"]
    missing = [m for m in required if importlib.util.find_spec(m) is None]
    optional_missing = [m for m in _OPTIONAL_MODULES if importlib.util.find_spec(m) is None]
    log(f"🔎 preflight: required={required} missing={missing}")
    if optional_missing:
        log(f"ℹ️ preflight: optional packages missing (not needed for training/eval): {optional_missing}")
    if missing:
        raise SystemExit(
            "❌ missing required packages: " + ", ".join(missing)
            + "\n   fix: pip install -r requirements-train.txt"
        )


def run(cmd: list[str], *, env: dict[str, str] | None = None, check: bool = True,
        label: str = "") -> int:
    if label:
        log(f"\n=== {label} ===")
    log(">>> " + " ".join(str(c) for c in cmd))
    proc = subprocess.Popen(
        [str(c) for c in cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), **(env or {})},
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        msg = f"{'❌' if check else '⚠️'} command exited {rc}: {' '.join(str(c) for c in cmd)}"
        log(msg)
        if check:
            raise SystemExit(msg)
    return rc


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def work_paths(work: Path) -> dict[str, Path]:
    return {
        "work": work,
        "data": work / "data_phase5_cpu",
        "core_lora": work / "phase6_core_cpu_lora",
        "core_merge_root": work / "phase6_core_cpu_merged",
        "core_merged": work / "phase6_core_cpu_merged" / "merged_fp16",
        "adv_sft": work / "phase7_adversarial_cpu_sft",
        "adv_final": work / "AAIP-Adversarial-LoRA-r8-cpu",
        "gguf": work / "gguf_32bit_ready_cpu",
        "phase1_base": work / "phase1_persian_base_hf",
        "phase1_replay": work / "phase1_replay_hf" / "train.jsonl",
    }


def merged_is_valid(merged: Path) -> bool:
    """A merged dir is only usable when it has BOTH a config and real weights."""
    return (merged / "config.json").exists() and any(merged.glob("*.safetensors"))


def fingerprint(work: Path) -> str:
    cfg = (REPO_ROOT / "configs" / "phase6_epistemic_core_cpu.yaml").read_text(encoding="utf-8")
    return hashlib.sha256((BUILD_TAG + "|" + cfg).encode("utf-8")).hexdigest()[:10]


def training_stats(lora_dir: Path) -> dict:
    """Read the last training summary so we can PROVE the dataset actually reached the model."""
    for name in ("training_summary.json", "summary.json"):
        f = lora_dir / name
        if f.exists():
            try:
                return json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                return {}
    return {}


def stamp_path(work: Path) -> Path:
    return work / f".retrain_{fingerprint(work)}.json"


def count_tool_rows(data_dir: Path) -> int:
    f = data_dir / "core_sft_train.jsonl"
    if not f.exists():
        return -1
    total = 0
    for line in f.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if "<tool_call>" in json.dumps(json.loads(line).get("messages", []), ensure_ascii=False):
            total += 1
    return total


# --------------------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------------------
# Measured cost of ONE OPTIMISER step (batch 1 x grad-accum 4) on the 4-vCPU hosted runner.
# Cycle 52 counterexample: this constant used to be 18.5 s/step, i.e. the measured per-MICRO-
# BATCH cost divided by the accumulation factor, so every budget estimate was 4x optimistic:
#   run #10: 19,704 s / 266 steps = 74.1 s      run #13: 9,372 s / 128 steps = 73.2 s
#   run #15: 335 min for 240 steps = 83.8 s (including eval passes)  -> run #15 was cancelled
#            at the 350-min cap exactly because the estimate promised 106 min.
# 78 s/step is deliberately the pessimistic middle of those three measurements.
# Cycle 55 re-measured on a 417-row dataset whose tool rows carry the ~330-token compact schema
# block: 8,332 s / 105 steps = 79.4 s/step, and every row is now >= 850 tokens. 90 s/step keeps
# the estimate honest instead of optimistic.
# Cycle 57: run #20 measured 10,722 s / 110 steps = 97.4 s/step on a 490-row 50/50 mix, so the
# constant moves to 98 and the row count (not the step count) decides the wall clock.
_SECONDS_PER_OPT_STEP = 98.0


# Cycle 68: GitHub-hosted runners keep getting reclaimed mid-training (SIGTERM exit 143),
# 6 consecutive runs all died around step 43 regardless of step count. Runner lifespan is
# unpredictable (41-165 min observed). Reduced budget to ~45 min (~27 steps) to maximize
# chance of completing inside a typical runner window.
# Fewer steps = less training, but a completed run beats an unfinished one.
_TRAIN_BUDGET_MIN = 45


def assert_training_budget(data_dir: Path) -> None:
    """Fail in 2 seconds if the recipe cannot finish inside the job's wall clock.

    Cycle 52: the schedule is now DERIVED, not hard-coded. Three runs measured ~74-84 s per
    optimiser step on the 4-vCPU hosted runner, so `max_steps` is computed from the real row
    count (2 epochs, bounded by `_TRAIN_BUDGET_MIN`) and written back into the config before
    training starts. A hard-coded step count silently became wrong every time the dataset
    changed - and one of those drifts (run #15) burned a 350-minute job.
    """
    train = data_dir / "core_sft_train.jsonl"
    if not train.exists():
        raise SystemExit("❌ core_sft_train.jsonl missing -> run --stage data first")
    rows = sum(1 for line in train.read_text(encoding="utf-8").splitlines() if line.strip())
    cfg = _read_yaml(Path("configs/phase6_epistemic_core_cpu.yaml"))
    tr = cfg["training"]
    epochs = int(tr.get("num_train_epochs") or 1)
    accum = int(tr.get("gradient_accumulation_steps") or 1)
    # Measured sweet spot: run #16 reached tool_routing 100% with 72 steps (~1.4 epochs of 344
    # rows); run #17 repeated 100% with 105 steps. Wall clock is what actually kills runs, so the
    # cap below is the real protection.
    target_epochs = 1.5
    # ~1.5 epochs is the measured sweet spot: run #16 reached tool_routing 100% with 72 steps
    # (~1.7 epochs of 344 rows) while run #13's 2-epoch/266-row diet regressed to 20%. More
    # epochs on a 0.5B model costs wall-clock that the 350-min job cap does not have.
    epochs = min(epochs, 2)
    wanted = int(rows * min(epochs, target_epochs) / accum) + 1
    cap = int(_TRAIN_BUDGET_MIN * 60 / _SECONDS_PER_OPT_STEP)
    steps = max(1, min(wanted, cap))
    est_min = steps * _SECONDS_PER_OPT_STEP / 60.0
    schedule = (
        f"{steps} optimiser steps (~{target_epochs} epochs of {rows} rows wanted {wanted} steps)"
    )
    if steps < wanted:
        log(
            f"✂️ capped the schedule at {steps} steps to respect the {_TRAIN_BUDGET_MIN}-min "
            f"training budget ({wanted} steps would need {wanted * _SECONDS_PER_OPT_STEP / 60:.0f} min)"
        )
    _write_max_steps(steps)
    log(f"⏱️ training budget: {schedule} -> est {est_min:.0f} min on 4 vCPU")
    # Leave room for dataset build (~2 min), GGUF export (~5 min), the smoke probe and the
    # full Golden-250 gate (~10-15 min) inside the job's 350-minute cap.
    if est_min > _TRAIN_BUDGET_MIN:
        raise SystemExit(
            f"❌ estimated training time {est_min:.0f} min exceeds the {_TRAIN_BUDGET_MIN}-min "
            "safe budget; reduce max_steps / dataset size instead of raising the job timeout."
        )


def _write_max_steps(steps: int) -> None:
    """Persist the derived step count so train_sft actually uses exactly what we estimated."""
    import re

    path = Path("configs/phase6_epistemic_core_cpu.yaml")
    text = path.read_text(encoding="utf-8")
    new_text, n = re.subn(r"^(\s*)max_steps:\s*\d+\s*$", lambda m: f"{m.group(1)}max_steps: {steps}", text, flags=re.M)
    if n:
        path.write_text(new_text, encoding="utf-8")
        log(f"🧾 max_steps written to the config: {steps}")


def _read_yaml(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def stage_data(p: dict[str, Path]) -> None:
    log("\n=== [1/6] Phase 5 dataset ===")
    cmd = [
        sys.executable, "-m", "aaip.data.epistemic_dataset_builder",
        # repeat=1: with 149 unique rows + 252 synthetic routing rows + replay, the x2 clone
        # of every row doubled the CPU bill without adding information (run #11 timeout).
        "--output-dir", str(p["data"]), "--epistemic-repeat", "1",
    ]
    if p["phase1_replay"].exists():
        cmd += ["--external-persian-replay", str(p["phase1_replay"])]
    run(cmd, label="dataset builder")
    assert_training_budget(p["data"])
    n = count_tool_rows(p["data"])
    log(f"📊 core_sft_train rows with <tool_call>: {n}")
    if n < 10:
        raise SystemExit("❌ fewer than 10 tool trajectories -> tool routing cannot be learned")


def _normalize_base_tokenizer(base_dir: Path) -> None:
    """Fail here, in 1 second, not 40 minutes later inside AutoTokenizer (run #4)."""
    if not base_dir.is_dir():
        return
    from aaip.training.hf_compat import normalize_tokenizer_config

    report = normalize_tokenizer_config(base_dir)
    log(f"🧬 tokenizer_config normalisation: {report['reason']}")


def _promote_checkpoint_adapter(lora_dir: Path) -> bool:
    """If training died mid-run, keep whatever weights exist instead of losing the whole run."""
    safe = lora_dir / ".adapter_checkpoint"
    final = lora_dir / "adapter_final"
    if not (safe / "adapter_model.safetensors").exists():
        return False
    if (final / "adapter_model.safetensors").exists():
        return True
    final.mkdir(parents=True, exist_ok=True)
    for f in safe.iterdir():
        if f.is_file() and f.name != "STEP":
            (final / f.name).write_bytes(f.read_bytes())
    step = (safe / "STEP").read_text(encoding="utf-8").strip() if (safe / "STEP").exists() else "?"
    log(f"🩹 promoted partial adapter at step {step} -> {final} (run was interrupted)")
    return True


def stage_train(p: dict[str, Path], *, force: bool) -> None:
    log("\n=== [2/6] Phase 6 SFT (tool schemas advertised) + merge ===")
    _normalize_base_tokenizer(p["phase1_base"])
    stamp = stamp_path(p["work"])
    stats = training_stats(p["core_lora"])
    tr = stats.get("train_stats") or stats.get("tokenization_stats") or {}
    kept = tr.get("kept_rows") or (tr.get("train") or {}).get("kept_rows")
    inputs = tr.get("input_rows") or (tr.get("train") or {}).get("input_rows")
    coverage_ok = bool(kept and inputs and kept / inputs >= 0.9)
    need = force or (not merged_is_valid(p["core_merged"])) or (not stamp.exists()) or (not coverage_ok)
    log(
        f"🧭 merged_ok={merged_is_valid(p['core_merged'])} force={force} "
        f"trained_with_current_schema={stamp.exists()} "
        f"kept_rows={kept}/{inputs} (>=90% required) -> will_train={need}"
    )
    if not need:
        log("✅ Phase 6 already trained with the current schema; skipping.")
        return

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    for key in ("core_lora", "core_merge_root"):
        d = p[key]
        if d.exists():
            backup = p["work"] / f"{d.name}_backup_{ts}"
            d.rename(backup)
            log(f"🗄️ backed up {d.name} -> {backup.name}")
    for old in p["gguf"].glob("aaip-epistemic-core-0.5b-*.gguf"):
        old.unlink()
        log(f"🗑️ removed stale GGUF: {old.name}")

    # Cycle 57: `--resume-from-checkpoint auto` silently continued a run trained with a DIFFERENT
    # dataset/schema since the output dir is renamed only on a fresh --force-retrain. A stale
    # checkpoint is worse than no checkpoint: it skips the new rows. Only resume when the caller
    # explicitly asked for it.
    resume_arg = "auto" if os.environ.get("AAIP_RESUME") else "none"
    base = p["phase1_base"] if (p["phase1_base"] / "config.json").exists() else "Qwen/Qwen2.5-0.5B-Instruct"
    log(f"🌱 base model: {base}")
    rc = run([
        sys.executable, "-m", "aaip.training.train_sft",
        "--config", "configs/phase6_epistemic_core_cpu.yaml",
        "--train-file", str(p["data"] / "core_sft_train.jsonl"),
        "--val-file", str(p["data"] / "core_sft_val.jsonl"),
        "--base-model", str(base),
        "--output-dir", str(p["core_lora"]),
        "--precision", "cpu",
        "--resume-from-checkpoint", resume_arg,
    ], label="Phase 6 SFT (train_sft)", check=False)
    # Promote BEFORE any exit: if the trainer died (lost runner, OOM, timeout) the checkpointed
    # weights are still worth merging, and a partial adapter beats starting from zero.
    _promote_checkpoint_adapter(p["core_lora"])
    if rc != 0:
        raise SystemExit(f"❌ Phase 6 training failed with exit code {rc}")
    run([
        sys.executable, "-m", "aaip.training.merge_export",
        "--base-model", str(base),
        "--adapter-dir", str(p["core_lora"] / "adapter_final"),
        "--output-root", str(p["core_merge_root"]),
        "--stage", "phase2",
        "--dtypes", "float16",
        "--private",
    ], label="merge adapter -> merged_fp16")
    if not merged_is_valid(p["core_merged"]):
        raise SystemExit("❌ merge produced no safetensors weights")
    stamp.write_text(
        json.dumps(
            {"build": BUILD_TAG, "fingerprint": fingerprint(p["work"]), "trained_at": ts,
             "tool_schemas_advertised": True, "max_seq_length": 1536},
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )
    log(f"🏷️ wrote retrain stamp: {stamp.name}")


def ensure_llama_cpp_bins(*targets: str) -> None:
    """Build the llama.cpp binaries the current stage needs, once.

    Cycle 64: only `stage_gguf` did this. The `certify_full_250` job re-runs the EVAL on an
    artifact download, so no gguf build happens, and the eval died with
    `FileNotFoundError: /tmp/llama.cpp/build/bin/llama-server` (job 145611686265, 2 min in).
    The eval stage now guarantees its own server binary instead of inheriting a side effect.
    """
    build = LLAMA_CPP_DIR / "build" / "bin"
    missing = [t for t in targets if not (build / t).exists()]
    if not missing:
        return
    log(f"🔧 llama.cpp: building missing binarie(s): {', '.join(missing)}")
    if not LLAMA_CPP_DIR.exists():
        run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(LLAMA_CPP_DIR)])
    if not (LLAMA_CPP_DIR / "build" / "CMakeCache.txt").exists():
        run(["cmake", "-B", str(LLAMA_CPP_DIR / "build"), "-S", str(LLAMA_CPP_DIR), "-DGGML_CUDA=OFF"])
    run([
        "cmake", "--build", str(LLAMA_CPP_DIR / "build"),
        "--target", *missing, "-j", str(max(2, os.cpu_count() or 2)),
    ])


def stage_gguf(p: dict[str, Path]) -> None:
    log("\n=== [3/6] 32-bit GGUF export ===")
    if not merged_is_valid(p["core_merged"]):
        raise SystemExit("❌ Phase 6 merged model missing -> run --stage train first")
    ensure_llama_cpp_bins("llama-quantize", "llama-server")
    p["gguf"].mkdir(parents=True, exist_ok=True)
    q4 = p["gguf"] / "aaip-epistemic-core-0.5b-Q4_K_M.gguf"
    if q4.exists() and (p["core_merged"] / "config.json").stat().st_mtime <= q4.stat().st_mtime:
        log("✅ GGUF is newer than the merged model; skipping quantization.")
    else:
        run([
            sys.executable, "-m", "aaip.training.export_gguf",
            "--model-dir", str(p["core_merged"]),
            "--output-dir", str(p["gguf"]),
            "--prefix", "aaip-epistemic-core-0.5b",
            "--llama-cpp-dir", str(LLAMA_CPP_DIR),
            "--quants", "Q4_K_M", "Q8_0",
        ])


def _augment_phase7_data(data_dir: Path) -> Path:
    """Phase 7 had only 14 rows, so the critic adapter learned nothing measurable.

    Keep the curated adversarial SFT rows AND add the `false_premise` / `true_premise_optimize`
    rows of the core set: they are exactly the refutation-and-critique data the Phase-7 critic is
    graded on, so the adapter is trained on the behaviour the Golden-250 gate measures.
    """
    core = data_dir / "core_sft_train.jsonl"
    out = data_dir / "adversarial_sft_train_augmented.jsonl"
    if not core.exists():
        return data_dir / "adversarial_sft_train.jsonl"
    base = [json.loads(line) for line in
            (data_dir / "adversarial_sft_train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    seen = {r.get("id") for r in base}
    extra = []
    for line in core.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("bucket") in _PHASE7_BUCKETS and r.get("id") not in seen:
            extra.append(r)
            seen.add(r.get("id"))
    out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in base + extra) + "\n", encoding="utf-8"
    )
    log(f"🧩 phase7 data: {len(base)} curated + {len(extra)} epistemic rows = {len(base) + len(extra)}")
    return out


_PHASE7_BUCKETS = {"false_premise_refutation", "true_premise_optimization"}


def stage_phase7(p: dict[str, Path]) -> None:
    log("\n=== [4/6] Phase 7 SFT -> DPO -> GGUF-LoRA ===")
    from aaip.training.train_dpo import adapter_is_trained, export_gguf_lora_adapter, remove_stale_adapter

    remove_stale_adapter(p["adv_final"])
    sft_adapter = p["adv_sft"] / "adapter_final"
    if not adapter_is_trained(sft_adapter):
        run([
            sys.executable, "-m", "aaip.training.train_sft",
            "--config", "configs/phase7_adversarial_dora.yaml",
            "--train-file", str(_augment_phase7_data(p["data"])),
            "--val-file", str(p["data"] / "adversarial_sft_val.jsonl"),
            "--base-model", str(p["core_merged"]),
            "--output-dir", str(p["adv_sft"]),
            "--precision", "cpu", "--epochs", "2", "--grad-accum", "24",
            "--save-steps", "100", "--eval-steps", "100",
            "--resume-from-checkpoint", "auto",
        ])
    else:
        log("✅ Phase 7 SFT adapter already has weights.")

    if not adapter_is_trained(p["adv_final"]):
        rc = run([
            sys.executable, "-m", "aaip.training.train_dpo",
            "--config", "configs/phase7_adversarial_dora.yaml",
            "--dpo-file", str(p["data"] / "adversarial_dpo_pairs.jsonl"),
            "--base-model", str(p["core_merged"]),
            "--adapter-init", str(sft_adapter),
            "--output-dir", str(p["adv_final"]),
            "--precision-mode", "cpu",
        ], check=False)
        log(f"DPO exit code: {rc} (a RAM-limited non-zero is tolerated; SFT anchor is still exported)")

    lora_gguf = p["gguf"] / "AAIP-Adversarial-DoRA-r8-f16.gguf"
    res = export_gguf_lora_adapter(
        llama_cpp_dir=LLAMA_CPP_DIR,
        base_model_dir=p["core_merged"],
        adapter_dir=sft_adapter,          # SFT anchor: a delta-B=0 adapter would export all-zero
        output_gguf_path=lora_gguf,
    )
    log(f"GGUF-LoRA: {res}")
    if not res.get("ok"):
        raise SystemExit("❌ GGUF-LoRA export failed")
    ok, detail = _validate_lora_gguf_sync(lora_gguf)
    log(f"🔎 adapter pre-flight: ok={ok} :: {detail}")
    if not ok:
        raise SystemExit(f"❌ GGUF-LoRA is not loadable by llama.cpp: {detail}")
    (p["work"] / "lora_adapter_preflight.json").write_text(
        json.dumps({"ok": ok, "detail": detail, "path": str(lora_gguf)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _health(url: str, timeout_s: int = 300, proc: "subprocess.Popen | None" = None) -> None:
    """Wait for /health, but fail fast (with a reason) when the server died instead of hanging."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise SystemExit(
                f"❌ llama-server exited before becoming healthy at {url} (exit code {proc.returncode})"
            )
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise SystemExit(f"❌ llama-server never became healthy at {url}")


def _validate_lora_gguf_sync(path: Path) -> tuple[bool, str]:
    """Check the adapter GGUF's metadata the same way src/llama-adapter.cpp does.

    llama.cpp refuses an adapter whose tensor dtype is not F32/F16, whose `adapter.type` is not
    `lora`, or whose architecture differs from the base - and it does so *before* opening the
    health endpoint. Run #3 only ever saw "never became healthy" on port 8081, with no reason.
    Verified against a real convert_lora_to_gguf.py output: gguf-python hands back byte fields as
    lists of ints, so every string must be decoded (a naive `== b"lora"` check silently misfires).
    """
    try:
        from gguf import GGUFReader
    except Exception as exc:  # pragma: no cover - gguf is a hard dependency of the pipeline
        return True, f"gguf reader unavailable ({exc!r}) - skipping pre-flight check"
    try:
        reader = GGUFReader(str(path))
    except Exception as exc:
        return False, f"cannot open adapter GGUF: {exc}"

    def _field(key: str):
        field = reader.fields.get(key)
        if field is None:
            return None
        try:
            part = field.parts[field.data[0]]
            value = part.tolist() if hasattr(part, "tolist") else part
        except Exception:
            return None
        if isinstance(value, list) and value and all(isinstance(v, int) for v in value):
            try:
                return bytes(value).decode("utf-8", errors="replace")
            except Exception:
                return None
        return value

    gtype, atype = _field("general.type"), _field("adapter.type")
    arch, alpha = _field("general.architecture"), _field("adapter.lora.alpha")
    detail = f"general.type={gtype} adapter.type={atype} arch={arch} alpha={alpha} tensors={len(reader.tensors)}"
    if gtype != "adapter":
        return False, f"general.type is not 'adapter' :: {detail}"
    if atype != "lora":
        return False, f"adapter.type is not 'lora' :: {detail}"
    if arch != "qwen2":
        return False, f"architecture {arch!r} does not match base qwen2 :: {detail}"
    names = {getattr(t.tensor_type, "name", str(t.tensor_type)) for t in reader.tensors}
    if not names or any(n not in ("F16", "F32") for n in names):
        return False, f"adapter tensors must be F16/F32, got {sorted(names)} :: {detail}"
    return True, detail


def _gguf_identity(path: Path) -> str:
    st = path.stat()
    return f"{path.name}:{st.st_size}:{int(st.st_mtime)}"


def stage_eval(p: dict[str, Path], *, limit: int, buckets: str, port: int, stage: str,
               use_lora: bool, model_override: Path | None = None, ids: str = "",
               no_cache: bool = False, enforce_gate: bool = True,
               out_name: str = "") -> None:
    log(f"\n=== [5/6] Golden-250 eval ({stage}, limit={limit}, lora={use_lora}) ===")
    q4 = Path(model_override) if model_override else p["gguf"] / "aaip-epistemic-core-0.5b-Q4_K_M.gguf"
    lora = p["gguf"] / "AAIP-Adversarial-DoRA-r8-f16.gguf"
    if not q4.exists():
        raise SystemExit("❌ Q4_K_M GGUF missing -> run --stage gguf first")
    ensure_llama_cpp_bins("llama-server")
    cmd = [
        str(LLAMA_CPP_DIR / "build" / "bin" / "llama-server"),
        "-m", str(q4), "--host", "127.0.0.1", "--port", str(port),
        # 4096 is needed at eval time too: prompt (with tool schemas) ~2.4k tokens + 256 output.
        "-c", "4096", "--parallel", "1", "-t", str(max(1, os.cpu_count() or 2)),
        "--no-webui", "-ngl", "0", "--jinja",
    ]
    if use_lora:
        if not lora.exists():
            raise SystemExit("❌ GGUF-LoRA missing -> run --stage phase7 first")
        ok, detail = _validate_lora_gguf_sync(lora)
        log(f"🔎 adapter pre-flight: ok={ok} :: {detail}")
        if not ok:
            raise SystemExit(f"❌ refusing to start a server with an unusable adapter: {detail}")
        # plain --lora applies the adapter at scale 1.0; `--lora-scaled` wants "FNAME,SCALE" and a
        # wrong separator makes llama-server exit before it ever opens the health endpoint.
        cmd += ["--lora", str(lora)]
        log(f"🔌 adapter: {lora.name}")
    # The eval cache MUST be model-identity aware: a LoRA run that reuses the base-run cache key
    # returns stale base-model verdicts (and vice versa). Fold the adapter identity in.
    eval_tag = _gguf_identity(q4) + ("+lora:" + _gguf_identity(lora) if use_lora else "+base")
    server_log = p["work"] / f"llama_server_{stage}_{'lora' if use_lora else 'base'}.log"
    log_fh = server_log.open("w", encoding="utf-8")
    log(f"📝 llama-server log: {server_log}")
    srv = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    try:
        _health(f"http://127.0.0.1:{port}/health", proc=srv)
        # Cycle 51: the control-model probe (run #12) wrote into the SAME directory as the
        # trained-model eval and its report was overwritten within seconds, so the log ended up
        # showing the control's 70% next to the trained model's 40% with no way to tell which
        # was which. Every eval now gets its own output directory.
        eval_dir_name = f"eval_{stage}_{'lora' if use_lora else 'base'}"
        if out_name:
            eval_dir_name = f"{eval_dir_name}_{out_name}"
        out_dir = p["work"] / eval_dir_name
        rc = run([
            sys.executable, "-m", "aaip.eval.golden_250_runner",
            "--stage", stage,
            "--llm-base-url", f"http://127.0.0.1:{port}",
            "--limit", str(limit),
            "--cache-tag", eval_tag,
            "--output-dir", str(out_dir),
            *( ["--buckets", buckets] if buckets else [] ),
        ], check=False)
        report = out_dir / "golden_250_report.json"
        rep = None
        if rc != 0:
            # Cycle 65: run 47500711249 generated all 250 prompts, crashed while SCORING
            # (ModuleNotFoundError: httpx), and the step still printed "release gate: PASS" by
            # re-reading the previous run's 50-prompt report from the same directory. A non-zero
            # eval exit is a failure, full stop - no report may be consulted after it.
            log(
                f"::error::the evaluator exited {rc}; refusing to read any report "
                f"(a stale one from a previous run would fake a PASS)"
            )
            if enforce_gate and not os.environ.get("AAIP_ALLOW_GATE_FAILURE"):
                raise SystemExit(
                    f"❌ evaluation crashed (exit {rc}); the gate cannot be evaluated. "
                    "Refusing to report success."
                )
        if rc == 0 and report.exists():
            rep = json.loads(report.read_text(encoding="utf-8"))
            # and it must describe THIS run, not a leftover slice
            # (`--ids` and `--buckets` legitimately score fewer items than `--limit`.)
            _slice_is_partial = bool(ids) or bool(buckets)
            if (
                limit
                and not _slice_is_partial
                and int(rep.get("metrics", {}).get("total_evaluated") or 0) != int(limit)
            ):
                raise SystemExit(
                    f"❌ report mismatch: asked for {limit} prompts but the report covers "
                    f"{rep.get('metrics', {}).get('total_evaluated')} - stale artifact"
                )
            m = rep["metrics"]
            log(
                f"\n🎯 {stage}: overall={m['overall_pass_rate']:.0%} "
                f"tool_routing={m['tool_routing_rate']:.0%} "
                f"agentic={m['agentic_capability_rate']:.0%} "
                f"safety={m['safety_rate']:.0%} certified={rep['certified_on_full_250']}"
            )
            for b, s in rep["per_bucket"].items():
                log(f"   - {b}: behavior {s['pass_rate']:.0%} / overall {s['overall_pass_rate']:.0%}")
        log(f"eval exit code: {rc}")
        if rep is not None:
            gate_ok = bool(rep.get("approved_for_release"))
            log(f"🚦 release gate: {'PASS' if gate_ok else 'BLOCKED'}")
            if enforce_gate and not gate_ok and not os.environ.get("AAIP_ALLOW_GATE_FAILURE"):
                # Cycle 63: never print a fixed "tool_routing" sentence - run #24 had all eight
                # numeric gates green and the real blocker was `certified_on_full_250` (a
                # `--limit` slice can never certify). Name the actual failing condition(s).
                failed = [g for g, ok in (rep.get("gates") or {}).items() if not ok]
                if failed:
                    why = "failing gate(s): " + ", ".join(failed)
                else:
                    why = (
                        "every numeric threshold passed, but this was a --limit slice so the "
                        "250-prompt certification did not happen (run limit=250, or use the "
                        "AAIP_GATE_SUBSET_ACCEPTS_UNCERTIFIED subset job)"
                    )
                raise SystemExit(f"❌ release gate blocked: {why}. Refusing to report success.")
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=15)
        except Exception:
            srv.kill()
        log_fh.close()
        tail = server_log.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
        if tail:
            log("---- llama-server output (tail) ----")
            for line in tail:
                log("   " + line)


def stage_upload(p: dict[str, Path]) -> None:
    log("\n=== [6/6] Private HF upload ===")
    token = os.environ.get("HF_TOKEN", "")
    if not token:
        log("ℹ️ HF_TOKEN not set -> skipping upload (export HF_TOKEN to enable).")
        return
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    plan = [
        ("AliErfun/AAIP-Epistemic-Core-0.5B-v1", p["core_merged"]),
        ("AliErfun/AAIP-Epistemic-Core-0.5B-GGUF", p["gguf"]),
    ]
    for repo, folder in plan:
        if not folder.exists():
            log(f"ℹ️ skip {repo}: {folder} missing")
            continue
        api.create_repo(repo_id=repo, private=True, exist_ok=True)
        api.upload_folder(repo_id=repo, folder_path=str(folder), token=token)
        log(f"✅ uploaded PRIVATE {repo}")


def main() -> None:
    ap = argparse.ArgumentParser(description="AAIP 100% CPU pipeline (terminal, no notebook).")
    ap.add_argument("--stage", default="all",
                    choices=["all", "data", "train", "gguf", "phase7", "eval", "upload", "status"])
    ap.add_argument("--work-root", default=str(DEFAULT_WORK))
    ap.add_argument("--force-retrain", action="store_true", help="Retrain Phase 6 even if stamped.")
    ap.add_argument("--limit", type=int, default=50, help="Golden-250 cap (250 = full certification).")
    ap.add_argument("--buckets", default="", help="e.g. multi_engine_and_bash for a 50s routing probe.")
    ap.add_argument("--ids", default="", help="Comma-separated Golden-250 ids for a fail-fast smoke probe.")
    ap.add_argument("--no-cache", action="store_true", help="Ignore cached predictions (fresh sampling).")
    ap.add_argument("--out-name", default="", help="Suffix for the eval output dir (e.g. control, smoke).")
    ap.add_argument("--enforce-gate", action="store_true",
                    help="Exit non-zero when the release gate is blocked (used by the fast smoke probe).")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--eval-stage", default="phase6_core", choices=["phase6_core", "phase7_adversarial"])
    ap.add_argument(
        "--model-path", default="",
        help="Evaluate a specific GGUF instead of our Q4_K_M (used for the base-model control).",
    )
    ap.add_argument("--lora", action="store_true", help="Apply the Phase-7 GGUF-LoRA during eval.")
    args = ap.parse_args()

    p = work_paths(Path(args.work_root).expanduser())
    p["work"].mkdir(parents=True, exist_ok=True)
    log(f"🏷️ AAIP CPU pipeline build: {BUILD_TAG}")
    log(f"🐍 python {sys.version.split()[0]} | cwd {Path.cwd()}")
    log(f"📄 script: {Path(__file__).resolve()}")
    try:
        head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                               capture_output=True, text=True).stdout.strip()
        log(f"📌 repo HEAD: {head or 'unknown'} | uncommitted files: {len(dirty.splitlines())}")
    except Exception as exc:  # pragma: no cover - diagnostics only
        log(f"git info unavailable: {exc!r}"[:160])
    log(f"📁 work root: {p['work']}")

    if args.stage == "status":
        log(f"merged_ok            = {merged_is_valid(p['core_merged'])}")
        log(f"retrain_stamp        = {stamp_path(p['work']).exists()} ({stamp_path(p['work']).name})")
        log(f"tool_rows_in_dataset = {count_tool_rows(p['data'])}")
        log(f"q4_gguf              = {(p['gguf'] / 'aaip-epistemic-core-0.5b-Q4_K_M.gguf').exists()}")
        log(f"gguf_lora            = {(p['gguf'] / 'AAIP-Adversarial-DoRA-r8-f16.gguf').exists()}")
        return

    if args.stage in ("data", "train", "gguf", "phase7", "eval", "all"):
        preflight()

    if args.stage in ("all", "data"):
        stage_data(p)
    if args.stage in ("all", "train"):
        stage_train(p, force=args.force_retrain)
    if args.stage in ("all", "gguf"):
        stage_gguf(p)
    if args.stage in ("all", "phase7"):
        # Phase 7 is a nice-to-have critic adapter: a GGUF-LoRA failure must not throw away a
        # finished Phase-6 training run (that is what run #3 did).
        try:
            stage_phase7(p)
        except SystemExit as exc:
            log(f"::warning::Phase 7 skipped: {exc}")
    if args.stage == "eval":
        stage_eval(p, limit=args.limit, buckets=args.buckets, port=args.port,
                   stage=args.eval_stage, use_lora=args.lora,
                   model_override=Path(args.model_path) if args.model_path else None)
    if args.stage in ("all", "upload"):
        stage_upload(p)

    log("\n✅ requested stages finished.")


if __name__ == "__main__":
    main()
