#!/usr/bin/env python3
"""Pull the private Phase-1 Persian base + replay cache so the CPU pipeline preserves Phase 1.

Runs inside GitHub Actions (and locally) with `HF_TOKEN` in the environment. It never fails the
job when the token is absent or a repo is unreachable: it prints a clear reason and lets the
pipeline fall back to `Qwen/Qwen2.5-0.5B-Instruct`.

Layout produced (same paths the pipeline/notebook expect):
    outputs/AAIP_Epistemic_CPU_v2/phase1_persian_base_hf/       <- pure Phase-1 merged model
    outputs/AAIP_Epistemic_CPU_v2/phase1_replay_hf/train.jsonl  <- Phase-1 Persian replay
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("AAIP_WORK_ROOT", REPO_ROOT / "outputs" / "AAIP_Epistemic_CPU_v2"))
BASE_REPO = os.environ.get("AAIP_PHASE1_MODEL_REPO", "AliErfun/AAIP-Phase1-Persian-v1")
# Cycle 70: the replay source is no longer the opaque `AliErfun/aaip` artifact. It is rebuilt
# from ONE audited professional dataset (amiralifirouzi/Persian-SFT-102K, 84.6k rows) by
# scripts/aaip_build_persian_replay.py, which writes the same path the pipeline reads. The
# fallbacks below stay only as a compatibility bridge for older runs.
REPLAY_REPO = os.environ.get("AAIP_PHASE1_REPLAY_REPO", "AliErfun/aaip")
REPLAY_FILE = os.environ.get("AAIP_PHASE1_REPLAY_FILE", "phase1_replay/train.jsonl")
REPLAY_BUILDER = os.environ.get("AAIP_REPLAY_BUILDER", "scripts/aaip_build_persian_replay.py")
REPLAY_MAX_ROWS = os.environ.get("AAIP_REPLAY_MAX_ROWS", "20000")


def log(msg: str) -> None:
    print(f"[prefetch] {msg}", flush=True)


def main() -> int:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    if not token:
        log("HF_TOKEN is not set -> skipping private Phase-1 prefetch (pipeline will use the fallback base).")
        return 0

    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except Exception as exc:  # pragma: no cover - dependency issue
        log(f"huggingface_hub unavailable: {exc!r}")
        return 0

    WORK.mkdir(parents=True, exist_ok=True)
    dest_model = WORK / "phase1_persian_base_hf"
    dest_replay = WORK / "phase1_replay_hf" / "train.jsonl"
    dest_replay.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {"model": None, "replay_rows": None}

    # 1) Phase-1 merged model (pure Persian + deep thinking) -> copy into the work root.
    try:
        snapshot = snapshot_download(
            repo_id=BASE_REPO,
            token=token,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"],
        )
        src = Path(snapshot)
        if dest_model.exists():
            shutil.rmtree(dest_model)
        shutil.copytree(src, dest_model)
        has_weights = any(dest_model.glob("*.safetensors"))
        has_config = (dest_model / "config.json").exists()
        summary["model"] = {"path": str(dest_model), "weights": has_weights, "config": has_config}
        log(f"Phase-1 base ready: {dest_model} (weights={has_weights}, config={has_config})")
        if not (has_weights and has_config):
            log("⚠️ Phase-1 snapshot looks incomplete -> pipeline will ignore it and use the fallback base.")
    except Exception as exc:
        log(f"Phase-1 model unavailable ({exc!r}) -> fallback base will be used.")

    # 2) Phase-1 Persian replay, rebuilt from the audited 102K dataset. This runs FIRST and is
    #    token-free (public dataset): the previous path depended on a private artifact, so the
    #    whole Persian replay silently vanished whenever HF_TOKEN was absent.
    if Path(REPLAY_BUILDER).exists():
        import subprocess

        try:
            rc = subprocess.run(
                [sys.executable, REPLAY_BUILDER, "--out", str(dest_replay),
                 "--max-rows", REPLAY_MAX_ROWS],
                check=False,
            ).returncode
            if rc == 0 and dest_replay.exists():
                rows = sum(1 for line in dest_replay.read_text(encoding="utf-8").splitlines() if line.strip())
                summary["replay_rows"] = rows
                summary["replay_source"] = "amiralifirouzi/Persian-SFT-102K (python builder)"
                log(f"replay rebuilt from the audited dataset: {rows} rows, "
                    f"{dest_replay.stat().st_size / (1024 * 1024):.1f} MB")
                (WORK / "phase1_prefetch.json").write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
                return 0
            log(f"replay builder exited {rc} -> trying the legacy private artifact")
        except Exception as exc:
            log(f"replay builder failed ({exc!r}) -> trying the legacy private artifact")

    # 3) Legacy: Phase-1 Persian replay private artifact. It has been published as BOTH a dataset repo and a model repo
    #    over time, so try both (`repo_type` matters: the wrong one returns 401/404 and the run
    #    silently loses the entire Persian replay -> Phase-1 preservation broken).
    for repo_kind in ("dataset", "model"):
        try:
            path = hf_hub_download(
                repo_id=REPLAY_REPO,
                filename=REPLAY_FILE,
                repo_type=repo_kind,
                token=token,
            )
            shutil.copyfile(path, dest_replay)
            log(f"replay source: {REPLAY_REPO} (repo_type={repo_kind})")
            break
        except Exception as exc:
            log(f"replay not found as {repo_kind} ({type(exc).__name__}) -> trying next")
    try:
        if not dest_replay.exists():
            raise FileNotFoundError("no replay file resolved")
        rows = sum(1 for line in dest_replay.read_text(encoding="utf-8").splitlines() if line.strip())
        summary["replay_rows"] = rows
        log(f"Phase-1 replay ready: {dest_replay} ({rows} rows, "
            f"{dest_replay.stat().st_size / (1024 * 1024):.1f} MB)")
    except Exception as exc:
        log(f"⚠️ Phase-1 replay unavailable ({exc!r}) -> dataset will use the built-in replay only.")
        summary["replay_error"] = repr(exc)[:200]

    (WORK / "phase1_prefetch.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
