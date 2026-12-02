#!/usr/bin/env python3
"""Fetch the stock Qwen2.5-0.5B-Instruct Q4_K_M GGUF as an evaluation CONTROL.

Why (Cycle 46): run #8's fine-tune scored 0% on tool routing, but the *base* model answers the
same Golden-250 prompts with a perfectly formed
`<tool_call>{"name": "web_search", "arguments": {...}}</tool_call>` (measured locally with
llama.cpp and the same compact schemas). Without running that control inside CI we cannot tell
"the probe/model is broken" from "our fine-tune regressed", and we spent three runs on the wrong
half of that question. The control is a public download, so no token is required.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
FILE = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
DEST_DIR = Path("outputs/AAIP_Epistemic_CPU_v2")
DEST = DEST_DIR / "base_control_qwen2.5-0.5b-instruct-q4_k_m.gguf"


def main() -> int:
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    if DEST.exists() and DEST.stat().st_size > 200 * 1024 * 1024:
        print(f"[control] already present: {DEST}")
        return 0
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(REPO, FILE)
        import shutil

        shutil.copyfile(path, DEST)
        print(f"[control] ready: {DEST} ({DEST.stat().st_size / (1024 * 1024):.0f} MB)")
        return 0
    except Exception as exc:  # never fail the job: the control is diagnostic only
        print(f"[control] unavailable ({type(exc).__name__}: {exc}) -> control probe will be skipped")
        return 0


if __name__ == "__main__":
    sys.exit(main())
