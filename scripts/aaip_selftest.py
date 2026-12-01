#!/usr/bin/env python3
"""Import-smoke-test for every AAIP module the CPU pipeline touches.

Run in CI *before* the long training step. `--help` checks are not enough: argparse exits before
heavy imports execute, which is how a missing `httpx` reached the 20-minute mark in run #2.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

MODULES = [
    "aaip.data.epistemic_dataset_builder",
    "aaip.eval.golden_250_runner",
    "aaip.training.train_sft",
    "aaip.training.train_dpo",
    "aaip.training.merge_export",
    "aaip.training.export_gguf",
    "aaip.tools.contracts",
    "aaip.web.meta_search",
]


def main() -> int:
    failures: list[tuple[str, str]] = []
    for name in MODULES:
        try:
            importlib.import_module(name)
            print(f"import OK: {name}", flush=True)
        except Exception as exc:  # noqa: BLE001 - we want the reason, not a stack
            failures.append((name, repr(exc)[:200]))
            print(f"import FAIL: {name} -> {exc!r}", flush=True)

    # Behavioural smoke: the frozen contracts and the schema-aware renderer must work.
    try:
        from aaip.tools.contracts import get_read_only_tools

        tools = get_read_only_tools(include_ask_user=False)
        assert len(tools) >= 5, tools
        print(f"tool contracts OK: {len(tools)} read-only schemas", flush=True)
    except Exception as exc:  # noqa: BLE001
        failures.append(("tool contracts", repr(exc)[:200]))

    try:
        from aaip.training.train_sft import _row_needs_tool_schemas

        assert _row_needs_tool_schemas([{"role": "assistant", "content": "<tool_call>{}</tool_call>"}])
        print("tool-schema renderer OK", flush=True)
    except Exception as exc:  # noqa: BLE001
        failures.append(("train_sft renderer", repr(exc)[:200]))

    try:
        from aaip.eval.golden_250_runner import EVAL_CACHE_VERSION, load_golden_eval_250

        n = len(load_golden_eval_250())
        assert n == 250, n
        print(f"golden lock OK: {n} prompts | cache {EVAL_CACHE_VERSION}", flush=True)
    except Exception as exc:  # noqa: BLE001
        failures.append(("golden lock", repr(exc)[:200]))

    if failures:
        print("\nSELFTEST_FAILED", flush=True)
        for name, err in failures:
            print(f" - {name}: {err}", flush=True)
        print("fix: pip install -r requirements-train.txt", flush=True)
        return 1
    print("\nSELFTEST_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
