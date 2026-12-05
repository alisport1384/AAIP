"""Print the *training* capability of this machine - measured, never assumed.

The user's second requirement is "trainability". The honest answer depends on where the training
runs, so this script reports the facts that decide it:

  * PyTorch has NO wheel for 32-bit ARM (`armv7l`) - verified with
    `pip download torch --platform manylinux_2_28_armv7l` -> "No matching distribution found".
    So a 32-bit device can RUN the model (see scripts/aaip_build_armv7.sh) but cannot train it.
  * 64-bit hosts (x86_64, aarch64) have wheels -> training happens there, and the artifact that
    travels to the 32-bit device is the GGUF.

Exit code is 0 only when training is actually possible here.
"""

from __future__ import annotations

import json
import platform
import shutil
import sys


def main() -> int:
    uname = platform.machine()
    ptr = 8 if sys.maxsize > 2**32 else 4
    torch_ver = "missing"
    try:
        import torch  # type: ignore

        torch_ver = torch.__version__
    except Exception:  # pragma: no cover - torch may be absent on a minimal runner
        pass

    try:
        import importlib.util

        spec = importlib.util.find_spec("aaip.training.train_sft")
        if spec is None:
            raise ModuleNotFoundError("aaip.training.train_sft")
        # Import for real: an importable module is the only claim worth making.
        import aaip.training.train_sft as _trainer  # noqa: F401  # type: ignore

        trainer_path = f"importable: {_trainer.__file__}"
    except Exception as exc:  # pragma: no cover - depends on the runner
        trainer_path = f"aaip.training.train_sft NOT importable ({type(exc).__name__})"

    trainable = bool(ptr == 8 and torch_ver != "missing")
    report = {
        "machine": uname,
        "pointer_bits": ptr * 8,
        "torch": torch_ver,
        "trainer": trainer_path,
        "python": sys.version.split()[0],
        "gcc": shutil.which("gcc") or shutil.which("clang") or "none",
        "trainable_here": trainable,
        "why": (
            "64-bit host with torch: training runs here"
            if trainable
            else "32-bit ABI or missing torch: this machine can RUN the GGUF but not TRAIN "
            "(PyPI ships no torch wheel for armv7l; aarch64/x86_64 do)"
        ),
        "shipping_path": "train on a 64-bit host -> export GGUF -> run on armeabi-v7a",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if trainable else 3


if __name__ == "__main__":
    raise SystemExit(main())
