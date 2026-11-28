"""Hardware-safe precision resolution for Qwen2.5-0.5B-Instruct fine-tuning.

Prevents two classic GPU fine-tuning bugs discovered in Phase 1 research:
1. PyTorch's `torch.cuda.is_bf16_supported()` can return True on NVIDIA T4 (sm_75)
   due to software emulation (`including_emulation=True`), causing slowdowns or crashes.
   We check hardware compute capability directly (`major >= 8` for Ampere/Ada/Hopper).
2. Loading base weights directly in `float16` on T4/P100 and updating them causes
   numeric fragility and token-collapse ("systemsystem..."). On pre-Ampere GPUs we
   load 0.5B weights in `float32` (~2 GB VRAM) and use AMP `fp16=True` in Trainer so
   master weights remain `float32`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PrecisionPlan:
    """Resolved hardware precision configuration for training."""

    device: str
    has_native_bf16: bool
    load_dtype_name: str  # "bfloat16" | "float32"
    bf16: bool
    fp16: bool
    use_cpu: bool
    pad_to_multiple_of: int
    reason: str

    def torch_load_dtype(self) -> Any:
        import torch

        if self.load_dtype_name == "bfloat16":
            return torch.bfloat16
        if self.load_dtype_name == "float16":
            return torch.float16
        return torch.float32


def detect_cuda_capability() -> tuple[bool, tuple[int, int] | None]:
    """Inspect active CUDA device without relying on emulated bf16 checks."""
    import torch

    if not torch.cuda.is_available():
        return False, None
    major, minor = torch.cuda.get_device_capability(0)
    return True, (int(major), int(minor))


def resolve_precision_plan(
    mode: str = "auto",
    *,
    cuda_available: bool | None = None,
    compute_capability: tuple[int, int] | None = None,
) -> PrecisionPlan:
    """Determine safe base-model load dtype and Trainer AMP flags.

    Args:
        mode: "auto", "bf16", "fp16", or "fp32" / "cpu".
        cuda_available: Optional override for deterministic offline testing.
        compute_capability: Optional (major, minor) override for testing T4/P100/L4/A100.
    """
    normalized_mode = (mode or "auto").strip().lower()
    if normalized_mode not in {"auto", "bf16", "fp16", "fp32", "cpu"}:
        raise ValueError(
            f"Unsupported precision_mode={mode!r}. Expected one of: auto, bf16, fp16, fp32, cpu."
        )

    if cuda_available is None:
        cuda_available, detected_cc = detect_cuda_capability()
        if compute_capability is None:
            compute_capability = detected_cc

    if normalized_mode == "cpu" or not cuda_available:
        if normalized_mode in {"bf16", "fp16"} and not cuda_available:
            raise ValueError(
                f"precision_mode={normalized_mode!r} requested, but no CUDA GPU is available. "
                "Use precision_mode='auto' or 'cpu' for CPU smoke tests."
            )
        return PrecisionPlan(
            device="cpu",
            has_native_bf16=False,
            load_dtype_name="float32",
            bf16=False,
            fp16=False,
            use_cpu=True,
            pad_to_multiple_of=1,
            reason="CPU mode: float32 for safe smoke testing without GPU.",
        )

    major = compute_capability[0] if compute_capability is not None else 0
    minor = compute_capability[1] if compute_capability is not None else 0
    has_native_bf16 = major >= 8  # Ampere (sm_80+), Ada (sm_89), Hopper (sm_90)

    if normalized_mode == "bf16":
        if not has_native_bf16:
            raise ValueError(
                f"Native bfloat16 requires CUDA compute capability >= 8.0 (Ampere+), "
                f"but detected sm_{major}{minor} (e.g. T4/P100). "
                "Use precision_mode='auto' (fp32 base + fp16 AMP) to prevent crashes or slow emulation."
            )
        return PrecisionPlan(
            device="cuda",
            has_native_bf16=True,
            load_dtype_name="bfloat16",
            bf16=True,
            fp16=False,
            use_cpu=False,
            pad_to_multiple_of=8,
            reason=f"Explicit native bf16 on CUDA sm_{major}{minor}.",
        )

    if normalized_mode == "fp16":
        return PrecisionPlan(
            device="cuda",
            has_native_bf16=has_native_bf16,
            load_dtype_name="float32",
            bf16=False,
            fp16=True,
            use_cpu=False,
            pad_to_multiple_of=8,
            reason=(
                f"Explicit fp16 AMP on CUDA sm_{major}{minor}: base loaded in fp32 "
                "so Trainer keeps fp32 master weights and avoids fp16 gradient collapse."
            ),
        )

    if normalized_mode == "fp32":
        return PrecisionPlan(
            device="cuda",
            has_native_bf16=has_native_bf16,
            load_dtype_name="float32",
            bf16=False,
            fp16=False,
            use_cpu=False,
            pad_to_multiple_of=8,
            reason=f"Explicit full fp32 on CUDA sm_{major}{minor}.",
        )

    # Auto mode
    if has_native_bf16:
        return PrecisionPlan(
            device="cuda",
            has_native_bf16=True,
            load_dtype_name="bfloat16",
            bf16=True,
            fp16=False,
            use_cpu=False,
            pad_to_multiple_of=8,
            reason=f"Auto-selected native bf16 on CUDA sm_{major}{minor} (Ampere+).",
        )

    return PrecisionPlan(
        device="cuda",
        has_native_bf16=False,
        load_dtype_name="float32",
        bf16=False,
        fp16=True,
        use_cpu=False,
        pad_to_multiple_of=8,
        reason=(
            f"Auto-selected fp32 base + fp16 AMP on pre-Ampere CUDA sm_{major}{minor} "
            "(T4/P100 safe; avoids emulated bf16 and fp16 weight collapse)."
        ),
    )
