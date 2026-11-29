"""Lightweight CPU/GPU GGUF Inference Backend (`llama-cpp-python`) for AAIP Phase 7.

Implements the same `GenerationBackend` protocol as `HuggingFaceGenerationBackend`,
allowing AAIP's continuous multi-turn engine AND Phase-6 FastAPI Web App to run
quantized `AAIP-Qwen2.5-0.5B` GGUF (`Q8_0` / `Q5_K_M` / `Q4_K_M`) smoothly on CPU-only
cloud tiers (Hugging Face Spaces CPU, Colab CPU) with ~400–650 MB RAM footprint!
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aaip.inference.chat_engine import SamplingProfile
from aaip.training.export_gguf import inspect_gguf_header


def format_qwen_chatml_prompt(
    messages: list[dict[str, str]],
    *,
    prefill_prefix: str = "",
) -> str:
    """Render standard Qwen2.5 ChatML prompt string for deterministic GGUF completion."""
    parts: list[str] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    if prefill_prefix:
        parts.append(prefill_prefix)
    return "".join(parts)


class GGUFGenerationBackend:
    """`llama-cpp-python` runner for quantized AAIP GGUF models."""

    def __init__(
        self,
        gguf_path: str | Path,
        *,
        n_ctx: int = 4096,
        n_threads: int | None = None,
        n_gpu_layers: int = 0,
        verbose: bool = False,
        _llama_instance: Any | None = None,
    ) -> None:
        self.gguf_path = Path(gguf_path)
        self.n_ctx = int(n_ctx)
        if _llama_instance is not None:
            self._llm = _llama_instance
            return

        # Validate GGUF binary header before handing to C++ runtime
        inspect_gguf_header(self.gguf_path)

        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise ImportError(
                "Cannot load GGUF backend: install `llama-cpp-python` "
                "(`pip install llama-cpp-python`)."
            ) from exc

        kwargs: dict[str, Any] = {
            "model_path": str(self.gguf_path),
            "n_ctx": self.n_ctx,
            "n_gpu_layers": int(n_gpu_layers),
            "verbose": bool(verbose),
        }
        if n_threads is not None and n_threads > 0:
            kwargs["n_threads"] = int(n_threads)
        self._llm = Llama(**kwargs)

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        sampling: SamplingProfile,
        prefill_prefix: str = "",
    ) -> str:
        prompt = format_qwen_chatml_prompt(messages, prefill_prefix=prefill_prefix)
        out = self._llm(
            prompt,
            max_tokens=sampling.max_new_tokens,
            temperature=sampling.temperature if sampling.do_sample else 0.0,
            top_p=sampling.top_p,
            top_k=sampling.top_k,
            repeat_penalty=sampling.repetition_penalty,
            stop=["<|im_end|>", "<|endoftext|>"],
            echo=False,
        )
        choices = out.get("choices") or [{}]
        return str(choices[0].get("text") or "").strip()
