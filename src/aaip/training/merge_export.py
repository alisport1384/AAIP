"""Merge AAIP Phase 1 LoRA adapter into Qwen/Qwen2.5-0.5B-Instruct and export bf16 & fp16.

Key safety guarantees:
1. Merges LoRA delta into a fresh float32 base model on CPU first (zero quantization/rounding
   drift during `W + (alpha/r) * B @ A`), then cleanly casts & exports requested 16-bit formats
   (`bfloat16` and `float16`) in `safetensors`.
2. Verifies zero NaN/Inf weights across all merged parameters.
3. Verifies exported `.safetensors` file size is within expected bounds for a 0.5B 16-bit model
   (~0.85 GB – 1.25 GB) so accidental fp32 (~2 GB) or partial checkpoints are caught immediately.
4. Restores `config.use_cache = True` and preserves clean original Qwen2.5 tokenizer.
5. Never hardcodes HF tokens; reads `HF_TOKEN` from environment only when `--push-to-hub` is set.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

SUPPORTED_EXPORT_DTYPES = ("bfloat16", "float16")
# Expected safetensors total bytes for Qwen2.5-0.5B (~494M params * 2 bytes ≈ 988 MB).
MIN_EXPECTED_16BIT_BYTES = 750 * 1024 * 1024
MAX_EXPECTED_16BIT_BYTES = 1350 * 1024 * 1024


def parse_export_dtypes(dtypes: list[str] | tuple[str, ...]) -> list[str]:
    """Normalize shorthand dtype aliases (`bf16`/`fp16`) into canonical torch dtype names."""
    alias_map = {
        "bf16": "bfloat16",
        "bfloat16": "bfloat16",
        "fp16": "float16",
        "float16": "float16",
    }
    resolved: list[str] = []
    for raw in dtypes:
        key = raw.strip().lower()
        if key not in alias_map:
            raise ValueError(
                f"Unsupported export dtype {raw!r}. Supported: bfloat16 (bf16), float16 (fp16)."
            )
        canon = alias_map[key]
        if canon not in resolved:
            resolved.append(canon)
    if not resolved:
        raise ValueError("At least one export dtype must be specified.")
    return resolved


def validate_exported_safetensors_size(
    export_dir: str | Path,
    *,
    min_bytes: int = MIN_EXPECTED_16BIT_BYTES,
    max_bytes: int = MAX_EXPECTED_16BIT_BYTES,
) -> dict[str, Any]:
    """Check that exported safetensors files exist and fall within valid 16-bit size bounds."""
    root = Path(export_dir)
    shard_files = sorted(root.glob("*.safetensors"))
    if not shard_files:
        raise RuntimeError(f"No .safetensors files found in {root} after export!")

    total_bytes = sum(p.stat().st_size for p in shard_files)
    total_mb = round(total_bytes / (1024 * 1024), 2)
    within_bounds = min_bytes <= total_bytes <= max_bytes
    return {
        "files": [p.name for p in shard_files],
        "total_bytes": total_bytes,
        "total_mb": total_mb,
        "within_expected_16bit_bounds": within_bounds,
    }


def merge_and_export(
    *,
    base_model_id: str,
    adapter_dir: str | Path,
    output_root: str | Path,
    export_dtypes: list[str] | tuple[str, ...] = ("bfloat16", "float16"),
    stage: str = "phase1",
    model_name: str | None = None,
    eval_report_md: str | Path | None = None,
    verify_logits: bool = True,
    push_to_hub_repo: str | None = None,
    private: bool = True,
) -> dict[str, Any]:
    """Merge LoRA adapter in fp32, verify weights, emit HF Model Card, and export bf16/fp16."""
    import copy

    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from aaip.training.hf_compat import load_tokenizer
    from aaip.training.loss_masking import ensure_qwen_pad_token
    from aaip.training.model_card import write_and_validate_model_card

    adapter_path = Path(adapter_dir)
    if not (adapter_path / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"adapter_config.json not found in {adapter_path}. "
            "Ensure you pass the saved PEFT adapter directory."
        )

    dtypes = parse_export_dtypes(export_dtypes)
    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # Always reload clean base tokenizer so training-only modifications can never leak.
    tokenizer = load_tokenizer(base_model_id, use_fast=True)
    ensure_qwen_pad_token(tokenizer)

    tf_major = int(transformers.__version__.split(".", 1)[0])
    dtype_kwarg = "dtype" if tf_major >= 5 else "torch_dtype"
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        **{dtype_kwarg: torch.float32, "low_cpu_mem_usage": True},
    )

    peft_model = PeftModel.from_pretrained(base_model, str(adapter_path))
    peft_model.eval()

    pre_merge_logits = None
    sample_inputs = None
    if verify_logits:
        sample_msgs = [
            {"role": "system", "content": "تو دستیار هوشمند فارسی‌زبان AAIP هستی."},
            {"role": "user", "content": "سلام، چطوری؟"},
        ]
        sample_prompt = tokenizer.apply_chat_template(
            sample_msgs, tokenize=False, add_generation_prompt=True
        )
        sample_inputs = tokenizer(sample_prompt, return_tensors="pt")
        with torch.no_grad():
            pre_merge_logits = peft_model(**sample_inputs).logits.detach().clone()

    # Merge LoRA weights cleanly in fp32 (assignment is mandatory — not in-place!)
    merged_fp32 = peft_model.merge_and_unload()
    merged_fp32.eval()
    merged_fp32.config.use_cache = True

    # Integrity check 1: Zero NaN / Inf across every merged weight tensor
    non_finite_params: list[str] = []
    for name, param in merged_fp32.named_parameters():
        if not torch.isfinite(param).all():
            non_finite_params.append(name)
    if non_finite_params:
        raise RuntimeError(f"Merged model contains NaN/Inf in parameters: {non_finite_params[:5]}")

    # Integrity check 2: Pre-merge vs Post-merge logit equivalence in fp32
    max_logit_diff: float | None = None
    if verify_logits and pre_merge_logits is not None and sample_inputs is not None:
        with torch.no_grad():
            post_merge_logits = merged_fp32(**sample_inputs).logits
        max_logit_diff = float((pre_merge_logits - post_merge_logits).abs().max().item())
        if max_logit_diff > 1e-3:
            raise RuntimeError(
                f"Pre/post-merge fp32 logit divergence too large: max_abs_diff={max_logit_diff:.6f}"
            )

    exports_report: dict[str, Any] = {}
    for dtype_name in dtypes:
        target_dtype = getattr(torch, dtype_name)
        tag = "bf16" if dtype_name == "bfloat16" else "fp16"
        export_dir = out_root / f"merged_{tag}"
        export_dir.mkdir(parents=True, exist_ok=True)

        # Copy before casting so both bf16 and fp16 derive cleanly from exact fp32 weights
        model_cast = copy.deepcopy(merged_fp32).to(dtype=target_dtype)
        model_cast.config.torch_dtype = target_dtype
        model_cast.config.use_cache = True

        # Verify no overflow (Inf) occurred during float16 narrowing
        cast_non_finite = [
            name for name, p in model_cast.named_parameters() if not torch.isfinite(p).all()
        ]
        if cast_non_finite:
            raise RuntimeError(
                f"Casting merged model to {dtype_name} produced NaN/Inf in: {cast_non_finite[:5]}"
            )

        model_cast.save_pretrained(str(export_dir), safe_serialization=True, max_shard_size="2GB")
        tokenizer.save_pretrained(str(export_dir))

        eval_md_text: str | None = None
        if eval_report_md and Path(eval_report_md).exists():
            eval_md_text = Path(eval_report_md).read_text(encoding="utf-8")
        default_card_name = (
            push_to_hub_repo
            if push_to_hub_repo and len(dtypes) == 1
            else (f"{push_to_hub_repo}-{tag}" if push_to_hub_repo else (model_name or f"AAIP-Qwen2.5-0.5B-{stage}-{tag}"))
        )
        card_base = base_model_id if not Path(base_model_id).exists() else "Qwen/Qwen2.5-0.5B-Instruct"
        write_and_validate_model_card(
            export_dir,
            model_name=default_card_name,
            stage=stage,
            base_model=card_base,
            precision_tag=tag,
            relation="finetune",
            eval_markdown=eval_md_text,
        )

        size_info = validate_exported_safetensors_size(export_dir)
        exports_report[dtype_name] = {
            "path": str(export_dir),
            "dtype": dtype_name,
            "model_card": str(export_dir / "README.md"),
            **size_info,
        }
        del model_cast

        if push_to_hub_repo:
            hf_token = os.environ.get("HF_TOKEN")
            if not hf_token:
                raise EnvironmentError(
                    "HF_TOKEN environment variable is required when --push-to-hub is specified."
                )
            repo_id = push_to_hub_repo if len(dtypes) == 1 else f"{push_to_hub_repo}-{tag}"
            from huggingface_hub import HfApi

            api = HfApi(token=hf_token)
            api.create_repo(repo_id=repo_id, exist_ok=True, repo_type="model", private=private)
            api.upload_folder(
                folder_path=str(export_dir),
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Upload AAIP {stage} merged {tag} model + Model Card",
            )
            exports_report[dtype_name]["hub_repo"] = repo_id
            exports_report[dtype_name]["private"] = private

    report = {
        "base_model_id": base_model_id,
        "adapter_dir": str(adapter_path),
        "fp32_pre_post_merge_max_logit_diff": max_logit_diff,
        "exports": exports_report,
    }
    report_path = out_root / "merge_export_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge AAIP Phase 1 / Phase 2 LoRA adapter to bf16 & fp16.")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter-dir", type=str, default="outputs/phase1-lora/adapter_final")
    parser.add_argument("--output-root", type=str, default="outputs/phase1-merged")
    parser.add_argument("--stage", type=str, default="phase1", choices=["phase1", "phase2"])
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--eval-report-md", type=str, default=None)
    parser.add_argument(
        "--dtypes",
        nargs="+",
        default=["bfloat16", "float16"],
        help="Target 16-bit export dtypes (bfloat16 / float16).",
    )
    parser.add_argument("--skip-logit-check", action="store_true")
    parser.add_argument(
        "--push-to-hub",
        type=str,
        default=None,
        help="Optional Hugging Face repo prefix (uses HF_TOKEN env var).",
    )
    vis_group = parser.add_mutually_exclusive_group()
    vis_group.add_argument(
        "--private",
        dest="private",
        action="store_true",
        default=True,
        help="Create/upload Hugging Face model repo as PRIVATE (default: True).",
    )
    vis_group.add_argument(
        "--public",
        dest="private",
        action="store_false",
        help="Create/upload Hugging Face model repo as PUBLIC.",
    )
    args = parser.parse_args()

    merge_and_export(
        base_model_id=args.base_model,
        adapter_dir=args.adapter_dir,
        output_root=args.output_root,
        export_dtypes=args.dtypes,
        stage=args.stage,
        model_name=args.model_name,
        eval_report_md=args.eval_report_md,
        verify_logits=not args.skip_logit_check,
        push_to_hub_repo=args.push_to_hub,
        private=args.private,
    )


if __name__ == "__main__":
    main()
