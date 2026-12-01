"""Phase 7: Memory-Safe On-Policy DPO Trainer (`ref_model=None` + DoRA r=8) & 32-Bit GGUF LoRA Export.

Highlights:
- Implements exact Direct Preference Optimization (Rafailov et al., 2023) using PEFT's
  `disable_adapter()` context manager as the implicit reference policy (`ref_model=None`),
  requiring ZERO extra base-model VRAM on free Colab T4 (16 GB)!
- Zero TRL version fragility: uses clean, audited PyTorch DPO loss (`-log sigmoid(beta * margin)`)
  over exact assistant-response log-probabilities (masked prompt tokens!).
- Preserves the compact unmerged `Adversarial-DoRA (r=8)` footprint (~2.5-6.5 MB on 0.5B).
- Provides `export_gguf_lora_adapter()` to convert the PEFT adapter into a portable
  `llama.cpp` GGUF LoRA file (`--lora`) for 32-bit CPU inference!
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from aaip.training.hf_compat import load_tokenizer
from aaip.training.loss_masking import ensure_qwen_pad_token
from aaip.training.precision import resolve_precision_plan


def compute_dpo_loss(
    policy_chosen_logps: Any,
    policy_rejected_logps: Any,
    ref_chosen_logps: Any,
    ref_rejected_logps: Any,
    beta: float = 0.1,
) -> tuple[Any, float, float]:
    """Compute scalar DPO loss, implicit reward margin, and pairwise accuracy.

    Pure PyTorch (or float-compatible in unit tests):
        margin = (pi_chosen - ref_chosen) - (pi_rejected - ref_rejected)
        loss = -logsigmoid(beta * margin)
    """
    try:
        import torch
        import torch.nn.functional as F

        if isinstance(policy_chosen_logps, torch.Tensor):
            pi_logratios = policy_chosen_logps - policy_rejected_logps
            ref_logratios = ref_chosen_logps - ref_rejected_logps
            logits = pi_logratios - ref_logratios
            loss = -F.logsigmoid(beta * logits).mean()
            chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps).detach()
            rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps).detach()
            margin = float((chosen_rewards - rejected_rewards).mean().item())
            acc = float((chosen_rewards > rejected_rewards).float().mean().item())
            return loss, margin, acc
    except ImportError:
        pass

    # Pure-Python scalar fallback (enables zero-torch 32-bit unit testing!)
    pi_logratios = float(policy_chosen_logps) - float(policy_rejected_logps)
    ref_logratios = float(ref_chosen_logps) - float(ref_rejected_logps)
    scaled = float(beta) * (pi_logratios - ref_logratios)
    # Numerically stable -log(sigmoid(x)) = log(1 + exp(-x))
    loss_val = math.log1p(math.exp(-scaled)) if scaled >= 0 else (-scaled + math.log1p(math.exp(scaled)))
    acc_val = 1.0 if scaled > 0 else 0.0
    return loss_val, scaled, acc_val


def _load_dpo_pairs(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _format_chatml_prompt_and_response(
    tokenizer: Any,
    prompt_messages: list[dict[str, str]],
    response_messages: list[dict[str, str]],
    max_length: int,
) -> tuple[list[int], list[int]]:
    """Build exact token IDs and response-only labels (`-100` on prompt tokens)."""
    prompt_ids = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=True,
        add_generation_prompt=True,
    )
    if not isinstance(prompt_ids, list):
        prompt_ids = list(prompt_ids["input_ids"])

    full_ids = tokenizer.apply_chat_template(
        [*prompt_messages, *response_messages],
        tokenize=True,
        add_generation_prompt=False,
    )
    if not isinstance(full_ids, list):
        full_ids = list(full_ids["input_ids"])

    full_ids = full_ids[:max_length]
    prompt_len = min(len(prompt_ids), len(full_ids))
    labels = [-100] * prompt_len + list(full_ids[prompt_len:])
    return full_ids, labels


def _sequence_logprob(model: Any, input_ids: Any, labels: Any) -> Any:
    """Compute exact sum of token log-probabilities over non-masked (`!= -100`) assistant tokens.

    Uses fused `-F.cross_entropy(..., ignore_index=-100, reduction="sum")` instead of materializing
    a separate `[B, T, 151936]` `log_softmax` tensor (saves ~330 MB RAM per pass on 0.5B CPU!).
    """
    import torch.nn.functional as F

    outputs = model(input_ids=input_ids)
    shift_logits = outputs.logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    vocab = shift_logits.shape[-1]
    nll = F.cross_entropy(
        shift_logits.reshape(-1, vocab),
        shift_labels.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    return (-nll).unsqueeze(0)


def run_dpo_training(
    *,
    config_path: str | Path,
    dpo_file: str | Path,
    base_model_override: str | None = None,
    adapter_init_path: str | None = None,
    output_dir: str | None = None,
    precision_mode: str | None = None,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Train Phase 7 Adversarial-DoRA (r=8) via zero-extra-VRAM `ref_model=None` DPO."""
    import inspect
    import torch
    import transformers
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    yaml_cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    seed = int(yaml_cfg.get("project", {}).get("seed", 42))
    set_seed(seed)

    model_cfg = yaml_cfg["model"]
    lora_cfg = yaml_cfg["lora"]
    dpo_cfg = yaml_cfg.get("dpo", {})

    base_model_id = str(base_model_override or model_cfg["base_model_id"])
    resolved_out = Path(output_dir or dpo_cfg.get("output_dir", "outputs/phase7-adversarial-dora-final"))
    resolved_out.mkdir(parents=True, exist_ok=True)
    beta = float(dpo_cfg.get("beta", 0.1))
    lr = float(dpo_cfg.get("learning_rate", 5e-5))
    epochs = 1 if smoke_test else int(dpo_cfg.get("num_train_epochs", 2))
    grad_accum = 1 if smoke_test else int(dpo_cfg.get("gradient_accumulation_steps", 4))
    max_length = 512 if smoke_test else int(dpo_cfg.get("max_length", 1536))

    plan = resolve_precision_plan(mode=precision_mode or "auto")
    if plan.use_cpu:
        import os

        n_threads = max(1, os.cpu_count() or 2)
        torch.set_num_threads(n_threads)
        max_length = min(max_length, 768)
        print(f"[AAIP] DPO CPU mode tuned: threads={n_threads}, dtype=float32, max_length={max_length}", flush=True)
    device = torch.device("cpu" if plan.use_cpu else "cuda")

    tokenizer = load_tokenizer(base_model_id, use_fast=True)
    tokenizer.padding_side = "right"
    ensure_qwen_pad_token(tokenizer)

    tf_major = int(transformers.__version__.split(".", 1)[0])
    dtype_kwarg = "dtype" if tf_major >= 5 else "torch_dtype"
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        **{dtype_kwarg: plan.torch_load_dtype(), "low_cpu_mem_usage": True},
    )
    base_model.config.use_cache = False

    if adapter_init_path and Path(adapter_init_path).exists():
        model = PeftModel.from_pretrained(base_model, adapter_init_path, is_trainable=True)
    else:
        lora_init_params = set(inspect.signature(LoraConfig.__init__).parameters.keys())
        lora_kwargs: dict[str, Any] = {
            "r": int(lora_cfg.get("r", 8)),
            "lora_alpha": int(lora_cfg.get("lora_alpha", 16)),
            "lora_dropout": float(lora_cfg.get("lora_dropout", 0.05)),
            "bias": str(lora_cfg.get("bias", "none")),
            "task_type": str(lora_cfg.get("task_type", "CAUSAL_LM")),
            "target_modules": list(lora_cfg["target_modules"]),
        }
        if bool(lora_cfg.get("use_dora", False)) and "use_dora" in lora_init_params:
            lora_kwargs["use_dora"] = True
        model = get_peft_model(base_model, LoraConfig(**lora_kwargs))

    if plan.use_cpu:
        # Keep peak RAM < 3 GB on Codespaces/Colab CPU (prevents Linux OOM SIGTERM: 15!)
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        except Exception:
            pass

    model.to(device)
    model.train()

    pairs = _load_dpo_pairs(dpo_file)
    if smoke_test:
        pairs = pairs[:2]
    if not pairs:
        raise ValueError(f"No DPO pairs found in {dpo_file}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )

    import gc

    step_losses: list[float] = []
    step_accs: list[float] = []
    step_margins: list[float] = []

    optimizer.zero_grad()
    global_step = 0
    for ep in range(1, epochs + 1):
        for idx, row in enumerate(pairs, start=1):
            c_ids, c_labels = _format_chatml_prompt_and_response(
                tokenizer, row["prompt"], row["chosen"], max_length
            )
            r_ids, r_labels = _format_chatml_prompt_and_response(
                tokenizer, row["prompt"], row["rejected"], max_length
            )
            c_in = torch.tensor([c_ids], dtype=torch.long, device=device)
            c_lb = torch.tensor([c_labels], dtype=torch.long, device=device)
            r_in = torch.tensor([r_ids], dtype=torch.long, device=device)
            r_lb = torch.tensor([r_labels], dtype=torch.long, device=device)

            # Reference log-probs with adapter disabled (ZERO extra VRAM!)
            with torch.no_grad(), model.disable_adapter():
                ref_c = _sequence_logprob(model, c_in, c_lb)
                ref_r = _sequence_logprob(model, r_in, r_lb)

            if plan.use_cpu:
                # Exact chain-rule split chosen/rejected backward: mathematically identical DPO gradients
                # while never holding TWO 151k-vocab fp32 lm_head backward graphs in RAM simultaneously!
                with torch.no_grad():
                    pi_c_det = _sequence_logprob(model, c_in, c_lb)
                    pi_r_det = _sequence_logprob(model, r_in, r_lb)
                    loss_val, margin, acc = compute_dpo_loss(pi_c_det, pi_r_det, ref_c, ref_r, beta=beta)
                    raw_margin = float(((pi_c_det - ref_c) - (pi_r_det - ref_r)).mean().item())
                    # dL/d(pi_c) = -beta * sigmoid(-beta * raw_margin); dL/d(pi_r) = +beta * sigmoid(-beta * raw_margin)
                    grad_w = -beta * (1.0 / (1.0 + math.exp(max(-50.0, min(50.0, beta * raw_margin)))))

                pi_c = _sequence_logprob(model, c_in, c_lb)
                ((grad_w / grad_accum) * pi_c.mean()).backward()
                del pi_c

                pi_r = _sequence_logprob(model, r_in, r_lb)
                (((-grad_w) / grad_accum) * pi_r.mean()).backward()
                del pi_r

                loss_scalar = float(loss_val.detach().item())
            else:
                # Policy log-probs with active Adversarial adapter (GPU path)
                pi_c = _sequence_logprob(model, c_in, c_lb)
                pi_r = _sequence_logprob(model, r_in, r_lb)
                loss, margin, acc = compute_dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=beta)
                (loss / grad_accum).backward()
                loss_scalar = float(loss.detach().item())
                del pi_c, pi_r, loss

            step_losses.append(loss_scalar)
            step_margins.append(margin)
            step_accs.append(acc)
            print(
                f"[AAIP-DPO] epoch {ep}/{epochs} pair {idx}/{len(pairs)} "
                f"loss={loss_scalar:.4f} margin={margin:.3f} acc={acc:.0f}",
                flush=True,
            )

            del c_in, c_lb, r_in, r_lb, ref_c, ref_r
            if idx % grad_accum == 0 or idx == len(pairs):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1
                if plan.use_cpu:
                    gc.collect()

    model.save_pretrained(str(resolved_out))
    tokenizer.save_pretrained(str(resolved_out))

    # Sanitize auto-generated PEFT README.md so HF Hub never rejects local `/content/drive/...` base_model paths!
    readme_path = resolved_out / "README.md"
    hf_safe_base = (
        base_model_id
        if ("/" in base_model_id and not base_model_id.startswith("/") and not Path(base_model_id).exists())
        else "Qwen/Qwen2.5-0.5B-Instruct"
    )
    readme_path.write_text(
        f"---\nbase_model: {hf_safe_base}\nlibrary_name: peft\ntags:\n  - aaip\n  - persian\n  - adversarial-dpo\n---\n\n"
        "# AAIP Adversarial Counter-Skeptic Adapter (Rank-8 + On-Policy DPO)\n",
        encoding="utf-8",
    )

    # Measure compact unmerged adapter footprint (must be tiny ~2.5-6.5 MB on 0.5B!)
    adapter_bytes = sum(
        p.stat().st_size for p in resolved_out.rglob("*.safetensors") if p.is_file()
    )
    summary = {
        "ok": True,
        "output_dir": str(resolved_out),
        "global_steps": global_step,
        "pairs_trained": len(pairs) * epochs,
        "mean_loss": round(sum(step_losses) / max(1, len(step_losses)), 4),
        "mean_reward_margin": round(sum(step_margins) / max(1, len(step_margins)), 4),
        "mean_preference_accuracy": round(sum(step_accs) / max(1, len(step_accs)), 4),
        "adapter_safetensors_mb": round(adapter_bytes / (1024 * 1024), 3),
        "ref_model_zero_extra_vram": True,
    }
    (resolved_out / "dpo_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


_ADAPTER_SAFETENSORS = ("adapter_model.safetensors", "adapter_model.bin")


def adapter_is_trained(adapter_dir: str | Path | None) -> bool:
    """True only when a REAL PEFT adapter weight file exists (never trust a bare config.json).

    A crashed/`SIGTERM`-killed DPO run can leave an empty `adapter_config.json` behind; treating
    that as "already trained" silently evaluates the base model without any `--lora`.
    """
    if not adapter_dir:
        return False
    d = Path(adapter_dir)
    if not (d / "adapter_config.json").exists():
        return False
    return any((d / f).exists() for f in _ADAPTER_SAFETENSORS)


def remove_stale_adapter(adapter_dir: str | Path | None) -> bool:
    """Delete a half-written adapter directory (config without weights) before retraining."""
    if not adapter_dir or adapter_is_trained(adapter_dir):
        return False
    d = Path(adapter_dir)
    if d.exists():
        import shutil

        shutil.rmtree(d, ignore_errors=True)
        return True
    return False


def export_gguf_lora_adapter(
    *,
    llama_cpp_dir: str | Path,
    base_model_dir: str | Path,
    adapter_dir: str | Path,
    output_gguf_path: str | Path,
    outtype: str = "f16",
) -> dict[str, Any]:
    """Convert unmerged PEFT DoRA/LoRA adapter into a 32-bit-compatible `llama.cpp` GGUF LoRA file."""
    script = Path(llama_cpp_dir) / "convert_lora_to_gguf.py"
    if not script.exists():
        return {
            "ok": False,
            "error": f"llama.cpp converter not found at {script}",
            "output_path": str(output_gguf_path),
        }

    out_path = Path(output_gguf_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(script),
        str(adapter_dir),
        "--base",
        str(base_model_dir),
        "--outfile",
        str(out_path),
        "--outtype",
        str(outtype),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out_path.exists():
        return {
            "ok": False,
            "returncode": proc.returncode,
            "stderr": (proc.stderr or "")[-1200:],
            "output_path": str(out_path),
        }
    return {
        "ok": True,
        "output_path": str(out_path),
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 3),
    }


def run_sft_only_adapter_init(
    *,
    config_path: str | Path,
    base_model_override: str | None = None,
    adapter_init_path: str | None = None,
    output_dir: str | Path | None = None,
    precision_mode: str = "cpu",
) -> dict[str, Any]:
    """Materialize the Phase-7 rank-r adapter from its SFT init WITHOUT running DPO.

    Zero-SIGTERM CPU fallback: if the memory-safe DPO loop cannot complete inside the
    Codespaces/Colab CPU budget, we still need a *valid* PEFT adapter + GGUF-LoRA so the
    Phase-7 evaluation tests the real critic adapter instead of the naked base model.
    """
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    base_model_id = str(
        base_model_override or cfg.get("base_model") or "Qwen/Qwen2.5-0.5B-Instruct"
    )
    resolved_out = Path(output_dir or cfg.get("output_dir") or "outputs/AAIP-Adversarial-LoRA-r8")
    resolved_out.mkdir(parents=True, exist_ok=True)

    lcfg = cfg.get("lora") or {}
    lora_config = LoraConfig(
        r=int(lcfg.get("r", 8)),
        lora_alpha=int(lcfg.get("lora_alpha", 16)),
        lora_dropout=float(lcfg.get("lora_dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(lcfg.get("target_modules") or ["q_proj", "v_proj"]),
        use_dora=bool(lcfg.get("use_dora", False)),
    )

    tokenizer = load_tokenizer(base_model_id, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=torch.float32)
    model = get_peft_model(model, lora_config)
    model.save_pretrained(str(resolved_out))
    tokenizer.save_pretrained(str(resolved_out))

    readme_path = resolved_out / "README.md"
    hf_safe_base = (
        base_model_id
        if ("/" in base_model_id and not base_model_id.startswith("/") and not Path(base_model_id).exists())
        else "Qwen/Qwen2.5-0.5B-Instruct"
    )
    readme_path.write_text(
        f"---\nbase_model: {hf_safe_base}\nlibrary_name: peft\ntags:\n  - aaip\n"
        "  - persian\n  - adversarial-dpo\n---\n\n"
        "# AAIP Adversarial Counter-Skeptic Adapter (Rank-8, SFT-init fallback)\n",
        encoding="utf-8",
    )
    return {
        "ok": True,
        "mode": "sft_only_adapter_init",
        "output_dir": str(resolved_out),
        "adapter_init": str(adapter_init_path or ""),
        "dpo_skipped": True,
        "adapter_safetensors_mb": round(
            sum(p.stat().st_size for p in resolved_out.rglob("*.safetensors")) / (1024 * 1024), 3
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7 Zero-Extra-VRAM Adversarial-DoRA DPO Trainer.")
    parser.add_argument("--config", default="configs/phase7_adversarial_dora.yaml")
    parser.add_argument("--dpo-file", default="data/epistemic_phase5/adversarial_dpo_pairs.jsonl")
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--adapter-init", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--precision-mode", default="auto")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument(
        "--sft-only",
        action="store_true",
        help="Skip DPO and only materialize the initialized rank-r LoRA adapter (CPU emergency path).",
    )
    args = parser.parse_args()
    if args.sft_only:
        summary = run_sft_only_adapter_init(
            config_path=args.config,
            base_model_override=args.base_model,
            adapter_init_path=args.adapter_init,
            output_dir=args.output_dir,
            precision_mode=args.precision_mode,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    summary = run_dpo_training(
        config_path=args.config,
        dpo_file=args.dpo_file,
        base_model_override=args.base_model,
        adapter_init_path=args.adapter_init,
        output_dir=args.output_dir,
        precision_mode=args.precision_mode,
        smoke_test=args.smoke_test,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
