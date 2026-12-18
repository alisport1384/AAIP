"""Phase 1 LoRA SFT Trainer for AAIP on Qwen/Qwen2.5-0.5B-Instruct.

Highlights:
- Hardware-safe precision plan (`resolve_precision_plan`): native bf16 on Ampere+
  (L4/A100/H100), fp32 base + fp16 AMP on T4/P100, fp32 on CPU smoke tests.
- Exact multi-turn assistant-only loss masking (`build_masked_example`) immune to
  TRL version churn, BPE boundary drift, and user `<|im_start|>` prompt injection.
- Preserves Qwen2.5's distinct `<|endoftext|>` pad token (never overwrites with `<|im_end|>`!).
- Enables `enable_input_require_grads()` when using gradient checkpointing + LoRA.
- Supports automatic checkpoint resume (`--resume-from-checkpoint auto`) for Colab/Kaggle.
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any

import yaml

from aaip.training.loss_masking import (
    QwenSFTDataCollator,
    build_masked_example,
    ensure_qwen_pad_token,
)
from aaip.training.hf_compat import load_tokenizer
from aaip.training.precision import PrecisionPlan, resolve_precision_plan


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def find_latest_checkpoint(output_dir: str | Path) -> str | None:
    """Return latest `checkpoint-*` directory inside `output_dir`, or None.

    Cycle 68: GitHub-hosted runners are reclaimed mid-training (SIGTERM 143).
    The heartbeat callback saves to `.adapter_checkpoint` every 10 steps, but
    HF Trainer's `checkpoint-*` dirs only exist if `save_steps` divides into
    `max_steps`. With short budgets (e.g. 27 steps, save_steps=20) only
    `checkpoint-20` exists; with longer budgets none may exist yet. Fall back
    to `.adapter_checkpoint` so `--resume-from-checkpoint auto` can recover
    progress after runner reclamation.
    """
    root = Path(output_dir)
    if not root.exists():
        return None
    checkpoints: list[tuple[int, Path]] = []
    for entry in root.iterdir():
        if entry.is_dir() and entry.name.startswith("checkpoint-"):
            suffix = entry.name.split("-", 1)[1]
            if suffix.isdigit():
                checkpoints.append((int(suffix), entry))
    if not checkpoints:
        # Fall back to the heartbeat callback's `.adapter_checkpoint` dir
        adapter = root / ".adapter_checkpoint"
        if adapter.is_dir() and (adapter / "adapter_model.safetensors").exists():
            step_file = adapter / "STEP"
            step = int(step_file.read_text(encoding="utf-8").strip()) if step_file.exists() else 0
            return str(adapter)
    if not checkpoints:
        return None
    checkpoints.sort(key=lambda item: item[0])
    return str(checkpoints[-1][1])


def build_training_arguments_kwargs(
    train_cfg: dict[str, Any],
    plan: PrecisionPlan,
    *,
    output_dir: str,
    has_eval: bool,
    smoke_test: bool,
    seed: int,
    available_param_names: set[str],
) -> dict[str, Any]:
    """Construct transformers-version-safe TrainingArguments kwargs (4.46 through 5.x)."""
    eval_key = "eval_strategy" if "eval_strategy" in available_param_names else "evaluation_strategy"
    eval_steps = 5 if smoke_test else int(train_cfg.get("eval_steps", 100))
    save_steps = 5 if smoke_test else int(train_cfg.get("save_steps", 50))
    logging_steps = 1 if smoke_test else int(train_cfg.get("logging_steps", 20))

    kwargs: dict[str, Any] = {
        "output_dir": output_dir,
        "num_train_epochs": 1 if smoke_test else float(train_cfg.get("num_train_epochs", 2)),
        "max_steps": 3 if smoke_test else int(train_cfg.get("max_steps", -1)),
        "per_device_train_batch_size": 1 if smoke_test else int(train_cfg.get("per_device_train_batch_size", 1)),
        "per_device_eval_batch_size": 1 if smoke_test else int(train_cfg.get("per_device_eval_batch_size", 1)),
        "gradient_accumulation_steps": 1 if smoke_test else int(train_cfg.get("gradient_accumulation_steps", 16)),
        "eval_accumulation_steps": int(train_cfg.get("eval_accumulation_steps", 1)),
        "group_by_length": False if smoke_test else bool(train_cfg.get("group_by_length", True)),
        "learning_rate": float(train_cfg.get("learning_rate", 2e-4)),
        "weight_decay": float(train_cfg.get("weight_decay", 0.01)),
        "warmup_ratio": float(train_cfg.get("warmup_ratio", 0.05)),
        "lr_scheduler_type": str(train_cfg.get("lr_scheduler_type", "cosine")),
        "max_grad_norm": float(train_cfg.get("max_grad_norm", 1.0)),
        "bf16": plan.bf16,
        "fp16": plan.fp16,
        "gradient_checkpointing": bool(train_cfg.get("gradient_checkpointing", True)) and not plan.use_cpu,
        "logging_steps": logging_steps,
        "save_strategy": "steps",
        "save_steps": save_steps,
        "save_total_limit": int(train_cfg.get("save_total_limit", 3)),
        eval_key: "steps" if has_eval else "no",
        "eval_steps": eval_steps if has_eval else None,
        "load_best_model_at_end": False,
        "report_to": "none",
        "remove_unused_columns": False,
        "seed": seed,
        "dataloader_pin_memory": not plan.use_cpu,
    }

    if "use_cpu" in available_param_names:
        kwargs["use_cpu"] = plan.use_cpu
    elif "no_cuda" in available_param_names:
        kwargs["no_cuda"] = plan.use_cpu

    if kwargs["gradient_checkpointing"] and "gradient_checkpointing_kwargs" in available_param_names:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    # Drop None values for optional eval_steps when eval is disabled
    return {k: v for k, v in kwargs.items() if v is not None and k in available_param_names}


class _ListTorchDataset:
    """Minimal map-style dataset wrapping pre-masked feature dicts for HF Trainer."""

    def __init__(self, features: list[dict[str, Any]]) -> None:
        self._features = [
            {
                "input_ids": f["input_ids"],
                "attention_mask": f["attention_mask"],
                "labels": f["labels"],
            }
            for f in features
        ]

    def __len__(self) -> int:
        return len(self._features)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self._features[idx]


def _tokenize_split(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    *,
    max_length: int,
    verify_first: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    features: list[dict[str, Any]] = []
    dropped_over_len = 0
    total_tokens = 0
    total_supervised = 0

    verified_plain = False
    verified_with_tools = False
    rows_with_tool_calls = 0
    rows_with_advertised_tools = 0
    for row in rows:
        row_tools = row.get("tools") or None
        # Cycle 32: a trajectory whose assistant turn contains `<tool_call>` MUST be rendered with
        # the frozen 6+1 schemas, otherwise the model is trained to emit tool JSON that was never
        # offered — the documented root cause of the 0% `multi_engine_and_bash` Golden-250 score.
        if not row_tools and _row_needs_tool_schemas(row.get("messages") or []):
            row_tools = _default_tool_schemas()
            rows_with_tool_calls += 1
        if row_tools:
            rows_with_advertised_tools += 1
        do_verify = False
        if verify_first:
            if row_tools and not verified_with_tools:
                do_verify = True
                verified_with_tools = True
            elif not row_tools and not verified_plain:
                do_verify = True
                verified_plain = True
        feat = build_masked_example(
            row["messages"],
            tokenizer,
            tools=row_tools,
            max_length=max_length,
            verify_against_template=do_verify,
        )
        if feat is None:
            dropped_over_len += 1
            continue
        features.append(feat)
        total_tokens += feat["num_tokens"]
        total_supervised += feat["supervised_tokens"]

    ratio = (total_supervised / total_tokens) if total_tokens > 0 else 0.0
    stats = {
        "input_rows": len(rows),
        "kept_rows": len(features),
        "dropped_over_max_length_or_empty": dropped_over_len,
        "total_tokens": total_tokens,
        "supervised_assistant_tokens": total_supervised,
        "supervised_token_ratio": round(ratio, 4),
        "rows_with_advertised_tool_schemas": rows_with_advertised_tools,
        "rows_auto_given_tool_schemas": rows_with_tool_calls,
    }
    return features, stats



_TOOL_HINT_RE = __import__("re").compile(r"<tool_call>|<tool_response>", __import__("re").IGNORECASE)
_TOOL_SCHEMAS_CACHE: list[dict[str, Any]] | None = None


def _row_needs_tool_schemas(messages: list[dict[str, Any]]) -> bool:
    """True when this row must be rendered WITH the frozen tool schemas.

    Cycle 57 (run #20): the old rule was "some assistant/tool turn mentions the protocol",
    which is false for every negative example. So the 96 `synthetic_direct_answer` rows were
    trained WITHOUT `tools=` while the eval ALWAYS sends the 5 compact schemas - a train/serve
    mismatch. The model therefore learned "a tool is available -> call it" and answered
    "سلام! وقت بخیر" with `<tool_call>web_search</tool_call>` (`simple_direct_guard` 0/50).
    Serving always advertises the tools, so every row must be tokenised that way.
    """
    if not messages:
        return False
    if any(m.get("tool_calls") for m in messages):
        return True
    roles = {str(m.get("role")) for m in messages}
    if "tool" in roles:
        return True
    # a single-turn prompt/answer pair: at serving time the schemas are still in the prompt
    if roles <= {"system", "user", "assistant"}:
        return True
    for m in messages:
        role = str(m.get("role"))
        content = m.get("content")
        if role in ("assistant", "tool") and _TOOL_HINT_RE.search(str(content or "")):
            return True
        if m.get("tool_calls"):
            return True
    return False


def _default_tool_schemas() -> list[dict[str, Any]]:
    global _TOOL_SCHEMAS_CACHE
    if _TOOL_SCHEMAS_CACHE is None:
        from aaip.tools.contracts import get_compact_tool_schemas

        # Compact view: same names/enums/required, no 1289-token description dump (Cycle 44).
        _TOOL_SCHEMAS_CACHE = get_compact_tool_schemas(include_ask_user=False)
    return _TOOL_SCHEMAS_CACHE


def render_training_texts(
    tokenizer: Any, rows: list[dict[str, Any]]
) -> tuple[list[str], dict[str, int]]:
    """Render chat rows to training text and *report* whether tool schemas were advertised.

    Why this exists (Cycle 31): the Phase 5 dataset contains tool-routing trajectories whose
    assistant turns contain `<tool_call>{...}</tool_call>`. If training renders those prompts
    WITHOUT the frozen tool schemas, the model learns "emit JSON out of nowhere" instead of
    "call the tool that was offered" — which is exactly why the released core scored 0% on the
    `multi_engine_and_bash` Golden-250 bucket. We cannot fix the historical Phase 6 checkpoint
    here, but we now (a) always pass `tools=` when a row needs them, and (b) print hard numbers
    so a regression is visible in the very first training log lines.
    """
    import json as _json

    from aaip.tools.contracts import get_compact_tool_schemas

    tool_schemas = get_compact_tool_schemas(include_ask_user=False)
    texts: list[str] = []
    stats = {"rows": len(rows), "rows_with_tool_calls": 0, "rows_rendered_with_tools": 0}
    for row in rows:
        msgs = row.get("messages") or []
        needs_tools = any(
            _TOOL_HINT_RE.search(str(m.get("content", "")))
            for m in msgs
            if str(m.get("role")) == "assistant"
        )
        if needs_tools:
            stats["rows_with_tool_calls"] += 1
        try:
            text = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=False,
                tools=tool_schemas if needs_tools else None,
            )
            if needs_tools:
                stats["rows_rendered_with_tools"] += 1
        except Exception:
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        texts.append(text)
    return texts, stats


def make_heartbeat_callback(model_ref: Any, out_dir: Path, every: int = 10) -> Any:
    """Return a TrainerCallback that checkpoints weights and prints a heartbeat.

    Why a callback and not a segmented `trainer.train(max_steps=...)` loop: transformers 4.46
    `Trainer.train()` has NO `max_steps` parameter and raises
    `TypeError: train() got unexpected keyword arguments: max_steps` (this killed run #19 after
    19 seconds). The requirement it was meant to serve is real though - run #14 lost 147 minutes
    of CPU when the hosted runner vanished, leaving no checkpoint and no heartbeat - and a
    callback satisfies it on every transformers 4.x/5.x version.
    """
    from transformers import TrainerCallback

    class _HeartbeatCallback(TrainerCallback):
        def __init__(self) -> None:
            self.last_saved = -1

        def on_step_end(self, args, state, control, **kwargs):  # noqa: ANN001
            step = int(getattr(state, "global_step", 0) or 0)
            if step <= self.last_saved or step % max(1, int(every)) != 0:
                return control
            self.last_saved = step
            total = int(getattr(state, "max_steps", 0) or 0)
            try:
                safe = Path(out_dir) / ".adapter_checkpoint"
                safe.mkdir(parents=True, exist_ok=True)
                model_ref.save_pretrained(str(safe), safe_serialization=True)
                (safe / "STEP").write_text(str(step), encoding="utf-8")
                # Cycle 68: save trainer_state.json so HF Trainer's --resume-from-checkpoint
                # can restore the exact step/epoch after runner reclamation (SIGTERM 143).
                state.save_to_file(str(safe / "trainer_state.json"))
            except Exception as exc:  # the safety net must never kill a good training run
                print(f"[AAIP] adapter safety-net save failed: {exc!r}"[:200], flush=True)
            print(f"[AAIP] ✅ heartbeat: {step}/{total} steps done", flush=True)
            return control

    return _HeartbeatCallback()


def run_training(
    config_path: str | Path,
    train_file: str | Path,
    val_file: str | Path | None = None,
    *,
    base_model_override: str | None = None,
    max_seq_length_override: int | None = None,
    epochs_override: float | None = None,
    batch_size_override: int | None = None,
    grad_accum_override: int | None = None,
    save_steps_override: int | None = None,
    eval_steps_override: int | None = None,
    output_dir: str | None = None,
    precision_mode: str | None = None,
    resume_from_checkpoint: str | None = None,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Run Phase 1 or Phase 2 LoRA SFT training and save the final adapter checkpoint."""
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    yaml_cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    seed = int(yaml_cfg.get("project", {}).get("seed", 42))
    set_seed(seed)

    model_cfg = yaml_cfg["model"]
    lora_cfg = yaml_cfg["lora"]
    train_cfg = dict(yaml_cfg["training"])
    if epochs_override is not None:
        train_cfg["num_train_epochs"] = float(epochs_override)
    if batch_size_override is not None:
        train_cfg["per_device_train_batch_size"] = int(batch_size_override)
    if grad_accum_override is not None:
        train_cfg["gradient_accumulation_steps"] = int(grad_accum_override)
    if save_steps_override is not None:
        train_cfg["save_steps"] = int(save_steps_override)
    if eval_steps_override is not None:
        train_cfg["eval_steps"] = int(eval_steps_override)

    base_model_id = str(base_model_override or model_cfg["base_model_id"])
    max_length = (
        512
        if smoke_test
        else int(max_seq_length_override or model_cfg.get("max_seq_length", 2048))
    )
    resolved_out = output_dir or str(train_cfg.get("output_dir", "outputs/phase1-lora"))
    resolved_precision = precision_mode or str(train_cfg.get("precision_mode", "auto"))

    plan = resolve_precision_plan(mode=resolved_precision)
    if plan.use_cpu:
        import os

        n_threads = max(1, os.cpu_count() or 2)
        torch.set_num_threads(n_threads)
        print(f"[AAIP] CPU mode tuned: threads={n_threads}, dtype=float32 (zero emulated bf16 overhead)")
    print(f"[AAIP] Precision plan: {plan}")

    # Phase-1 base may carry a legacy list-typed `extra_special_tokens` (see hf_compat).
    tokenizer = load_tokenizer(base_model_id, use_fast=True)
    tokenizer.padding_side = "right"
    pad_token_id = ensure_qwen_pad_token(tokenizer)
    print(
        f"[AAIP] Tokenizer loaded: pad_token={tokenizer.pad_token!r} ({pad_token_id}), "
        f"eos_token={tokenizer.eos_token!r} ({tokenizer.eos_token_id})"
    )

    train_rows = _load_jsonl(train_file)
    val_rows = _load_jsonl(val_file) if val_file and Path(val_file).exists() else []

    train_feats, train_stats = _tokenize_split(
        train_rows, tokenizer, max_length=max_length, verify_first=True
    )
    if not train_feats:
        raise RuntimeError("Zero valid training examples remained after tokenization & length filtering.")
    val_feats, val_stats = (
        _tokenize_split(val_rows, tokenizer, max_length=max_length, verify_first=False)
        if val_rows
        else ([], {"input_rows": 0, "kept_rows": 0})
    )
    print(f"[AAIP] Train tokenization stats: {json.dumps(train_stats)}")
    print(f"[AAIP] Val tokenization stats:   {json.dumps(val_stats)}")

    # Version-safe dtype kwarg (transformers 4.x vs 5.x)
    tf_major = int(transformers.__version__.split(".", 1)[0])
    dtype_kwarg = "dtype" if tf_major >= 5 else "torch_dtype"
    load_kwargs: dict[str, Any] = {
        dtype_kwarg: plan.torch_load_dtype(),
        "low_cpu_mem_usage": True,
    }
    model = AutoModelForCausalLM.from_pretrained(base_model_id, **load_kwargs)
    model.config.use_cache = False

    use_grad_ckpt = bool(train_cfg.get("gradient_checkpointing", True)) and not plan.use_cpu
    if use_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # Crucial for LoRA + gradient checkpointing to keep input grads active
        model.enable_input_require_grads()

    lora_init_params = set(inspect.signature(LoraConfig.__init__).parameters.keys())
    lora_kwargs: dict[str, Any] = {
        "r": int(lora_cfg.get("r", 16)),
        "lora_alpha": int(lora_cfg.get("lora_alpha", 32)),
        "lora_dropout": float(lora_cfg.get("lora_dropout", 0.05)),
        "bias": str(lora_cfg.get("bias", "none")),
        "task_type": str(lora_cfg.get("task_type", "CAUSAL_LM")),
        "target_modules": list(lora_cfg["target_modules"]),
    }
    if bool(lora_cfg.get("use_dora", False)) and "use_dora" in lora_init_params:
        lora_kwargs["use_dora"] = True
    peft_config = LoraConfig(**lora_kwargs)
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    ta_params = set(inspect.signature(TrainingArguments.__init__).parameters.keys())
    ta_kwargs = build_training_arguments_kwargs(
        train_cfg,
        plan,
        output_dir=resolved_out,
        has_eval=bool(val_feats),
        smoke_test=smoke_test,
        seed=seed,
        available_param_names=ta_params,
    )
    training_args = TrainingArguments(**ta_kwargs)

    collator = QwenSFTDataCollator(
        pad_token_id=pad_token_id,
        pad_to_multiple_of=plan.pad_to_multiple_of,
        return_tensors="pt",
    )

    trainer_params = set(inspect.signature(Trainer.__init__).parameters.keys())
    tok_kwarg = "processing_class" if "processing_class" in trainer_params else "tokenizer"
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": _ListTorchDataset(train_feats),
        "eval_dataset": _ListTorchDataset(val_feats) if val_feats else None,
        "data_collator": collator,
        tok_kwarg: tokenizer,
    }
    trainer = Trainer(**trainer_kwargs)

    resume_arg: str | bool | None = None
    if resume_from_checkpoint == "auto":
        resume_arg = find_latest_checkpoint(resolved_out)
        if resume_arg:
            print(f"[AAIP] Auto-resuming from latest checkpoint: {resume_arg}")
    elif resume_from_checkpoint and resume_from_checkpoint != "none":
        resume_arg = resume_from_checkpoint

    # Cycle 56: `Trainer.train(max_steps=...)` DOES NOT EXIST (transformers 4.46 raises
    # `TypeError: train() got unexpected keyword arguments: max_steps`), so run #19 died after
    # 19 seconds. The heartbeat and the checkpoint safety net still have to survive a lost runner
    # (run #14 lost 147 min of CPU), and the version-safe way to do that is a CALLBACK:
    #   * every `checkpoint_every` optimizer steps write `.adapter_checkpoint/` (weights only),
    #   * print one heartbeat line the job log shows immediately.


    trainer.add_callback(
        make_heartbeat_callback(model, Path(resolved_out), int(train_cfg.get("checkpoint_every", 10)))
    )
    train_result = trainer.train(resume_from_checkpoint=resume_arg)
    eval_metrics = trainer.evaluate() if val_feats else {}

    adapter_dir = Path(resolved_out) / "adapter_final"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    summary = {
        "base_model_id": base_model_id,
        "adapter_dir": str(adapter_dir),
        "precision_plan": plan.__dict__,
        "train_stats": train_stats,
        "val_stats": val_stats,
        "train_metrics": dict(train_result.metrics),
        "eval_metrics": dict(eval_metrics),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }
    summary_path = Path(resolved_out) / "training_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[AAIP] Saved adapter to {adapter_dir} and summary to {summary_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AAIP Phase 1 / Phase 2 LoRA on Qwen2.5-0.5B.")
    parser.add_argument("--config", type=str, default="configs/phase1_persian_thinking.yaml")
    parser.add_argument("--train-file", type=str, default="data/processed/phase1/train.jsonl")
    parser.add_argument("--val-file", type=str, default="data/processed/phase1/val.jsonl")
    parser.add_argument(
        "--base-model",
        type=str,
        default=None,
        help="Optional base model override (e.g. merged AAIP-v1 directory for Phase 2 training).",
    )
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--save-steps", type=int, default=None)
    parser.add_argument("--eval-steps", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument(
        "--precision",
        type=str,
        default=None,
        choices=["auto", "bf16", "fp16", "fp32", "cpu"],
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint dir, or 'auto' to resume from latest checkpoint-* in output_dir.",
    )
    parser.add_argument("--smoke-test", action="store_true", help="Run a tiny 3-step smoke test.")
    args = parser.parse_args()

    run_training(
        config_path=args.config,
        train_file=args.train_file,
        val_file=args.val_file,
        base_model_override=args.base_model,
        max_seq_length_override=args.max_seq_length,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        grad_accum_override=args.grad_accum,
        save_steps_override=args.save_steps,
        eval_steps_override=args.eval_steps,
        output_dir=args.output_dir,
        precision_mode=args.precision,
        resume_from_checkpoint=args.resume_from_checkpoint,
        smoke_test=args.smoke_test,
    )


if __name__ == "__main__":
    main()
