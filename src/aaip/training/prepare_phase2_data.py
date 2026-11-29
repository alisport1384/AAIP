"""CLI to prepare leak-free Phase 2 (Tool Calling + RAG Grounding + Replay) SFT dataset.

Usage:
    # Build Phase 2 train/val JSONL using gold seeds + Phase 1 Persian/thinking replay
    PYTHONPATH=src python3 -m aaip.training.prepare_phase2_data \
        --config configs/phase2_tool_grounding.yaml \
        --output-dir data/processed/phase2

    # Optional: pass a full Phase-1 train.jsonl file as a rich replay pool
    PYTHONPATH=src python3 -m aaip.training.prepare_phase2_data \
        --config configs/phase2_tool_grounding.yaml \
        --phase1-replay-file data/processed/phase1/train.jsonl \
        --output-dir data/processed/phase2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from aaip.data.dataset_builder import DatasetBuilderConfig, process_records, save_jsonl
from aaip.data.phase2_dataset_builder import (
    Phase2BuilderConfig,
    load_phase2_jsonl,
    mix_phase2_with_phase1_replay,
    process_phase2_records,
    split_phase2_train_val,
)
from aaip.data.thinking_booster import load_seed_records


def _resolve_repo_path(repo_root: Path, rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (repo_root / p)


def build_phase2_dataset(
    config_path: str | Path,
    output_dir: str | Path,
    *,
    phase1_replay_file: str | Path | None = None,
    train_p2_repeat_override: int | None = None,
    use_hf_tokenizer: bool = False,
) -> dict[str, Any]:
    """Build leak-free Phase 2 train.jsonl & val.jsonl with Stage-1 anti-forgetting replay."""
    cfg_path = Path(config_path).resolve()
    repo_root = cfg_path.parent.parent
    yaml_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    seed = int(yaml_cfg.get("project", {}).get("seed", 42))
    data_cfg = yaml_cfg.get("data", {})
    p2_cfg = Phase2BuilderConfig(
        max_seq_length=int(yaml_cfg.get("model", {}).get("max_seq_length", 3072)),
        min_persian_ratio_in_think=float(data_cfg.get("min_persian_ratio_in_think", 0.65)),
        val_ratio=float(data_cfg.get("val_ratio", 0.15)),
        min_val_samples=int(data_cfg.get("min_val_samples", 4)),
        max_val_samples=int(data_cfg.get("max_val_samples", 200)),
        phase1_replay_ratio=float(data_cfg.get("phase1_replay_ratio", 0.30)),
        train_p2_repeat=(
            int(train_p2_repeat_override)
            if train_p2_repeat_override is not None
            else int(data_cfg.get("train_p2_repeat", 1))
        ),
        seed=seed,
    )

    # Load all enabled Phase 2 JSONL seed/dataset files
    raw_p2: list[dict[str, Any]] = []
    for src_rel in data_cfg.get("phase2_files", ["data/seeds/phase2_tool_grounding_seeds.jsonl"]):
        src_path = _resolve_repo_path(repo_root, src_rel)
        if src_path.exists():
            raw_p2.extend(load_phase2_jsonl(src_path))

    token_counter = None
    if use_hf_tokenizer:
        from transformers import AutoTokenizer

        from aaip.training.loss_masking import render_qwen_chatml_with_spans

        tok_id = str(yaml_cfg["model"].get("tokenizer_id") or yaml_cfg["model"]["base_model_id"])
        tokenizer = AutoTokenizer.from_pretrained(tok_id, use_fast=True)

        def _exact_counter(
            msgs: list[dict[str, Any]], tools: list[dict[str, Any]] | None
        ) -> int:
            text, _ = render_qwen_chatml_with_spans(msgs, tools=tools)
            return len(tokenizer(text, add_special_tokens=False)["input_ids"])

        token_counter = _exact_counter

    # 1. Validate & deduplicate unique Phase 2 trajectories
    cleaned_p2, p2_report = process_phase2_records(
        raw_p2,
        p2_cfg,
        token_counter=token_counter,
    )

    # 2. Split unique Phase 2 trajectories FIRST (zero leakage into val!)
    train_p2_unique, val_p2 = split_phase2_train_val(
        cleaned_p2,
        val_ratio=p2_cfg.val_ratio,
        min_val_samples=p2_cfg.min_val_samples,
        max_val_samples=p2_cfg.max_val_samples,
        seed=p2_cfg.seed,
    )

    # 3. Load Phase-1 Persian Fluency & Deep-Thinking Replay pool
    replay_pool: list[dict[str, Any]] = []
    replay_path = (
        Path(phase1_replay_file)
        if phase1_replay_file
        else _resolve_repo_path(
            repo_root,
            data_cfg.get("default_phase1_replay_file", "data/seeds/persian_deep_thinking_seeds.jsonl"),
        )
    )
    if replay_path.exists():
        raw_replay = load_seed_records(replay_path)
        replay_pool, _ = process_records(
            raw_replay,
            DatasetBuilderConfig(max_seq_length=p2_cfg.max_seq_length),
        )

    # 4. Mix train_p2_unique + Phase-1 replay ONLY on train split
    train_combined, mix_stats = mix_phase2_with_phase1_replay(
        train_p2_unique,
        replay_pool,
        phase1_replay_ratio=p2_cfg.phase1_replay_ratio,
        train_p2_repeat=p2_cfg.train_p2_repeat,
        seed=p2_cfg.seed,
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "train.jsonl"
    val_path = out / "val.jsonl"
    report_path = out / "build_report.json"

    n_train = save_jsonl(train_combined, train_path)
    n_val = save_jsonl(val_p2, val_path)

    summary = {
        "train_path": str(train_path),
        "val_path": str(val_path),
        "num_train": n_train,
        "num_val": n_val,
        "phase2_audit_report": p2_report.to_dict(),
        "replay_mix_stats": mix_stats,
    }
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare AAIP Phase 2 Tool-Calling SFT dataset.")
    parser.add_argument("--config", type=str, default="configs/phase2_tool_grounding.yaml")
    parser.add_argument("--output-dir", type=str, default="data/processed/phase2")
    parser.add_argument(
        "--phase1-replay-file",
        type=str,
        default=None,
        help="Optional Phase 1 train.jsonl path to sample 30% anti-forgetting replay from.",
    )
    parser.add_argument(
        "--train-p2-repeat",
        type=int,
        default=None,
        help="Optional override for Phase 2 training trajectory repeat count (1..5).",
    )
    parser.add_argument(
        "--use-hf-tokenizer",
        action="store_true",
        help="Count exact Qwen2.5 token lengths with AutoTokenizer.",
    )
    args = parser.parse_args()
    summary = build_phase2_dataset(
        config_path=args.config,
        output_dir=args.output_dir,
        phase1_replay_file=args.phase1_replay_file,
        train_p2_repeat_override=args.train_p2_repeat,
        use_hf_tokenizer=args.use_hf_tokenizer,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
