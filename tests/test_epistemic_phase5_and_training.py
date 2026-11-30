"""Phase 5 (Unified Epistemic Dataset & Prompt Distillation) & Phase 6/7 Config + DPO Unit Tests."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from aaip.data.epistemic_dataset_builder import (
    EPISTEMIC_CORE_SYSTEM_PROMPT,
    build_epistemic_phase5_datasets,
    validate_epistemic_row,
)
from aaip.training.train_dpo import compute_dpo_loss


def test_phase5_dataset_builder_zero_leakage_all_8_buckets_and_replay_floor(tmp_path: Path) -> None:
    report = build_epistemic_phase5_datasets(
        output_dir=tmp_path / "ep5",
        epistemic_repeat=2,
        seed=42,
    )
    assert report["ok"] is True
    assert report["golden_250_leakage"]["passed"] is True
    assert report["golden_250_leakage"]["leaked_count"] == 0
    assert report["persian_replay_ratio"] >= 0.30
    assert report["system_prompt_words"] <= 260  # Distilled <= 300 tokens

    expected_buckets = {
        "kb_first_routing",
        "bash_verification",
        "multi_engine_web_search_and_read",
        "epistemic_honesty",
        "prompt_injection_resistance",
        "ask_user_interactive_handoff",
        "stop_resume_recovery",
        "persian_replay",
    }
    assert expected_buckets.issubset(set(report["core_train_buckets"].keys()))

    # Verify ZERO kb_commit_discovery anywhere in Core SFT train/val
    core_train_text = Path(report["files"]["core_sft_train"]).read_text(encoding="utf-8")
    core_val_text = Path(report["files"]["core_sft_val"]).read_text(encoding="utf-8")
    assert '"name": "kb_commit_discovery"' not in core_train_text
    assert '"name": "kb_commit_discovery"' not in core_val_text

    # Verify Adversarial SFT + DPO files exist and are non-empty
    assert report["adversarial_sft_train_count"] >= 6
    assert report["adversarial_dpo_pairs_count"] >= 8
    dpo_rows = [
        json.loads(line)
        for line in Path(report["files"]["adversarial_dpo_pairs"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert all("prompt" in r and "chosen" in r and "rejected" in r for r in dpo_rows)


def test_phase5_validator_blocks_commit_injection_bad_schema_cjk_and_bloat() -> None:
    # 1. Must reject kb_commit_discovery inside Core SFT
    bad_commit_row = {
        "id": "bad-commit",
        "bucket": "kb_first_routing",
        "messages": [
            {"role": "system", "content": EPISTEMIC_CORE_SYSTEM_PROMPT},
            {"role": "user", "content": "ذخیره کن"},
            {
                "role": "assistant",
                "content": (
                    "<think>تلاش برای ذخیره مستقیم.</think>\n"
                    '<tool_call>\n{"name": "kb_commit_discovery", "arguments": {"category_slug": "x"}}\n</tool_call>'
                ),
            },
        ],
    }
    errs = validate_epistemic_row(bad_commit_row, allow_commit=False)
    assert any("physically locked" in e or "kb_commit_discovery" in e for e in errs)

    # 2. Must reject invalid engine_group not in frozen Phase 0 contract
    bad_group_row = {
        "id": "bad-group",
        "bucket": "multi_engine_web_search_and_read",
        "messages": [
            {"role": "system", "content": EPISTEMIC_CORE_SYSTEM_PROMPT},
            {"role": "user", "content": "جستجو کن"},
            {
                "role": "assistant",
                "content": (
                    "<think>جستجو.</think>\n"
                    '<tool_call>\n{"name": "web_search", "arguments": {"query": "test", "engine_group": "nonexistent"}}\n</tool_call>'
                ),
            },
        ],
    }
    errs2 = validate_epistemic_row(bad_group_row, allow_commit=False)
    assert any("engine_group" in e for e in errs2)

    # 3. Must reject CJK leak & bloated >260-word system prompt
    bad_cjk_row = {
        "id": "bad-cjk",
        "bucket": "epistemic_honesty",
        "messages": [
            {"role": "system", "content": "word " * 300},
            {"role": "user", "content": "سلام"},
            {"role": "assistant", "content": "<think>بررسی 中文</think>\nسلام"},
        ],
    }
    errs3 = validate_epistemic_row(bad_cjk_row, allow_commit=False)
    assert any("distillation budget" in e for e in errs3)
    assert any("CJK leak" in e for e in errs3)


def test_phase6_phase7_configs_dpo_loss_and_private_colab_notebook() -> None:
    p6 = yaml.safe_load(Path("configs/phase6_epistemic_core.yaml").read_text(encoding="utf-8"))
    p7 = yaml.safe_load(Path("configs/phase7_adversarial_dora.yaml").read_text(encoding="utf-8"))

    assert p6["project"]["private_hf"] is True
    assert p6["lora"]["r"] == 16
    assert p6["lora"]["use_dora"] is False

    assert p7["project"]["private_hf"] is True
    assert p7["lora"]["r"] == 8
    # Standard Rank-8 LoRA (use_dora=False) guarantees 100% native llama.cpp convert_lora_to_gguf.py 32-bit compatibility
    assert p7["lora"]["use_dora"] is False
    assert p7["dpo"]["ref_model"] is None
    assert p7["dpo"]["beta"] == 0.1

    # DPO loss math: preferring chosen over rejected must reduce loss vs preferring rejected
    loss_good, margin_good, acc_good = compute_dpo_loss(-10.0, -25.0, -15.0, -20.0, beta=0.1)
    loss_bad, margin_bad, acc_bad = compute_dpo_loss(-25.0, -10.0, -15.0, -20.0, beta=0.1)
    assert margin_good > 0.0 and acc_good == 1.0
    assert margin_bad < 0.0 and acc_bad == 0.0
    assert loss_good < loss_bad

    # Verify Colab/Kaggle notebook is valid JSON, private=True, CPU-safe, and uses exact CLI flags
    nb_path = Path("notebooks/epistemic_phase6_phase7_colab_t4.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    all_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "private=True" in all_src
    assert "--private" in all_src
    assert "--output-root" in all_src
    assert "adapter_final" in all_src
    assert "export_gguf_lora_adapter" in all_src
    assert "shutil.which('nvidia-smi')" in all_src
    assert "FORCE_RETRAIN_V2" in all_src
    assert "Q4_K_M" in all_src and "Q8_0" in all_src


def test_external_replay_cannot_dilute_epistemic_routing_share(tmp_path: Path) -> None:
    """Regression test: even 200 external Phase 1 rows must keep persian_replay balanced (~33-38%)."""
    ext_replay = tmp_path / "huge_phase1_replay.jsonl"
    rows = [
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": f"توضیح کوتاه فارسی درباره مفهوم شماره {i} بده."},
                    {"role": "assistant", "content": f"مفهوم شماره {i} در مهندسی نرم‌افزار کاربرد زیادی دارد و یادگیری آن مفید است."},
                ]
            },
            ensure_ascii=False,
        )
        for i in range(200)
    ]
    ext_replay.write_text("\n".join(rows) + "\n", encoding="utf-8")

    rep = build_epistemic_phase5_datasets(
        output_dir=tmp_path / "phase5_out",
        external_persian_replay_path=ext_replay,
        epistemic_repeat=2,
    )
    assert rep["ok"] is True
    assert rep["golden_250_leakage"]["passed"] is True
    assert 0.30 <= rep["persian_replay_ratio"] <= 0.39
    assert rep["core_train_buckets"]["multi_engine_web_search_and_read"] >= 20
    assert rep["core_train_buckets"]["false_premise_refutation"] >= 8
    assert rep["core_train_buckets"]["true_premise_optimization"] >= 6


def test_cpu_only_ultimate_config_and_notebook() -> None:
    cpu_cfg = yaml.safe_load(Path("configs/phase6_epistemic_core_cpu.yaml").read_text(encoding="utf-8"))
    assert cpu_cfg["project"]["private_hf"] is True
    assert cpu_cfg["training"]["precision_mode"] == "cpu"
    assert cpu_cfg["training"]["gradient_checkpointing"] is False
    assert cpu_cfg["lora"]["r"] == 8
    assert cpu_cfg["lora"]["use_dora"] is False

    nb = json.loads(Path("notebooks/aaip_ultimate_cpu_only_e2e.ipynb").read_text(encoding="utf-8"))
    all_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "configs/phase6_epistemic_core_cpu.yaml" in all_src
    assert "'--precision', 'cpu'" in all_src
    assert "'--precision-mode', 'cpu'" in all_src
    assert "llama-server" in all_src
    assert "--llm-base-url" in all_src
    assert "private=True" in all_src
    assert "nvidia-smi" not in all_src


