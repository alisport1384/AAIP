"""Tests & Counterexamples for Steps 1.4 & 2.5 GPU Pipeline, HF Model Cards & Release Gates."""

from __future__ import annotations

import inspect
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from aaip.eval.release_gate import (
    evaluate_phase1_release_gate,
    evaluate_phase2_release_gate,
    render_release_certificate_markdown,
)
from aaip.training.merge_export import merge_and_export
from aaip.training.model_card import (
    generate_model_card_markdown,
    validate_model_card_markdown,
    write_and_validate_model_card,
)
from aaip.training.train_sft import run_training

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Official 2026 Hugging Face Model Card & YAML Counterexamples
# ---------------------------------------------------------------------------


def test_model_card_generates_valid_hf_yaml_for_phase1_phase2_and_gguf(tmp_path: Path) -> None:
    for stage, rel, prec, expected_lib in [
        ("phase1", "finetune", "bf16", "transformers"),
        ("phase2", "finetune", "fp16", "transformers"),
        ("gguf", "quantized", "Q8_0", "gguf"),
    ]:
        out_dir = tmp_path / stage
        readme = write_and_validate_model_card(
            out_dir,
            model_name=f"alisport1384/AAIP: {stage} #persian",
            stage=stage,
            base_model="Qwen/Qwen2.5-0.5B-Instruct",
            precision_tag=prec,
            relation=rel,
            eval_markdown="| metric | score |\n| :--- | :---: |\n| pass | 92% |",
        )
        content = readme.read_text(encoding="utf-8")
        parsed = validate_model_card_markdown(content)
        assert parsed["library_name"] == expected_lib
        assert parsed["pipeline_tag"] == "text-generation"
        assert parsed["base_model_relation"] == rel
        assert "fa" in parsed["language"]
        assert "نتایج ارزیابی قبل و بعد" in content


def test_model_card_validator_rejects_missing_hub_fields_and_broken_yaml() -> None:
    with pytest.raises(ValueError, match="begin with YAML"):
        validate_model_card_markdown("# No frontmatter here")

    with pytest.raises(ValueError, match="missing required Hugging Face Hub keys"):
        validate_model_card_markdown("---\nlanguage:\n  - fa\n---\n# Body\n")

    with pytest.raises(ValueError, match="Persian ISO code 'fa'"):
        validate_model_card_markdown(
            "---\nlanguage:\n  - en\nlicense: apache-2.0\nlibrary_name: transformers\n"
            "pipeline_tag: text-generation\nbase_model: Qwen/Qwen2.5-0.5B-Instruct\n"
            "base_model_relation: finetune\n---\n# English only\n"
        )

    # Reject unknown stage
    with pytest.raises(ValueError, match="Unsupported stage"):
        generate_model_card_markdown(model_name="x", stage="phase99")


# ---------------------------------------------------------------------------
# 2. Automated Release Gate (Step 1.4 & Step 2.5 + Anti-Forgetting Counterexamples)
# ---------------------------------------------------------------------------


def test_phase1_release_gate_approves_improvement_and_blocks_regression() -> None:
    base = {
        "structural_pass_rate": 0.45,
        "thinking_persian_purity_rate": 0.25,
        "tag_valid_rate": 0.60,
        "no_cjk_rate": 0.85,
        "no_repetition_rate": 0.90,
        "persian_ok_rate": 0.72,
    }
    good_v1 = {
        "structural_pass_rate": 0.86,
        "thinking_persian_purity_rate": 0.91,
        "tag_valid_rate": 0.96,
        "no_cjk_rate": 1.0,
        "no_repetition_rate": 0.98,
        "persian_ok_rate": 0.93,
    }
    ok_res = evaluate_phase1_release_gate(base, good_v1)
    assert ok_res["approved"] is True
    assert ok_res["passed_count"] == ok_res["total_count"] == 6
    assert "APPROVED FOR RELEASE" in render_release_certificate_markdown(ok_res)

    # Counterexample: English thinking leakage inside <think> MUST block v1 release!
    bad_v1 = {**good_v1, "thinking_persian_purity_rate": 0.40}
    bad_res = evaluate_phase1_release_gate(base, bad_v1)
    assert bad_res["approved"] is False
    failed_ids = [c["id"] for c in bad_res["criteria"] if not c["passed"]]
    assert "p1_persian_purity_in_think" in failed_ids


def test_phase2_release_gate_enforces_anti_forgetting_and_zero_tool_hallucination() -> None:
    v1_p2 = {
        "overall_pass_rate": 0.52,
        "tool_schema_validity_rate": 0.65,
        "tool_selection_accuracy": 0.58,
        "no_hallucinated_tool_response_rate": 0.88,
        "grounding_and_refusal_rate": 0.55,
        "persian_fluency_rate": 0.90,
    }
    good_v2_p2 = {
        "overall_pass_rate": 0.92,
        "tool_schema_validity_rate": 0.97,
        "tool_selection_accuracy": 0.94,
        "no_hallucinated_tool_response_rate": 1.0,
        "grounding_and_refusal_rate": 0.91,
        "persian_fluency_rate": 0.91,
    }
    v1_p1 = {"structural_pass_rate": 0.90, "persian_ok_rate": 0.92}
    good_v2_p1 = {"structural_pass_rate": 0.87, "persian_ok_rate": 0.90}

    ok = evaluate_phase2_release_gate(v1_p2, good_v2_p2, v1_p1_summary=v1_p1, v2_p1_summary=good_v2_p1)
    assert ok["approved"] is True
    assert ok["passed_count"] == ok["total_count"] == 8

    # Counterexample A: Catastrophic forgetting (<94% of v1 structural quality -> 0.80 < 0.846)
    forgot_v2_p1 = {"structural_pass_rate": 0.80, "persian_ok_rate": 0.90}
    forgot = evaluate_phase2_release_gate(v1_p2, good_v2_p2, v1_p1_summary=v1_p1, v2_p1_summary=forgot_v2_p1)
    assert forgot["approved"] is False
    assert any(c["id"] == "p2_anti_forgetting_phase1_structural" and not c["passed"] for c in forgot["criteria"])

    # Counterexample B: Single hallucinated <tool_response> tag MUST block v2 release!
    hall_v2 = {**good_v2_p2, "no_hallucinated_tool_response_rate": 0.96}
    hall = evaluate_phase2_release_gate(v1_p2, hall_v2, v1_p1_summary=v1_p1, v2_p1_summary=good_v2_p1)
    assert hall["approved"] is False
    assert any(c["id"] == "p2_zero_hallucinated_tool_response" and not c["passed"] for c in hall["criteria"])


def test_release_gate_cli_strict_exit_codes(tmp_path: Path) -> None:
    eval_json = tmp_path / "p1_eval.json"
    eval_json.write_text(
        json.dumps(
            {
                "summaries": {
                    "Base": {
                        "structural_pass_rate": 0.4,
                        "thinking_persian_purity_rate": 0.2,
                        "tag_valid_rate": 0.5,
                        "no_cjk_rate": 0.8,
                        "no_repetition_rate": 0.9,
                        "persian_ok_rate": 0.7,
                    },
                    "AAIP-v1": {
                        "structural_pass_rate": 0.88,
                        "thinking_persian_purity_rate": 0.92,
                        "tag_valid_rate": 0.97,
                        "no_cjk_rate": 1.0,
                        "no_repetition_rate": 0.99,
                        "persian_ok_rate": 0.94,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    out_md = tmp_path / "cert.md"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "aaip.eval.release_gate",
            "--stage",
            "phase1",
            "--phase1-eval-json",
            str(eval_json),
            "--output-md",
            str(out_md),
            "--strict",
        ],
        cwd=str(REPO_ROOT),
        env={"PYTHONPATH": str(REPO_ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_md.exists()
    assert "APPROVED FOR RELEASE" in out_md.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 3. Training Signatures & Both GPU Notebooks (Step 1.4 & Step 2.5) Integrity
# ---------------------------------------------------------------------------


def test_train_sft_and_merge_export_signatures_support_phase2_chaining() -> None:
    train_params = set(inspect.signature(run_training).parameters.keys())
    assert {
        "base_model_override",
        "max_seq_length_override",
        "epochs_override",
        "batch_size_override",
        "grad_accum_override",
        "save_steps_override",
    }.issubset(train_params)

    merge_params = set(inspect.signature(merge_and_export).parameters.keys())
    assert {"stage", "model_name", "eval_report_md", "private"}.issubset(merge_params)
    assert inspect.signature(merge_and_export).parameters["private"].default is True


def test_phase1_and_phase2_gpu_notebooks_valid_with_2026_torchao_fix_and_zero_secrets() -> None:
    import yaml

    secret_re = re.compile(r"(?:ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,})")
    for nb_name in ("phase1_train_colab_kaggle.ipynb", "phase2_train_colab_kaggle.ipynb"):
        path = REPO_ROOT / "notebooks" / nb_name
        raw = path.read_text(encoding="utf-8")
        assert not secret_re.search(raw), f"Secret found in {nb_name}"
        nb = json.loads(raw)
        assert nb["nbformat"] == 4
        joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        assert "pip uninstall -y torchao" in joined
        assert "CUDA_VISIBLE_DEVICES=0" in joined
        assert "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" in joined
        assert "--batch-size 1" in joined
        assert "--save-steps 40" in joined
        assert "aaip.eval.release_gate" in joined
        assert "aaip.training.merge_export" in joined
        assert "sys.path.insert(0" in joined
        assert "--max-new-tokens 1024" in joined
        assert "HF_PRIVATE = True" in joined

    # Verify T4 Qwen2.5 151,936-vocab OOM guards in both YAML configs
    for cfg_name in ("phase1_persian_thinking.yaml", "phase2_tool_grounding.yaml"):
        cfg = yaml.safe_load((REPO_ROOT / "configs" / cfg_name).read_text(encoding="utf-8"))["training"]
        assert cfg["per_device_train_batch_size"] == 1
        assert cfg["gradient_accumulation_steps"] == 16
        assert cfg["group_by_length"] is True
        assert cfg["save_steps"] <= 50


def test_evaluate_phase1_summarize_reports_tag_reason_counts() -> None:
    from aaip.eval.evaluate_phase1 import score_response, summarize_scores

    items = [
        {
            "id": "p1",
            "category": "reasoning",
            "expect_thinking": True,
            "messages": [{"role": "user", "content": "مسئله"}],
        },
        {
            "id": "p2",
            "category": "direct",
            "expect_thinking": False,
            "messages": [{"role": "user", "content": "سلام"}],
        },
    ]
    s1 = score_response(items[0], "<think>بررسی مرحله به مرحله مسئله فارسی بدون بسته شدن تگ...")
    s2 = score_response(items[1], "سلام! چطور می‌توانم کمکتان کنم؟")
    summary = summarize_scores([s1, s2])
    assert summary["tag_reason_counts"]["malformed_think_tags:['<think>']"] == 1
    assert summary["tag_reason_counts"]["no_think_block"] == 1


def test_should_deep_think_does_not_trigger_on_compound_persian_greetings() -> None:
    from aaip.inference.chat_engine import should_deep_think

    # Compound greetings containing 'چطوره/چطوری' must stay direct (no false-positive thinking)
    for greeting in (
        "سلام! حالت چطوره؟",
        "سلام خوبی؟",
        "درود، چطوری؟",
        "سلام، حالتون چطوره؟",
        "ممنون، مرسی!",
    ):
        assert should_deep_think(greeting, mode="auto") is False, f"False positive on: {greeting}"

    # Genuine analytical 'چطور' questions MUST still activate deep thinking
    assert should_deep_think("چطور می‌توانیم خطای الگوریتم را کاهش دهیم؟", mode="auto") is True
    assert should_deep_think("چرا حافظه GPU پر می‌شود؟", mode="auto") is True


