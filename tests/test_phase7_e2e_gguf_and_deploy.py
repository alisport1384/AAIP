"""Comprehensive Phase 7 Tests: E2E 7-Gate Stress, GGUF Pipeline, Cache Invalidation & HF Space Deploy.

Covers:
1. `BoundedTTLCache` LRU eviction, TTL expiry, mutation isolation & RAG delete cache invalidation.
2. `export_gguf.py` pre-flight audit counterexamples (unmerged LoRA, empty safetensors, missing
   tokenizer, direct K-quant rejection), 2-pass plan, and binary GGUF v3 header validation.
3. `GGUFGenerationBackend` Qwen ChatML prompt formatting & orchestrator `gguf` tool-loop wiring.
4. `push_hf_space.py` real repo staging audit, secret-leak blocker counterexample & YAML guard.
5. Full 7-Gate E2E & 10-Turn Stress Runner (`run_phase7_e2e_suite`) + Docker/Colab integrity.
"""

from __future__ import annotations

import json
import shutil
import struct
import time
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from aaip.app.cache import BoundedTTLCache
from aaip.app.orchestrator import AAIPAgentOrchestrator
from aaip.app.server import create_app
from aaip.deploy.push_hf_space import deploy_to_hf_space, stage_hf_space_bundle
from aaip.eval.evaluate_e2e_phase7 import render_markdown_report, run_phase7_e2e_suite
from aaip.inference.chat_engine import DEFAULT_DIRECT_SAMPLING
from aaip.inference.gguf_backend import GGUFGenerationBackend, format_qwen_chatml_prompt
from aaip.training.export_gguf import (
    build_gguf_export_plan,
    export_to_gguf,
    inspect_gguf_header,
    validate_merged_hf_model_dir,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Bounded LRU+TTL Cache & Mutation/Delete Invalidation Counterexamples
# ---------------------------------------------------------------------------


def test_bounded_ttl_cache_lru_expiry_and_deep_copy_isolation() -> None:
    cache = BoundedTTLCache(max_entries=2, ttl_seconds=0.15)
    cache.set("k1", {"hits": [1]})
    cache.set("k2", {"hits": [2]})

    # Mutating returned dict MUST NOT mutate cached copy
    got1 = cache.get("k1")
    assert got1 == {"hits": [1]}
    got1["hits"].append(999)
    assert cache.get("k1") == {"hits": [1]}

    # Adding k3 evicts LRU key (k2, since k1 was just touched)
    cache.set("k3", {"hits": [3]})
    assert cache.get("k2") is None
    assert cache.get("k1") == {"hits": [1]}
    assert cache.get("k3") == {"hits": [3]}

    # TTL expiration
    time.sleep(0.18)
    assert cache.get("k1") is None
    assert cache.stats()["size"] <= 2


# ---------------------------------------------------------------------------
# 2. GGUF 2-Pass Pipeline & Binary Header Validation Counterexamples
# ---------------------------------------------------------------------------


def test_gguf_audit_rejects_unmerged_lora_empty_weights_and_invalid_quants(tmp_path: Path) -> None:
    # Counterexample A: Unmerged LoRA adapter dir
    lora_dir = tmp_path / "lora_adapter"
    lora_dir.mkdir()
    (lora_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    (lora_dir / "adapter_model.safetensors").write_bytes(b"1234")
    audit_lora = validate_merged_hf_model_dir(lora_dir)
    assert audit_lora.is_valid is False
    assert any("unmerged LoRA" in e for e in audit_lora.errors)

    # Counterexample B: Empty 0-byte weight file + missing tokenizer
    broken_dir = tmp_path / "broken_merged"
    broken_dir.mkdir()
    (broken_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]}),
        encoding="utf-8",
    )
    (broken_dir / "model.safetensors").write_bytes(b"")
    audit_broken = validate_merged_hf_model_dir(broken_dir)
    assert audit_broken.is_valid is False
    assert any("empty (0 bytes)" in e for e in audit_broken.errors)
    assert any("Missing tokenizer" in e for e in audit_broken.errors)

    # Valid merged model directory -> dry-run succeeds cleanly
    good_dir = tmp_path / "good_merged"
    good_dir.mkdir()
    (good_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]}),
        encoding="utf-8",
    )
    (good_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (good_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (good_dir / "model.safetensors").write_bytes(b"SAFETENSORS_HEADER_BYTES")

    dry = export_to_gguf(
        good_dir,
        tmp_path / "gguf_out",
        base_outtype="f16",
        quant_types=("Q8_0", "Q4_K_M"),
        dry_run=True,
    )
    assert dry["status"] == "dry_run"
    assert dry["audit"]["is_valid"] is True
    assert len(dry["steps"]) == 3
    assert "convert_hf_to_gguf.py" in dry["steps"][0]["command"][1]
    assert dry["steps"][1]["command"][-1] == "Q8_0"
    assert dry["steps"][2]["command"][-1] == "Q4_K_M"

    # Counterexample C: Direct K-quant as base_outtype rejected
    with pytest.raises(ValueError, match="Unsupported base_outtype"):
        build_gguf_export_plan(good_dir, tmp_path / "out", base_outtype="Q4_K_M")

    # Counterexample D: Unknown quantization preset rejected
    with pytest.raises(ValueError, match="Unsupported quantization preset"):
        build_gguf_export_plan(good_dir, tmp_path / "out", quant_types=("Q99_FAKE",))


def test_gguf_binary_header_inspector_valid_and_corrupt_counterexamples(tmp_path: Path) -> None:
    valid_gguf = tmp_path / "valid.gguf"
    valid_gguf.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 290, 28) + b"\x00" * 32)
    info = inspect_gguf_header(valid_gguf)
    assert info.magic_valid is True
    assert info.version == 3
    assert info.tensor_count == 290
    assert info.metadata_kv_count == 28

    bad_magic = tmp_path / "bad_magic.gguf"
    bad_magic.write_bytes(b"FAKE" + struct.pack("<IQQ", 3, 10, 5))
    with pytest.raises(ValueError, match="Invalid GGUF magic"):
        inspect_gguf_header(bad_magic)

    bad_ver = tmp_path / "bad_ver.gguf"
    bad_ver.write_bytes(b"GGUF" + struct.pack("<IQQ", 99, 10, 5))
    with pytest.raises(ValueError, match="Unsupported GGUF format version"):
        inspect_gguf_header(bad_ver)

    zero_tensors = tmp_path / "zero_tensors.gguf"
    zero_tensors.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 5))
    with pytest.raises(ValueError, match="tensor_count is 0"):
        inspect_gguf_header(zero_tensors)


# ---------------------------------------------------------------------------
# 3. GGUF Backend Formatting & Orchestrator Integration
# ---------------------------------------------------------------------------


def test_gguf_backend_chatml_prompt_and_orchestrator_tool_loop(tmp_path: Path) -> None:
    prompt = format_qwen_chatml_prompt(
        [{"role": "system", "content": "SYS"}, {"role": "user", "content": "سلام"}],
        prefill_prefix="<think>\n",
    )
    assert "<|im_start|>system\nSYS<|im_end|>\n" in prompt
    assert prompt.endswith("<|im_start|>assistant\n<think>\n")

    # Mock llama-cpp callable returning tool call then final Persian answer
    scripted = [
        '<think>باید ۹ در ۱۲ را حساب کنم.</think>\n<tool_call>\n{"name": "calculate", "arguments": {"expression": "9 * 12"}}\n</tool_call>',
        "<think>پاسخ ۱۰۸ شد.</think>\nنتیجه دقیق برابر **۱۰۸** است.",
    ]
    calls = {"n": 0}

    def _fake_llama(prompt_str: str, **kwargs: Any) -> dict[str, Any]:
        idx = min(calls["n"], len(scripted) - 1)
        calls["n"] += 1
        return {"choices": [{"text": scripted[idx]}]}

    gguf_backend = GGUFGenerationBackend(tmp_path / "fake.gguf", _llama_instance=_fake_llama)
    # Direct generate check
    assert "tool_call" in gguf_backend.generate([{"role": "user", "content": "9*12"}], sampling=DEFAULT_DIRECT_SAMPLING)

    # Reset and wire into FastAPI app with `backend_mode="gguf"`
    calls["n"] = 0
    base_app = create_app(data_dir=tmp_path / "run")
    orch = AAIPAgentOrchestrator(
        session_store=base_app.state.session_store,
        dispatcher=base_app.state.dispatcher,
        backend_mode="gguf",
        hf_backend=gguf_backend,
    )
    app = create_app(
        data_dir=tmp_path / "run",
        rag_manager=base_app.state.rag_manager,
        orchestrator=orch,
    )
    client = TestClient(app)
    res = client.post(
        "/api/chat",
        json={"message": "۹ ضربدر ۱۲؟", "enable_rag": False, "enable_web": False, "enable_calculator": True},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["backend_mode"] == "gguf"
    assert body["calculation"]["result"] == "108"
    assert "۱۰۸" in body["answer"]


# ---------------------------------------------------------------------------
# 4. HF Docker Space Bundler, YAML Audit & Secret-Leak Blocker
# ---------------------------------------------------------------------------


def test_hf_space_bundle_dry_run_and_secret_leak_counterexample(tmp_path: Path) -> None:
    dry = deploy_to_hf_space("alisport1384/aaip-test", repo_root=REPO_ROOT, dry_run=True)
    assert dry["status"] == "dry_run"
    bundle = dry["bundle"]
    assert bundle["secret_scan"] == "clean"
    assert "Dockerfile" in bundle["files"]
    assert "README.md" in bundle["files"]
    assert "requirements-app.txt" in bundle["files"]
    assert not any("__pycache__" in f or ".git/" in f or f.endswith(".env") for f in bundle["files"])

    # Counterexample: leaked HF token inside repo MUST abort Space bundle staging!
    tainted_repo = tmp_path / "tainted_repo"
    shutil.copytree(REPO_ROOT / "src", tainted_repo / "src")
    shutil.copytree(REPO_ROOT / "docs", tainted_repo / "docs")
    shutil.copytree(REPO_ROOT / "deploy", tainted_repo / "deploy")
    for fname in ("Dockerfile", "requirements-app.txt", "pyproject.toml"):
        shutil.copy2(REPO_ROOT / fname, tainted_repo / fname)
    fake_tok = "hf_" + "A" * 28
    (tainted_repo / "docs" / "leak_test.md").write_text(f"token={fake_tok}\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="Secret scan blocked deployment"):
        stage_hf_space_bundle(tainted_repo, tmp_path / "staged_out")


# ---------------------------------------------------------------------------
# 5. Full Phase-7 7-Gate E2E Stress Suite & Deployment Artifact Integrity
# ---------------------------------------------------------------------------


def test_phase7_e2e_seven_gate_stress_suite_passes_all_gates() -> None:
    report = run_phase7_e2e_suite(REPO_ROOT)
    assert report["all_passed"] is True, json.dumps(report, ensure_ascii=False, indent=2)
    assert report["passed_gates"] == 7
    assert report["total_gates"] == 7

    md = render_markdown_report(report)
    assert "READY FOR v1.0.0" in md
    assert "گیت ۶: تست استرس گفتگوی پیوسته ۱۰ نوبتی" in md


def test_deployment_artifacts_docker_compose_and_phase7_colab_valid() -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "USER user" in dockerfile
    assert "EXPOSE 7860" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "urllib.request" in dockerfile

    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert "aaip-app" in compose["services"]
    assert "llama-cpp-server" in compose["services"]

    nb = json.loads((REPO_ROOT / "notebooks" / "phase7_full_pipeline_export_and_deploy_colab.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 5
