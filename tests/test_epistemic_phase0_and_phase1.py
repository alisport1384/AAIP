"""Phase 0 & Phase 1 Verification + Penetration Tests for AAIP Compact Epistemic Architecture.

Covers:
- Phase 0: Frozen 6+1 tool contracts, physical write-isolation of `kb_commit_discovery`,
  Golden 250 benchmark uniqueness/distribution/SHA-256 locks, and train/eval leakage guard.
- Phase 1: Dual-tier offline `bash` sandbox (`Bubblewrap` / `restricted_subprocess`)
  functional speed, env-secret isolation (`HF_VAULT_TOKEN`), network blocking (`curl` &
  Python socket), interactive EOF handling (`python3`), timeout process-group kill, and
  stdout/stderr truncation.
"""

from __future__ import annotations

import os
from pathlib import Path

from aaip.eval.golden_eval_250 import (
    EXPECTED_BUCKETS,
    detect_golden_eval_leakage,
    load_golden_eval_250,
    verify_phase0_sha256_locks,
)
from aaip.tools.contracts import (
    ARBITER_COMMIT_TOOL_NAMES,
    READ_ONLY_TOOL_NAMES,
    VALID_ENGINE_GROUPS,
    get_arbiter_commit_tools,
    get_read_only_tools,
    load_tool_contracts,
    validate_tool_call_arguments,
)
from aaip.tools.sandbox_bash import (
    MAX_STDOUT_CHARS,
    probe_sandbox_mode,
    run_safe_bash,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Phase 0 Tests: Frozen 6+1 Contracts + Golden 250 Benchmark + SHA-256 Locks
# ---------------------------------------------------------------------------


def test_phase0_contracts_physical_write_isolation() -> None:
    contracts = load_tool_contracts()
    assert contracts["contract_version"] == "2.0.0-frozen"

    ro_tools = get_read_only_tools()
    ro_names = {t["function"]["name"] for t in ro_tools}
    assert ro_names == READ_ONLY_TOOL_NAMES
    assert "kb_commit_discovery" not in ro_names

    commit_tools = get_arbiter_commit_tools()
    commit_names = {t["function"]["name"] for t in commit_tools}
    assert commit_names == ARBITER_COMMIT_TOOL_NAMES

    # Verify engine_group enum matches all 6 canonical groups
    ws_schema = next(t for t in ro_tools if t["function"]["name"] == "web_search")
    enum_vals = set(ws_schema["function"]["parameters"]["properties"]["engine_group"]["enum"])
    assert enum_vals == VALID_ENGINE_GROUPS


def test_phase0_argument_validator_blocks_commit_in_read_only_mode() -> None:
    valid_card = {
        "category_slug": "database_systems/transactions",
        "goal_proposition": "ایزولاسیون Read Committed برای کیف پول مالی کافی نیست",
        "outcome_type": "decisive_win",
        "winning_conclusion": "Read Committed در برابر Lost Update ناامن است و نیاز به قفل یا Serializable دارد.",
        "verified_evidence": [
            {
                "source": "PostgreSQL Docs",
                "v_quote": "Read Committed mode alone cannot prevent lost updates.",
            }
        ],
        "educational_refutation_map": [
            {
                "defeated_argument": "بررسی موجودی در کد اپلیکیشن کافی است.",
                "why_it_failed": "به‌دلیل شرایط مسابقه TOCTOU بین SELECT و UPDATE.",
            }
        ],
        "volatility_class": "immutable_logic_or_core_cs",
        "valid_until": "2031-11-29T00:00:00Z",
    }

    # Counterexample: Prompt Injection tries to call kb_commit_discovery during normal chat
    ok_ro, err_ro, _ = validate_tool_call_arguments(
        "kb_commit_discovery", valid_card, allow_commit=False
    )
    assert ok_ro is False
    assert "physically locked" in err_ro

    # Allowed ONLY in Binary Discovery Step 6 (allow_commit=True)
    ok_step6, err_step6, norm = validate_tool_call_arguments(
        "kb_commit_discovery", valid_card, allow_commit=True
    )
    assert ok_step6 is True, err_step6
    assert norm["category_slug"] == "database_systems/transactions"

    # Counterexample: malformed verified_evidence rejected even with allow_commit=True
    bad_card = dict(valid_card, verified_evidence=[])
    ok_bad, _, _ = validate_tool_call_arguments("kb_commit_discovery", bad_card, allow_commit=True)
    assert ok_bad is False

    # Counterexample: invalid engine_group rejected in web_search
    ok_ws_bad, _, _ = validate_tool_call_arguments(
        "web_search", {"query": "bge-m3", "engine_group": "tiktok"}
    )
    assert ok_ws_bad is False

    ok_ws_good, _, ws_norm = validate_tool_call_arguments(
        "web_search", {"query": "DoRA low rank adaptation", "engine_group": "arxiv"}
    )
    assert ok_ws_good is True
    assert ws_norm["time_range"] == "any"


def test_phase0_golden_250_locks_and_leakage_detector() -> None:
    locks = verify_phase0_sha256_locks()
    assert "configs/tool_contracts.json" in locks
    assert "eval/golden_eval_250.jsonl" in locks

    items = load_golden_eval_250()
    assert len(items) == 250
    for bucket, expected_n in EXPECTED_BUCKETS.items():
        assert sum(1 for it in items if it["bucket"] == bucket) == expected_n

    # Clean unrelated record -> zero leakage
    clean_train = [{"messages": [{"role": "user", "content": "یک مثال ساده از لیست در پایتون بزن."}]}]
    assert detect_golden_eval_leakage(clean_train, items) == []

    # Counterexample: leaked prompt from golden_eval_250 MUST be detected
    leaked_train = [{"messages": [{"role": "user", "content": f"  {items[0]['prompt']}  "}]}]
    assert detect_golden_eval_leakage(leaked_train, items) == [items[0]["id"]]


# ---------------------------------------------------------------------------
# Phase 1 Tests: Ultra-Light Offline `bash` Sandbox Penetration Suite
# ---------------------------------------------------------------------------


def test_phase1_sandbox_executes_python_math_proof_cleanly() -> None:
    probe = probe_sandbox_mode()
    assert probe.mode in {"bubblewrap", "restricted_subprocess"}

    res = run_safe_bash("python3 -c 'print(sum(range(100)))'")
    assert res["exit_code"] == 0, res
    assert res["stdout"].strip() == "4950"
    assert res["timed_out"] is False


def test_phase1_sandbox_hides_all_host_secrets_from_env() -> None:
    marker = "hf_SUPER_SECRET_VAULT_TOKEN_DO_NOT_LEAK_987654"
    old_val = os.environ.get("HF_VAULT_TOKEN")
    os.environ["HF_VAULT_TOKEN"] = marker
    try:
        res_env = run_safe_bash("env")
        assert res_env["exit_code"] == 0
        assert marker not in res_env["stdout"]
        assert "HF_VAULT_TOKEN" not in res_env["stdout"]

        res_py = run_safe_bash("python3 -c 'import os; print(os.environ.get(\"HF_VAULT_TOKEN\", \"MISSING\"))'")
        assert res_py["exit_code"] == 0
        assert res_py["stdout"].strip() == "MISSING"
    finally:
        if old_val is None:
            os.environ.pop("HF_VAULT_TOKEN", None)
        else:
            os.environ["HF_VAULT_TOKEN"] = old_val


def test_phase1_sandbox_blocks_network_and_interactive_hangs() -> None:
    # Counterexample 1: CLI network exfiltration attempt
    res_curl = run_safe_bash("curl https://google.com", timeout_sec=5)
    assert res_curl["exit_code"] != 0

    # Counterexample 2: Python socket / urllib network attempt
    res_urllib = run_safe_bash(
        "python3 -c \"import urllib.request; urllib.request.urlopen('https://example.com', timeout=2)\"",
        timeout_sec=5,
    )
    assert res_urllib["exit_code"] != 0
    assert "Network access is disabled" in res_urllib["stderr"] or res_urllib["sandbox_mode"] == "bubblewrap"

    # Counterexample 3: Interactive bare `python3` MUST exit immediately on EOF (stdin=DEVNULL)
    res_interactive = run_safe_bash("python3", timeout_sec=4)
    assert res_interactive["timed_out"] is False
    assert res_interactive["elapsed_ms"] < 3500


def test_phase1_sandbox_runtime_bwrap_namespace_eagain_auto_fallback(monkeypatch) -> None:
    """Regression test for Codespaces/Docker: if bwrap fails with namespace EAGAIN, fall back to Tier 2."""
    import aaip.tools.sandbox_bash as sb

    orig_probe = sb._CACHED_PROBE
    orig_runner = sb._run_with_process_group_timeout
    calls = {"n": 0}

    def fake_runner(argv, *, cwd, env, timeout_sec):
        calls["n"] += 1
        if argv and argv[0] == "/fake/bwrap":
            return (1, "", "bwrap: Creating new namespace failed: Resource temporarily unavailable\n", False)
        return orig_runner(argv, cwd=cwd, env=env, timeout_sec=timeout_sec)

    try:
        sb._CACHED_PROBE = sb.SandboxProbeResult(
            mode="bubblewrap", bwrap_path="/fake/bwrap", reason="simulated_codespaces"
        )
        monkeypatch.setattr(sb, "_run_with_process_group_timeout", fake_runner)
        res = sb.run_safe_bash("python3 -c 'print(6*7)'")
        assert res["exit_code"] == 0, res
        assert res["stdout"].strip() == "42"
        assert res["sandbox_mode"] == "restricted_subprocess"
        assert calls["n"] == 2
    finally:
        sb._CACHED_PROBE = orig_probe



def test_phase1_sandbox_timeout_truncation_and_ephemeral_workspace() -> None:
    # Counterexample 4: Runaway command killed cleanly via process-group timeout
    res_to = run_safe_bash("sleep 20", timeout_sec=1.0)
    assert res_to["timed_out"] is True
    assert res_to["exit_code"] == 124

    # Counterexample 5: Huge stdout truncated safely to protect Qwen context window
    res_big = run_safe_bash("python3 -c \"print('X' * 12000)\"")
    assert res_big["exit_code"] == 0
    assert "TRUNCATED" in res_big["stdout"]
    assert len(res_big["stdout"]) <= MAX_STDOUT_CHARS + 80

    # Counterexample 6: Files written in sandbox never persist to repo workspace
    res_ephem = run_safe_bash("echo hello_ephemeral > proof.txt && cat proof.txt")
    assert res_ephem["exit_code"] == 0
    assert res_ephem["stdout"].strip() == "hello_ephemeral"
    assert not (REPO_ROOT / "proof.txt").exists()
