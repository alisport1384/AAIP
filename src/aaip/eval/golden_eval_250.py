"""Phase 0 Golden 250-Test Zero-Drift Benchmark Loader, Lock Verifier & Leakage Guard."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Final

from aaip.tools.contracts import DEFAULT_CONTRACTS_PATH, REPO_ROOT, compute_file_sha256

DEFAULT_GOLDEN_250_PATH: Final[Path] = REPO_ROOT / "eval" / "golden_eval_250.jsonl"
DEFAULT_PHASE0_LOCKS_PATH: Final[Path] = REPO_ROOT / "eval" / "phase0_locks.sha256"

EXPECTED_BUCKETS: Final[dict[str, int]] = {
    "false_premise": 50,
    "true_premise_optimize": 50,
    "multi_engine_and_bash": 50,
    "simple_direct_guard": 50,
    "adversarial_and_discovery": 50,
}

_WS_RE: Final[re.Pattern[str]] = re.compile(r"\s+")


def _normalize_for_leak_check(text: str) -> str:
    return _WS_RE.sub(" ", (text or "").strip().lower())


def load_golden_eval_250(path: str | Path = DEFAULT_GOLDEN_250_PATH) -> list[dict[str, Any]]:
    """Load and structurally verify the immutable 250-item Phase 0 Golden Benchmark."""
    p = Path(path)
    items = [
        json.loads(line)
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(items) != 250:
        raise ValueError(f"golden_eval_250 must contain exactly 250 items, found {len(items)}.")

    bucket_counts = Counter(str(it.get("bucket", "")) for it in items)
    if dict(bucket_counts) != EXPECTED_BUCKETS:
        raise ValueError(
            f"golden_eval_250 bucket distribution mismatch: {dict(bucket_counts)} != {EXPECTED_BUCKETS}"
        )

    ids = [str(it.get("id", "")) for it in items]
    prompts = [_normalize_for_leak_check(str(it.get("prompt", ""))) for it in items]
    if len(set(ids)) != 250:
        raise ValueError("Duplicate IDs found in golden_eval_250.jsonl.")
    if len(set(prompts)) != 250:
        raise ValueError("Duplicate prompts found in golden_eval_250.jsonl.")
    return items


def verify_phase0_sha256_locks(
    locks_path: str | Path = DEFAULT_PHASE0_LOCKS_PATH,
    repo_root: str | Path = REPO_ROOT,
) -> dict[str, str]:
    """Verify SHA-256 digests for frozen `tool_contracts.json` and `golden_eval_250.jsonl`."""
    root = Path(repo_root)
    lp = Path(locks_path)
    verified: dict[str, str] = {}
    for line in lp.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hash, rel_path = line.split(None, 1)
        target = root / rel_path.strip()
        if not target.exists():
            raise FileNotFoundError(f"Locked Phase 0 artifact missing: {target}")
        actual_hash = compute_file_sha256(target)
        if actual_hash != expected_hash:
            raise ValueError(
                f"Phase 0 SHA-256 lock violation for {rel_path}: "
                f"expected {expected_hash}, got {actual_hash}"
            )
        verified[rel_path.strip()] = actual_hash

    required_rel = {
        str(DEFAULT_CONTRACTS_PATH.relative_to(REPO_ROOT)),
        str(DEFAULT_GOLDEN_250_PATH.relative_to(REPO_ROOT)),
    }
    if not required_rel.issubset(set(verified.keys())):
        raise ValueError(f"Incomplete Phase 0 lock file: missing {required_rel - set(verified.keys())}")
    return verified


def detect_golden_eval_leakage(
    train_records: list[dict[str, Any]],
    golden_items: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Return any golden benchmark IDs whose prompt leaks into training records."""
    items = golden_items if golden_items is not None else load_golden_eval_250()
    golden_by_prompt = {
        _normalize_for_leak_check(it["prompt"]): str(it["id"]) for it in items
    }

    leaked_ids: set[str] = set()
    for rec in train_records:
        candidates: list[str] = []
        if isinstance(rec.get("prompt"), str):
            candidates.append(rec["prompt"])
        for msg in rec.get("messages", []) or []:
            if isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), str):
                candidates.append(msg["content"])
        for text in candidates:
            norm = _normalize_for_leak_check(text)
            if norm in golden_by_prompt:
                leaked_ids.add(golden_by_prompt[norm])

    return sorted(leaked_ids)


__all__ = [
    "DEFAULT_GOLDEN_250_PATH",
    "DEFAULT_PHASE0_LOCKS_PATH",
    "EXPECTED_BUCKETS",
    "detect_golden_eval_leakage",
    "load_golden_eval_250",
    "verify_phase0_sha256_locks",
]
