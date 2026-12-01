"""Compatibility shims for loading HF tokenizers from directories we did not create.

Why this file exists (cycle 40, run #4):
    run #4 died after ~40 minutes inside `AutoTokenizer.from_pretrained(...)` with

        AttributeError: 'list' object has no attribute 'keys'
        tokenization_utils_base.py:1210  in _set_model_specific_special_tokens

    The private Phase-1 base (`AliErfun/AAIP-Phase1-Persian-v1`) ships a
    `tokenizer_config.json` whose `extra_special_tokens` field is a **list**, while
    transformers >= 4.5x requires a **dict** there. The list form was silently ignored by
    older releases, so the artifact itself is fine - only the loader is strict now.

    Instead of pinning transformers forever, we normalise the artifact once, locally, and
    keep every token declared in `additional_special_tokens` so nothing is lost.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _dedup_extend(seq: list[Any], extra: list[Any]) -> list[Any]:
    out = list(seq)
    for item in extra:
        if item not in out:
            out.append(item)
    return out


def normalize_tokenizer_config(model_dir: str | Path) -> dict[str, Any]:
    """Make `<model_dir>/tokenizer_config.json` loadable by modern transformers.

    Returns a small report: {"changed": bool, "reason": str}. Never raises on malformed input;
    the loader itself will complain if the file is truly unusable.
    """
    cfg_path = Path(model_dir) / "tokenizer_config.json"
    if not cfg_path.exists():
        return {"changed": False, "reason": "no tokenizer_config.json"}
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - defensive
        return {"changed": False, "reason": f"unreadable: {exc!r}"}

    extra = cfg.get("extra_special_tokens")
    if extra is None or isinstance(extra, dict):
        return {"changed": False, "reason": "already compatible"}

    if isinstance(extra, list):
        # Keep the tokens themselves: they belong in additional_special_tokens, which every
        # transformers version understands.
        declared = [t for t in extra if isinstance(t, str)]
        cfg["additional_special_tokens"] = _dedup_extend(
            [t for t in (cfg.get("additional_special_tokens") or []) if isinstance(t, str)],
            declared,
        )
        cfg.pop("extra_special_tokens", None)
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"changed": True, "reason": f"list->additional_special_tokens ({len(declared)} tokens)"}

    cfg.pop("extra_special_tokens", None)
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"changed": True, "reason": f"dropped unsupported type {type(extra).__name__}"}


def load_tokenizer(model_path_or_id: str, **kwargs: Any):
    """`AutoTokenizer.from_pretrained` that survives the legacy list-typed config field."""
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(model_path_or_id, **kwargs)
    except AttributeError as exc:
        if "has no attribute 'keys'" not in str(exc):
            raise
        local = Path(model_path_or_id)
        report = normalize_tokenizer_config(local) if local.is_dir() else {"changed": False}
        if not report.get("changed"):  # pragma: no cover - remote/non-dir path
            raise
        # `local_files_only` keeps this from silently re-downloading a corrupted copy.
        return AutoTokenizer.from_pretrained(model_path_or_id, local_files_only=True, **kwargs)


__all__ = ["load_tokenizer", "normalize_tokenizer_config"]
