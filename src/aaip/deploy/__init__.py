"""AAIP Phase 7 — 100%-Online Cloud & Hugging Face Spaces Deployment Utilities."""

from __future__ import annotations

from typing import Any

__all__ = ["deploy_to_hf_space", "stage_hf_space_bundle"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from aaip.deploy import push_hf_space

        return getattr(push_hf_space, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
