"""AAIP evaluation suites and benchmark scoring."""

from __future__ import annotations

from typing import Any

__all__ = [
    "extract_think_and_answer",
    "load_benchmark",
    "render_markdown_report",
    "score_response",
    "summarize_scores",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from aaip.eval import evaluate_phase1

        return getattr(evaluate_phase1, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
