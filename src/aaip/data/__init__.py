"""Phase 1 data cleaning, thinking-protocol formatting, and dataset building utilities."""

from aaip.data.dataset_builder import BuildReport, DatasetBuilderConfig, process_records
from aaip.data.persian_cleaner import (
    contains_translation_artifact,
    has_repetition_loop,
    has_unexpected_cjk,
    normalize_persian_text,
)
from aaip.data.thinking_formatter import (
    AAIP_SYSTEM_DIRECT_EN,
    AAIP_SYSTEM_DIRECT_FA,
    AAIP_SYSTEM_THINKING_EN,
    AAIP_SYSTEM_THINKING_FA,
    apply_system_prompt_policy,
    attach_reasoning,
    validate_think_tags,
)

__all__ = [
    "AAIP_SYSTEM_DIRECT_EN",
    "AAIP_SYSTEM_DIRECT_FA",
    "AAIP_SYSTEM_THINKING_EN",
    "AAIP_SYSTEM_THINKING_FA",
    "BuildReport",
    "DatasetBuilderConfig",
    "apply_system_prompt_policy",
    "attach_reasoning",
    "contains_translation_artifact",
    "has_repetition_loop",
    "has_unexpected_cjk",
    "normalize_persian_text",
    "process_records",
    "validate_think_tags",
]
