"""Phase 8 & 9: 6-Step Binary Discovery Engine (Dual-Mirror Debate, <v_quote> Verifier, Swap-Averaged Arbiter & Unlock Gate)."""

from aaip.discovery.orchestrator import (
    DEFAULT_SHORT_CIRCUIT_THRESHOLD,
    MAX_DEBATE_ROUNDS,
    DiscoveryResult,
    MirrorTurnOutput,
    ToolEvidenceRecord,
    evaluate_epistemic_value_filter,
    extract_v_quotes,
    run_binary_discovery,
    run_swap_averaged_arbiter,
    verify_v_quotes,
)

__all__ = [
    "DEFAULT_SHORT_CIRCUIT_THRESHOLD",
    "MAX_DEBATE_ROUNDS",
    "DiscoveryResult",
    "MirrorTurnOutput",
    "ToolEvidenceRecord",
    "evaluate_epistemic_value_filter",
    "extract_v_quotes",
    "run_binary_discovery",
    "run_swap_averaged_arbiter",
    "verify_v_quotes",
]
