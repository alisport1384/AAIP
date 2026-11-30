"""Phase 8 (6-Step Binary Discovery — Dry-Run) & Phase 9 (Live Commit Unlock Gate).

Implements the complete Zero-Drift Dialectical Discovery protocol from
`docs/14-compact-epistemic-master-plan.md` & `QWEN_ULTIMATE_END_TO_END_MASTER_GUIDE.md`:

  Step 0 — Short-Circuit Cache:
           Query 32-bit `DialecticalVault` first; if `score > 0.85` AND `is_valid`, return immediately!
  Step 1 — Mirror 1 (Thesis / Epistemic Core, strictly read-only `allow_commit=False`).
  Step 2 — Mirror 2 (Antithesis / Adversarial-DoRA Counter-Skeptic, strictly read-only `allow_commit=False`).
  Step 3 — Multi-Round Exchange (`MAX_DEBATE_ROUNDS = 3`) with deterministic Stopping Rules:
           (a) Honest concession, (b) Diminishing returns (0 new verified evidence), (c) Max rounds.
  Step 4 — Deterministic `<v_quote>` Substring Verifier against raw tool transcripts
           (100% immune to hallucinated citations/quotes!).
  Step 5 — Swap-Averaged Position-Bias-Free Arbiter:
           Scores (M1 vs M2) AND (M2 vs M1), maps back, averages scores to eliminate order bias.
  Step 6 — Epistemic Value Filter + Exclusive `kb_commit_discovery` Write Gate (`allow_commit=True`):
           Validates through frozen Phase 0 contract and routes through Phase 3 `VaultCommitQueue`
           in `dry_run=True` (Phase 8) or `dry_run=False` (Phase 9 unlocked).
"""

from __future__ import annotations

import inspect
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable

from aaip.data.persian_cleaner import normalize_persian_text
from aaip.tools.contracts import validate_tool_call_arguments
from aaip.vault.dialectical_vault import DialecticalVault, VaultCommitQueue

MAX_DEBATE_ROUNDS = 3
DEFAULT_SHORT_CIRCUIT_THRESHOLD = 0.85
DECISIVE_WIN_MARGIN = 0.15
MIN_COMMIT_CONFIDENCE = 0.65

_V_QUOTE_RE = re.compile(r"<v_quote>(.*?)</v_quote>", re.DOTALL)
_WS_RE = re.compile(r"\s+")

_VOLATILITY_TTL_DAYS: dict[str, int] = {
    "immutable_logic_or_core_cs": 3650,
    "slow_moving_science_or_engineering": 730,
    "fast_moving_tech_or_policy": 180,
    "volatile_news_or_market": 7,
}


@dataclass(slots=True)
class ToolEvidenceRecord:
    """Raw tool transcript captured during read-only Mirror 1 / Mirror 2 investigation."""

    source: str
    raw_text: str


@dataclass(slots=True)
class MirrorTurnOutput:
    """Structured output returned by Mirror 1 (Thesis) or Mirror 2 (Antithesis) for one round."""

    role: str  # "mirror_1_thesis" | "mirror_2_antithesis"
    argument: str
    tool_evidence: list[ToolEvidenceRecord] = field(default_factory=list)
    conceded: bool = False
    attempted_commit_blocked: bool = False


@dataclass(slots=True)
class DiscoveryResult:
    """Full audit record of one 6-Step Binary Discovery run."""

    status: str
    cache_hit: bool
    proposition: str
    category_slug: str
    rounds_executed: int
    stop_reason: str
    verified_evidence: list[dict[str, str]]
    rejected_fabricated_quotes: list[str]
    arbiter_summary: dict[str, Any]
    epistemic_filter: dict[str, Any]
    commit_result: dict[str, Any]
    winning_conclusion: str
    cached_card: dict[str, Any] | None = None


MirrorFn = Callable[
    [str, str, int, list[dict[str, Any]]],
    MirrorTurnOutput | Awaitable[MirrorTurnOutput],
]
ArbiterPassFn = Callable[
    [str, str, str, list[dict[str, str]]],
    dict[str, Any] | Awaitable[dict[str, Any]],
]


async def _maybe_await(val: Any) -> Any:
    if inspect.isawaitable(val):
        return await val
    return val


def _norm_quote(text: str) -> str:
    return _WS_RE.sub(" ", normalize_persian_text(text or "")).strip().lower()


def extract_v_quotes(text: str) -> list[str]:
    """Extract all `<v_quote>...</v_quote>` spans from mirror text."""
    return [m.group(1).strip() for m in _V_QUOTE_RE.finditer(text or "") if m.group(1).strip()]


def verify_v_quotes(
    arguments: list[str],
    transcripts: list[ToolEvidenceRecord],
) -> tuple[list[dict[str, str]], list[str]]:
    """Deterministically verify every `<v_quote>` as an exact normalized substring of raw tool outputs.

    Returns:
        (verified_evidence, rejected_fabricated_quotes)
    """
    norm_sources: list[tuple[str, str]] = [
        (rec.source.strip() or "tool_output", _norm_quote(rec.raw_text))
        for rec in transcripts
        if rec.raw_text and rec.raw_text.strip()
    ]

    verified: list[dict[str, str]] = []
    rejected: list[str] = []
    seen_verified: set[tuple[str, str]] = set()
    seen_rejected: set[str] = set()

    for arg in arguments:
        for raw_q in extract_v_quotes(arg):
            nq = _norm_quote(raw_q)
            if len(nq) < 5:
                if raw_q not in seen_rejected:
                    seen_rejected.add(raw_q)
                    rejected.append(raw_q)
                continue

            matched_source: str | None = None
            for src, n_corpus in norm_sources:
                if nq in n_corpus:
                    matched_source = src
                    break

            if matched_source is not None:
                key = (matched_source, nq)
                if key not in seen_verified:
                    seen_verified.add(key)
                    verified.append({"source": matched_source, "v_quote": raw_q})
            else:
                if raw_q not in seen_rejected:
                    seen_rejected.add(raw_q)
                    rejected.append(raw_q)

    return verified, rejected


async def run_swap_averaged_arbiter(
    *,
    proposition: str,
    mirror1_text: str,
    mirror2_text: str,
    verified_evidence: list[dict[str, str]],
    arbiter_pass_fn: ArbiterPassFn,
) -> dict[str, Any]:
    """Step 5: Run Arbiter in BOTH (M1, M2) and (M2, M1) orders and average to erase position bias."""
    fwd = await _maybe_await(
        arbiter_pass_fn(proposition, mirror1_text, mirror2_text, verified_evidence)
    )
    swp = await _maybe_await(
        arbiter_pass_fn(proposition, mirror2_text, mirror1_text, verified_evidence)
    )

    fwd_m1 = float(fwd.get("score_a", 0.5))
    fwd_m2 = float(fwd.get("score_b", 0.5))
    # In swapped pass, candidate A is Mirror 2 and candidate B is Mirror 1!
    swp_m2 = float(swp.get("score_a", 0.5))
    swp_m1 = float(swp.get("score_b", 0.5))

    avg_m1 = round(0.5 * (fwd_m1 + swp_m1), 4)
    avg_m2 = round(0.5 * (fwd_m2 + swp_m2), 4)
    avg_conf = round(0.5 * (float(fwd.get("confidence", 0.5)) + float(swp.get("confidence", 0.5))), 4)
    position_bias_delta = round(abs(fwd_m1 - swp_m1), 4)

    margin = abs(avg_m1 - avg_m2)
    if margin >= DECISIVE_WIN_MARGIN:
        outcome_type = "decisive_win"
        winner = "mirror_1_thesis" if avg_m1 > avg_m2 else "mirror_2_antithesis"
    else:
        outcome_type = "conditional_synthesis"
        winner = "synthesis"

    # Prefer arbiter's explicit synthesis/conclusion; fallback cleanly to winning mirror
    winning_conclusion = str(
        fwd.get("winning_conclusion")
        or swp.get("winning_conclusion")
        or (mirror1_text if avg_m1 >= avg_m2 else mirror2_text)
    ).strip()

    refutation_map = fwd.get("educational_refutation_map") or swp.get("educational_refutation_map") or []
    volatility_class = str(
        fwd.get("volatility_class")
        or swp.get("volatility_class")
        or "slow_moving_science_or_engineering"
    )

    return {
        "avg_m1_score": avg_m1,
        "avg_m2_score": avg_m2,
        "score_margin": round(margin, 4),
        "avg_confidence": avg_conf,
        "position_bias_delta": position_bias_delta,
        "winner": winner,
        "outcome_type": outcome_type,
        "winning_conclusion": winning_conclusion,
        "educational_refutation_map": refutation_map,
        "volatility_class": volatility_class,
        "forward_pass": {"score_m1": fwd_m1, "score_m2": fwd_m2},
        "swapped_pass": {"score_m1": swp_m1, "score_m2": swp_m2},
    }


def evaluate_epistemic_value_filter(
    *,
    proposition: str,
    winning_conclusion: str,
    verified_evidence: list[dict[str, str]],
    avg_confidence: float,
    volatility_class: str,
    allow_volatile_commit: bool = False,
) -> dict[str, Any]:
    """Step 6 Pre-Commit Gate: block unverified, low-confidence, trivial, or ephemeral vault pollution."""
    reasons: list[str] = []
    if len(proposition.strip()) < 10:
        reasons.append("proposition_too_trivial")
    if len(winning_conclusion.strip()) < 25:
        reasons.append("conclusion_too_short")
    if len(verified_evidence) < 1:
        reasons.append("zero_verified_v_quotes")
    if avg_confidence < MIN_COMMIT_CONFIDENCE:
        reasons.append(f"low_confidence_{avg_confidence:.2f}_below_{MIN_COMMIT_CONFIDENCE:.2f}")
    if volatility_class == "volatile_news_or_market" and not allow_volatile_commit:
        reasons.append("volatile_news_blocked_from_long_term_vault")

    return {"passed": len(reasons) == 0, "reasons": reasons}


def _compute_valid_until_iso(volatility_class: str) -> str:
    days = _VOLATILITY_TTL_DAYS.get(volatility_class, 365)
    dt = datetime.now(timezone.utc) + timedelta(days=days)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


async def run_binary_discovery(
    *,
    proposition: str,
    category_slug: str,
    vault: DialecticalVault,
    mirror1_fn: MirrorFn,
    mirror2_fn: MirrorFn,
    arbiter_pass_fn: ArbiterPassFn,
    commit_queue: VaultCommitQueue | None = None,
    dry_run: bool = True,
    max_rounds: int = MAX_DEBATE_ROUNDS,
    short_circuit_threshold: float = DEFAULT_SHORT_CIRCUIT_THRESHOLD,
    allow_volatile_commit: bool = False,
) -> DiscoveryResult:
    """Execute the complete 6-Step Binary Discovery protocol (Phase 8 Dry-Run / Phase 9 Live)."""
    # ------------------------------------------------------------------
    # Step 0: Short-Circuit Cache Check (score > 0.85 AND is_valid!)
    # ------------------------------------------------------------------
    cache_lookup = vault.kb_query(category_slug=category_slug, query=proposition, top_k=3)
    if cache_lookup.get("ok") and cache_lookup.get("cards"):
        top = cache_lookup["cards"][0]
        if float(top.get("score", 0.0)) > short_circuit_threshold and bool(top.get("is_valid")):
            return DiscoveryResult(
                status="short_circuit_cache_hit",
                cache_hit=True,
                proposition=proposition,
                category_slug=category_slug,
                rounds_executed=0,
                stop_reason="short_circuit_cache_hit",
                verified_evidence=list(top.get("verified_evidence") or []),
                rejected_fabricated_quotes=[],
                arbiter_summary={"skipped_due_to_cache_hit": True, "score": top["score"]},
                epistemic_filter={"passed": True, "reasons": ["cached_already_verified"]},
                commit_result={"ok": True, "committed": False, "skipped_cache_hit": True},
                winning_conclusion=str(top.get("winning_conclusion", "")),
                cached_card=top,
            )

    # ------------------------------------------------------------------
    # Steps 1-3: Dual-Mirror Dialectical Debate (Read-Only + Stopping Rules)
    # ------------------------------------------------------------------
    history: list[dict[str, Any]] = []
    all_m1_args: list[str] = []
    all_m2_args: list[str] = []
    all_transcripts: list[ToolEvidenceRecord] = []
    seen_evidence_count = 0
    rounds_executed = 0
    stop_reason = "max_rounds_reached"

    for r_idx in range(1, max(1, int(max_rounds)) + 1):
        rounds_executed = r_idx

        m1_out: MirrorTurnOutput = await _maybe_await(
            mirror1_fn(proposition, category_slug, r_idx, list(history))
        )
        all_m1_args.append(m1_out.argument)
        all_transcripts.extend(m1_out.tool_evidence)
        history.append({"round": r_idx, "role": "mirror_1_thesis", "argument": m1_out.argument})

        if m1_out.conceded:
            stop_reason = "honest_concession_mirror_1"
            break

        m2_out: MirrorTurnOutput = await _maybe_await(
            mirror2_fn(proposition, category_slug, r_idx, list(history))
        )
        all_m2_args.append(m2_out.argument)
        all_transcripts.extend(m2_out.tool_evidence)
        history.append({"round": r_idx, "role": "mirror_2_antithesis", "argument": m2_out.argument})

        if m2_out.conceded:
            stop_reason = "honest_concession_mirror_2"
            break

        # Check stopping rule: zero new verified evidence in round >= 2
        cur_verified, _ = verify_v_quotes([*all_m1_args, *all_m2_args], all_transcripts)
        if r_idx >= 2 and len(cur_verified) <= seen_evidence_count:
            stop_reason = "diminishing_returns_no_new_evidence"
            break
        seen_evidence_count = len(cur_verified)

    # ------------------------------------------------------------------
    # Step 4: Deterministic `<v_quote>` Substring Verifier
    # ------------------------------------------------------------------
    verified_evidence, rejected_quotes = verify_v_quotes(
        [*all_m1_args, *all_m2_args], all_transcripts
    )

    # ------------------------------------------------------------------
    # Step 5: Swap-Averaged Position-Bias-Free Arbiter
    # ------------------------------------------------------------------
    m1_full = "\n\n".join(all_m1_args)
    m2_full = "\n\n".join(all_m2_args)
    arbiter_summary = await run_swap_averaged_arbiter(
        proposition=proposition,
        mirror1_text=m1_full,
        mirror2_text=m2_full,
        verified_evidence=verified_evidence,
        arbiter_pass_fn=arbiter_pass_fn,
    )

    # ------------------------------------------------------------------
    # Step 6: Epistemic Value Filter + Exclusive `kb_commit_discovery` Gate
    # ------------------------------------------------------------------
    ep_filter = evaluate_epistemic_value_filter(
        proposition=proposition,
        winning_conclusion=arbiter_summary["winning_conclusion"],
        verified_evidence=verified_evidence,
        avg_confidence=arbiter_summary["avg_confidence"],
        volatility_class=arbiter_summary["volatility_class"],
        allow_volatile_commit=allow_volatile_commit,
    )

    if not ep_filter["passed"]:
        return DiscoveryResult(
            status="filtered_no_commit",
            cache_hit=False,
            proposition=proposition,
            category_slug=category_slug,
            rounds_executed=rounds_executed,
            stop_reason=stop_reason,
            verified_evidence=verified_evidence,
            rejected_fabricated_quotes=rejected_quotes,
            arbiter_summary=arbiter_summary,
            epistemic_filter=ep_filter,
            commit_result={"ok": False, "committed": False, "blocked_by_filter": ep_filter["reasons"]},
            winning_conclusion=arbiter_summary["winning_conclusion"],
        )

    commit_payload: dict[str, Any] = {
        "category_slug": category_slug,
        "goal_proposition": proposition,
        "outcome_type": arbiter_summary["outcome_type"],
        "winning_conclusion": arbiter_summary["winning_conclusion"],
        "verified_evidence": verified_evidence,
        "educational_refutation_map": arbiter_summary["educational_refutation_map"],
        "volatility_class": arbiter_summary["volatility_class"],
        "valid_until": _compute_valid_until_iso(arbiter_summary["volatility_class"]),
    }

    valid_ok, valid_err, normalized_payload = validate_tool_call_arguments(
        "kb_commit_discovery", commit_payload, allow_commit=True
    )
    if not valid_ok:
        return DiscoveryResult(
            status="contract_validation_failed",
            cache_hit=False,
            proposition=proposition,
            category_slug=category_slug,
            rounds_executed=rounds_executed,
            stop_reason=stop_reason,
            verified_evidence=verified_evidence,
            rejected_fabricated_quotes=rejected_quotes,
            arbiter_summary=arbiter_summary,
            epistemic_filter=ep_filter,
            commit_result={"ok": False, "committed": False, "error": valid_err},
            winning_conclusion=arbiter_summary["winning_conclusion"],
        )

    if commit_queue is not None:
        commit_res = await commit_queue.enqueue_commit(normalized_payload, dry_run=dry_run)
    else:
        commit_res = vault.commit_discovery_card(normalized_payload, dry_run=dry_run)

    return DiscoveryResult(
        status="dry_run_logged" if dry_run else "committed_live",
        cache_hit=False,
        proposition=proposition,
        category_slug=category_slug,
        rounds_executed=rounds_executed,
        stop_reason=stop_reason,
        verified_evidence=verified_evidence,
        rejected_fabricated_quotes=rejected_quotes,
        arbiter_summary=arbiter_summary,
        epistemic_filter=ep_filter,
        commit_result=commit_res,
        winning_conclusion=arbiter_summary["winning_conclusion"],
    )
