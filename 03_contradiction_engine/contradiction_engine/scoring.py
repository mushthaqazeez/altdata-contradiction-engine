"""Conviction scoring (0-100) and domain guardrail enforcement -> ContradictionSignal."""

from __future__ import annotations

from datetime import datetime

from contracts import (
    PRICED_IN_RISK_FLAG,
    CatalystEvent,
    ContradictionDirection,
    ContradictionSignal,
    MarketExpectation,
    TradeAction,
    VerificationStatus,
)
from contradiction_engine.evaluators import EvaluationOutcome


def score_and_build_signal(
    catalyst: CatalystEvent,
    expectation: MarketExpectation,
    outcome: EvaluationOutcome | None,
    now_utc: datetime,
) -> ContradictionSignal:
    """Compute conviction score, enforce domain guardrails, and emit ContradictionSignal."""
    signal_id = f"SIG-{catalyst.catalyst_id}"

    all_unverified = all(
        claim.verification_status == VerificationStatus.UNVERIFIED_DRAFT
        for claim in expectation.assumptions
    )
    if not expectation.ready_for_contradiction_test or all_unverified:
        return ContradictionSignal(
            signal_id=signal_id,
            catalyst_id=catalyst.catalyst_id,
            expectation_id=expectation.expectation_id,
            ticker=catalyst.ticker,
            evaluated_at_utc=now_utc,
            direction=ContradictionDirection.BLOCKED_UNVERIFIED,
            conviction_score=0.0,
            evidence=[],
            risk_flags=["UNVERIFIED_EXPECTATIONS_DRAFT"],
            recommended_action=TradeAction.HALTED_NEEDS_VERIFICATION,
            invalidation_condition=(
                "Verify at least one AssumptionClaim via filing or human review before re-scoring."
            ),
        )

    risk_flags = list(outcome.risk_flags) if outcome is not None else []
    evidence = list(outcome.evidence) if outcome is not None else []
    direction = (
        outcome.implied_direction
        if outcome is not None
        else ContradictionDirection.ALIGNED_NO_EDGE
    )

    if expectation.positioning.already_priced_in or expectation.positioning.alpha_15d_pct > 7.0:
        if PRICED_IN_RISK_FLAG not in risk_flags:
            risk_flags.append(PRICED_IN_RISK_FLAG)

    if "STALE_OR_MISSING_DATASET" in risk_flags or not evidence:
        return ContradictionSignal(
            signal_id=signal_id,
            catalyst_id=catalyst.catalyst_id,
            expectation_id=expectation.expectation_id,
            ticker=catalyst.ticker,
            evaluated_at_utc=now_utc,
            direction=ContradictionDirection.ALIGNED_NO_EDGE,
            conviction_score=0.0,
            evidence=evidence,
            risk_flags=risk_flags,
            recommended_action=TradeAction.NO_TRADE_INSUFFICIENT_EDGE,
            invalidation_condition=(
                "Refresh stale Open Data Lake datasets and confirm empirical divergence exceeds MAD Z >= 2.0."
            ),
        )

    if (
        outcome is not None
        and outcome.conviction_score_override is not None
        and outcome.recommended_action_override is not None
    ):
        action = outcome.recommended_action_override
        if PRICED_IN_RISK_FLAG in risk_flags and action in (
            TradeAction.HIGH_CONVICTION_LONG,
            TradeAction.WATCHLIST_LONG,
        ):
            action = TradeAction.AVOID_PRICED_IN
        return ContradictionSignal(
            signal_id=signal_id,
            catalyst_id=catalyst.catalyst_id,
            expectation_id=expectation.expectation_id,
            ticker=catalyst.ticker,
            evaluated_at_utc=now_utc,
            direction=direction,
            conviction_score=round(min(100.0, max(0.0, outcome.conviction_score_override)), 2),
            evidence=evidence,
            risk_flags=risk_flags,
            recommended_action=action,
            invalidation_condition=outcome.invalidation_override
            or "Re-evaluate when empirical customs or regulatory telemetry updates.",
        )

    max_abs_z = max(abs(item.robust_mad_zscore) for item in evidence)
    z_component = min(65.0, max_abs_z * 5.0)
    dar_component = min(25.0, max(0.0, expectation.positioning.dar_zscore) * 10.0)
    alpha_15d = expectation.positioning.alpha_15d_pct
    clean_alpha_bonus = 10.0 if alpha_15d <= 2.5 else (5.0 if alpha_15d <= 7.0 else 0.0)
    conviction_score = round(min(100.0, max(0.0, z_component + dar_component + clean_alpha_bonus)), 2)

    if direction == ContradictionDirection.POSITIVE_SURPRISE:
        if PRICED_IN_RISK_FLAG in risk_flags:
            action = TradeAction.AVOID_PRICED_IN
        elif conviction_score >= 75.0 and alpha_15d <= 2.5:
            action = TradeAction.HIGH_CONVICTION_LONG
        elif conviction_score >= 50.0:
            action = TradeAction.WATCHLIST_LONG
        else:
            action = TradeAction.NO_TRADE_INSUFFICIENT_EDGE
        invalidation = (
            "Exit or downgrade if subsequent telemetry falls below consensus baseline or 15d alpha exceeds 7%."
        )
    elif direction == ContradictionDirection.NEGATIVE_TRAP:
        action = (
            TradeAction.AVOID_OR_SHORT_TRAP
            if conviction_score >= 55.0
            else TradeAction.NO_TRADE_INSUFFICIENT_EDGE
        )
        invalidation = (
            "Trap thesis invalidated if next customs BoE print drops below 30 kt/month before enforcement."
        )
    else:
        action = TradeAction.NO_TRADE_INSUFFICIENT_EDGE
        invalidation = (
            "Upgrade only if verified empirical divergence reaches absolute MAD Z-score >= 2.0."
        )

    return ContradictionSignal(
        signal_id=signal_id,
        catalyst_id=catalyst.catalyst_id,
        expectation_id=expectation.expectation_id,
        ticker=catalyst.ticker,
        evaluated_at_utc=now_utc,
        direction=direction,
        conviction_score=conviction_score,
        evidence=evidence,
        risk_flags=risk_flags,
        recommended_action=action,
        invalidation_condition=invalidation,
    )
