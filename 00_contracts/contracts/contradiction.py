"""Contradiction signal, empirical evidence, and trade action contracts."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import Field, model_validator

from contracts.base import ContractBase, Ticker

PRICED_IN_RISK_FLAG = "PRICED_IN_ALPHA_GT_7PCT"


class ContradictionDirection(StrEnum):
    """Outcome direction when testing empirical alt-data against market expectations."""

    POSITIVE_SURPRISE = "POSITIVE_SURPRISE"
    NEGATIVE_TRAP = "NEGATIVE_TRAP"
    ALIGNED_NO_EDGE = "ALIGNED_NO_EDGE"
    BLOCKED_UNVERIFIED = "BLOCKED_UNVERIFIED"


class TradeAction(StrEnum):
    """Actionable signal disposition produced by Pillar 3 (Contradiction Engine)."""

    HIGH_CONVICTION_LONG = "HIGH_CONVICTION_LONG"
    WATCHLIST_LONG = "WATCHLIST_LONG"
    AVOID_OR_SHORT_TRAP = "AVOID_OR_SHORT_TRAP"
    AVOID_PRICED_IN = "AVOID_PRICED_IN"
    NO_TRADE_INSUFFICIENT_EDGE = "NO_TRADE_INSUFFICIENT_EDGE"
    HALTED_NEEDS_VERIFICATION = "HALTED_NEEDS_VERIFICATION"


class EmpiricalEvidence(ContractBase):
    """Single empirical observation from Pillar 4 compared against an AssumptionClaim."""

    claim_id: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    dataset_as_of_utc: datetime
    observed_value: float
    robust_mad_zscore: float
    contradiction_summary: str = Field(min_length=1)
    contradicts_market: bool


class ContradictionSignal(ContractBase):
    """Final validated signal emitted by Pillar 3 (Contradiction Engine)."""

    signal_id: str = Field(min_length=1)
    catalyst_id: str = Field(min_length=1)
    expectation_id: str = Field(min_length=1)
    ticker: Ticker
    evaluated_at_utc: datetime
    direction: ContradictionDirection
    conviction_score: float = Field(ge=0.0, le=100.0)
    evidence: list[EmpiricalEvidence] = Field(default_factory=list)
    risk_flags: list[str] = Field(default_factory=list)
    recommended_action: TradeAction
    invalidation_condition: str = Field(min_length=10)

    @model_validator(mode="after")
    def _enforce_signal_guardrails(self) -> "ContradictionSignal":
        if PRICED_IN_RISK_FLAG in self.risk_flags and self.recommended_action in (
            TradeAction.HIGH_CONVICTION_LONG,
            TradeAction.WATCHLIST_LONG,
        ):
            raise ValueError(
                f"Priced-In Guardrail violated: cannot recommend {self.recommended_action} "
                f"when '{PRICED_IN_RISK_FLAG}' is in risk_flags"
            )

        if (
            self.direction == ContradictionDirection.BLOCKED_UNVERIFIED
            and self.recommended_action != TradeAction.HALTED_NEEDS_VERIFICATION
        ):
            raise ValueError(
                f"Verification Guardrail violated: direction={self.direction} requires "
                f"recommended_action={TradeAction.HALTED_NEEDS_VERIFICATION}, got {self.recommended_action}"
            )
        return self
