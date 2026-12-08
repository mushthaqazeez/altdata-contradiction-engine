"""Market expectation, positioning snapshot, and zero-hallucination gate contracts."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import Field, model_validator

from contracts.base import ContractBase, Ticker, VerificationStatus


class AssumptionClaim(ContractBase):
    """A quantitative/narrative market expectation claim tied to a catalyst."""

    claim_id: str = Field(min_length=1)
    metric_name: str = Field(min_length=1)
    market_expected_value: float | None = None
    unit: str = Field(min_length=1)
    narrative_statement: str = Field(min_length=1)
    direction_assumed: Literal["BULLISH", "BEARISH", "NEUTRAL"]
    verification_status: VerificationStatus
    sources: list[str] = Field(default_factory=list)


class MarketPositioningSnapshot(ContractBase):
    """Pre-catalyst price/volume positioning snapshot with priced-in guardrail."""

    as_of_date: date
    alpha_15d_pct: float
    dar_zscore: float
    already_priced_in: bool
    benchmark_index: str = Field(
        default="NIFTY 50",
        description="Sectoral or broad index used for alpha_15d_pct",
    )
    single_day_dar_zscore: float | None = Field(
        default=None,
        description="Un-smoothed single-day delivery quantity Robust MAD Z-score for reference",
    )

    @model_validator(mode="after")
    def _enforce_priced_in_guardrail(self) -> "MarketPositioningSnapshot":
        if self.alpha_15d_pct > 7.0 and not self.already_priced_in:
            raise ValueError(
                f"Priced-In Guardrail violated: alpha_15d_pct={self.alpha_15d_pct:.2f} > 7.0 requires already_priced_in=True"
            )
        return self


class MarketExpectation(ContractBase):
    """Canonical expectation contract emitted by Pillar 2 (Market Expectations)."""

    expectation_id: str = Field(min_length=1)
    catalyst_id: str = Field(min_length=1)
    ticker: Ticker
    captured_at_utc: datetime
    assumptions: list[AssumptionClaim] = Field(min_length=1)
    positioning: MarketPositioningSnapshot
    ready_for_contradiction_test: bool

    @model_validator(mode="after")
    def _enforce_zero_hallucination_gate(self) -> "MarketExpectation":
        if self.ready_for_contradiction_test and all(
            claim.verification_status == VerificationStatus.UNVERIFIED_DRAFT
            for claim in self.assumptions
        ):
            raise ValueError(
                "Zero-Hallucination Gate violated: ready_for_contradiction_test cannot be True "
                "when all AssumptionClaim items are UNVERIFIED_DRAFT"
            )
        return self
