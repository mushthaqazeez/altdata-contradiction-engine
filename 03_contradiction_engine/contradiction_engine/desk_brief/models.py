"""Immutable Pydantic V2 data models for the Unified Desk Execution Brief."""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Literal

from pydantic import Field

from contracts import CatalystType, ContractBase, Ticker


class DeskTier(StrEnum):
    """Portfolio action tier assigned after ticker-level conflict netting & sizing."""

    TIER_1_CORE_LONG = "TIER_1_CORE_LONG"
    TIER_2_STARTER_LONG = "TIER_2_STARTER_LONG"
    TRAP_AVOID_OR_SHORT = "TRAP_AVOID_OR_SHORT"
    CROWDED_WATCHLIST = "CROWDED_WATCHLIST"
    CONFLICTED_VETO = "CONFLICTED_VETO"
    BLOCKED_VERIFICATION = "BLOCKED_VERIFICATION"
    NO_ACTION = "NO_ACTION"


class DatasetFreshnessStatus(ContractBase):
    """Freshness audit entry for a Pillar 4 dataset referenced by signals or market spine."""

    dataset_id: str = Field(min_length=1)
    last_updated_utc: datetime | None = None
    freshness_ttl_hours: int | None = None
    is_stale: bool
    status_label: Literal["FRESH", "STALE", "MISSING"]


class ThemeCapAdjustment(ContractBase):
    """Audit record for sector, 6-digit HS theme, or gross long exposure cap scaling."""

    cap_type: Literal["SECTOR", "HS6_THEME", "GROSS_EXPOSURE"]
    group_key: str = Field(min_length=1)
    tickers_affected: list[str]
    raw_weight_sum_pct: float
    capped_weight_sum_pct: float
    scale_factor: float


class NettedTickerPlan(ContractBase):
    """Netted per-ticker portfolio execution plan across all active catalysts."""

    ticker: Ticker
    sector_index: str
    hs6_themes: list[str] = Field(default_factory=list)
    net_tier: DeskTier
    primary_signal_id: str = Field(min_length=1)
    supporting_signal_ids: list[str] = Field(default_factory=list)
    catalyst_types: list[CatalystType] = Field(default_factory=list)
    primary_forcing_date: date | None = None
    days_to_forcing: int | None = None
    alpha_15d_pct: float | None = None
    dar_zscore: float | None = None
    raw_conviction_score: float = Field(ge=0.0, le=100.0)
    desk_priority_score: float = Field(ge=0.0, le=100.0)
    pre_cap_weight_pct: float = Field(ge=0.0)
    final_weight_pct: float = Field(ge=0.0)
    median_20d_turnover_cr: float | None = None
    realized_vol_20d_ann_pct: float | None = None
    portfolio_flags: list[str] = Field(default_factory=list)
    market_assumptions_summary: list[str] = Field(default_factory=list)
    evidence_summaries: list[str] = Field(default_factory=list)
    invalidation_conditions: list[str] = Field(default_factory=list)


class DeskExecutionBrief(ContractBase):
    """Complete ranked, capped, and freshness-audited execution brief."""

    generated_at_utc: datetime
    as_of_date: date
    total_signals_ingested: int = Field(ge=0)
    unique_tickers: int = Field(ge=0)
    total_long_weight_pct: float = Field(ge=0.0)
    dataset_freshness: list[DatasetFreshnessStatus] = Field(default_factory=list)
    long_book: list[NettedTickerPlan] = Field(default_factory=list)
    trap_book: list[NettedTickerPlan] = Field(default_factory=list)
    crowded_watchlist: list[NettedTickerPlan] = Field(default_factory=list)
    conflict_vetoes: list[NettedTickerPlan] = Field(default_factory=list)
    blocked_verification: list[NettedTickerPlan] = Field(default_factory=list)
    no_action: list[NettedTickerPlan] = Field(default_factory=list)
    theme_cap_adjustments: list[ThemeCapAdjustment] = Field(default_factory=list)
