"""Immutable Pydantic V2 schemas for Trade Journal & 5-Slice Attribution."""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum

from pydantic import Field, model_validator

from contracts import CatalystType, ContractBase, Ticker


class TradeDirection(StrEnum):
    """Direction or shadow disposition of a logged journal entry."""

    LONG = "LONG"
    SHADOW_AVOID_TRAP = "SHADOW_AVOID_TRAP"
    SHADOW_CROWDED_AVOID = "SHADOW_CROWDED_AVOID"


class TradeStatus(StrEnum):
    """Lifecycle status of a logged journal trade."""

    OPEN = "OPEN"
    CLOSED = "CLOSED"
    CANCELLED = "CANCELLED"


class ExitReason(StrEnum):
    """Structured exit attribution reason."""

    TARGET_HIT = "TARGET_HIT"
    FORCING_EVENT_PASSED = "FORCING_EVENT_PASSED"
    INVALIDATION_TRIGGERED = "INVALIDATION_TRIGGERED"
    TRAP_VETO_EXIT = "TRAP_VETO_EXIT"
    TIME_STOP = "TIME_STOP"
    SHADOW_WINDOW_COMPLETE = "SHADOW_WINDOW_COMPLETE"
    MANUAL_OVERRIDE = "MANUAL_OVERRIDE"


class JournalEntry(ContractBase):
    """Single live or shadow-trap journal record persisted in trade_ledger.json."""

    # Auto-hydrated signal context
    trade_id: str = Field(min_length=1)
    ticker: Ticker
    direction: TradeDirection
    is_shadow: bool = False
    primary_signal_id: str = Field(min_length=1)
    catalyst_types: list[CatalystType] = Field(default_factory=list)
    entry_brief_date: date
    primary_forcing_date: date | None = None
    entry_desk_score: float = Field(ge=0.0, le=100.0)
    entry_tier: str = Field(min_length=1)
    suggested_weight_pct: float = Field(ge=0.0, le=100.0)
    benchmark_index: str = Field(default="NIFTY 50", min_length=1)
    reference_price_on_brief: float | None = Field(default=None, gt=0.0)
    invalidation_conditions: list[str] = Field(default_factory=list)

    # Human-owned execution fields
    status: TradeStatus = TradeStatus.OPEN
    actual_entry_date: date
    actual_entry_price: float = Field(gt=0.0)
    actual_weight_pct: float = Field(ge=0.0, le=100.0)
    actual_exit_date: date | None = None
    actual_exit_price: float | None = Field(default=None, gt=0.0)
    exit_reason: ExitReason | None = None
    execution_notes: str | None = None

    @model_validator(mode="after")
    def _enforce_journal_invariants(self) -> "JournalEntry":
        if self.status == TradeStatus.CLOSED and (
            self.actual_exit_date is None
            or self.actual_exit_price is None
            or self.exit_reason is None
        ):
            raise ValueError(
                "CLOSED journal entry requires actual_exit_date, actual_exit_price, and exit_reason."
            )

        if self.direction in (
            TradeDirection.SHADOW_AVOID_TRAP,
            TradeDirection.SHADOW_CROWDED_AVOID,
        ):
            if not self.is_shadow:
                raise ValueError(
                    f"Shadow direction {self.direction} requires is_shadow=True."
                )
            if self.actual_weight_pct != 0.0:
                raise ValueError(
                    f"Shadow direction {self.direction} requires actual_weight_pct=0.0."
                )
        return self


class TradePerformanceSnapshot(ContractBase):
    """Live or closed mark-to-market performance & watchdog alert snapshot."""

    trade_id: str = Field(min_length=1)
    ticker: Ticker
    direction: TradeDirection
    is_shadow: bool
    status: TradeStatus
    catalyst_types: list[CatalystType] = Field(default_factory=list)
    as_of_date: date
    holding_days: int
    entry_price: float = Field(gt=0.0)
    mark_or_exit_price: float | None = None
    entry_slippage_pct: float | None = None
    raw_return_pct: float | None = None
    benchmark_return_pct: float | None = None
    excess_alpha_pct: float | None = None
    avoided_drawdown_alpha_pct: float | None = None
    mfe_pct: float | None = None
    mae_pct: float | None = None
    days_past_forcing: int | None = None
    active_alerts: list[str] = Field(default_factory=list)


class SliceAttributionRow(ContractBase):
    """Live execution performance summary for one catalyst slice (or ALL_SLICES)."""

    catalyst_type: str = Field(min_length=1)
    total_trades: int = Field(ge=0)
    closed_trades: int = Field(ge=0)
    hit_rate_pct: float | None = None
    avg_excess_alpha_pct: float | None = None
    avg_entry_slippage_pct: float | None = None
    avg_mae_pct: float | None = None
    kill_switch_exits: int = Field(ge=0)
    time_stop_exits: int = Field(ge=0)


class ShadowAttributionRow(ContractBase):
    """Shadow trap/crowded filter validation summary for one catalyst slice (or ALL_SLICES)."""

    catalyst_type: str = Field(min_length=1)
    shadow_calls: int = Field(ge=0)
    evaluated_calls: int = Field(ge=0)
    trap_accuracy_pct: float | None = None
    avg_avoided_drawdown_alpha_pct: float | None = None


class JournalAttributionReport(ContractBase):
    """Complete live execution & shadow trap attribution report."""

    generated_at_utc: datetime
    as_of_date: date
    open_live_count: int = Field(ge=0)
    closed_live_count: int = Field(ge=0)
    shadow_count: int = Field(ge=0)
    live_by_slice: list[SliceAttributionRow] = Field(default_factory=list)
    shadow_by_slice: list[ShadowAttributionRow] = Field(default_factory=list)
    open_snapshots: list[TradePerformanceSnapshot] = Field(default_factory=list)
