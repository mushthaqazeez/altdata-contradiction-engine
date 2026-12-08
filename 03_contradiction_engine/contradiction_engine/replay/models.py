"""Immutable Pydantic V2 schemas for Point-in-Time replay & OAT calibration."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import Field

from contracts import (
    CatalystEvent,
    ContractBase,
    ContradictionSignal,
    MarketExpectation,
    Ticker,
)


class ReplayCaseSpec(ContractBase):
    """Configuration manifest for a self-contained historical replay case."""

    slug: str = Field(min_length=1)
    title: str = Field(min_length=1)
    ticker: Ticker
    benchmark_index: str = "NIFTY 50"
    hs_codes: list[str] = Field(min_length=1)
    eval_dates: list[date] = Field(min_length=1)
    dgcis_lag_days: int = Field(default=45, ge=0)
    boe_lag_days: int = Field(default=10, ge=0)
    data_provenance: Literal["CALIBRATED_OFFLINE_FIXTURE", "REAL_HISTORICAL_CSV"]
    notes: str | None = None


class DatedCatalystSnapshot(ContractBase):
    """Bi-temporal snapshot of a CatalystEvent as known on as_of_date."""

    as_of_date: date
    event: CatalystEvent


class DatedExpectationSnapshot(ContractBase):
    """Bi-temporal snapshot of a MarketExpectation as known on as_of_date."""

    as_of_date: date
    expectation: MarketExpectation


class ForwardOutcome(ContractBase):
    """Forward excess return and excursion metrics entering on t_eval + 1 trading day."""

    entry_date: date | None = None
    entry_price: float | None = None
    alpha_fwd_15d_pct: float | None = None
    alpha_fwd_30d_pct: float | None = None
    alpha_fwd_60d_pct: float | None = None
    mfe_30d_pct: float | None = None
    mae_30d_pct: float | None = None
    mfe_60d_pct: float | None = None
    mae_60d_pct: float | None = None


class ReplayEvalPoint(ContractBase):
    """Single evaluated Point-in-Time replay checkpoint with economic grading."""

    case_slug: str = Field(min_length=1)
    eval_date: date
    ticker: Ticker
    signal: ContradictionSignal
    outcome: ForwardOutcome
    verdict_aligned: bool | None = None
    failure_mode: str | None = None


class ParameterSensitivityRow(ContractBase):
    """One-at-a-Time (OAT) +/-20% perturbation result for a regulatory threshold."""

    parameter_name: str = Field(min_length=1)
    baseline_value: float
    perturbed_value: float
    perturbation_label: Literal["-20%", "+20%"]
    total_points: int = Field(ge=0)
    action_flips: int = Field(ge=0)
    flip_rate_pct: float = Field(ge=0.0, le=100.0)
    is_fragile: bool


class CalibrationReport(ContractBase):
    """Full replay & OAT sensitivity calibration report."""

    generated_at_utc: datetime
    cases_evaluated: list[str]
    eval_points: list[ReplayEvalPoint]
    sensitivity_rows: list[ParameterSensitivityRow] = Field(default_factory=list)
    fragile_parameters: list[str] = Field(default_factory=list)
