"""Abstract base class and CatalystType-dispatched empirical evaluators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import polars as pl

from contracts import (
    CatalystEvent,
    CatalystType,
    ContradictionDirection,
    DataCatalog,
    EmpiricalEvidence,
    MarketExpectation,
    TradeAction,
)
from contradiction_engine.math_primitives import robust_mad_zscore


@dataclass(frozen=True)
class EvaluationOutcome:
    """Intermediate output returned by a BaseContradictionEvaluator before final scoring."""

    evidence: list[EmpiricalEvidence]
    implied_direction: ContradictionDirection
    risk_flags: list[str] = field(default_factory=list)
    recommended_action_override: TradeAction | None = None
    conviction_score_override: float | None = None
    invalidation_override: str | None = None


class BaseContradictionEvaluator(ABC):
    """Base interface for testing a MarketExpectation against Open Data Lake datasets."""

    catalyst_type: CatalystType

    @abstractmethod
    def evaluate(
        self,
        catalyst: CatalystEvent,
        expectation: MarketExpectation,
        catalog: DataCatalog,
        store_dir: Path,
        now_utc: datetime,
    ) -> EvaluationOutcome:
        """Compare expectation claims against empirical datasets and return evidence."""


def _check_dataset_freshness(
    dataset_id: str,
    catalog: DataCatalog,
    store_dir: Path,
    now_utc: datetime,
) -> tuple[Path | None, datetime | None, str | None]:
    """Validate dataset presence in catalog, freshness TTL, and file existence."""
    manifest = catalog.datasets.get(dataset_id)
    if manifest is None:
        return None, None, f"MISSING_DATASET:{dataset_id}"
    if manifest.is_stale(now_utc):
        return None, manifest.last_updated_utc, f"STALE_DATASET:{dataset_id}"
    dataset_path = store_dir / manifest.relative_path
    if not dataset_path.exists():
        return None, manifest.last_updated_utc, f"MISSING_DATASET_FILE:{dataset_id}"
    return dataset_path, manifest.last_updated_utc, None


class RegulatoryCustomsEvaluator(BaseContradictionEvaluator):
    """Evaluates REGULATORY_QCO_ADD expectations against Customs BoE import volumes."""

    catalyst_type = CatalystType.REGULATORY_QCO_ADD
    dataset_id = "customs_boe_imports"

    def evaluate(
        self,
        catalyst: CatalystEvent,
        expectation: MarketExpectation,
        catalog: DataCatalog,
        store_dir: Path,
        now_utc: datetime,
    ) -> EvaluationOutcome:
        dataset_path, as_of_utc, err_flag = _check_dataset_freshness(
            self.dataset_id, catalog, store_dir, now_utc
        )
        if err_flag is not None or dataset_path is None or as_of_utc is None:
            return EvaluationOutcome(
                evidence=[],
                implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
                risk_flags=[err_flag or "STALE_OR_MISSING_DATASET", "STALE_OR_MISSING_DATASET"],
            )

        df = pl.read_parquet(dataset_path).filter(pl.col("ticker") == catalyst.ticker)
        if df.is_empty():
            return EvaluationOutcome(
                evidence=[],
                implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
                risk_flags=[f"NO_ROWS_FOR_TICKER:{catalyst.ticker}"],
            )

        baseline_vals = df.filter(~pl.col("is_latest"))["import_volume_kt"].to_list()
        latest_vals = df.filter(pl.col("is_latest"))["import_volume_kt"].to_list()
        if not baseline_vals or not latest_vals:
            return EvaluationOutcome(
                evidence=[],
                implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
                risk_flags=["INSUFFICIENT_TIME_SERIES"],
            )

        observed = float(latest_vals[-1])
        zscore = robust_mad_zscore(observed, baseline_vals)
        claim = expectation.assumptions[0]

        # Import surge prior to QCO/ADD enforcement traps bullish immediate margin expansion.
        expected_val = claim.market_expected_value if claim.market_expected_value is not None else 0.0
        contradicts = observed > expected_val and zscore >= 2.0
        direction = (
            ContradictionDirection.NEGATIVE_TRAP
            if contradicts
            else ContradictionDirection.ALIGNED_NO_EDGE
        )
        summary = (
            f"Customs BoE import volume surged to {observed:.1f} kt (MAD Z={zscore:.2f}) vs "
            f"market expectation of {expected_val:.1f} kt, indicating front-loaded supply."
            if contradicts
            else f"Customs BoE import volume at {observed:.1f} kt (MAD Z={zscore:.2f}) aligns with expectations."
        )
        evidence = [
            EmpiricalEvidence(
                claim_id=claim.claim_id,
                dataset_id=self.dataset_id,
                dataset_as_of_utc=as_of_utc,
                observed_value=observed,
                robust_mad_zscore=round(zscore, 4),
                contradiction_summary=summary,
                contradicts_market=contradicts,
            )
        ]
        return EvaluationOutcome(evidence=evidence, implied_direction=direction)


class CapexPowerTelemetryEvaluator(BaseContradictionEvaluator):
    """Evaluates CAPEX_COMMISSIONING expectations against industrial power telemetry."""

    catalyst_type = CatalystType.CAPEX_COMMISSIONING
    dataset_id = "industrial_power_telemetry"

    def evaluate(
        self,
        catalyst: CatalystEvent,
        expectation: MarketExpectation,
        catalog: DataCatalog,
        store_dir: Path,
        now_utc: datetime,
    ) -> EvaluationOutcome:
        dataset_path, as_of_utc, err_flag = _check_dataset_freshness(
            self.dataset_id, catalog, store_dir, now_utc
        )
        if err_flag is not None or dataset_path is None or as_of_utc is None:
            return EvaluationOutcome(
                evidence=[],
                implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
                risk_flags=[err_flag or "STALE_OR_MISSING_DATASET", "STALE_OR_MISSING_DATASET"],
            )

        df = pl.read_parquet(dataset_path).filter(pl.col("ticker") == catalyst.ticker)
        if df.is_empty():
            return EvaluationOutcome(
                evidence=[],
                implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
                risk_flags=[f"NO_ROWS_FOR_TICKER:{catalyst.ticker}"],
            )

        baseline_vals = df.filter(~pl.col("is_latest"))["utilization_pct"].to_list()
        latest_vals = df.filter(pl.col("is_latest"))["utilization_pct"].to_list()
        if not baseline_vals or not latest_vals:
            return EvaluationOutcome(
                evidence=[],
                implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
                risk_flags=["INSUFFICIENT_TIME_SERIES"],
            )

        observed = float(latest_vals[-1])
        zscore = robust_mad_zscore(observed, baseline_vals)
        claim = expectation.assumptions[0]

        expected_val = claim.market_expected_value if claim.market_expected_value is not None else 0.0
        contradicts = observed > expected_val and zscore >= 2.0
        direction = (
            ContradictionDirection.POSITIVE_SURPRISE
            if contradicts
            else ContradictionDirection.ALIGNED_NO_EDGE
        )
        summary = (
            f"Grid telemetry implies {observed:.1f}% utilization (MAD Z={zscore:.2f}) vs "
            f"conservative consensus ramp of {expected_val:.1f}%."
            if contradicts
            else f"Grid telemetry utilization at {observed:.1f}% (MAD Z={zscore:.2f}) aligns with consensus."
        )
        evidence = [
            EmpiricalEvidence(
                claim_id=claim.claim_id,
                dataset_id=self.dataset_id,
                dataset_as_of_utc=as_of_utc,
                observed_value=observed,
                robust_mad_zscore=round(zscore, 4),
                contradiction_summary=summary,
                contradicts_market=contradicts,
            )
        ]
        return EvaluationOutcome(evidence=evidence, implied_direction=direction)


class FallbackAlignedEvaluator(BaseContradictionEvaluator):
    """Skeleton evaluator for catalyst types pending empirical dataset wiring."""

    def __init__(self, catalyst_type: CatalystType) -> None:
        self.catalyst_type = catalyst_type

    def evaluate(
        self,
        catalyst: CatalystEvent,
        expectation: MarketExpectation,
        catalog: DataCatalog,
        store_dir: Path,
        now_utc: datetime,
    ) -> EvaluationOutcome:
        return EvaluationOutcome(
            evidence=[],
            implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
            risk_flags=[f"NO_EVALUATOR_WIRED:{self.catalyst_type}"],
        )


def get_default_evaluators(
    smoke_test: bool = False,
    allow_stale: bool = False,
) -> dict[CatalystType, BaseContradictionEvaluator]:
    """Return evaluator dispatch table keyed by CatalystType."""
    from contradiction_engine.evaluators.capex import CapexContradictionEvaluator
    from contradiction_engine.evaluators.earnings import EarningsContradictionEvaluator
    from contradiction_engine.evaluators.lockins import LockinContradictionEvaluator
    from contradiction_engine.evaluators.regulatory import RegulatoryContradictionEvaluator
    from contradiction_engine.evaluators.tenders import TenderContradictionEvaluator

    reg_evaluator: BaseContradictionEvaluator = (
        RegulatoryCustomsEvaluator()
        if smoke_test
        else RegulatoryContradictionEvaluator(allow_stale=allow_stale)
    )
    capex_evaluator: BaseContradictionEvaluator = (
        CapexPowerTelemetryEvaluator()
        if smoke_test
        else CapexContradictionEvaluator(allow_stale=allow_stale)
    )
    tender_evaluator: BaseContradictionEvaluator = (
        FallbackAlignedEvaluator(CatalystType.GOVT_TENDER_AWARD)
        if smoke_test
        else TenderContradictionEvaluator(allow_stale=allow_stale)
    )
    lockin_evaluator: BaseContradictionEvaluator = (
        FallbackAlignedEvaluator(CatalystType.SUPPLY_LOCKIN_EXPIRY)
        if smoke_test
        else LockinContradictionEvaluator(allow_stale=allow_stale)
    )
    earnings_evaluator: BaseContradictionEvaluator = (
        FallbackAlignedEvaluator(CatalystType.EARNINGS_PRINT)
        if smoke_test
        else EarningsContradictionEvaluator(allow_stale=allow_stale)
    )
    return {
        CatalystType.REGULATORY_QCO_ADD: reg_evaluator,
        CatalystType.CAPEX_COMMISSIONING: capex_evaluator,
        CatalystType.EARNINGS_PRINT: earnings_evaluator,
        CatalystType.GOVT_TENDER_AWARD: tender_evaluator,
        CatalystType.SUPPLY_LOCKIN_EXPIRY: lockin_evaluator,
    }
