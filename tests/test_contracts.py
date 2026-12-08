"""Unit tests for 00_contracts schemas, domain guardrails, and atomic I/O."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from contracts import (
    PRICED_IN_RISK_FLAG,
    AssumptionClaim,
    CapexPayload,
    CatalystEvent,
    CatalystType,
    ContradictionDirection,
    ContradictionSignal,
    DataCatalog,
    DatasetManifest,
    DateConfidence,
    EarningsPayload,
    MarketExpectation,
    MarketPositioningSnapshot,
    RegulatoryPayload,
    SupplyLockinPayload,
    TenderPayload,
    TradeAction,
    VerificationStatus,
    read_model,
    read_model_list,
    write_model_atomic,
    write_model_list_atomic,
)


def _sample_positioning(alpha_15d_pct: float = 2.0, already_priced_in: bool = False) -> MarketPositioningSnapshot:
    return MarketPositioningSnapshot(
        as_of_date=date(2026, 11, 26),
        alpha_15d_pct=alpha_15d_pct,
        dar_zscore=1.8,
        already_priced_in=already_priced_in,
    )


def test_contract_immutability_extra_forbid_and_ticker_normalization() -> None:
    event = CatalystEvent(
        catalyst_id="CAT-1",
        ticker="  trent ",
        exchange="NSE",
        isin="INE849A01020",
        catalyst_type=CatalystType.EARNINGS_PRINT,
        forcing_date=date(2026, 12, 18),
        date_confidence=DateConfidence.CONFIRMED_EXCHANGE,
        title="Q3 Earnings",
        source_dataset_id="nse_corporate_announcements",
        source_url="https://www.nseindia.com/example",
        payload=EarningsPayload(fiscal_quarter="Q3FY27", is_annual_audit=False),
    )
    assert event.ticker == "TRENT"

    with pytest.raises(ValidationError):
        event.title = "Mutated"  # type: ignore[misc]

    with pytest.raises(ValidationError):
        EarningsPayload(fiscal_quarter="Q3FY27", unknown_field="nope")  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ("catalyst_type", "payload"),
    [
        (CatalystType.EARNINGS_PRINT, EarningsPayload(fiscal_quarter="Q3FY27")),
        (
            CatalystType.REGULATORY_QCO_ADD,
            RegulatoryPayload(
                authority="DGTR",
                measure_type="QCO",
                hs_codes=["39041090"],
                enforcement_date=date(2026, 12, 5),
            ),
        ),
        (
            CatalystType.CAPEX_COMMISSIONING,
            CapexPayload(
                project_name="Angul HSM",
                capex_inr_cr=5000.0,
                capacity_addition_pct=25.0,
                plant_location="Angul",
            ),
        ),
        (
            CatalystType.GOVT_TENDER_AWARD,
            TenderPayload(
                tender_id="GEM-2026-99",
                issuing_authority="NHAI",
                order_value_inr_cr=1200.0,
                execution_months=24,
            ),
        ),
        (
            CatalystType.SUPPLY_LOCKIN_EXPIRY,
            SupplyLockinPayload(subtype="PE_LOCKIN", shares_unlocked_pct_float=12.5),
        ),
    ],
)
def test_discriminated_payload_union_roundtrip(catalyst_type: CatalystType, payload: object) -> None:
    event = CatalystEvent(
        catalyst_id=f"CAT-{catalyst_type}",
        ticker="TESTEQ",
        exchange="BSE",
        isin="INE000A01000",
        catalyst_type=catalyst_type,
        forcing_date=date(2026, 12, 1),
        date_confidence=DateConfidence.CONFIRMED_EXCHANGE,
        title="Test Catalyst",
        source_dataset_id="test_feed",
        source_url="https://example.com",
        payload=payload,  # type: ignore[arg-type]
    )
    dumped = event.model_dump_json()
    loaded = CatalystEvent.model_validate_json(dumped)
    assert loaded == event


def test_catalyst_type_payload_mismatch_rejected() -> None:
    with pytest.raises(ValidationError, match="does not match"):
        CatalystEvent(
            catalyst_id="CAT-BAD",
            ticker="TESTEQ",
            exchange="NSE",
            isin="INE000A01000",
            catalyst_type=CatalystType.EARNINGS_PRINT,
            forcing_date=date(2026, 12, 1),
            date_confidence=DateConfidence.CONFIRMED_EXCHANGE,
            title="Mismatch",
            source_dataset_id="test_feed",
            source_url="https://example.com",
            payload=CapexPayload(
                project_name="Plant",
                capex_inr_cr=100.0,
                capacity_addition_pct=10.0,
                plant_location="Pune",
            ),
        )


def test_zero_hallucination_gate() -> None:
    draft_claim = AssumptionClaim(
        claim_id="CLM-1",
        metric_name="ebitda_margin_pct",
        market_expected_value=18.0,
        unit="pct",
        narrative_statement="Draft margin estimate",
        direction_assumed="BULLISH",
        verification_status=VerificationStatus.UNVERIFIED_DRAFT,
        sources=[],
    )

    with pytest.raises(ValidationError, match="Zero-Hallucination Gate"):
        MarketExpectation(
            expectation_id="EXP-1",
            catalyst_id="CAT-1",
            ticker="TRENT",
            captured_at_utc=datetime.now(timezone.utc),
            assumptions=[draft_claim],
            positioning=_sample_positioning(),
            ready_for_contradiction_test=True,
        )

    # Allowed when ready_for_contradiction_test=False
    blocked = MarketExpectation(
        expectation_id="EXP-1",
        catalyst_id="CAT-1",
        ticker="TRENT",
        captured_at_utc=datetime.now(timezone.utc),
        assumptions=[draft_claim],
        positioning=_sample_positioning(),
        ready_for_contradiction_test=False,
    )
    assert blocked.ready_for_contradiction_test is False

    # Allowed when at least one claim is verified
    verified_claim = draft_claim.model_copy(update={"verification_status": VerificationStatus.VERIFIED_FILING})
    ready = MarketExpectation(
        expectation_id="EXP-2",
        catalyst_id="CAT-1",
        ticker="TRENT",
        captured_at_utc=datetime.now(timezone.utc),
        assumptions=[draft_claim, verified_claim],
        positioning=_sample_positioning(),
        ready_for_contradiction_test=True,
    )
    assert ready.ready_for_contradiction_test is True


def test_priced_in_guardrails_on_positioning_and_signal() -> None:
    with pytest.raises(ValidationError, match="Priced-In Guardrail"):
        _sample_positioning(alpha_15d_pct=7.5, already_priced_in=False)

    valid_pos = _sample_positioning(alpha_15d_pct=7.5, already_priced_in=True)
    assert valid_pos.already_priced_in is True

    now = datetime.now(timezone.utc)
    for long_action in (TradeAction.HIGH_CONVICTION_LONG, TradeAction.WATCHLIST_LONG):
        with pytest.raises(ValidationError, match="Priced-In Guardrail"):
            ContradictionSignal(
                signal_id="SIG-1",
                catalyst_id="CAT-1",
                expectation_id="EXP-1",
                ticker="JINDALSTEL",
                evaluated_at_utc=now,
                direction=ContradictionDirection.POSITIVE_SURPRISE,
                conviction_score=85.0,
                evidence=[],
                risk_flags=[PRICED_IN_RISK_FLAG],
                recommended_action=long_action,
                invalidation_condition="Invalidate if alpha stays elevated above 7%.",
            )

    with pytest.raises(ValidationError, match="Verification Guardrail"):
        ContradictionSignal(
            signal_id="SIG-2",
            catalyst_id="CAT-2",
            expectation_id="EXP-2",
            ticker="TRENT",
            evaluated_at_utc=now,
            direction=ContradictionDirection.BLOCKED_UNVERIFIED,
            conviction_score=0.0,
            evidence=[],
            risk_flags=["UNVERIFIED_EXPECTATIONS_DRAFT"],
            recommended_action=TradeAction.NO_TRADE_INSUFFICIENT_EDGE,
            invalidation_condition="Verify claims before testing against alt-data.",
        )


def test_dataset_manifest_is_stale() -> None:
    now = datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc)
    manifest = DatasetManifest(
        dataset_id="customs_boe_imports",
        source_name="CBIC",
        file_format="parquet",
        relative_path="customs_boe_imports.parquet",
        last_updated_utc=now - timedelta(hours=12),
        freshness_ttl_hours=24,
        row_count=10,
        sha256_checksum="a" * 64,
    )
    assert manifest.is_stale(now) is False
    assert manifest.is_stale(now + timedelta(hours=13)) is True


def test_atomic_io_roundtrip_and_no_leftover_tmp(tmp_path: Path) -> None:
    now = datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc)
    catalog = DataCatalog(
        generated_at_utc=now,
        datasets={
            "ds1": DatasetManifest(
                dataset_id="ds1",
                source_name="SRC",
                file_format="json",
                relative_path="ds1.json",
                last_updated_utc=now,
                freshness_ttl_hours=24,
                row_count=1,
                sha256_checksum="b" * 64,
            )
        },
    )
    cat_path = tmp_path / "catalog.json"
    write_model_atomic(cat_path, catalog, DataCatalog)
    loaded_catalog = read_model(cat_path, DataCatalog)
    assert loaded_catalog == catalog

    events = [
        CatalystEvent(
            catalyst_id="CAT-IO-1",
            ticker="FINPIPE",
            exchange="NSE",
            isin="INE183A01024",
            catalyst_type=CatalystType.EARNINGS_PRINT,
            forcing_date=date(2026, 12, 1),
            date_confidence=DateConfidence.CONFIRMED_EXCHANGE,
            title="IO Test",
            source_dataset_id="ds1",
            source_url="https://example.com",
            payload=EarningsPayload(fiscal_quarter="Q3FY27"),
        )
    ]
    list_path = tmp_path / "events.json"
    write_model_list_atomic(list_path, events, CatalystEvent)
    loaded_events = read_model_list(list_path, CatalystEvent)
    assert loaded_events == events
    assert not list(tmp_path.glob("*.tmp"))
