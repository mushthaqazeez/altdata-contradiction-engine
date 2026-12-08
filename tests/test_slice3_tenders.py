"""Deterministic tests for Vertical Slice #3: Government Tenders & Winner's Curse Engine."""

from __future__ import annotations

import json
import shutil
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest
import yaml
from httpx import Client, MockTransport, Response

from catalyst_registry.ingestors.tenders import GovtTenderIngestor
from contracts import (
    DATA_LAKE_CONFIG_DIR,
    PRICED_IN_RISK_FLAG,
    AssumptionClaim,
    CatalystEvent,
    CatalystType,
    ContradictionDirection,
    DataCatalog,
    DatasetManifest,
    DateConfidence,
    MarketExpectation,
    MarketPositioningSnapshot,
    TenderPayload,
    TradeAction,
    VerificationStatus,
    write_model_atomic,
)
from contradiction_engine.evaluators.tenders import TenderContradictionEvaluator
from contradiction_engine.replay import ReplayRunner, seed_calibrated_replay_cases
from contradiction_engine.scoring import score_and_build_signal
from open_data_lake.http_client import ResilientHttpClient
from open_data_lake.registry import OpenDataLakeRegistry, _sha256_file
from open_data_lake.updaters import (
    CounterpartyPaymentHealthUpdater,
    CpppGemBidSheetsUpdater,
    TenderEntityMappingUpdater,
)


def _tender_catalyst(
    ticker: str,
    tender_id: str,
    order_value_inr_cr: float,
    trailing_annual_rev_cr: float | None = 5000.0,
    company_jv_share_pct: float = 100.0,
    is_jv_consortium: bool = False,
    tender_stage: str = "BID_OPENED_L1",
    counterparty_tier: str = "CENTRAL_PSU_DEFENSE",
    contract_pricing_type: str = "WITH_PVC_ESCALATION",
    authority_key: str = "PGCIL",
    department_estimate_inr_cr: float | None = None,
    qualified_bidder_count: int | None = 3,
) -> CatalystEvent:
    return CatalystEvent(
        catalyst_id=f"CAT-TND-{tender_id}",
        ticker=ticker,
        exchange="NSE",
        isin="INE000A01000",
        catalyst_type=CatalystType.GOVT_TENDER_AWARD,
        forcing_date=date(2026, 3, 5),
        date_confidence=DateConfidence.REGULATORY_GAZETTE,
        title=f"Tender {tender_id}",
        source_dataset_id="cppp_gem_bid_sheets",
        source_url="https://eprocure.gov.in/",
        payload=TenderPayload(
            tender_id=tender_id,
            issuing_authority="POWER GRID CORPORATION OF INDIA" if authority_key == "PGCIL" else "STATE WATER MISSION",
            order_value_inr_cr=order_value_inr_cr,
            execution_months=24,
            tender_stage=tender_stage,  # type: ignore[arg-type]
            counterparty_tier=counterparty_tier,  # type: ignore[arg-type]
            contract_pricing_type=contract_pricing_type,  # type: ignore[arg-type]
            authority_key=authority_key,
            department_estimate_inr_cr=department_estimate_inr_cr,
            qualified_bidder_count=qualified_bidder_count,
            trailing_annual_rev_cr=trailing_annual_rev_cr,
            company_jv_share_pct=company_jv_share_pct,
            is_jv_consortium=is_jv_consortium,
        ),
    )


def _tender_expectation(
    catalyst: CatalystEvent,
    direction_assumed: str = "BULLISH",
    alpha_15d: float = 1.5,
    dar_z: float = 2.0,
) -> MarketExpectation:
    return MarketExpectation(
        expectation_id=f"EXP-{catalyst.catalyst_id}",
        catalyst_id=catalyst.catalyst_id,
        ticker=catalyst.ticker,
        captured_at_utc=datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc),
        assumptions=[
            AssumptionClaim(
                claim_id=f"CLM-{catalyst.ticker}-01",
                metric_name="ebitda_margin_pct",
                market_expected_value=10.0,
                unit="pct",
                narrative_statement="Market expects full margin realization on headline order win.",
                direction_assumed=direction_assumed,  # type: ignore[arg-type]
                verification_status=VerificationStatus.VERIFIED_FILING,
                sources=["https://eprocure.gov.in/"],
            )
        ],
        positioning=MarketPositioningSnapshot(
            as_of_date=date(2026, 3, 10),
            alpha_15d_pct=alpha_15d,
            dar_zscore=dar_z,
            already_priced_in=alpha_15d > 7.0,
        ),
        ready_for_contradiction_test=True,
    )


def test_jv_headline_inflation_and_effective_materiality() -> None:
    """Rs 1,000 Cr JV win with 40% share on Rs 5,000 Cr revenue -> 8.0% effective materiality (immaterial)."""
    now_utc = datetime(2026, 3, 10, 18, 0, tzinfo=timezone.utc)
    cat = _tender_catalyst(
        ticker="NCC",
        tender_id="TND-JV-01",
        order_value_inr_cr=1000.0,
        trailing_annual_rev_cr=5000.0,
        company_jv_share_pct=40.0,
        is_jv_consortium=True,
    )
    exp = _tender_expectation(cat, direction_assumed="BULLISH")

    ev = TenderContradictionEvaluator(allow_stale=True)
    out = ev.evaluate_pit(cat, exp, None, None, now_utc, now_utc)
    sig = score_and_build_signal(cat, exp, out, now_utc)
    assert sig.direction == ContradictionDirection.ALIGNED_NO_EDGE
    assert sig.recommended_action == TradeAction.NO_TRADE_INSUFFICIENT_EDGE
    assert "IMMATERIAL_ORDER_SIZE" in sig.risk_flags
    assert "JV_HEADLINE_INFLATION" in sig.risk_flags
    assert sig.evidence[0].observed_value == pytest.approx(8.0)


def test_pillar1_tender_ingestor_four_forcing_dates_and_jv_matching(tmp_path: Path) -> None:
    store_dir = tmp_path / "store"
    inbox_dir = tmp_path / "inbox"
    (inbox_dir / "cppp_gem").mkdir(parents=True)
    (inbox_dir / "counterparty_health").mkdir(parents=True)

    (inbox_dir / "cppp_gem" / "bids.json").write_text(
        json.dumps(
            [
                {
                    "tender_id": "TND-L1-SILENT",
                    "portal": "CPPP_GEPNIC",
                    "issuing_authority": "POWER GRID CORPORATION OF INDIA",
                    "bid_open_date": "2026-10-01",
                    "status_date": "2026-10-01",
                    "l1_bidder_name": "HITACHI ENERGY INDIA LIMITED",
                    "l1_bid_inr_cr": 1500.0,
                    "l2_bid_inr_cr": 1530.0,
                    "status": "L1_DECLARED",
                },
                {
                    "tender_id": "TND-JV-LOA",
                    "portal": "STATE_EPROC",
                    "issuing_authority": "UP JAL NIGAM SWSM",
                    "bid_open_date": "2026-09-01",
                    "loa_date": "2026-10-15",
                    "status_date": "2026-10-15",
                    "l1_bidder_name": "NCC - ABC INFRA JV",
                    "l1_bid_inr_cr": 1100.0,
                    "l2_bid_inr_cr": 1240.0,
                    "jv_share_pct": 45.0,
                    "status": "LOA_ISSUED",
                },
                {
                    "tender_id": "TND-CANCEL-01",
                    "portal": "IREPS",
                    "issuing_authority": "NORTHERN RAILWAY",
                    "bid_open_date": "2026-08-01",
                    "status_date": "2026-10-20",
                    "l1_bidder_name": "RVNL",
                    "l1_bid_inr_cr": 800.0,
                    "status": "CANCELLED",
                },
            ]
        ),
        encoding="utf-8",
    )

    empty_client = ResilientHttpClient(
        pace_range_seconds=(0.0, 0.0),
        backoff_base_seconds=0.0,
        client=Client(transport=MockTransport(lambda req: Response(404))),
    )
    catalog = OpenDataLakeRegistry(
        store_dir=store_dir,
        updaters=[
            TenderEntityMappingUpdater(config_dir=DATA_LAKE_CONFIG_DIR),
            CounterpartyPaymentHealthUpdater(config_dir=DATA_LAKE_CONFIG_DIR, inbox_dir=inbox_dir),
            CpppGemBidSheetsUpdater(http_client=empty_client, inbox_dir=inbox_dir),
        ],
    ).run(now_utc=datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc))

    # Also add exchange_announcements.parquet with an order-win LoA announcement for POWERINDIA?
    # Keep POWERINDIA silent (no BSE announcement), add BSE LoA for NCC to verify cross-link!
    ann_df = pl.DataFrame(
        [
            {
                "announcement_id": "ANN-NCC-LOA",
                "published_at_utc": datetime(2026, 10, 15, 10, 0, tzinfo=timezone.utc),
                "bse_scrip_code": "500294",
                "ticker": "NCC",
                "isin": "INE868B01028",
                "company_name": "NCC LIMITED",
                "category": "Order",
                "subcategory": None,
                "headline": "Receipt of Letter of Award for TND-JV-LOA",
                "pdf_url": "https://www.bseindia.com/ncc-loa.pdf",
            }
        ]
    )
    ann_path = store_dir / "exchange_announcements.parquet"
    ann_df.write_parquet(ann_path)
    new_manifests = dict(catalog.datasets)
    new_manifests["exchange_announcements"] = DatasetManifest(
        dataset_id="exchange_announcements",
        source_name="TEST",
        file_format="parquet",
        relative_path="exchange_announcements.parquet",
        last_updated_utc=datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc),
        freshness_ttl_hours=24,
        row_count=1,
        sha256_checksum=_sha256_file(ann_path),
    )
    write_model_atomic(
        store_dir / "catalog.json",
        DataCatalog(generated_at_utc=catalog.generated_at_utc, datasets=new_manifests),
        DataCatalog,
    )

    events = GovtTenderIngestor().ingest(store_dir)
    by_id = {e.catalyst_id: e for e in events}

    # 1. SILENT_L1_DECLARATION
    assert "CAT-TENDER-L1-TND-L1-SILENT-POWERINDIA" in by_id
    assert by_id["CAT-TENDER-L1-TND-L1-SILENT-POWERINDIA"].payload.tender_stage == "BID_OPENED_L1"  # type: ignore[union-attr]

    # 2. BSE_LOA_HEADLINE_AUDIT + JV consortium detection
    loa_ev = by_id["CAT-TENDER-LOA-TND-JV-LOA-NCC"]
    assert loa_ev.payload.is_jv_consortium is True  # type: ignore[union-attr]
    assert loa_ev.payload.company_jv_share_pct == 45.0  # type: ignore[union-attr]
    assert loa_ev.payload.tender_stage == "LOA_AWARDED"  # type: ignore[union-attr]
    assert loa_ev.payload.counterparty_tier == "STATE_DEPT_HIGH_STRESS"  # type: ignore[union-attr]

    # 3. TENDER_CANCELLATION_SHOCK
    assert "CAT-TENDER-CANCEL-TND-CANCEL-01-RVNL-CANCELLED" in by_id
    assert by_id["CAT-TENDER-CANCEL-TND-CANCEL-01-RVNL-CANCELLED"].payload.tender_stage == "CANCELLED_RETENDER"  # type: ignore[union-attr]

    # 4. EXECUTION_MARGIN_CHECKPOINT (loa_date + 120d)
    exec_ev = by_id["CAT-TENDER-EXEC-TND-JV-LOA-NCC"]
    assert exec_ev.forcing_date == date(2026, 10, 15) + timedelta(days=120)


def test_all_five_tender_regimes_agency_alb_override_and_erosion_math(tmp_path: Path) -> None:
    ev = TenderContradictionEvaluator(allow_stale=True)
    now_utc = datetime(2026, 3, 10, 18, 0, tzinfo=timezone.utc)

    # Erosion math: FIXED_PRICE (gamma=1.25) vs WITH_PVC_ESCALATION (gamma=0.70)
    erosion_fixed = ev.compute_implied_ebitda_erosion(11.0, 14.0, "FIXED_PRICE")
    erosion_pvc = ev.compute_implied_ebitda_erosion(11.0, 14.0, "WITH_PVC_ESCALATION")
    assert erosion_fixed > erosion_pvc
    # (8*0.65 + 6*0.50)*1.25 = (5.2 + 3.0)*1.25 = 10.25 vs 8.2*0.70 = 5.74
    assert erosion_fixed == pytest.approx(10.25)
    assert erosion_pvc == pytest.approx(5.74)

    # Regime 1, 2, 4, 5 via the 2 calibrated replay fixtures
    cases_dir = tmp_path / "cases"
    seed_calibrated_replay_cases(cases_dir)
    runner = ReplayRunner()
    pts = runner.run_cases(
        [
            cases_dir / "epc_winners_curse_state_trap_2025_2026",
            cases_dir / "power_td_silent_l1_inflection_2025_2026",
        ]
    )
    by_key = {(p.case_slug, p.eval_date): p for p in pts}

    # Winner's Curse + JV Headline Inflation
    t_curse = by_key[("epc_winners_curse_state_trap_2025_2026", date(2025, 11, 15))].signal
    assert t_curse.direction == ContradictionDirection.NEGATIVE_TRAP
    assert t_curse.recommended_action == TradeAction.AVOID_OR_SHORT_TRAP
    assert "WINNERS_CURSE_L1_L2_SPREAD" in t_curse.risk_flags
    assert "JV_HEADLINE_INFLATION" in t_curse.risk_flags

    # Cancellation Shock
    t_cancel = by_key[("epc_winners_curse_state_trap_2025_2026", date(2026, 4, 15))].signal
    assert t_cancel.direction == ContradictionDirection.NEGATIVE_TRAP
    assert t_cancel.recommended_action == TradeAction.AVOID_OR_SHORT_TRAP
    assert "TENDER_CANCELLED_OR_RETENDERED" in t_cancel.risk_flags

    # Silent Disciplined L1 + Coiled Spring
    t_long = by_key[("power_td_silent_l1_inflection_2025_2026", date(2026, 3, 10))].signal
    assert t_long.direction == ContradictionDirection.POSITIVE_SURPRISE
    assert t_long.recommended_action == TradeAction.HIGH_CONVICTION_LONG
    assert "DISCIPLINED_L1_PVC_PROTECTED" in t_long.risk_flags

    # Crowded Order-Win Chase -> AVOID_PRICED_IN
    t_chase = by_key[("power_td_silent_l1_inflection_2025_2026", date(2026, 4, 22))].signal
    assert t_chase.direction == ContradictionDirection.POSITIVE_SURPRISE
    assert t_chase.recommended_action == TradeAction.AVOID_PRICED_IN
    assert PRICED_IN_RISK_FLAG in t_chase.risk_flags

    # Agency-specific ALB/APSD cutoff override (10% overrides default 12%)
    cp_df = pl.DataFrame(
        [
            {
                "authority_key": "INDIAN_RAILWAYS",
                "authority_aliases": ["INDIAN RAILWAYS"],
                "counterparty_tier": "CENTRAL_PSU_DEFENSE",
                "avg_receivable_days": 85.0,
                "budget_payment_stress_score": 20.0,
                "alb_apsd_trigger_discount_pct": 10.0,
                "active_dispute_flag": False,
            },
            {
                "authority_key": "STATE_PWD_ROADS",
                "authority_aliases": ["STATE PWD"],
                "counterparty_tier": "STATE_DEPT_HIGH_STRESS",
                "avg_receivable_days": 165.0,
                "budget_payment_stress_score": 75.0,
                "alb_apsd_trigger_discount_pct": 15.0,
                "active_dispute_flag": False,
            },
        ]
    )
    alb_cat = _tender_catalyst(
        ticker="RVNL",
        tender_id="TND-ALB-105",
        order_value_inr_cr=3580.0,
        trailing_annual_rev_cr=10000.0,
        contract_pricing_type="FIXED_PRICE",
        authority_key="INDIAN_RAILWAYS",
        department_estimate_inr_cr=4000.0,  # D_est = 10.5% (>= 10% agency override, < 12% default)
        qualified_bidder_count=5,
    )
    alb_exp = _tender_expectation(alb_cat, direction_assumed="BULLISH")
    alb_out = ev.evaluate_pit(alb_cat, alb_exp, None, cp_df, now_utc, now_utc)
    alb_sig = score_and_build_signal(alb_cat, alb_exp, alb_out, now_utc)
    assert alb_sig.recommended_action == TradeAction.AVOID_OR_SHORT_TRAP
    assert "ABNORMALLY_LOW_BID_APSD" in alb_sig.risk_flags

    # Regime 3: State Counterparty Working-Capital Trap (receivable_days >= 150, D_est = 9% >= 8%, S_L1_L2 < 8%, non-ALB)
    wc_tenders = pl.DataFrame(
        [
            {
                "tender_id": "TND-WC-TRAP",
                "portal": "STATE_EPROC",
                "issuing_authority": "STATE PWD",
                "authority_key": "STATE_PWD_ROADS",
                "counterparty_tier": "STATE_DEPT_HIGH_STRESS",
                "bid_open_date": date(2026, 3, 1),
                "loa_date": None,
                "status_date": date(2026, 3, 1),
                "department_estimate_inr_cr": 1000.0,
                "qualified_bidder_count": 4,
                "l1_bidder_name": "PNC INFRATECH",
                "l1_bid_inr_cr": 910.0,  # D_est = 9.0%
                "l2_bidder_name": "OTHER",
                "l2_bid_inr_cr": 950.0,  # S_L1_L2 = 4.2% (< 8%)
                "l3_bid_inr_cr": 980.0,
                "median_bid_inr_cr": 950.0,
                "contract_pricing_type": "ITEM_RATE",
                "is_jv_consortium": False,
                "jv_share_pct": 100.0,
                "execution_months": 24,
                "status": "L1_DECLARED",
                "source_url": "https://eprocure.gov.in/",
            }
        ]
    ).with_columns(pl.col("bid_open_date").cast(pl.Date), pl.col("loa_date").cast(pl.Date), pl.col("status_date").cast(pl.Date))
    wc_cat = _tender_catalyst(
        ticker="PNCINFRA",
        tender_id="TND-WC-TRAP",
        order_value_inr_cr=910.0,
        trailing_annual_rev_cr=5000.0,
        counterparty_tier="STATE_DEPT_HIGH_STRESS",
        contract_pricing_type="ITEM_RATE",
        authority_key="STATE_PWD_ROADS",
        department_estimate_inr_cr=1000.0,
        qualified_bidder_count=4,
    )
    wc_exp = _tender_expectation(wc_cat, direction_assumed="BULLISH")
    wc_out = ev.evaluate_pit(wc_cat, wc_exp, wc_tenders, cp_df, now_utc, now_utc)
    wc_sig = score_and_build_signal(wc_cat, wc_exp, wc_out, now_utc)
    assert wc_sig.direction == ContradictionDirection.NEGATIVE_TRAP
    assert wc_sig.recommended_action == TradeAction.AVOID_OR_SHORT_TRAP
    assert "COUNTERPARTY_RECEIVABLE_STRESS" in wc_sig.risk_flags


def test_bitemporal_anti_leakage_for_loa_and_cancellation(tmp_path: Path) -> None:
    """Future LOA_ISSUED / CANCELLED rows (status_date > eval_date) must not alter silent L1 signal."""
    cases_orig = tmp_path / "orig"
    seed_calibrated_replay_cases(cases_orig)
    pwr_orig = cases_orig / "power_td_silent_l1_inflection_2025_2026"

    spec_path = pwr_orig / "case_spec.yaml"
    spec_data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec_data["eval_dates"] = ["2026-03-10"]
    spec_path.write_text(yaml.safe_dump(spec_data, sort_keys=False), encoding="utf-8")

    runner = ReplayRunner()
    sig_orig = runner.run_cases([pwr_orig])[0].signal
    assert sig_orig.recommended_action == TradeAction.HIGH_CONVICTION_LONG

    # Clone and inject a future CANCELLED row on status_date = 2026-03-11 (> 2026-03-10)
    pwr_poison = tmp_path / "poison"
    shutil.copytree(pwr_orig, pwr_poison)
    t_path = pwr_poison / "store" / "cppp_gem_bid_sheets.parquet"
    t_df = pl.read_parquet(t_path)
    future_cancel = pl.DataFrame(
        [
            {
                "tender_id": "TND-PGCIL-HVDC-01",
                "portal": "CPPP_GEPNIC",
                "issuing_authority": "POWER GRID CORPORATION OF INDIA",
                "authority_key": "PGCIL",
                "counterparty_tier": "CENTRAL_PSU_DEFENSE",
                "bid_open_date": date(2026, 3, 5),
                "loa_date": date(2026, 3, 11),
                "status_date": date(2026, 3, 11),
                "department_estimate_inr_cr": 1522.84,
                "qualified_bidder_count": 3,
                "l1_bidder_name": "HITACHI ENERGY INDIA LIMITED",
                "l1_bid_inr_cr": 1500.0,
                "l2_bidder_name": "GE T&D INDIA",
                "l2_bid_inr_cr": 1532.18,
                "l3_bid_inr_cr": 1580.0,
                "median_bid_inr_cr": 1532.18,
                "contract_pricing_type": "WITH_PVC_ESCALATION",
                "is_jv_consortium": False,
                "jv_share_pct": 100.0,
                "execution_months": 36,
                "status": "CANCELLED",
                "source_url": "https://eprocure.gov.in/pgcil-hvdc-cancel",
            }
        ],
        schema=t_df.schema,
    )
    pl.concat([t_df, future_cancel], how="vertical").write_parquet(t_path)

    sig_poison = runner.run_cases([pwr_poison])[0].signal
    assert sig_poison == sig_orig
