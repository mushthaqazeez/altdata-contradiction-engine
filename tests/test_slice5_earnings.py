"""Tests for Vertical Slice #5: Earnings Print Engine (Sector Filter, Hybrid T-35, IEC Isolation, Math, Binary Cap)."""

from __future__ import annotations

import math
import shutil
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from contracts import (
    AssumptionClaim,
    CatalystEvent,
    CatalystType,
    ContradictionDirection,
    DataCatalog,
    DatasetManifest,
    DateConfidence,
    EarningsPayload,
    MarketExpectation,
    MarketPositioningSnapshot,
    TradeAction,
    VerificationStatus,
)
from contradiction_engine.evaluators.earnings import (
    EarningsContradictionEvaluator,
    pareto_log_bsr,
)
from contradiction_engine.replay import ReplayRunner, seed_calibrated_replay_cases
from contradiction_engine.scoring import score_and_build_signal
from catalyst_registry.ingestors.earnings import EarningsPrintIngestor
from open_data_lake.registry import OpenDataLakeRegistry
from open_data_lake.updaters import (
    DemandPricingTelemetryUpdater,
    EarningsUniverseSpecsUpdater,
    NseBoardMeetingsUpdater,
)

NOW = datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc)
AS_OF = date(2026, 5, 1)
DUMMY_SHA = "0" * 64


class _MockBoardMeetingsHttp:
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records

    def get_json(self, url: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> Any:
        if "corporate-board-meetings" in url:
            return self.records
        return []

    def get_text(self, url: str, allow_404: bool = False) -> str | None:
        return ""

    def close(self) -> None:
        return None


def _make_catalog(as_of: datetime = NOW) -> DataCatalog:
    return DataCatalog(
        generated_at_utc=as_of,
        datasets={
            "demand_pricing_telemetry": DatasetManifest(
                dataset_id="demand_pricing_telemetry",
                source_name="TEST",
                file_format="parquet",
                relative_path="demand_pricing_telemetry.parquet",
                last_updated_utc=as_of,
                freshness_ttl_hours=48,
                row_count=50,
                sha256_checksum=DUMMY_SHA,
            ),
            "customs_import_flows": DatasetManifest(
                dataset_id="customs_import_flows",
                source_name="TEST",
                file_format="parquet",
                relative_path="customs_import_flows.parquet",
                last_updated_utc=as_of,
                freshness_ttl_hours=72,
                row_count=50,
                sha256_checksum=DUMMY_SHA,
            ),
            "nse_board_meetings": DatasetManifest(
                dataset_id="nse_board_meetings",
                source_name="TEST",
                file_format="parquet",
                relative_path="nse_board_meetings.parquet",
                last_updated_utc=as_of,
                freshness_ttl_hours=24,
                row_count=10,
                sha256_checksum=DUMMY_SHA,
            ),
            "earnings_universe_specs": DatasetManifest(
                dataset_id="earnings_universe_specs",
                source_name="TEST",
                file_format="parquet",
                relative_path="earnings_universe_specs.parquet",
                last_updated_utc=as_of,
                freshness_ttl_hours=168,
                row_count=10,
                sha256_checksum=DUMMY_SHA,
            ),
        },
    )


def _exp(
    cid: str,
    ticker: str,
    *,
    eval_date: date = AS_OF,
    direction: str = "BULLISH",
    alpha: float = 1.2,
    dar_z: float = 1.9,
) -> MarketExpectation:
    return MarketExpectation(
        expectation_id=f"EXP-{cid}",
        catalyst_id=cid,
        ticker=ticker,
        captured_at_utc=NOW,
        assumptions=[
            AssumptionClaim(
                claim_id=f"CLM-{cid}",
                metric_name="ebitda_margin_and_volume",
                market_expected_value=0.0,
                unit="pct",
                narrative_statement="Consensus EBITDA & volume expectations for quarter print.",
                direction_assumed=direction,  # type: ignore[arg-type]
                verification_status=VerificationStatus.VERIFIED_HUMAN,
                sources=["https://bseindia.com/test"],
            )
        ],
        positioning=MarketPositioningSnapshot(
            as_of_date=eval_date,
            alpha_15d_pct=alpha,
            dar_zscore=dar_z,
            already_priced_in=(alpha > 7.0),
            benchmark_index="NIFTY 50",
        ),
        ready_for_contradiction_test=True,
    )


def _earn_event(
    cid: str,
    ticker: str,
    forcing_date: date,
    payload: EarningsPayload,
) -> CatalystEvent:
    return CatalystEvent(
        catalyst_id=cid,
        ticker=ticker,
        exchange="NSE",
        isin="INE001A01036",
        catalyst_type=CatalystType.EARNINGS_PRINT,
        forcing_date=forcing_date,
        date_confidence=DateConfidence.CONFIRMED_EXCHANGE,
        title=f"{ticker} Q4FY26 Results",
        source_dataset_id="nse_board_meetings",
        source_url="https://www.nseindia.com/test",
        payload=payload,
    )


def _build_dispatch_demand(
    ticker: str,
    eval_date: date,
    *,
    surge_vol: float = 120.0,
    base_mrp: float = 10000.0,
    base_realized: float = 9800.0,
    curr_mrp: float = 10000.0,
    curr_realized: float = 9800.0,
) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for days_back in range(55, -1, -1):
        obs_dt = eval_date - timedelta(days=days_back)
        is_curr = days_back <= 13
        vol = surge_vol if is_curr else [98.0, 100.0, 102.0][days_back % 3]
        mrp = curr_mrp if is_curr else base_mrp
        realized = curr_realized if is_curr else base_realized
        rows.append(
            {
                "obs_date": obs_dt,
                "ticker": ticker,
                "channel": "PHYSICAL_DISPATCH",
                "region_tier": "ALL_INDIA",
                "sku_or_asin": "DEFAULT",
                "raw_bsr": None,
                "stockout_pct": None,
                "dispatch_volume": vol,
                "mrp_inr": mrp,
                "realized_price_inr": realized,
                "proxy_weight": 1.0,
            }
        )
    return pl.DataFrame(rows).with_columns(pl.col("obs_date").cast(pl.Date))


def _boe_customs_row(period_dt: date, hs: str, iec: str | None, unit_cif: float, gran: str = "DAILY_BOE") -> dict[str, Any]:
    return {
        "granularity": gran,
        "period_date": period_dt,
        "hs_code": hs,
        "raw_hs_code": hs,
        "country_of_origin": "AUSTRALIA",
        "port_of_destination": "INMAA1",
        "importer_iec": iec,
        "quantity": 100.0,
        "unit": "MTS",
        "assessable_value_usd": round(100.0 * unit_cif, 4),
        "unit_cif_usd": unit_cif,
        "source_tier": "TIER1_BOE",
    }


def test_strict_iec_isolation_for_battery_duopoly() -> None:
    """Refined lead (780110) CIF spike under EXIDEIND's IEC must produce zero drag on ARE&M."""
    catalog = _make_catalog()
    forcing = AS_OF + timedelta(days=20)
    customs_rows: list[dict[str, Any]] = []
    # Inject massive lead spike (+40% CIF) strictly under EXIDEIND IEC (0288005678) + broad MONTHLY_DGCIS spike
    for d_back in (120, 100):
        customs_rows.append(_boe_customs_row(AS_OF - timedelta(days=d_back), "780110", "0288005678", 2.00))
        customs_rows.append(_boe_customs_row(AS_OF - timedelta(days=d_back), "780110", None, 2.00, gran="MONTHLY_DGCIS"))
    for d_back in (55, 50):
        customs_rows.append(_boe_customs_row(AS_OF - timedelta(days=d_back), "780110", "0288005678", 2.80))  # +40%
        customs_rows.append(_boe_customs_row(AS_OF - timedelta(days=d_back), "780110", None, 2.90, gran="MONTHLY_DGCIS"))
    customs_df = pl.DataFrame(customs_rows).with_columns(pl.col("period_date").cast(pl.Date))

    demand_df = pl.concat(
        [_build_dispatch_demand("EXIDEIND", AS_OF), _build_dispatch_demand("ARE&M", AS_OF)],
        how="vertical",
    )
    evaluator = EarningsContradictionEvaluator(allow_stale=True, demand_df=demand_df, customs_df=customs_df)

    # EXIDEIND sees its own IEC +40% lead spike -> BOM_MARGIN_SQUEEZE_TRAP
    cat_exide = _earn_event(
        "C-EXIDE",
        "EXIDEIND",
        forcing,
        EarningsPayload(
            fiscal_quarter="Q4FY26",
            base_dol=1.95,
            revenue_weight=0.90,
            fifo_lag_days=45,
            iec_codes=["0288005678"],
            bom_weights={"780110": 1.0},
        ),
    )
    out_exide = evaluator.evaluate(cat_exide, _exp("C-EXIDE", "EXIDEIND", direction="BULLISH"), catalog, Path("."), NOW)
    assert out_exide.recommended_action_override == TradeAction.AVOID_OR_SHORT_TRAP
    assert "BOM_MARGIN_SQUEEZE_TRAP" in out_exide.risk_flags

    # ARE&M has ZERO rows matching its IEC (0988001234) -> BOM_IEC_DATA_UNAVAILABLE, zero drag -> beats cleanly
    cat_amar = _earn_event(
        "C-AMAR",
        "ARE&M",
        forcing,
        EarningsPayload(
            fiscal_quarter="Q4FY26",
            base_dol=1.90,
            revenue_weight=0.90,
            fifo_lag_days=45,
            iec_codes=["0988001234"],
            bom_weights={"780110": 1.0},
        ),
    )
    out_amar = evaluator.evaluate(cat_amar, _exp("C-AMAR", "ARE&M", direction="NEUTRAL"), catalog, Path("."), NOW)
    assert "BOM_IEC_DATA_UNAVAILABLE" in out_amar.risk_flags
    assert "BOM_MARGIN_SQUEEZE_TRAP" not in out_amar.risk_flags
    assert out_amar.recommended_action_override == TradeAction.HIGH_CONVICTION_LONG


def test_pillar1_sector_eligibility_and_hybrid_t35_resolution(tmp_path: Path) -> None:
    """EarningsPrintIngestor drops BFSI/IT_SERVICES, prefers NSE meetings over anchors, tags 3 countdown windows."""
    store_dir = tmp_path / "store"
    inbox_dir = tmp_path / "inbox"
    ref_today = date(2026, 4, 20)
    # 2026-04-20 + 35d = 2026-05-25. For Q4FY26 (quarter end 2026-03-31):
    # GMBREW offset=28 -> 2026-04-28 (T+8d -> INTIMATION_DRIFT via HISTORICAL_ANCHOR)
    # EXIDEIND offset=42 -> 2026-05-12 (T+22d -> STEALTH_ACCUMULATION via HISTORICAL_ANCHOR)
    # HDFCBANK offset=25 -> 2026-04-25 (eligible_for_altdata=false, BFSI -> DROPPED!)
    # TCS offset=14 -> 2026-04-14 (past + IT_SERVICES -> DROPPED!)
    # Plus confirmed NSE board meetings:
    # BLUESTARCO on 2026-04-21 (T+1d -> BINARY_EVENT_HOLD via CONFIRMED_EXCHANGE)
    # CEATLTD on 2026-05-15 (T+25d -> CONFIRMED_EXCHANGE overrides historical anchor 2026-05-05!)
    # HDFCBANK & TCS also in NSE response to prove sector filter runs even on confirmed meetings!
    mock_http = _MockBoardMeetingsHttp(
        [
            {
                "symbol": "BLUESTARCO",
                "bm_date": "2026-04-21",
                "bm_desc": "To approve Audited Financial Results for Q4FY26",
            },
            {
                "symbol": "CEATLTD",
                "bm_date": "2026-05-15",
                "bm_desc": "Financial Results Q4FY26",
            },
            {
                "symbol": "HDFCBANK",
                "bm_date": "2026-04-24",
                "bm_desc": "Audited Financial Results Q4FY26",
            },
            {
                "symbol": "TCS",
                "bm_date": "2026-04-22",
                "bm_desc": "Financial Results Q4FY26",
            },
        ]
    )

    registry = OpenDataLakeRegistry(
        store_dir=store_dir,
        updaters=[
            EarningsUniverseSpecsUpdater(),
            NseBoardMeetingsUpdater(http_client=mock_http, inbox_dir=inbox_dir),
            DemandPricingTelemetryUpdater(inbox_dir=inbox_dir),
        ],
    )
    catalog = registry.run(now_utc=datetime(2026, 4, 20, 12, 0, tzinfo=timezone.utc))
    assert catalog.datasets["earnings_universe_specs"].row_count == 10
    assert catalog.datasets["demand_pricing_telemetry"].row_count == 0

    events = EarningsPrintIngestor().ingest(store_dir, as_of_date=ref_today)
    by_ticker = {e.ticker: e for e in events}

    assert "HDFCBANK" not in by_ticker
    assert "TCS" not in by_ticker

    bs = by_ticker["BLUESTARCO"]
    assert bs.forcing_date == date(2026, 4, 21)
    assert bs.date_confidence == DateConfidence.CONFIRMED_EXCHANGE
    assert isinstance(bs.payload, EarningsPayload)
    assert bs.payload.earnings_window == "BINARY_EVENT_HOLD"

    ceat = by_ticker["CEATLTD"]
    assert ceat.forcing_date == date(2026, 5, 15)  # Confirmed overrides anchor
    assert ceat.date_confidence == DateConfidence.CONFIRMED_EXCHANGE
    assert isinstance(ceat.payload, EarningsPayload)
    assert ceat.payload.earnings_window == "STEALTH_ACCUMULATION"

    gm = by_ticker["GMBREW"]
    assert gm.date_confidence == DateConfidence.HISTORICAL_ANCHOR
    assert isinstance(gm.payload, EarningsPayload)
    assert gm.payload.earnings_window == "INTIMATION_DRIFT"
    assert gm.payload.base_pi == pytest.approx(2.2 * 0.90)


def test_pareto_log_bsr_stratified_qcomm_ueef_and_fifo_bom_math() -> None:
    """Verify Pareto Log-BSR math, Tier1/Tier2 stratification, UEEF erosion trap, and clipped Pi_eff."""
    assert pareto_log_bsr(100.0, alpha=0.85) == pytest.approx(-0.85 * math.log(100.0))

    catalog = _make_catalog()
    forcing = AS_OF + timedelta(days=20)
    customs_df = pl.DataFrame(
        [
            _boe_customs_row(AS_OF - timedelta(days=110), "741110", "0388014511", 10.0),
            _boe_customs_row(AS_OF - timedelta(days=55), "741110", "0388014511", 9.0),  # -10% CIF tailwind
        ]
    ).with_columns(pl.col("period_date").cast(pl.Date))

    # Build promotional UEEF erosion telemetry (ueef rises from 0.02 to 0.10 -> delta_ueef = +0.08 >= 0.03)
    eroded_demand = _build_dispatch_demand(
        "BLUESTARCO",
        AS_OF,
        surge_vol=125.0,
        base_mrp=10000.0,
        base_realized=9800.0,   # ueef = 0.02
        curr_mrp=10000.0,
        curr_realized=9000.0,   # ueef = 0.10 -> d_ueef = +0.08
    )
    cat = _earn_event(
        "C-UEEF",
        "BLUESTARCO",
        forcing,
        EarningsPayload(
            fiscal_quarter="Q4FY26",
            base_dol=2.3,
            revenue_weight=0.85,
            fifo_lag_days=45,
            tier1_weight=0.55,
            iec_codes=["0388014511"],
            bom_weights={"741110": 1.0},
        ),
    )
    ev_trap = EarningsContradictionEvaluator(allow_stale=True, demand_df=eroded_demand, customs_df=customs_df)
    out_trap = ev_trap.evaluate(cat, _exp("C-UEEF", "BLUESTARCO", direction="BULLISH"), catalog, Path("."), NOW)
    assert out_trap.recommended_action_override == TradeAction.AVOID_OR_SHORT_TRAP
    assert "UEEF_PROMOTIONAL_EROSION_TRAP" in out_trap.risk_flags

    # Now test clean BSR + QComm stratified surge with benign BOM -> check clipped pi_eff & long beat
    rows: list[dict[str, Any]] = []
    for days_back in range(55, -1, -1):
        obs_dt = AS_OF - timedelta(days=days_back)
        is_curr = days_back <= 13
        bsr = 100.0 if is_curr else [450.0, 420.0, 390.0][days_back % 3]
        so_t1 = 35.0 if is_curr else [8.0, 10.0, 12.0][days_back % 3]
        so_t2 = 28.0 if is_curr else [7.0, 9.0, 11.0][days_back % 3]
        rows.extend(
            [
                {
                    "obs_date": obs_dt,
                    "ticker": "BLUESTARCO",
                    "channel": "MARKETPLACE_BSR",
                    "region_tier": "ALL_INDIA",
                    "sku_or_asin": "AC_15T",
                    "raw_bsr": bsr,
                    "stockout_pct": None,
                    "dispatch_volume": None,
                    "mrp_inr": 40000.0,
                    "realized_price_inr": 39200.0,
                    "proxy_weight": 1.0,
                },
                {
                    "obs_date": obs_dt,
                    "ticker": "BLUESTARCO",
                    "channel": "QCOMMERCE_DARKSTORE",
                    "region_tier": "TIER1_METRO",
                    "sku_or_asin": "FAN_QC",
                    "raw_bsr": None,
                    "stockout_pct": so_t1,
                    "dispatch_volume": None,
                    "mrp_inr": None,
                    "realized_price_inr": None,
                    "proxy_weight": 1.0,
                },
                {
                    "obs_date": obs_dt,
                    "ticker": "BLUESTARCO",
                    "channel": "QCOMMERCE_DARKSTORE",
                    "region_tier": "TIER2_BHARAT",
                    "sku_or_asin": "FAN_QC",
                    "raw_bsr": None,
                    "stockout_pct": so_t2,
                    "dispatch_volume": None,
                    "mrp_inr": None,
                    "realized_price_inr": None,
                    "proxy_weight": 1.0,
                },
            ]
        )
    strat_df = pl.DataFrame(rows).with_columns(pl.col("obs_date").cast(pl.Date))
    ev_beat = EarningsContradictionEvaluator(allow_stale=True, demand_df=strat_df, customs_df=customs_df)
    out_beat = ev_beat.evaluate(cat, _exp("C-UEEF", "BLUESTARCO", direction="NEUTRAL", alpha=1.2, dar_z=1.9), catalog, Path("."), NOW)
    assert out_beat.recommended_action_override == TradeAction.HIGH_CONVICTION_LONG
    pi_ev = [e for e in out_beat.evidence if e.dataset_id == "customs_import_flows"][0]
    # base_pi = 2.3*0.85 = 1.955; delta_gms = +0.10 -> 1 + 2*0.10 = 1.20 -> pi_eff = 2.346
    assert pi_ev.observed_value == pytest.approx(1.955 * 1.20, abs=0.02)


def test_hard_binary_cap_blocks_fresh_longs_but_keeps_traps_active() -> None:
    """On T-1 (BINARY_EVENT_HOLD), valid beats are capped cleanly while Margin Squeeze Traps remain active."""
    catalog = _make_catalog()
    forcing_t1 = AS_OF + timedelta(days=1)  # days_to_print = 1 -> BINARY_EVENT_HOLD
    demand_ok = _build_dispatch_demand("BLUESTARCO", AS_OF, surge_vol=125.0)
    customs_ok = pl.DataFrame(
        [
            _boe_customs_row(AS_OF - timedelta(days=110), "741110", "0388014511", 10.0),
            _boe_customs_row(AS_OF - timedelta(days=55), "741110", "0388014511", 9.6),
        ]
    ).with_columns(pl.col("period_date").cast(pl.Date))
    cat_ok = _earn_event(
        "C-BIN-LONG",
        "BLUESTARCO",
        forcing_t1,
        EarningsPayload(
            fiscal_quarter="Q4FY26",
            base_dol=2.3,
            revenue_weight=0.85,
            fifo_lag_days=45,
            iec_codes=["0388014511"],
            bom_weights={"741110": 1.0},
        ),
    )
    out_ok = EarningsContradictionEvaluator(allow_stale=True, demand_df=demand_ok, customs_df=customs_ok).evaluate(
        cat_ok, _exp("C-BIN-LONG", "BLUESTARCO", direction="NEUTRAL", alpha=1.0, dar_z=2.1), catalog, Path("."), NOW
    )
    assert out_ok.recommended_action_override == TradeAction.NO_TRADE_INSUFFICIENT_EDGE
    assert "BINARY_EVENT_HOLD_LONG_BLOCKED" in out_ok.risk_flags

    # On T-1, BOM Margin Squeeze Trap MUST still emit AVOID_OR_SHORT_TRAP
    customs_squeeze = pl.DataFrame(
        [
            _boe_customs_row(AS_OF - timedelta(days=110), "741110", "0388014511", 10.0),
            _boe_customs_row(AS_OF - timedelta(days=55), "741110", "0388014511", 12.0),  # +20% spike
        ]
    ).with_columns(pl.col("period_date").cast(pl.Date))
    out_trap = EarningsContradictionEvaluator(allow_stale=True, demand_df=demand_ok, customs_df=customs_squeeze).evaluate(
        cat_ok, _exp("C-BIN-LONG", "BLUESTARCO", direction="BULLISH"), catalog, Path("."), NOW
    )
    assert out_trap.recommended_action_override == TradeAction.AVOID_OR_SHORT_TRAP
    assert "BOM_MARGIN_SQUEEZE_TRAP" in out_trap.risk_flags


def test_bitemporal_anti_leakage_for_future_demand_and_lagged_customs(tmp_path: Path) -> None:
    """Future demand rows and DAILY_BOE rows inside 10d publication lag must not alter eval_date signal."""
    cases_orig = tmp_path / "orig"
    cases_leak = tmp_path / "leak"
    seed_calibrated_replay_cases(cases_orig)

    # First verify calibrated outcomes across both Slice 5 fixtures
    runner = ReplayRunner()
    bs_slug = "cooling_coiled_spring_beat_2025_2026"
    ceat_slug = "tyre_bom_margin_squeeze_trap_2025_2026"
    pts = runner.run_cases([cases_orig / bs_slug, cases_orig / ceat_slug])
    by_key = {(p.case_slug, p.eval_date): p.signal for p in pts}

    assert by_key[(ceat_slug, date(2026, 4, 11))].recommended_action == TradeAction.AVOID_OR_SHORT_TRAP
    assert by_key[(ceat_slug, date(2026, 4, 28))].recommended_action == TradeAction.AVOID_OR_SHORT_TRAP
    assert by_key[(bs_slug, date(2026, 4, 14))].recommended_action == TradeAction.HIGH_CONVICTION_LONG
    assert by_key[(bs_slug, date(2026, 5, 2))].recommended_action == TradeAction.AVOID_PRICED_IN
    assert by_key[(bs_slug, date(2026, 5, 5))].recommended_action == TradeAction.NO_TRADE_INSUFFICIENT_EDGE
    assert "BINARY_EVENT_HOLD_LONG_BLOCKED" in by_key[(bs_slug, date(2026, 5, 5))].risk_flags

    # Clone BLUESTARCO replay case and inject future demand + un-published DAILY_BOE rows (> eval - 10d)
    shutil.copytree(cases_orig / bs_slug, cases_leak / bs_slug)
    leak_case = cases_leak / bs_slug
    eval_dt = date(2026, 4, 14)

    dem_path = leak_case / "store" / "demand_pricing_telemetry.parquet"
    dem_df = pl.read_parquet(dem_path)
    future_dem = pl.DataFrame(
        [
            {
                "obs_date": eval_dt + timedelta(days=2),
                "ticker": "BLUESTARCO",
                "channel": "PHYSICAL_DISPATCH",
                "region_tier": "ALL_INDIA",
                "sku_or_asin": "AC_15T",
                "raw_bsr": None,
                "stockout_pct": None,
                "dispatch_volume": 1.0,
                "mrp_inr": 45000.0,
                "realized_price_inr": 25000.0,
                "proxy_weight": 1.0,
            }
        ]
    ).with_columns(pl.col("obs_date").cast(pl.Date))
    pl.concat([dem_df, future_dem], how="vertical_relaxed").write_parquet(dem_path)

    cust_path = leak_case / "store" / "customs_import_flows.parquet"
    cust_df = pl.read_parquet(cust_path)
    future_boe = pl.DataFrame([_boe_customs_row(eval_dt - timedelta(days=3), "741110", "0388014511", 99.0)]).with_columns(
        pl.col("period_date").cast(pl.Date)
    )
    pl.concat([cust_df, future_boe], how="vertical").write_parquet(cust_path)

    leak_pts = runner.run_cases([leak_case])
    leak_sig = next(p.signal for p in leak_pts if p.eval_date == eval_dt)
    assert leak_sig.model_dump_json() == by_key[(bs_slug, eval_dt)].model_dump_json()

    # Also test 10d publication lag explicitly inside evaluator when fifo_lag_days=0
    cat_zero_lag = _earn_event(
        "C-LAG",
        "BLUESTARCO",
        AS_OF + timedelta(days=20),
        EarningsPayload(
            fiscal_quarter="Q4FY26",
            base_dol=2.3,
            revenue_weight=0.85,
            fifo_lag_days=0,
            iec_codes=["0388014511"],
            bom_weights={"741110": 1.0},
        ),
    )
    exp_zero_lag = _exp("C-LAG", "BLUESTARCO", eval_date=AS_OF, direction="BULLISH", alpha=1.1, dar_z=2.0)
    dem_zero = _build_dispatch_demand("BLUESTARCO", AS_OF, surge_vol=125.0)
    base_cust = pl.DataFrame(
        [
            _boe_customs_row(AS_OF - timedelta(days=90), "741110", "0388014511", 10.0),
            _boe_customs_row(AS_OF - timedelta(days=20), "741110", "0388014511", 10.0),
        ]
    ).with_columns(pl.col("period_date").cast(pl.Date))
    unpub_cust = pl.concat(
        [
            base_cust,
            pl.DataFrame([_boe_customs_row(AS_OF - timedelta(days=4), "741110", "0388014511", 50.0)]).with_columns(
                pl.col("period_date").cast(pl.Date)
            ),
        ],
        how="vertical",
    )
    out_clean = EarningsContradictionEvaluator(allow_stale=True, demand_df=dem_zero, customs_df=base_cust).evaluate(
        cat_zero_lag, exp_zero_lag, _make_catalog(), Path("."), NOW
    )
    out_unpub = EarningsContradictionEvaluator(allow_stale=True, demand_df=dem_zero, customs_df=unpub_cust).evaluate(
        cat_zero_lag, exp_zero_lag, _make_catalog(), Path("."), NOW
    )
    sig_clean = score_and_build_signal(cat_zero_lag, exp_zero_lag, out_clean, NOW)
    sig_unpub = score_and_build_signal(cat_zero_lag, exp_zero_lag, out_unpub, NOW)
    assert sig_clean.model_dump_json() == sig_unpub.model_dump_json()
