"""Tests for Vertical Slice #4: Supply Lock-ins, PE Liquidation, HFT Stripping, and Index Rebalances."""

from __future__ import annotations

import shutil
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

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
    MarketExpectation,
    MarketPositioningSnapshot,
    SupplyLockinPayload,
    TradeAction,
    VerificationStatus,
)
from contradiction_engine.evaluators.lockins import (
    LockinContradictionEvaluator,
    compute_days_of_delivery_supply,
    strip_hft_wash_deals,
)
from contradiction_engine.replay import ReplayRunner, seed_calibrated_replay_cases
from contradiction_engine.scoring import score_and_build_signal
from catalyst_registry.ingestors.lockins import SupplyLockinIngestor
from open_data_lake.http_client import HttpFetchError
from open_data_lake.registry import OpenDataLakeRegistry
from open_data_lake.updaters import (
    IndexRebalanceEventsUpdater,
    NseBulkBlockDealsUpdater,
    SupplyLockinCalendarUpdater,
)

NOW = datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc)
AS_OF = date(2026, 6, 15)
DUMMY_SHA = "0" * 64


class _FailingHttpClient:
    def get_text(self, url: str, allow_404: bool = False) -> str:
        raise HttpFetchError("Simulated NSE archive block for inbox fallback test")

    def close(self) -> None:
        return None


def _make_catalog(as_of: datetime = NOW) -> DataCatalog:
    return DataCatalog(
        generated_at_utc=as_of,
        datasets={
            "nse_bulk_block_deals": DatasetManifest(
                dataset_id="nse_bulk_block_deals",
                source_name="TEST",
                file_format="parquet",
                relative_path="nse_bulk_block_deals.parquet",
                last_updated_utc=as_of,
                freshness_ttl_hours=24,
                row_count=10,
                sha256_checksum=DUMMY_SHA,
            ),
            "nse_bhavcopy_delivery": DatasetManifest(
                dataset_id="nse_bhavcopy_delivery",
                source_name="TEST",
                file_format="parquet",
                relative_path="nse_bhavcopy_delivery.parquet",
                last_updated_utc=as_of,
                freshness_ttl_hours=36,
                row_count=20,
                sha256_checksum=DUMMY_SHA,
            ),
            "supply_lockin_calendar": DatasetManifest(
                dataset_id="supply_lockin_calendar",
                source_name="TEST",
                file_format="parquet",
                relative_path="supply_lockin_calendar.parquet",
                last_updated_utc=as_of,
                freshness_ttl_hours=72,
                row_count=5,
                sha256_checksum=DUMMY_SHA,
            ),
            "index_rebalance_events": DatasetManifest(
                dataset_id="index_rebalance_events",
                source_name="TEST",
                file_format="parquet",
                relative_path="index_rebalance_events.parquet",
                last_updated_utc=as_of,
                freshness_ttl_hours=48,
                row_count=5,
                sha256_checksum=DUMMY_SHA,
            ),
        },
    )


def _bhav_df(ticker: str, med_deliv_cr: float, total_turnover_lacs: float = 50000.0) -> pl.DataFrame:
    rows = []
    px = 500.0
    deliv_qty = int(round((med_deliv_cr * 1e7) / px))
    for i in range(25):
        rows.append(
            {
                "trade_date": AS_OF - timedelta(days=25 - i),
                "ticker": ticker,
                "series": "EQ",
                "close_price": px,
                "prev_close": px,
                "turnover_lacs": total_turnover_lacs,
                "delivery_qty": deliv_qty,
            }
        )
    return pl.DataFrame(rows).with_columns(pl.col("trade_date").cast(pl.Date))


def _exp(
    cid: str,
    ticker: str,
    *,
    direction: str = "BULLISH",
    alpha: float = 1.5,
    dar_z: float = 1.8,
) -> MarketExpectation:
    return MarketExpectation(
        expectation_id=f"EXP-{cid}",
        catalyst_id=cid,
        ticker=ticker,
        captured_at_utc=NOW,
        assumptions=[
            AssumptionClaim(
                claim_id=f"CLM-{cid}",
                metric_name="block_absorption",
                market_expected_value=0.5,
                unit="ratio",
                narrative_statement="Consensus view on lock-in/rebalance event.",
                direction_assumed=direction,  # type: ignore[arg-type]
                verification_status=VerificationStatus.VERIFIED_HUMAN,
                sources=["https://bseindia.com/test"],
            )
        ],
        positioning=MarketPositioningSnapshot(
            as_of_date=AS_OF,
            alpha_15d_pct=alpha,
            dar_zscore=dar_z,
            already_priced_in=(alpha > 7.0),
            benchmark_index="NIFTY 50",
        ),
        ready_for_contradiction_test=True,
    )


def _lockin_event(
    cid: str,
    ticker: str,
    forcing_date: date,
    payload: SupplyLockinPayload,
) -> CatalystEvent:
    return CatalystEvent(
        catalyst_id=cid,
        ticker=ticker,
        exchange="NSE",
        isin="INE001A01036",
        catalyst_type=CatalystType.SUPPLY_LOCKIN_EXPIRY,
        forcing_date=forcing_date,
        date_confidence=DateConfidence.REGULATORY_GAZETTE,
        title=f"{ticker} lock-in/rebalance test event",
        source_dataset_id="supply_lockin_calendar",
        source_url="https://www.sebi.gov.in/test",
        payload=payload,
    )


def test_hft_prop_wash_stripping_blocks_false_absorption() -> None:
    """Symmetrical HFT_PROP_DESK and low-netting-ratio (<0.20) prop churn must be dropped completely."""
    deals_df = pl.DataFrame(
        [
            # Rs 500 Cr symmetrical BUY + Rs 500 Cr SELL by GRAVITON (HFT_PROP_DESK)
            {
                "trade_date": AS_OF - timedelta(days=1),
                "ticker": "FIRSTCRY",
                "deal_type": "BULK",
                "client_name": "GRAVITON RESEARCH CAPITAL",
                "client_archetype": "HFT_PROP_DESK",
                "side": "BUY",
                "quantity": 10_000_000,
                "trade_price": 500.0,
                "deal_value_inr_cr": 500.0,
                "discount_to_prev_close_pct": 1.0,
            },
            {
                "trade_date": AS_OF - timedelta(days=1),
                "ticker": "FIRSTCRY",
                "deal_type": "BULK",
                "client_name": "GRAVITON RESEARCH CAPITAL",
                "client_archetype": "HFT_PROP_DESK",
                "side": "SELL",
                "quantity": 10_000_000,
                "trade_price": 500.0,
                "deal_value_inr_cr": 500.0,
                "discount_to_prev_close_pct": 1.0,
            },
            # Unclassified prop desk with abs(net_qty)/gross_qty = 0.05 (< 0.20)
            {
                "trade_date": AS_OF - timedelta(days=1),
                "ticker": "FIRSTCRY",
                "deal_type": "BULK",
                "client_name": "ALPHA PROP ARB LLP",
                "client_archetype": "UNKNOWN",
                "side": "BUY",
                "quantity": 525_000,
                "trade_price": 500.0,
                "deal_value_inr_cr": 26.25,
                "discount_to_prev_close_pct": 1.0,
            },
            {
                "trade_date": AS_OF - timedelta(days=1),
                "ticker": "FIRSTCRY",
                "deal_type": "BULK",
                "client_name": "ALPHA PROP ARB LLP",
                "client_archetype": "UNKNOWN",
                "side": "SELL",
                "quantity": 475_000,
                "trade_price": 500.0,
                "deal_value_inr_cr": 23.75,
                "discount_to_prev_close_pct": 1.0,
            },
        ]
    ).with_columns(pl.col("trade_date").cast(pl.Date))

    clean = strip_hft_wash_deals(deals_df, "FIRSTCRY", AS_OF - timedelta(days=10), AS_OF)
    assert clean.is_empty()

    # Confirm evaluator sees absorption_ratio = 0.0 and does NOT fire false clean clearance
    ev = LockinContradictionEvaluator(
        allow_stale=True,
        deals_df=deals_df,
        bhavcopy_df=_bhav_df("FIRSTCRY", med_deliv_cr=100.0),
    )
    cat = _lockin_event(
        "CAT-HFT-1",
        "FIRSTCRY",
        AS_OF - timedelta(days=2),
        SupplyLockinPayload(
            subtype="PE_LOCKIN",
            shares_unlocked_pct_float=20.0,
            lockin_stage="BLOCK_ABSORPTION_ACTIVE",
            seller_archetype="PE_VC_END_OF_LIFE",
            fund_vintage_years=8.0,
            estimated_moic=3.5,
            estimated_flow_inr_cr=600.0,  # D_supply = 6.0 >= 5.0
        ),
    )
    out = ev.evaluate(cat, _exp("CAT-HFT-1", "FIRSTCRY"), _make_catalog(), Path("."), NOW)
    assert out.implied_direction == ContradictionDirection.NEGATIVE_TRAP
    assert out.recommended_action_override == TradeAction.AVOID_OR_SHORT_TRAP
    abs_ev = [e for e in out.evidence if e.dataset_id == "nse_bulk_block_deals"][0]
    assert abs_ev.observed_value == 0.0


def test_delivery_turnover_denominator_d_supply() -> None:
    """D_supply divides estimated_flow_inr_cr by 20d median delivery turnover, not intraday turnover."""
    # Intraday turnover_lacs = 100,000 lacs (1000 Cr), while delivery turnover = 50 Cr/day
    bhav = _bhav_df("WAAREEENER", med_deliv_cr=50.0, total_turnover_lacs=100_000.0)
    d_supply, med_deliv = compute_days_of_delivery_supply(
        bhavcopy_df=bhav,
        ticker="WAAREEENER",
        eval_date=AS_OF,
        estimated_flow_inr_cr=250.0,
    )
    assert med_deliv == pytest.approx(50.0, abs=0.1)
    assert d_supply == pytest.approx(5.0, abs=0.05)


def test_pillar1_lockin_ingestor_four_forcing_dates(tmp_path: Path) -> None:
    """Verify SupplyLockinIngestor emits all 4 forcing date archetypes from Pillar 4 tables."""
    store_dir = tmp_path / "store"
    inbox_dir = tmp_path / "inbox"
    deals_inbox = inbox_dir / "bulk_block_deals"
    deals_inbox.mkdir(parents=True, exist_ok=True)

    # Inject a KFINTECH block sale (>= 35% of 2150 Cr tranche = >= 752.5 Cr) on 2026-06-16
    csv_text = "\n".join(
        [
            "trade_date,ticker,deal_type,client_name,side,quantity,trade_price",
            "2026-06-16,KFINTECH,BLOCK,GENERAL ATLANTIC SINGAPORE FUND PTE LTD,SELL,12000000,1000.0",
            "2026-06-16,KFINTECH,BLOCK,SBI MUTUAL FUND,BUY,9000000,1000.0",
            "2026-06-16,KFINTECH,BULK,GRAVITON RESEARCH CAPITAL,BUY,5000000,1000.0",
            "2026-06-16,KFINTECH,BULK,GRAVITON RESEARCH CAPITAL,SELL,5000000,1000.0",
        ]
    )
    (deals_inbox / "kfintech_block.csv").write_text(csv_text, encoding="utf-8")

    registry = OpenDataLakeRegistry(
        store_dir=store_dir,
        updaters=[
            SupplyLockinCalendarUpdater(inbox_dir=inbox_dir),
            IndexRebalanceEventsUpdater(inbox_dir=inbox_dir),
            NseBulkBlockDealsUpdater(http_client=_FailingHttpClient(), inbox_dir=inbox_dir),
        ],
    )
    catalog = registry.run(now_utc=NOW)
    assert catalog.datasets["nse_bulk_block_deals"].row_count == 4

    # Verify client_archetype classification
    deals_df = pl.read_parquet(store_dir / "nse_bulk_block_deals.parquet")
    arch_by_client = dict(zip(deals_df["client_name"].to_list(), deals_df["client_archetype"].to_list()))
    assert arch_by_client["GENERAL ATLANTIC SINGAPORE FUND PTE LTD"] == "PE_VC_FUND"
    assert arch_by_client["SBI MUTUAL FUND"] == "DII_MF"
    assert arch_by_client["GRAVITON RESEARCH CAPITAL"] == "HFT_PROP_DESK"

    events = SupplyLockinIngestor().ingest(store_dir, today=AS_OF)
    stages = {e.payload.lockin_stage for e in events if isinstance(e.payload, SupplyLockinPayload)}
    assert "PRE_EXPIRY_OVERHANG" in stages
    assert "POST_EXPIRY_CLEARED" in stages
    assert "BLOCK_ABSORPTION_ACTIVE" in stages
    assert "INDEX_ANNOUNCED" in stages
    assert "INDEX_EFFECTIVE" in stages

    block_events = [
        e for e in events
        if isinstance(e.payload, SupplyLockinPayload) and e.payload.lockin_stage == "BLOCK_ABSORPTION_ACTIVE"
    ]
    assert any(e.ticker == "KFINTECH" and e.forcing_date == date(2026, 6, 16) for e in block_events)


def test_all_five_lockin_rebalance_regimes_and_immaterial() -> None:
    """Deterministic unit coverage for all 5 Lock-in/Rebalance Regimes plus immaterial filter."""
    catalog = _make_catalog()
    bhav = _bhav_df("TESTCO", med_deliv_cr=100.0)
    empty_deals = pl.DataFrame(
        schema={
            "trade_date": pl.Date,
            "ticker": pl.Utf8,
            "deal_type": pl.Utf8,
            "client_name": pl.Utf8,
            "client_archetype": pl.Utf8,
            "side": pl.Utf8,
            "quantity": pl.Int64,
            "trade_price": pl.Float64,
            "deal_value_inr_cr": pl.Float64,
            "discount_to_prev_close_pct": pl.Float64,
        }
    )

    ev_empty = LockinContradictionEvaluator(allow_stale=True, deals_df=empty_deals, bhavcopy_df=bhav)

    # 1. Forced PE Liquidation Trap (forcedness=100, D_supply=6.0, absorption=0.0)
    cat1 = _lockin_event(
        "REG1",
        "TESTCO",
        AS_OF + timedelta(days=5),
        SupplyLockinPayload(
            subtype="PE_LOCKIN",
            shares_unlocked_pct_float=25.0,
            seller_archetype="PE_VC_END_OF_LIFE",
            fund_vintage_years=8.0,
            estimated_moic=3.5,
            estimated_flow_inr_cr=600.0,
        ),
    )
    out1 = ev_empty.evaluate(cat1, _exp("REG1", "TESTCO", direction="BULLISH", alpha=1.2, dar_z=0.5), catalog, Path("."), NOW)
    assert out1.recommended_action_override == TradeAction.AVOID_OR_SHORT_TRAP
    assert "FORCED_PE_LIQUIDATION_OVERHANG" in out1.risk_flags

    # 2. Crowded Index Front-Run Exit Trap
    cat2 = _lockin_event(
        "REG2",
        "TESTCO",
        AS_OF + timedelta(days=2),
        SupplyLockinPayload(
            subtype="INDEX_REBALANCE",
            shares_unlocked_pct_float=1.0,
            lockin_stage="INDEX_EFFECTIVE",
            seller_archetype="PASSIVE_INDEX_FLOW",
            flow_direction="PASSIVE_INFLOW",
            estimated_flow_inr_cr=300.0,
            index_family="MSCI_INDIA",
        ),
    )
    out2 = ev_empty.evaluate(cat2, _exp("REG2", "TESTCO", direction="BULLISH", alpha=9.2, dar_z=0.2), catalog, Path("."), NOW)
    assert out2.recommended_action_override == TradeAction.AVOID_OR_SHORT_TRAP
    assert "INDEX_FRONTRUN_EXIT_LIQUIDITY" in out2.risk_flags
    assert "PRICED_IN_ALPHA_GT_7PCT" in out2.risk_flags

    # 3. Phantom Overhang False Panic Long + Coiled Spring
    cat3 = _lockin_event(
        "REG3",
        "TESTCO",
        AS_OF - timedelta(days=3),
        SupplyLockinPayload(
            subtype="ANCHOR_LOCKIN",
            shares_unlocked_pct_float=5.0,
            seller_archetype="DII_ANCHOR_MF",
            fund_vintage_years=0.3,
            estimated_moic=0.95,
            estimated_flow_inr_cr=200.0,
        ),
    )
    out3 = ev_empty.evaluate(cat3, _exp("REG3", "TESTCO", direction="BEARISH", alpha=-5.5, dar_z=1.9), catalog, Path("."), NOW)
    assert out3.implied_direction == ContradictionDirection.POSITIVE_SURPRISE
    assert out3.recommended_action_override == TradeAction.HIGH_CONVICTION_LONG
    assert "PHANTOM_OVERHANG_FALSE_PANIC" in out3.risk_flags

    # 4 & 5. Clean Block Clearance Snapback (Coiled Spring HIGH_CONVICTION_LONG vs Crowded AVOID_PRICED_IN)
    clean_deals = pl.DataFrame(
        [
            {
                "trade_date": AS_OF - timedelta(days=1),
                "ticker": "TESTCO",
                "deal_type": "BLOCK",
                "client_name": "PE SELLER",
                "client_archetype": "PE_VC_FUND",
                "side": "SELL",
                "quantity": 8_000_000,
                "trade_price": 488.0,
                "deal_value_inr_cr": 400.0,
                "discount_to_prev_close_pct": 2.4,
            },
            {
                "trade_date": AS_OF - timedelta(days=1),
                "ticker": "TESTCO",
                "deal_type": "BLOCK",
                "client_name": "HDFC MUTUAL FUND",
                "client_archetype": "DII_MF",
                "side": "BUY",
                "quantity": 6_400_000,
                "trade_price": 488.0,
                "deal_value_inr_cr": 320.0,  # 80% absorption
                "discount_to_prev_close_pct": 2.4,
            },
        ]
    ).with_columns(pl.col("trade_date").cast(pl.Date))
    ev_clean = LockinContradictionEvaluator(allow_stale=True, deals_df=clean_deals, bhavcopy_df=bhav)
    cat4 = _lockin_event(
        "REG4",
        "TESTCO",
        AS_OF - timedelta(days=2),
        SupplyLockinPayload(
            subtype="PE_LOCKIN",
            shares_unlocked_pct_float=15.0,
            lockin_stage="BLOCK_ABSORPTION_ACTIVE",
            seller_archetype="PE_VC_EARLY_VINTAGE",
            fund_vintage_years=4.0,
            estimated_moic=2.0,
            estimated_flow_inr_cr=400.0,
        ),
    )
    out4 = ev_clean.evaluate(cat4, _exp("REG4", "TESTCO", direction="NEUTRAL", alpha=1.1, dar_z=2.1), catalog, Path("."), NOW)
    assert out4.recommended_action_override == TradeAction.HIGH_CONVICTION_LONG
    assert "CLEAN_BLOCK_CLEARANCE_SNAPBACK" in out4.risk_flags

    out5 = ev_clean.evaluate(cat4, _exp("REG4", "TESTCO", direction="NEUTRAL", alpha=8.2, dar_z=2.1), catalog, Path("."), NOW)
    sig5 = score_and_build_signal(cat4, _exp("REG4", "TESTCO", direction="NEUTRAL", alpha=8.2, dar_z=2.1), out5, NOW)
    assert sig5.recommended_action == TradeAction.AVOID_PRICED_IN
    assert "PRICED_IN_ALPHA_GT_7PCT" in sig5.risk_flags

    # 6. Immaterial Supply (D_supply = 100 / 100 = 1.0 < 1.5)
    cat_imm = _lockin_event(
        "IMM",
        "TESTCO",
        AS_OF,
        SupplyLockinPayload(
            subtype="PE_LOCKIN",
            shares_unlocked_pct_float=1.0,
            seller_archetype="PE_VC_END_OF_LIFE",
            estimated_flow_inr_cr=100.0,
        ),
    )
    out_imm = ev_empty.evaluate(cat_imm, _exp("IMM", "TESTCO"), catalog, Path("."), NOW)
    assert out_imm.recommended_action_override == TradeAction.NO_TRADE_INSUFFICIENT_EDGE
    assert "IMMATERIAL_SUPPLY_OVERHANG" in out_imm.risk_flags


def test_bitemporal_anti_leakage_for_future_block_deals(tmp_path: Path) -> None:
    """Injecting massive clean DII block absorption on trade_date > eval_date must not alter signal."""
    cases_orig = tmp_path / "orig"
    cases_leak = tmp_path / "leak"
    seed_calibrated_replay_cases(cases_orig)

    target_slug = "pe_forced_liquidation_to_block_snapback_2025_2026"
    orig_case = cases_orig / target_slug
    shutil.copytree(orig_case, cases_leak / target_slug)
    leak_case = cases_leak / target_slug

    # Check calibrated outputs across both Slice 4 cases
    runner = ReplayRunner()
    orig_pts = runner.run_cases([orig_case, cases_orig / "msci_crowded_frontrun_exit_trap_2025_2026"])
    by_key = {(p.case_slug, p.eval_date): p.signal for p in orig_pts}
    assert by_key[(target_slug, date(2025, 8, 3))].recommended_action == TradeAction.AVOID_OR_SHORT_TRAP
    assert by_key[(target_slug, date(2025, 8, 21))].recommended_action == TradeAction.HIGH_CONVICTION_LONG
    assert by_key[("msci_crowded_frontrun_exit_trap_2025_2026", date(2026, 2, 28))].recommended_action == TradeAction.AVOID_OR_SHORT_TRAP
    assert by_key[("msci_crowded_frontrun_exit_trap_2025_2026", date(2026, 4, 15))].recommended_action == TradeAction.HIGH_CONVICTION_LONG

    # Inject a future clean block deal on 2025-08-05 (> eval_date 2025-08-03)
    deals_path = leak_case / "store" / "nse_bulk_block_deals.parquet"
    deals_df = pl.read_parquet(deals_path)
    future_row = pl.DataFrame(
        [
            {
                "trade_date": date(2025, 8, 5),
                "ticker": "FIRSTCRY",
                "deal_type": "BLOCK",
                "client_name": "PPFAS MUTUAL FUND",
                "client_archetype": "DII_MF",
                "side": "BUY",
                "quantity": 70_000_000,
                "trade_price": 435.0,
                "deal_value_inr_cr": 3045.0,
                "prev_close": 440.0,
                "discount_to_prev_close_pct": 1.14,
            }
        ]
    ).with_columns(pl.col("trade_date").cast(pl.Date))
    pl.concat([deals_df, future_row], how="vertical").write_parquet(deals_path)

    leak_pts = runner.run_cases([leak_case])
    orig_t10 = by_key[(target_slug, date(2025, 8, 3))]
    leak_t10 = next(p.signal for p in leak_pts if p.eval_date == date(2025, 8, 3))
    assert leak_t10.model_dump_json() == orig_t10.model_dump_json()
