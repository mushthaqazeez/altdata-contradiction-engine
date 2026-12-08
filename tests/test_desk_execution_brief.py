"""Tests for Pillar 3 Unified Desk Execution Brief aggregation, netting, caps, and export."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest

from contracts import (
    AssumptionClaim,
    CapexPayload,
    CatalystEvent,
    CatalystType,
    ContradictionDirection,
    ContradictionSignal,
    DataCatalog,
    DatasetManifest,
    DateConfidence,
    EmpiricalEvidence,
    MarketExpectation,
    MarketPositioningSnapshot,
    RegulatoryPayload,
    TenderPayload,
    TradeAction,
    VerificationStatus,
    read_model,
    write_model_atomic,
    write_model_list_atomic,
)
from contradiction_engine.__main__ import main as p3_main
from contradiction_engine.desk_brief import (
    DeskBriefAggregator,
    DeskExecutionBrief,
    DeskTier,
)

NOW = datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc)
AS_OF = date(2026, 11, 26)
DUMMY_SHA = "0" * 64


def _cat_reg(
    cid: str,
    sym: str,
    forcing_date: date,
    hs_codes: list[str],
) -> CatalystEvent:
    return CatalystEvent(
        catalyst_id=cid,
        ticker=sym,
        exchange="NSE",
        isin="INE001A01036",
        catalyst_type=CatalystType.REGULATORY_QCO_ADD,
        forcing_date=forcing_date,
        date_confidence=DateConfidence.REGULATORY_GAZETTE,
        title=f"{sym} DGTR anti-dumping final findings",
        source_dataset_id="dgtr_notifications_feed",
        source_url="https://dgtr.gov.in/test",
        payload=RegulatoryPayload(
            authority="DGTR",
            measure_type="ANTI_DUMPING",
            hs_codes=hs_codes,
            enforcement_date=forcing_date,
            regulatory_stage="FINAL_FINDINGS",
        ),
    )


def _cat_capex(
    cid: str,
    sym: str,
    forcing_date: date,
    hs_codes: list[str] | None = None,
) -> CatalystEvent:
    return CatalystEvent(
        catalyst_id=cid,
        ticker=sym,
        exchange="NSE",
        isin="INE001A01036",
        catalyst_type=CatalystType.CAPEX_COMMISSIONING,
        forcing_date=forcing_date,
        date_confidence=DateConfidence.CONFIRMED_EXCHANGE,
        title=f"{sym} Greenfield Capex Commissioning",
        source_dataset_id="exchange_announcements",
        source_url="https://bseindia.com/test",
        payload=CapexPayload(
            project_name=f"{sym} Plant II",
            capex_inr_cr=250.0,
            capacity_addition_pct=35.0,
            plant_location="Dahej",
            capex_hs_codes=hs_codes or ["84798999"],
        ),
    )


def _cat_tender(cid: str, sym: str, forcing_date: date) -> CatalystEvent:
    return CatalystEvent(
        catalyst_id=cid,
        ticker=sym,
        exchange="NSE",
        isin="INE001A01036",
        catalyst_type=CatalystType.GOVT_TENDER_AWARD,
        forcing_date=forcing_date,
        date_confidence=DateConfidence.CONFIRMED_EXCHANGE,
        title=f"{sym} MSETCL L1 EPC Tender",
        source_dataset_id="govt_tender_notices",
        source_url="https://etenders.gov.in/test",
        payload=TenderPayload(
            tender_id=f"TND-{cid}",
            issuing_authority="MSETCL",
            order_value_inr_cr=420.0,
            execution_months=18,
            trailing_annual_rev_cr=1500.0,
        ),
    )


def _exp(
    eid: str,
    cid: str,
    sym: str,
    *,
    alpha: float = 1.5,
    dar_z: float = 2.0,
    already_priced_in: bool | None = None,
    verified: bool = True,
    sector: str = "NIFTY CHEMICALS",
) -> MarketExpectation:
    priced = (alpha > 7.0) if already_priced_in is None else already_priced_in
    status = VerificationStatus.VERIFIED_HUMAN if verified else VerificationStatus.UNVERIFIED_DRAFT
    return MarketExpectation(
        expectation_id=eid,
        catalyst_id=cid,
        ticker=sym,
        captured_at_utc=NOW - timedelta(days=1),
        assumptions=[
            AssumptionClaim(
                claim_id=f"CLM-{eid}",
                metric_name="import_volume_change",
                market_expected_value=0.0,
                unit="pct",
                narrative_statement="Consensus expects smooth volume ramp.",
                direction_assumed="BULLISH",
                verification_status=status,
                sources=["https://bseindia.com/concall"],
            )
        ],
        positioning=MarketPositioningSnapshot(
            as_of_date=AS_OF,
            alpha_15d_pct=alpha,
            dar_zscore=dar_z,
            already_priced_in=priced,
            benchmark_index=sector,
        ),
        ready_for_contradiction_test=verified,
    )


def _sig(
    sid: str,
    cid: str,
    eid: str,
    sym: str,
    action: TradeAction,
    score: float,
    *,
    dataset_id: str = "customs_import_flows",
    zscore: float = 2.6,
    risk_flags: list[str] | None = None,
) -> ContradictionSignal:
    if action in (TradeAction.HIGH_CONVICTION_LONG, TradeAction.WATCHLIST_LONG):
        direction = ContradictionDirection.POSITIVE_SURPRISE
    elif action == TradeAction.AVOID_OR_SHORT_TRAP:
        direction = ContradictionDirection.NEGATIVE_TRAP
    elif action == TradeAction.HALTED_NEEDS_VERIFICATION:
        direction = ContradictionDirection.BLOCKED_UNVERIFIED
    elif action == TradeAction.AVOID_PRICED_IN:
        direction = ContradictionDirection.POSITIVE_SURPRISE
    else:
        direction = ContradictionDirection.ALIGNED_NO_EDGE

    flags = list(risk_flags or [])
    if action == TradeAction.AVOID_PRICED_IN and "PRICED_IN_ALPHA_GT_7PCT" not in flags:
        flags.append("PRICED_IN_ALPHA_GT_7PCT")

    return ContradictionSignal(
        signal_id=sid,
        catalyst_id=cid,
        expectation_id=eid,
        ticker=sym,
        evaluated_at_utc=NOW,
        direction=direction,
        conviction_score=score,
        evidence=[
            EmpiricalEvidence(
                claim_id=f"CLM-{eid}",
                dataset_id=dataset_id,
                dataset_as_of_utc=NOW - timedelta(hours=2),
                observed_value=zscore * 10.0,
                robust_mad_zscore=zscore,
                contradiction_summary=f"Observed empirical alt-data divergence on {sym}.",
                contradicts_market=(action != TradeAction.NO_TRADE_INSUFFICIENT_EDGE),
            )
        ],
        risk_flags=flags,
        recommended_action=action,
        invalidation_condition="Close below 20-day VWAP or reversal in customs/filing delta.",
    )


def _build_market_spine(
    store_dir: Path,
    ticker_specs: dict[str, dict[str, float | str]],
    *,
    stale_datasets: set[str] | None = None,
) -> DataCatalog:
    """Write equity_master.parquet, nse_bhavcopy_delivery.parquet, and DataCatalog."""
    store_dir.mkdir(parents=True, exist_ok=True)
    stale = stale_datasets or set()

    eq_rows = [
        {
            "ticker": sym,
            "sector_index": str(spec.get("sector_index", "NIFTY CHEMICALS")),
            "company_name": f"{sym} India Ltd",
        }
        for sym, spec in ticker_specs.items()
    ]
    eq_rel = "equity_master.parquet"
    pl.DataFrame(eq_rows).write_parquet(store_dir / eq_rel)

    bhav_rows = []
    for day_idx in range(20):
        tdate = AS_OF - timedelta(days=20 - day_idx)
        for sym, spec in ticker_specs.items():
            turnover_cr = float(spec.get("turnover_cr", 25.0))
            base_px = 1000.0
            step = 1.01 if day_idx % 2 == 0 else 0.995
            px = round(base_px * (step if day_idx > 0 else 1.0) * (1.0 + 0.002 * day_idx), 2)
            bhav_rows.append(
                {
                    "ticker": sym,
                    "trade_date": tdate,
                    "close_price": px,
                    "turnover_lacs": turnover_cr * 100.0,
                }
            )
    bhav_rel = "nse_bhavcopy_delivery.parquet"
    pl.DataFrame(bhav_rows).write_parquet(store_dir / bhav_rel)

    datasets = {
        "equity_master": DatasetManifest(
            dataset_id="equity_master",
            source_name="NSE Equity Master",
            file_format="parquet",
            relative_path=eq_rel,
            last_updated_utc=NOW - (timedelta(hours=200) if "equity_master" in stale else timedelta(hours=2)),
            freshness_ttl_hours=48,
            row_count=len(eq_rows),
            sha256_checksum=DUMMY_SHA,
        ),
        "nse_bhavcopy_delivery": DatasetManifest(
            dataset_id="nse_bhavcopy_delivery",
            source_name="NSE Bhavcopy & Delivery",
            file_format="parquet",
            relative_path=bhav_rel,
            last_updated_utc=NOW - (timedelta(hours=200) if "nse_bhavcopy_delivery" in stale else timedelta(hours=2)),
            freshness_ttl_hours=48,
            row_count=len(bhav_rows),
            sha256_checksum=DUMMY_SHA,
        ),
        "customs_import_flows": DatasetManifest(
            dataset_id="customs_import_flows",
            source_name="ICEGATE / DGCIS Import Flows",
            file_format="parquet",
            relative_path="customs_import_flows.parquet",
            last_updated_utc=NOW - (timedelta(hours=400) if "customs_import_flows" in stale else timedelta(hours=6)),
            freshness_ttl_hours=168,
            row_count=50,
            sha256_checksum=DUMMY_SHA,
        ),
    }
    return DataCatalog(generated_at_utc=NOW, datasets=datasets)


def test_conflict_netting_precedence_and_flags(tmp_path: Path) -> None:
    """Verify CONFLICTED_VETO, CROWDED_OVERRIDE, CONFLUENCE_BOOST, and PARTIAL_UNVERIFIED_OVERHANG."""
    forcing = AS_OF + timedelta(days=20)
    specs = {
        "CONFLICT": {"sector_index": "NIFTY INDUSTRIALS", "turnover_cr": 20.0},
        "CROWDED": {"sector_index": "NIFTY CHEMICALS", "turnover_cr": 20.0},
        "CONFLUENCE": {"sector_index": "NIFTY PHARMA", "turnover_cr": 25.0},
        "OVERHANG": {"sector_index": "NIFTY AUTO", "turnover_cr": 30.0},
    }
    catalog = _build_market_spine(tmp_path / "store", specs)

    catalysts = [
        _cat_reg("C-CONF-1", "CONFLICT", forcing, ["29053100"]),
        _cat_tender("C-CONF-2", "CONFLICT", forcing + timedelta(days=5)),
        _cat_reg("C-CRWD-1", "CROWDED", forcing, ["29173500"]),
        _cat_capex("C-CRWD-2", "CROWDED", forcing),
        _cat_reg("C-CNFL-1", "CONFLUENCE", forcing, ["29339900"]),
        _cat_capex("C-CNFL-2", "CONFLUENCE", forcing + timedelta(days=3)),
        _cat_reg("C-OVRH-1", "OVERHANG", forcing, ["39011000"]),
        _cat_capex("C-OVRH-2", "OVERHANG", forcing, hs_codes=["84198990"]),
    ]
    expectations = [
        _exp("E-CONF-1", "C-CONF-1", "CONFLICT", sector="NIFTY INDUSTRIALS"),
        _exp("E-CONF-2", "C-CONF-2", "CONFLICT", sector="NIFTY INDUSTRIALS"),
        _exp("E-CRWD-1", "C-CRWD-1", "CROWDED", sector="NIFTY CHEMICALS"),
        _exp("E-CRWD-2", "C-CRWD-2", "CROWDED", alpha=8.5, sector="NIFTY CHEMICALS"),
        _exp("E-CNFL-1", "C-CNFL-1", "CONFLUENCE", alpha=1.2, dar_z=2.1, sector="NIFTY PHARMA"),
        _exp("E-CNFL-2", "C-CNFL-2", "CONFLUENCE", alpha=1.2, dar_z=2.1, sector="NIFTY PHARMA"),
        _exp("E-OVRH-1", "C-OVRH-1", "OVERHANG", verified=True, sector="NIFTY AUTO"),
        _exp("E-OVRH-2", "C-OVRH-2", "OVERHANG", verified=False, sector="NIFTY AUTO"),
    ]
    signals = [
        _sig("S-CONF-1", "C-CONF-1", "E-CONF-1", "CONFLICT", TradeAction.HIGH_CONVICTION_LONG, 82.0),
        _sig("S-CONF-2", "C-CONF-2", "E-CONF-2", "CONFLICT", TradeAction.AVOID_OR_SHORT_TRAP, 75.0),
        _sig("S-CRWD-1", "C-CRWD-1", "E-CRWD-1", "CROWDED", TradeAction.HIGH_CONVICTION_LONG, 84.0),
        _sig("S-CRWD-2", "C-CRWD-2", "E-CRWD-2", "CROWDED", TradeAction.AVOID_PRICED_IN, 78.0),
        _sig("S-CNFL-1", "C-CNFL-1", "E-CNFL-1", "CONFLUENCE", TradeAction.HIGH_CONVICTION_LONG, 76.0),
        _sig("S-CNFL-2", "C-CNFL-2", "E-CNFL-2", "CONFLUENCE", TradeAction.WATCHLIST_LONG, 70.0),
        _sig("S-OVRH-1", "C-OVRH-1", "E-OVRH-1", "OVERHANG", TradeAction.HIGH_CONVICTION_LONG, 82.0),
        _sig("S-OVRH-2", "C-OVRH-2", "E-OVRH-2", "OVERHANG", TradeAction.HALTED_NEEDS_VERIFICATION, 0.0),
    ]

    brief = DeskBriefAggregator().build_brief(
        signals=signals,
        catalysts=catalysts,
        expectations=expectations,
        catalog=catalog,
        store_dir=tmp_path / "store",
        as_of_date=AS_OF,
        now_utc=NOW,
    )

    assert len(brief.conflict_vetoes) == 1
    conf_plan = brief.conflict_vetoes[0]
    assert conf_plan.ticker == "CONFLICT"
    assert conf_plan.net_tier == DeskTier.CONFLICTED_VETO
    assert conf_plan.final_weight_pct == 0.0
    assert "CONFLICTED_VETO" in conf_plan.portfolio_flags

    assert len(brief.crowded_watchlist) == 1
    crowd_plan = brief.crowded_watchlist[0]
    assert crowd_plan.ticker == "CROWDED"
    assert crowd_plan.net_tier == DeskTier.CROWDED_WATCHLIST
    assert crowd_plan.final_weight_pct == 0.0
    assert "CROWDED_OVERRIDE" in crowd_plan.portfolio_flags

    longs = {p.ticker: p for p in brief.long_book}
    assert set(longs.keys()) == {"CONFLUENCE", "OVERHANG"}

    cnfl = longs["CONFLUENCE"]
    assert cnfl.net_tier == DeskTier.TIER_1_CORE_LONG
    assert "CONFLUENCE_BOOST" in cnfl.portfolio_flags
    assert cnfl.desk_priority_score >= 78.0
    assert cnfl.final_weight_pct == pytest.approx(8.0)

    ovrh = longs["OVERHANG"]
    assert ovrh.net_tier == DeskTier.TIER_1_CORE_LONG
    assert "PARTIAL_UNVERIFIED_OVERHANG" in ovrh.portfolio_flags


def test_liquidity_floor_and_informational_realized_vol(tmp_path: Path) -> None:
    """Low 20d median turnover (<5 Cr) caps weight at 4.0% without distorting vol metric."""
    forcing = AS_OF + timedelta(days=15)
    specs = {
        "THINCAP": {"sector_index": "NIFTY CHEMICALS", "turnover_cr": 3.2},
        "LIQUID": {"sector_index": "NIFTY PHARMA", "turnover_cr": 25.0},
    }
    catalog = _build_market_spine(tmp_path / "store", specs)

    catalysts = [
        _cat_reg("C-THIN", "THINCAP", forcing, ["29173500"]),
        _cat_reg("C-LIQ", "LIQUID", forcing, ["29339900"]),
    ]
    expectations = [
        _exp("E-THIN", "C-THIN", "THINCAP", sector="NIFTY CHEMICALS"),
        _exp("E-LIQ", "C-LIQ", "LIQUID", sector="NIFTY PHARMA"),
    ]
    signals = [
        _sig("S-THIN", "C-THIN", "E-THIN", "THINCAP", TradeAction.HIGH_CONVICTION_LONG, 85.0),
        _sig("S-LIQ", "C-LIQ", "E-LIQ", "LIQUID", TradeAction.HIGH_CONVICTION_LONG, 85.0),
    ]

    brief = DeskBriefAggregator().build_brief(
        signals=signals,
        catalysts=catalysts,
        expectations=expectations,
        catalog=catalog,
        store_dir=tmp_path / "store",
        as_of_date=AS_OF,
        now_utc=NOW,
    )

    longs = {p.ticker: p for p in brief.long_book}
    thin = longs["THINCAP"]
    liq = longs["LIQUID"]

    assert thin.median_20d_turnover_cr == pytest.approx(3.2, abs=0.05)
    assert thin.final_weight_pct == pytest.approx(4.0)
    assert "LOW_LIQUIDITY_CAP" in thin.portfolio_flags
    assert thin.realized_vol_20d_ann_pct is not None and thin.realized_vol_20d_ann_pct > 0.0

    assert liq.median_20d_turnover_cr == pytest.approx(25.0, abs=0.05)
    assert liq.net_tier == DeskTier.TIER_1_CORE_LONG
    assert liq.final_weight_pct == pytest.approx(8.0)
    assert "LOW_LIQUIDITY_CAP" not in liq.portfolio_flags


def test_simultaneous_sector_and_hs6_iterative_cap_scaling_order_independent(tmp_path: Path) -> None:
    """Three 8% longs in NIFTY CHEMICALS (two sharing HS6 291735) converge to <=12% HS6 & <=20% sector."""
    forcing = AS_OF + timedelta(days=15)
    specs = {
        "CHEM1": {"sector_index": "NIFTY CHEMICALS", "turnover_cr": 30.0},
        "CHEM2": {"sector_index": "NIFTY CHEMICALS", "turnover_cr": 30.0},
        "CHEM3": {"sector_index": "NIFTY CHEMICALS", "turnover_cr": 30.0},
    }
    catalog = _build_market_spine(tmp_path / "store", specs)

    catalysts = [
        _cat_reg("C-1", "CHEM1", forcing, ["29173500"]),
        _cat_reg("C-2", "CHEM2", forcing, ["29173500"]),
        _cat_reg("C-3", "CHEM3", forcing, ["29053100"]),
    ]
    expectations = [
        _exp("E-1", "C-1", "CHEM1"),
        _exp("E-2", "C-2", "CHEM2"),
        _exp("E-3", "C-3", "CHEM3"),
    ]
    signals = [
        _sig("S-1", "C-1", "E-1", "CHEM1", TradeAction.HIGH_CONVICTION_LONG, 86.0),
        _sig("S-2", "C-2", "E-2", "CHEM2", TradeAction.HIGH_CONVICTION_LONG, 84.0),
        _sig("S-3", "C-3", "E-3", "CHEM3", TradeAction.HIGH_CONVICTION_LONG, 82.0),
    ]

    brief_fwd = DeskBriefAggregator().build_brief(
        signals=signals,
        catalysts=catalysts,
        expectations=expectations,
        catalog=catalog,
        store_dir=tmp_path / "store",
        as_of_date=AS_OF,
        now_utc=NOW,
    )
    brief_rev = DeskBriefAggregator().build_brief(
        signals=list(reversed(signals)),
        catalysts=list(reversed(catalysts)),
        expectations=list(reversed(expectations)),
        catalog=catalog,
        store_dir=tmp_path / "store",
        as_of_date=AS_OF,
        now_utc=NOW,
    )

    weights = {p.ticker: p.final_weight_pct for p in brief_fwd.long_book}
    weights_rev = {p.ticker: p.final_weight_pct for p in brief_rev.long_book}
    assert weights == pytest.approx(weights_rev, abs=1e-4)

    hs6_sum = weights["CHEM1"] + weights["CHEM2"]
    sector_sum = weights["CHEM1"] + weights["CHEM2"] + weights["CHEM3"]
    assert hs6_sum <= 12.0 + 1e-4
    assert sector_sum <= 20.0 + 1e-4
    assert brief_fwd.total_long_weight_pct == pytest.approx(sum(weights.values()), abs=1e-2)

    cap_types = {adj.cap_type for adj in brief_fwd.theme_cap_adjustments}
    assert cap_types == {"SECTOR", "HS6_THEME"}
    assert sector_sum == pytest.approx(18.67, abs=0.05)


def test_timing_multiplier_and_stale_data_penalty(tmp_path: Path) -> None:
    """Stale evidence deducts 15 pts + flags STALE_DATA; distant forcing date scales by 0.78x."""
    specs = {
        "STALECO": {"sector_index": "NIFTY CHEMICALS", "turnover_cr": 25.0},
        "DISTANT": {"sector_index": "NIFTY PHARMA", "turnover_cr": 25.0},
    }
    catalog = _build_market_spine(
        tmp_path / "store",
        specs,
        stale_datasets={"customs_import_flows"},
    )

    catalysts = [
        _cat_reg("C-STALE", "STALECO", AS_OF + timedelta(days=20), ["29173500"]),
        _cat_reg("C-DIST", "DISTANT", AS_OF + timedelta(days=120), ["29339900"]),
    ]
    expectations = [
        _exp("E-STALE", "C-STALE", "STALECO", alpha=1.5, dar_z=0.5, sector="NIFTY CHEMICALS"),
        _exp("E-DIST", "C-DIST", "DISTANT", alpha=1.5, dar_z=0.5, sector="NIFTY PHARMA"),
    ]
    signals = [
        _sig("S-STALE", "C-STALE", "E-STALE", "STALECO", TradeAction.HIGH_CONVICTION_LONG, 82.0),
        _sig("S-DIST", "C-DIST", "E-DIST", "DISTANT", TradeAction.HIGH_CONVICTION_LONG, 85.0, dataset_id="equity_master"),
    ]

    brief = DeskBriefAggregator().build_brief(
        signals=signals,
        catalysts=catalysts,
        expectations=expectations,
        catalog=catalog,
        store_dir=tmp_path / "store",
        as_of_date=AS_OF,
        now_utc=NOW,
    )

    longs = {p.ticker: p for p in brief.long_book}
    stale_plan = longs["STALECO"]
    assert "STALE_DATA" in stale_plan.portfolio_flags
    assert stale_plan.desk_priority_score == pytest.approx(67.0, abs=0.2)
    assert stale_plan.net_tier == DeskTier.TIER_2_STARTER_LONG

    dist_plan = longs["DISTANT"]
    assert dist_plan.desk_priority_score == pytest.approx(66.3, abs=0.2)
    assert dist_plan.net_tier == DeskTier.TIER_2_STARTER_LONG


def test_markdown_and_json_export_and_standalone_cli(tmp_path: Path) -> None:
    """Exporter emits 3 atomic files with all 6 sections & actionable Pillar 2 CLI commands."""
    forcing = AS_OF + timedelta(days=15)
    specs = {
        "LONGCHEM": {"sector_index": "NIFTY CHEMICALS", "turnover_cr": 30.0},
        "TRAPENG": {"sector_index": "NIFTY INDUSTRIALS", "turnover_cr": 20.0},
        "BLOCKEDCO": {"sector_index": "NIFTY AUTO", "turnover_cr": 15.0},
    }
    store_dir = tmp_path / "store"
    state_dir = tmp_path / "state"
    catalog = _build_market_spine(store_dir, specs)
    write_model_atomic(store_dir / "catalog.json", catalog)

    catalysts = [
        _cat_reg("C-L", "LONGCHEM", forcing, ["29173500"]),
        _cat_tender("C-T", "TRAPENG", forcing),
        _cat_capex("C-B", "BLOCKEDCO", forcing),
    ]
    expectations = [
        _exp("E-L", "C-L", "LONGCHEM", alpha=1.5, dar_z=2.0, verified=True, sector="NIFTY CHEMICALS"),
        _exp("E-T", "C-T", "TRAPENG", alpha=4.0, dar_z=1.1, verified=True, sector="NIFTY INDUSTRIALS"),
        _exp("E-B", "C-B", "BLOCKEDCO", alpha=0.5, dar_z=0.3, verified=False, sector="NIFTY AUTO"),
    ]
    signals = [
        _sig("S-L", "C-L", "E-L", "LONGCHEM", TradeAction.HIGH_CONVICTION_LONG, 84.0),
        _sig("S-T", "C-T", "E-T", "TRAPENG", TradeAction.AVOID_OR_SHORT_TRAP, 79.0),
        _sig("S-B", "C-B", "E-B", "BLOCKEDCO", TradeAction.HALTED_NEEDS_VERIFICATION, 0.0),
    ]

    write_model_list_atomic(state_dir / "catalysts" / "active.json", catalysts, CatalystEvent)
    write_model_list_atomic(state_dir / "expectations" / "active.json", expectations, MarketExpectation)
    write_model_list_atomic(state_dir / "contradictions" / "signals.json", signals, ContradictionSignal)

    out_dir = state_dir / "contradictions" / "briefs"
    rc = p3_main(
        [
            "brief",
            "--as-of",
            AS_OF.isoformat(),
            "--store-dir",
            str(store_dir),
            "--state-dir",
            str(state_dir),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    dated_md = out_dir / "DESK_EXECUTION_BRIEF_2026_11_26.md"
    latest_md = out_dir / "latest_brief.md"
    latest_json = out_dir / "latest_brief.json"
    assert dated_md.exists()
    assert latest_md.exists()
    assert latest_json.exists()

    md_text = latest_md.read_text(encoding="utf-8")
    for heading in (
        "## 1. Executive Desk Header & Data Freshness Audit",
        "## 2. Actionable Long Book",
        "## 3. High-Conviction Traps & Crowded Watchlist",
        "## 4. Conflict Vetoes & Theme Concentration Alerts",
        "## 5. Structured Trade Cards",
        "## 6. Blocked Queue — Pillar 2 Verification Actions",
    ):
        assert heading in md_text

    assert "python -m market_expectations review --ticker BLOCKEDCO" in md_text
    assert "LONGCHEM" in md_text
    assert "TRAPENG" in md_text

    loaded = read_model(latest_json, DeskExecutionBrief)
    assert loaded.as_of_date == AS_OF
    assert loaded.total_signals_ingested == 3
    assert len(loaded.long_book) == 1
    assert len(loaded.trap_book) == 1
    assert len(loaded.blocked_verification) == 1
