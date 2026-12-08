"""Tests for Brief-over-Brief Diff and Trade Journal / 5-Slice Attribution."""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest
from pydantic import ValidationError

from contracts import (
    CatalystType,
    DataCatalog,
    DatasetManifest,
    read_model,
    write_model_atomic,
)
from contradiction_engine.__main__ import main as p3_main
from contradiction_engine.desk_brief import (
    DeskExecutionBrief,
    DeskTier,
    DiffCategory,
    NettedTickerPlan,
    compute_brief_diff,
    export_desk_brief,
    find_prior_brief_json,
)
from contradiction_engine.journal import (
    ExitReason,
    JournalEntry,
    TradeDirection,
    TradeLedgerManager,
    TradeStatus,
)
from contradiction_engine.thresholds import load_desk_brief_rules
from doctor import CheckStatus, check_workspace_and_reviews

NOW = datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _plan(
    ticker: str,
    tier: DeskTier,
    weight_pct: float = 0.0,
    score: float = 70.0,
    forcing_date: date | None = date(2026, 12, 10),
    catalyst_types: list[CatalystType] | None = None,
    sector_index: str = "NIFTY 50",
    signal_id: str | None = None,
) -> NettedTickerPlan:
    return NettedTickerPlan(
        ticker=ticker,
        sector_index=sector_index,
        hs6_themes=["847989"],
        net_tier=tier,
        primary_signal_id=signal_id or f"SIG_{ticker}",
        supporting_signal_ids=[],
        catalyst_types=catalyst_types or [CatalystType.REGULATORY_QCO_ADD],
        primary_forcing_date=forcing_date,
        days_to_forcing=(forcing_date - date(2026, 11, 20)).days if forcing_date else None,
        alpha_15d_pct=4.5,
        dar_zscore=1.8,
        raw_conviction_score=score,
        desk_priority_score=score,
        pre_cap_weight_pct=weight_pct,
        final_weight_pct=weight_pct,
        median_20d_turnover_cr=25.0,
        realized_vol_20d_ann_pct=28.0,
        portfolio_flags=[],
        market_assumptions_summary=["Baseline assumption verified."],
        evidence_summaries=["Verified primary evidence."],
        invalidation_conditions=["Exit if primary thesis breaks."],
    )


def _brief(
    as_of: date,
    *,
    long_book: list[NettedTickerPlan] | None = None,
    trap_book: list[NettedTickerPlan] | None = None,
    crowded_watchlist: list[NettedTickerPlan] | None = None,
    conflict_vetoes: list[NettedTickerPlan] | None = None,
    blocked_verification: list[NettedTickerPlan] | None = None,
    no_action: list[NettedTickerPlan] | None = None,
) -> DeskExecutionBrief:
    lb = long_book or []
    tb = trap_book or []
    cw = crowded_watchlist or []
    cv = conflict_vetoes or []
    bv = blocked_verification or []
    na = no_action or []
    total_tickers = len({p.ticker for grp in (lb, tb, cw, cv, bv, na) for p in grp})
    return DeskExecutionBrief(
        generated_at_utc=NOW,
        as_of_date=as_of,
        total_signals_ingested=total_tickers,
        unique_tickers=total_tickers,
        total_long_weight_pct=round(sum(p.final_weight_pct for p in lb), 2),
        dataset_freshness=[],
        long_book=lb,
        trap_book=tb,
        crowded_watchlist=cw,
        conflict_vetoes=cv,
        blocked_verification=bv,
        no_action=na,
        theme_cap_adjustments=[],
    )


def _seed_market_store(store_dir: Path) -> Path:
    store_dir.mkdir(parents=True, exist_ok=True)
    bhav_path = store_dir / "nse_bhavcopy_delivery.parquet"
    idx_path = store_dir / "nse_index_eod.parquet"

    bhav_df = pl.DataFrame(
        {
            "ticker": [
                # ALPHACO: brief date close=100, dip=96, exit=120
                "ALPHACO",
                "ALPHACO",
                "ALPHACO",
                "ALPHACO",
                # TRAPCO: brief date close=200, drops to 160 by +30d
                "TRAPCO",
                "TRAPCO",
                # CROWDCO: brief date close=500, drops to 475 by +30d
                "CROWDCO",
                "CROWDCO",
            ],
            "trade_date": [
                date(2026, 11, 20),
                date(2026, 11, 25),
                date(2026, 12, 1),
                date(2026, 12, 20),
                date(2026, 11, 20),
                date(2026, 12, 20),
                date(2026, 11, 20),
                date(2026, 12, 20),
            ],
            "close_price": [100.0, 96.9, 115.0, 120.0, 200.0, 160.0, 500.0, 475.0],
        }
    )
    idx_df = pl.DataFrame(
        {
            "index_name": [
                "NIFTY 50",
                "NIFTY 50",
                "NIFTY 50",
                "NIFTY 50",
                "NIFTY INDUSTRIALS",
                "NIFTY INDUSTRIALS",
            ],
            "trade_date": [
                date(2026, 11, 20),
                date(2026, 11, 25),
                date(2026, 12, 20),
                date(2026, 12, 21),
                date(2026, 11, 21),
                date(2026, 12, 20),
            ],
            "close_value": [1000.0, 1010.0, 1050.0, 1000.0, 2000.0, 2100.0],
        }
    )
    bhav_df.write_parquet(bhav_path)
    idx_df.write_parquet(idx_path)

    catalog = DataCatalog(
        generated_at_utc=NOW,
        datasets={
            "nse_bhavcopy_delivery": DatasetManifest(
                dataset_id="nse_bhavcopy_delivery",
                source_name="NSE Bhavcopy & Delivery",
                file_format="parquet",
                relative_path="nse_bhavcopy_delivery.parquet",
                last_updated_utc=NOW,
                freshness_ttl_hours=24,
                row_count=bhav_df.height,
                sha256_checksum=_sha256(bhav_path),
            ),
            "nse_index_eod": DatasetManifest(
                dataset_id="nse_index_eod",
                source_name="NSE Index EOD",
                file_format="parquet",
                relative_path="nse_index_eod.parquet",
                last_updated_utc=NOW,
                freshness_ttl_hours=24,
                row_count=idx_df.height,
                sha256_checksum=_sha256(idx_path),
            ),
        },
    )
    cat_path = store_dir / "catalog.json"
    write_model_atomic(cat_path, catalog)
    return cat_path


def test_brief_diff_all_categories_threshold_and_ordering(tmp_path: Path) -> None:
    """All 6 DiffCategories, <1.0% delta ignore rule, severity sorting, and dated JSON discovery."""
    briefs_dir = tmp_path / "contradictions" / "briefs"
    d1 = date(2026, 11, 13)
    d2 = date(2026, 11, 20)

    prior = _brief(
        d1,
        long_book=[
            _plan("VETOME", DeskTier.TIER_1_CORE_LONG, weight_pct=7.0, score=80.0),
            _plan("NOISECHG", DeskTier.TIER_1_CORE_LONG, weight_pct=6.0, score=75.0),
            _plan("BIGCHG", DeskTier.TIER_2_STARTER_LONG, weight_pct=3.0, score=62.0),
            _plan("DROPPED", DeskTier.TIER_2_STARTER_LONG, weight_pct=3.5, score=60.0),
        ],
        blocked_verification=[
            _plan("UNBLOCKED", DeskTier.BLOCKED_VERIFICATION, weight_pct=0.0, score=50.0),
        ],
    )
    current = _brief(
        d2,
        long_book=[
            _plan("NEWLONG", DeskTier.TIER_1_CORE_LONG, weight_pct=6.5, score=84.0),
            _plan("NOISECHG", DeskTier.TIER_1_CORE_LONG, weight_pct=6.4, score=76.0),  # +0.4% < 1.0% threshold
            _plan("BIGCHG", DeskTier.TIER_1_CORE_LONG, weight_pct=6.0, score=79.0),
        ],
        trap_book=[
            _plan("VETOME", DeskTier.TRAP_AVOID_OR_SHORT, weight_pct=0.0, score=78.0),
            _plan("NEWTRAP", DeskTier.TRAP_AVOID_OR_SHORT, weight_pct=0.0, score=72.0),
        ],
        no_action=[
            _plan("DROPPED", DeskTier.NO_ACTION, weight_pct=0.0, score=45.0),
            _plan("UNBLOCKED", DeskTier.NO_ACTION, weight_pct=0.0, score=51.0),
        ],
    )

    export_desk_brief(prior, output_dir=briefs_dir)
    assert (briefs_dir / "DESK_EXECUTION_BRIEF_2026_11_13.json").is_file()
    found_prior = find_prior_brief_json(briefs_dir, d2)
    assert found_prior is not None and found_prior.name == "DESK_EXECUTION_BRIEF_2026_11_13.json"

    diff = compute_brief_diff(current, prior, weight_delta_threshold=1.0)
    categories_seen = {item.category for item in diff.items}
    assert categories_seen == {
        DiffCategory.TRAP_OR_VETO_DOWNGRADE,
        DiffCategory.NEW_LONG_ENTRY,
        DiffCategory.TIER_OR_WEIGHT_CHANGE,
        DiffCategory.LONG_EXIT_OR_DROPPED,
        DiffCategory.NEW_TRAP_DETECTED,
        DiffCategory.BLOCK_RESOLVED,
    }
    assert all(item.ticker != "NOISECHG" for item in diff.items)
    # Severity order: TRAP_OR_VETO_DOWNGRADE must precede NEW_LONG_ENTRY, BLOCK_RESOLVED last
    assert diff.items[0].category == DiffCategory.TRAP_OR_VETO_DOWNGRADE
    assert diff.items[0].ticker == "VETOME"
    assert diff.items[-1].category == DiffCategory.BLOCK_RESOLVED
    assert diff.items[-1].ticker == "UNBLOCKED"

    # Exporting current brief auto-embeds Diff section into latest_brief.md
    _, latest_md, _ = export_desk_brief(current, output_dir=briefs_dir)
    md_text = latest_md.read_text(encoding="utf-8")
    assert "## Brief-over-Brief Changes — Changes Since 2026-11-13" in md_text
    assert "`TRAP_OR_VETO_DOWNGRADE`" in md_text
    assert "NOISECHG" not in md_text.split("## Brief-over-Brief Changes")[1].split("## 2. Actionable Long Book")[0]


def test_open_position_time_stop_boundary_and_veto_callout_in_brief(tmp_path: Path) -> None:
    """+15d does not fire TIME_STOP_BREACH; +16d fires; trap veto injects warning banner."""
    state_dir = tmp_path / "state"
    briefs_dir = state_dir / "contradictions" / "briefs"
    ledger_path = state_dir / "contradictions" / "journal" / "trade_ledger.json"
    store_dir = tmp_path / "store"
    cat_path = _seed_market_store(store_dir)

    forcing_dt = date(2026, 11, 5)
    b0 = _brief(
        date(2026, 11, 1),
        long_book=[
            _plan("ALPHACO", DeskTier.TIER_1_CORE_LONG, weight_pct=6.0, forcing_date=forcing_dt),
            _plan("VETOME", DeskTier.TIER_1_CORE_LONG, weight_pct=5.0, forcing_date=date(2026, 12, 1)),
        ],
    )
    export_desk_brief(b0, output_dir=briefs_dir, catalog_path=cat_path)

    mgr = TradeLedgerManager(ledger_path=ledger_path, briefs_dir=briefs_dir)
    mgr.log_trade("ALPHACO", actual_entry_price=100.0, actual_entry_date=date(2026, 11, 1), catalog_path=cat_path)
    mgr.log_trade("VETOME", actual_entry_price=200.0, actual_entry_date=date(2026, 11, 1), catalog_path=cat_path)

    # Exactly +15 days past forcing -> NO TIME_STOP_BREACH
    snaps_15 = mgr.evaluate_entries(as_of_date=date(2026, 11, 20), current_brief=b0, catalog_path=cat_path)
    alpha_15 = next(s for s in snaps_15 if s.ticker == "ALPHACO")
    assert alpha_15.days_past_forcing == 15
    assert "TIME_STOP_BREACH" not in alpha_15.active_alerts

    # +16 days past forcing AND VETOME moved to trap_book -> both alerts surface in latest_brief.md
    b1 = _brief(
        date(2026, 11, 21),
        long_book=[_plan("ALPHACO", DeskTier.TIER_1_CORE_LONG, weight_pct=6.0, forcing_date=forcing_dt)],
        trap_book=[_plan("VETOME", DeskTier.TRAP_AVOID_OR_SHORT, weight_pct=0.0, forcing_date=date(2026, 12, 1))],
    )
    _, latest_md, _ = export_desk_brief(
        b1,
        output_dir=briefs_dir,
        ledger_path=ledger_path,
        catalog_path=cat_path,
    )
    md_text = latest_md.read_text(encoding="utf-8")
    assert "> [!WARNING] Open Journal Position Alerts" in md_text
    assert "[OPEN POSITION TIME-STOP]" in md_text
    assert "ALPHACO" in md_text
    assert "[OPEN POSITION VETO ALERT]" in md_text
    assert "VETOME" in md_text
    # Preserve original 6 numbered headings
    for heading in (
        "## 1. Executive Desk Header & Data Freshness Audit",
        "## 2. Actionable Long Book",
        "## 3. High-Conviction Traps & Crowded Watchlist",
        "## 4. Conflict Vetoes & Theme Concentration Alerts",
        "## 5. Structured Trade Cards",
        "## 6. Blocked Queue — Pillar 2 Verification Actions",
    ):
        assert heading in md_text


def test_polars_mtm_slippage_excess_alpha_mfe_mae(tmp_path: Path) -> None:
    """Verify exact entry slippage, benchmark excess alpha, MFE, MAE, and CLI log/close/status."""
    store_dir = tmp_path / "store"
    state_dir = tmp_path / "state"
    briefs_dir = state_dir / "contradictions" / "briefs"
    cat_path = _seed_market_store(store_dir)

    b_init = _brief(
        date(2026, 11, 20),
        long_book=[
            _plan(
                "ALPHACO",
                DeskTier.TIER_1_CORE_LONG,
                weight_pct=6.0,
                forcing_date=date(2026, 12, 15),
                catalyst_types=[CatalystType.CAPEX_COMMISSIONING],
                sector_index="NIFTY INDUSTRIALS",
            )
        ],
    )
    export_desk_brief(b_init, output_dir=briefs_dir, catalog_path=cat_path)

    # CLI log on 2026-11-21 @ 102.0 vs brief close 100.0 -> +2.0% slippage
    rc = p3_main(
        [
            "journal",
            "log",
            "--ticker",
            "ALPHACO",
            "--price",
            "102.0",
            "--date",
            "2026-11-21",
            "--weight",
            "5.5",
            "--store-dir",
            str(store_dir),
            "--state-dir",
            str(state_dir),
        ]
    )
    assert rc == 0

    mgr = TradeLedgerManager(
        ledger_path=state_dir / "contradictions" / "journal" / "trade_ledger.json",
        briefs_dir=briefs_dir,
    )
    open_snap = mgr.evaluate_entries(as_of_date=date(2026, 12, 1), current_brief=b_init, catalog_path=cat_path)[0]
    assert open_snap.entry_slippage_pct == pytest.approx(2.0, rel=1e-4)
    # Closed via CLI on 2026-12-20 @ 120.0; dip close on path=96.9 (-5.0% vs 102.0)
    rc_close = p3_main(
        [
            "journal",
            "close",
            "ALPHACO",
            "--price",
            "120.0",
            "--reason",
            "TARGET_HIT",
            "--date",
            "2026-12-20",
            "--store-dir",
            str(store_dir),
            "--state-dir",
            str(state_dir),
        ]
    )
    assert rc_close == 0

    closed_snap = mgr.evaluate_entries(as_of_date=date(2026, 12, 20), current_brief=b_init, catalog_path=cat_path)[0]
    expected_raw = ((120.0 / 102.0) - 1.0) * 100.0  # +17.6471%
    expected_bench = ((2100.0 / 2000.0) - 1.0) * 100.0  # +5.0%
    expected_mae = ((96.9 / 102.0) - 1.0) * 100.0  # -5.0%
    assert closed_snap.raw_return_pct == pytest.approx(expected_raw, abs=1e-3)
    assert closed_snap.benchmark_return_pct == pytest.approx(expected_bench, abs=1e-3)
    assert closed_snap.excess_alpha_pct == pytest.approx(expected_raw - expected_bench, abs=1e-3)
    assert closed_snap.mfe_pct == pytest.approx(expected_raw, abs=1e-3)
    assert closed_snap.mae_pct == pytest.approx(expected_mae, abs=1e-3)
    assert p3_main(["journal", "status", "--as-of", "2026-12-20", "--store-dir", str(store_dir), "--state-dir", str(state_dir)]) == 0


def test_shadow_trap_opt_in_idempotency_and_attribution_separation(tmp_path: Path) -> None:
    """Shadow trap tracking is strictly opt-in, idempotent, 0%-weight enforced, and partitioned in attribution."""
    store_dir = tmp_path / "store"
    state_dir = tmp_path / "state"
    briefs_dir = state_dir / "contradictions" / "briefs"
    ledger_path = state_dir / "contradictions" / "journal" / "trade_ledger.json"
    cat_path = _seed_market_store(store_dir)

    b = _brief(
        date(2026, 11, 20),
        long_book=[_plan("ALPHACO", DeskTier.TIER_1_CORE_LONG, weight_pct=6.0, catalyst_types=[CatalystType.REGULATORY_QCO_ADD])],
        trap_book=[_plan("TRAPCO", DeskTier.TRAP_AVOID_OR_SHORT, weight_pct=0.0, catalyst_types=[CatalystType.GOVT_TENDER_AWARD])],
        crowded_watchlist=[_plan("CROWDCO", DeskTier.CROWDED_WATCHLIST, weight_pct=0.0, catalyst_types=[CatalystType.EARNINGS_PRINT])],
    )
    export_desk_brief(b, output_dir=briefs_dir, ledger_path=ledger_path, catalog_path=cat_path)
    # Opt-in guarantee: exporting brief NEVER creates trade_ledger.json
    assert not ledger_path.exists()

    # Pydantic model rejects non-zero weight on shadow direction
    with pytest.raises(ValidationError):
        JournalEntry(
            trade_id="SHD_BAD_20261120",
            ticker="TRAPCO",
            direction=TradeDirection.SHADOW_AVOID_TRAP,
            is_shadow=True,
            primary_signal_id="SIG_TRAPCO",
            catalyst_types=[CatalystType.GOVT_TENDER_AWARD],
            entry_brief_date=date(2026, 11, 20),
            entry_desk_score=70.0,
            entry_tier="TRAP_AVOID_OR_SHORT",
            suggested_weight_pct=0.0,
            actual_entry_date=date(2026, 11, 20),
            actual_entry_price=200.0,
            actual_weight_pct=2.0,
        )

    mgr = TradeLedgerManager(ledger_path=ledger_path, briefs_dir=briefs_dir, rules=load_desk_brief_rules())
    with pytest.raises(ValueError, match="trap_book"):
        mgr.log_trade("TRAPCO", actual_entry_price=200.0, catalog_path=cat_path)

    # First opt-in snapshot creates 2 entries (TRAPCO + CROWDCO); second call creates 0
    created_first = mgr.snapshot_traps_from_brief(as_of_date=date(2026, 11, 20), catalog_path=cat_path)
    assert len(created_first) == 2
    assert all(e.is_shadow and e.actual_weight_pct == 0.0 for e in created_first)
    created_second = mgr.snapshot_traps_from_brief(as_of_date=date(2026, 11, 20), catalog_path=cat_path)
    assert created_second == []

    # Log 1 live long trade and close at profit
    mgr.log_trade("ALPHACO", actual_entry_price=100.0, actual_entry_date=date(2026, 11, 20), actual_weight_pct=6.0, catalog_path=cat_path)
    mgr.close_trade("ALPHACO", actual_exit_price=120.0, exit_reason=ExitReason.TARGET_HIT, actual_exit_date=date(2026, 12, 20))

    # Evaluate attribution at +31 days (>= 30d shadow_trap_eval_horizon_days)
    rep = mgr.build_attribution_report(as_of_date=date(2026, 12, 21), current_brief=b, catalog_path=cat_path)
    assert rep.open_live_count == 0
    assert rep.closed_live_count == 1
    assert rep.shadow_count == 2

    all_live = next(r for r in rep.live_by_slice if r.catalyst_type == "ALL_SLICES")
    assert all_live.total_trades == 1
    assert all_live.hit_rate_pct == pytest.approx(100.0)

    all_shadow = next(r for r in rep.shadow_by_slice if r.catalyst_type == "ALL_SLICES")
    assert all_shadow.shadow_calls == 2
    assert all_shadow.evaluated_calls == 2
    assert all_shadow.trap_accuracy_pct == pytest.approx(100.0)
    # TRAPCO -20% vs NIFTY +5% -> +25% avoided drawdown; CROWDCO -5% vs NIFTY +5% -> +10%; avg = +17.5%
    assert all_shadow.avg_avoided_drawdown_alpha_pct == pytest.approx(17.5, rel=1e-3)

    assert p3_main(["journal", "report", "--as-of", "2026-12-21", "--export", "--store-dir", str(store_dir), "--state-dir", str(state_dir)]) == 0
    assert (state_dir / "contradictions" / "journal" / "JOURNAL_ATTRIBUTION_2026_12_21.md").is_file()


def test_doctor_zero_coupled_ledger_validation_and_overdue_warn(tmp_path: Path) -> None:
    """Root doctor.py validates trade_ledger.json without Pillar 3 imports and flags >15d overdue trades."""
    state_dir = tmp_path / "state"
    (state_dir / "catalysts").mkdir(parents=True)
    (state_dir / "expectations" / "review_cards").mkdir(parents=True)
    (state_dir / "contradictions" / "journal").mkdir(parents=True)
    (state_dir / "catalysts" / "active.json").write_text("[]", encoding="utf-8")
    (state_dir / "expectations" / "active.json").write_text("[]", encoding="utf-8")
    (state_dir / "contradictions" / "signals.json").write_text("[]", encoding="utf-8")

    ledger_path = state_dir / "contradictions" / "journal" / "trade_ledger.json"

    # 1. Corrupt ledger JSON -> FAIL
    ledger_path.write_text("{broken json", encoding="utf-8")
    res_bad, _, _, _ = check_workspace_and_reviews(state_dir=state_dir)
    assert res_bad.status == CheckStatus.FAIL
    assert any("trade_ledger.json" in f.message for f in res_bad.findings)

    # 2. Missing required key 'ticker' -> FAIL
    ledger_path.write_text(json.dumps([{"trade_id": "TRD_X", "status": "OPEN"}]), encoding="utf-8")
    res_missing, _, _, _ = check_workspace_and_reviews(state_dir=state_dir)
    assert res_missing.status == CheckStatus.FAIL

    # 3. Overdue live OPEN trade (>15d past primary_forcing_date) -> WARN + exact remediation; shadow ignored
    overdue_forcing = (date.today() - timedelta(days=16)).isoformat()
    ledger_path.write_text(
        json.dumps(
            [
                {
                    "trade_id": "TRD_OVERDUE_20261101",
                    "ticker": "OVERDUECO",
                    "status": "OPEN",
                    "is_shadow": False,
                    "primary_forcing_date": overdue_forcing,
                },
                {
                    "trade_id": "SHD_TRAP_20261101",
                    "ticker": "SHADOWCO",
                    "status": "OPEN",
                    "is_shadow": True,
                    "primary_forcing_date": overdue_forcing,
                },
            ]
        ),
        encoding="utf-8",
    )
    res_warn, _, _, _ = check_workspace_and_reviews(state_dir=state_dir)
    assert res_warn.status == CheckStatus.WARN
    warn_msgs = [f for f in res_warn.findings if "15-day post-forcing time-stop" in f.message]
    assert len(warn_msgs) == 1
    assert "OVERDUECO" in warn_msgs[0].message
    assert "SHADOWCO" not in warn_msgs[0].message
    assert warn_msgs[0].remediation == "python -m contradiction_engine journal status"
