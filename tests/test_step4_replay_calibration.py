"""Deterministic tests for Step 4: Bi-Temporal PIT Replay, Case Compiler & OAT Sensitivity Sweep."""

from __future__ import annotations

import shutil
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest
import yaml

from contracts import (
    CatalystEvent,
    CatalystType,
    DateConfidence,
    RegulatoryPayload,
    TradeAction,
    read_model_list,
    write_model_list_atomic,
)
from contradiction_engine.evaluators.regulatory import (
    PRICED_IN_THRESHOLD_BREACH_FLAG,
    RegulatoryContradictionEvaluator,
)
from contradiction_engine.replay import (
    DatedCatalystSnapshot,
    PointInTimeCaseStore,
    ReplayRunner,
    compile_case_from_raw_csvs,
    export_markdown_report,
    seed_calibrated_replay_cases,
)
from contradiction_engine.thresholds import RegulatoryThresholds, load_regulatory_thresholds


def test_strict_anti_leakage_invariance(tmp_path: Path) -> None:
    """Injecting future/unlagged customs surges & future DEFERRED catalyst must NOT alter eval_date signal."""
    cases_orig = tmp_path / "orig"
    seed_calibrated_replay_cases(cases_orig)
    steel_orig = cases_orig / "steel_qco_deferment_2025_2026"

    # Modify spec to evaluate strictly at 2026-06-10
    spec_path = steel_orig / "case_spec.yaml"
    spec_data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec_data["eval_dates"] = ["2026-06-10"]
    spec_path.write_text(yaml.safe_dump(spec_data, sort_keys=False), encoding="utf-8")

    runner = ReplayRunner()
    pts_orig = runner.run_cases([steel_orig])
    assert len(pts_orig) == 1
    sig_orig = pts_orig[0].signal
    assert sig_orig.recommended_action == TradeAction.HIGH_CONVICTION_LONG

    # Clone into poisoned dir and inject lagged + future customs surges & future DEFERRED snapshot
    steel_poison = tmp_path / "poison"
    shutil.copytree(steel_orig, steel_poison)

    # 1. Inject massive customs surge inside 45d DGCIS lag (2026-05-01 + 45d = 2026-06-15 > 2026-06-10)
    #    and inside 10d BoE lag (2026-06-05 + 10d = 2026-06-15 > 2026-06-10)
    cust_path = steel_poison / "store" / "customs_import_flows.parquet"
    cust_df = pl.read_parquet(cust_path)
    poison_rows = pl.DataFrame(
        [
            {
                "granularity": "MONTHLY_DGCIS",
                "period_date": date(2026, 5, 1),
                "hs_code": "72193390",
                "raw_hs_code": "72193390",
                "country_of_origin": "CHINA PR",
                "port_of_destination": None,
                "importer_iec": None,
                "quantity": 99999.0,
                "unit": "MTS",
                "assessable_value_usd": 99999000.0,
                "unit_cif_usd": 1000.0,
                "source_tier": "POISON_LAG",
            },
            {
                "granularity": "DAILY_BOE",
                "period_date": date(2026, 6, 5),
                "hs_code": "72193390",
                "raw_hs_code": "72193390",
                "country_of_origin": "CHINA PR",
                "port_of_destination": None,
                "importer_iec": None,
                "quantity": 99999.0,
                "unit": "MTS",
                "assessable_value_usd": 99999000.0,
                "unit_cif_usd": 1000.0,
                "source_tier": "POISON_BOE_LAG",
            },
        ],
        schema=cust_df.schema,
    )
    pl.concat([cust_df, poison_rows], how="vertical").write_parquet(cust_path)

    # 2. Inject future DEFERRED catalyst snapshot on 2026-06-11 (> 2026-06-10)
    cat_tl_path = steel_poison / "catalysts_timeline.json"
    snaps = read_model_list(cat_tl_path, DatedCatalystSnapshot)
    snaps.append(
        DatedCatalystSnapshot(
            as_of_date=date(2026, 6, 11),
            event=CatalystEvent(
                catalyst_id="CAT-STEEL-FUTURE-DEFER",
                ticker="JINDALSTEL",
                exchange="NSE",
                isin="INE749A01030",
                catalyst_type=CatalystType.REGULATORY_QCO_ADD,
                forcing_date=date(2027, 3, 31),
                date_confidence=DateConfidence.REGULATORY_GAZETTE,
                title="Future Deferment",
                source_dataset_id="bis_qco_registry",
                source_url="https://www.bis.gov.in/",
                payload=RegulatoryPayload(
                    authority="BIS",
                    measure_type="QCO",
                    hs_codes=["72193390"],
                    enforcement_date=date(2027, 3, 31),
                    regulatory_stage="QCO_DEFERRED",
                    measure_status="DEFERRED",
                    revenue_exposure_pct=65.0,
                    target_countries=["CHINA PR"],
                ),
            ),
        )
    )
    write_model_list_atomic(cat_tl_path, snaps, DatedCatalystSnapshot)

    pts_poison = runner.run_cases([steel_poison])
    assert len(pts_poison) == 1
    sig_poison = pts_poison[0].signal
    assert sig_poison == sig_orig


def test_forward_outcome_t_plus_1_entry_and_mfe_mae_math(tmp_path: Path) -> None:
    """Verify forward grading enters on t_eval + 1 (ignoring t_eval jump) and exact MFE/MAE math."""
    cases_dir = tmp_path / "cases"
    seed_calibrated_replay_cases(cases_dir)
    case_dir = cases_dir / "steel_qco_deferment_2025_2026"

    # Build controlled price/index series around eval_date = 2026-01-05
    eval_date = date(2026, 1, 5)
    trading_days: list[date] = []
    cur = date(2026, 1, 1)
    while len(trading_days) < 40:
        if cur.weekday() < 5:
            trading_days.append(cur)
        cur += timedelta(days=1)

    # Bar on eval_date (2026-01-05) jumps to 999.0 (MUST be ignored!)
    # t_entry = 2026-01-06 -> P_entry = 100.0, I_entry = 1000.0
    # Bar 5 after entry -> P = 90.0 (MAE = -10.0%)
    # Bar 10 after entry -> P = 125.0 (MFE = +25.0%)
    # Bar 15 after entry -> P = 110.0 (+10%), I = 1020.0 (+2%) -> alpha_15d = +8.0%
    # Bar 30 after entry -> P = 120.0 (+20%), I = 1050.0 (+5%) -> alpha_30d = +15.0%
    bhav_rows = []
    idx_rows = []
    entry_idx = trading_days.index(date(2026, 1, 6))
    for i, td in enumerate(trading_days):
        px = 100.0
        bx = 1000.0
        if td == eval_date:
            px = 999.0  # Same-day eval spike must NOT contaminate entry price
        elif i >= entry_idx:
            offset = i - entry_idx
            if offset == 0:
                px, bx = 100.0, 1000.0
            elif offset == 5:
                px, bx = 90.0, 1000.0
            elif offset == 10:
                px, bx = 125.0, 1010.0
            elif offset == 15:
                px, bx = 110.0, 1020.0
            elif offset == 30:
                px, bx = 120.0, 1050.0
            else:
                px, bx = 105.0, 1010.0
        bhav_rows.append(
            {
                "trade_date": td,
                "ticker": "JINDALSTEL",
                "series": "EQ",
                "open_price": px,
                "high_price": px,
                "low_price": px,
                "close_price": px,
                "prev_close": px,
                "total_traded_qty": 1000,
                "turnover_lacs": 10.0,
                "delivery_qty": 500,
                "delivery_pct": 50.0,
            }
        )
        idx_rows.append({"trade_date": td, "index_name": "NIFTY METAL", "close_value": bx, "pct_change": 0.0})

    pl.DataFrame(bhav_rows).write_parquet(case_dir / "store" / "nse_bhavcopy_delivery.parquet")
    pl.DataFrame(idx_rows).write_parquet(case_dir / "store" / "nse_index_eod.parquet")

    store = PointInTimeCaseStore(case_dir)
    out = store.compute_forward_outcome("JINDALSTEL", "NIFTY METAL", eval_date)
    assert out.entry_date == date(2026, 1, 6)
    assert out.entry_price == 100.0
    assert out.alpha_fwd_15d_pct == pytest.approx(8.0, abs=1e-4)
    assert out.alpha_fwd_30d_pct == pytest.approx(15.0, abs=1e-4)
    assert out.mfe_30d_pct == pytest.approx(25.0, abs=1e-4)
    assert out.mae_30d_pct == pytest.approx(-10.0, abs=1e-4)
    assert out.alpha_fwd_60d_pct is None  # Fewer than 60 post-entry bars


def test_externalized_threshold_config_injection(tmp_path: Path) -> None:
    default_cfg = load_regulatory_thresholds()
    assert default_cfg.priced_in_alpha_pct == 7.0

    cases_dir = tmp_path / "cases"
    seed_calibrated_replay_cases(cases_dir)
    boro_dir = cases_dir / "bororenew_solar_glass_2024_2026"
    store = PointInTimeCaseStore(boro_dir)

    # At 2026-07-20, BORORENEW has alpha_15d = 1.4% (HIGH_CONVICTION_LONG at default 7.0% cap)
    eval_dt = date(2026, 7, 20)
    cat = store.get_pit_catalyst(eval_dt)
    exp = store.get_pit_expectation(eval_dt)
    pit_cust = store.get_pit_customs(eval_dt)
    now_utc = datetime(2026, 7, 20, 18, 0, tzinfo=timezone.utc)

    ev_default = RegulatoryContradictionEvaluator(allow_stale=True)
    out_default = ev_default.evaluate_pit(cat, exp, pit_cust, store.get_customs_as_of_utc(), now_utc)
    assert out_default.recommended_action_override == TradeAction.HIGH_CONVICTION_LONG

    # Inject tighter cap priced_in_alpha_pct = 1.0 -> flips to AVOID_PRICED_IN without violating contract
    tight_cfg = RegulatoryThresholds(priced_in_alpha_pct=1.0)
    ev_tight = RegulatoryContradictionEvaluator(allow_stale=True, thresholds=tight_cfg)
    out_tight = ev_tight.evaluate_pit(cat, exp, pit_cust, store.get_customs_as_of_utc(), now_utc)
    assert out_tight.recommended_action_override == TradeAction.AVOID_PRICED_IN
    assert PRICED_IN_THRESHOLD_BREACH_FLAG in out_tight.risk_flags


def test_real_csv_case_compiler_roundtrip(tmp_path: Path) -> None:
    case_dir = tmp_path / "custom_real_case"
    (case_dir / "raw_inputs" / "bhavcopy").mkdir(parents=True)
    (case_dir / "raw_inputs" / "index").mkdir(parents=True)
    (case_dir / "raw_inputs" / "customs").mkdir(parents=True)

    (case_dir / "case_spec.yaml").write_text(
        yaml.safe_dump(
            {
                "slug": "custom_real_case",
                "title": "Real CSV Compilation Test",
                "ticker": "FINPIPE",
                "benchmark_index": "NIFTY 50",
                "hs_codes": ["39041090"],
                "eval_dates": ["2026-05-15"],
                "data_provenance": "REAL_HISTORICAL_CSV",
            }
        ),
        encoding="utf-8",
    )
    (case_dir / "raw_inputs" / "bhavcopy" / "bhav.csv").write_text(
        "SYMBOL,SERIES,DATE1,PREV_CLOSE,OPEN_PRICE,HIGH_PRICE,LOW_PRICE,CLOSE_PRICE,TTL_TRD_QNTY,TURNOVER_LACS,DELIV_QTY,DELIV_PER\n"
        "FINPIPE,EQ,15-May-2026,250,250,255,248,252,10000,25.2,6000,60.0\n"
        "FINPIPE,EQ,18-May-2026,252,252,260,251,258,12000,30.9,7000,58.3\n",
        encoding="utf-8",
    )
    (case_dir / "raw_inputs" / "index" / "idx.csv").write_text(
        "Index Name,Index Date,Closing Index Value,Change(%)\n"
        "Nifty 50,15-05-2026,24000.0,0.2\n"
        "Nifty 50,18-05-2026,24120.0,0.5\n",
        encoding="utf-8",
    )
    (case_dir / "raw_inputs" / "customs" / "dgcis.csv").write_text(
        "granularity,period_date,hs_code,country_of_origin,quantity,unit,assessable_value_usd\n"
        "MONTHLY_DGCIS,2026-02-01,39041090,CHINA PR,100000,KGS,95000\n",
        encoding="utf-8",
    )

    # Minimal timelines so PointInTimeCaseStore can load
    seed_src = tmp_path / "seed_src"
    seed_calibrated_replay_cases(seed_src)
    shutil.copy(seed_src / "pvc_qco_add_2024_2026" / "catalysts_timeline.json", case_dir / "catalysts_timeline.json")
    shutil.copy(seed_src / "pvc_qco_add_2024_2026" / "expectations_timeline.json", case_dir / "expectations_timeline.json")

    catalog = compile_case_from_raw_csvs(case_dir)
    assert catalog.datasets["nse_bhavcopy_delivery"].row_count == 2
    assert catalog.datasets["nse_index_eod"].row_count == 2
    assert catalog.datasets["customs_import_flows"].row_count == 1

    store = PointInTimeCaseStore(case_dir)
    cust = store.get_pit_customs(date(2026, 5, 15))
    assert cust.height == 1
    assert cust["unit"][0] == "MTS"
    assert cust["quantity"][0] == pytest.approx(100.0)


def test_four_calibrated_cases_replay_and_oat_fragility_trigger(tmp_path: Path) -> None:
    cases_dir = tmp_path / "replay_cases"
    reports_dir = tmp_path / "replay_reports"
    case_dirs = seed_calibrated_replay_cases(cases_dir)
    assert len(case_dirs) == 12

    runner = ReplayRunner()
    report = runner.build_calibration_report(case_dirs, sweep=True)

    # 4 Regulatory (10 pts) + 2 Capex (4 pts) + 2 Tender (4 pts) + 2 Lockin (4 pts) + 2 Earnings (5 pts) = 27 eval points
    assert len(report.eval_points) == 27
    assert len(report.sensitivity_rows) == 50  # (5 Regulatory + 5 Capex + 5 Tender + 5 Lockin + 5 Earnings) x (-20%, +20%)

    by_key = {(pt.case_slug, pt.eval_date): pt for pt in report.eval_points}
    # Verify lifecycle transitions across all 4 cases
    assert by_key[("bororenew_solar_glass_2024_2026", date(2025, 1, 10))].signal.recommended_action == TradeAction.AVOID_OR_SHORT_TRAP
    assert by_key[("bororenew_solar_glass_2024_2026", date(2025, 8, 20))].signal.recommended_action == TradeAction.AVOID_OR_SHORT_TRAP
    assert by_key[("bororenew_solar_glass_2024_2026", date(2026, 7, 20))].signal.recommended_action == TradeAction.HIGH_CONVICTION_LONG
    assert by_key[("bororenew_solar_glass_2024_2026", date(2026, 8, 18))].signal.recommended_action == TradeAction.AVOID_PRICED_IN

    assert by_key[("pvc_qco_add_2024_2026", date(2024, 12, 10))].signal.recommended_action == TradeAction.AVOID_OR_SHORT_TRAP
    assert by_key[("pvc_qco_add_2024_2026", date(2025, 7, 10))].signal.recommended_action == TradeAction.AVOID_OR_SHORT_TRAP

    assert by_key[("steel_qco_deferment_2025_2026", date(2026, 6, 10))].signal.recommended_action == TradeAction.HIGH_CONVICTION_LONG
    assert by_key[("steel_qco_deferment_2025_2026", date(2026, 6, 24))].signal.recommended_action == TradeAction.AVOID_OR_SHORT_TRAP

    assert by_key[("chem_absorption_sunset_2025_2026", date(2025, 10, 15))].signal.recommended_action == TradeAction.AVOID_OR_SHORT_TRAP
    assert by_key[("chem_absorption_sunset_2025_2026", date(2026, 4, 15))].signal.recommended_action == TradeAction.HIGH_CONVICTION_LONG

    # Export Markdown report cleanly
    md_path = export_markdown_report(report, reports_dir)
    assert md_path.exists()
    assert "bororenew_solar_glass_2024_2026" in md_path.read_text(encoding="utf-8")

    # Verify is_fragile triggers when a cliff-edge case flips > 25% of verdicts on +20% stockpile threshold
    cliff_dir = tmp_path / "cliff_case"
    shutil.copytree(cases_dir / "pvc_qco_add_2024_2026", cliff_dir)
    # Keep only the 2024-12-10 frontload eval_date and set pre-surge M_stockpile right on cliff = 2.15 months
    # (Baseline threshold 2.0 -> TRAP; +20% threshold 2.4 -> NO_TRADE since Z_frontload also < 2.0? Wait: set MAD wide enough so Z_frontload < 2.0 and M_stockpile = 2.15!)
    spec_d = yaml.safe_load((cliff_dir / "case_spec.yaml").read_text(encoding="utf-8"))
    spec_d["slug"] = "cliff_case"
    spec_d["eval_dates"] = ["2024-12-10"]
    (cliff_dir / "case_spec.yaml").write_text(yaml.safe_dump(spec_d, sort_keys=False), encoding="utf-8")

    # Baseline 12m oscillating widely [100, 500, 900] -> mean=500, med=500, mad=400;
    # Pre-surge 2 months at 1050 -> Z_frontload = 0.6745*(1050-500)/400 = 0.93 (< 2.0!),
    # while M_stockpile = (550 + 550)/500 = 2.20 (>= 2.0 at baseline, < 2.4 at +20%!)
    cliff_rows = []
    y, m = 2023, 9
    for i in range(12):
        q = [100.0, 500.0, 900.0][i % 3]
        cliff_rows.append(
            {
                "granularity": "MONTHLY_DGCIS",
                "period_date": date(y, m, 1),
                "hs_code": "39041020",
                "raw_hs_code": "39041020",
                "country_of_origin": "CHINA PR",
                "port_of_destination": None,
                "importer_iec": None,
                "quantity": q,
                "unit": "MTS",
                "assessable_value_usd": q * 800.0,
                "unit_cif_usd": 800.0,
                "source_tier": "CLIFF",
            }
        )
        m += 1
        if m > 12:
            m = 1
            y += 1
    for dt in (date(2024, 9, 1), date(2024, 10, 1)):
        cliff_rows.append(
            {
                "granularity": "MONTHLY_DGCIS",
                "period_date": dt,
                "hs_code": "39041020",
                "raw_hs_code": "39041020",
                "country_of_origin": "CHINA PR",
                "port_of_destination": None,
                "importer_iec": None,
                "quantity": 1050.0,
                "unit": "MTS",
                "assessable_value_usd": 1050.0 * 800.0,
                "unit_cif_usd": 800.0,
                "source_tier": "CLIFF",
            }
        )
    pl.DataFrame(cliff_rows).with_columns(
        pl.col("period_date").cast(pl.Date),
        pl.col("quantity").cast(pl.Float64),
        pl.col("assessable_value_usd").cast(pl.Float64),
        pl.col("unit_cif_usd").cast(pl.Float64),
    ).write_parquet(cliff_dir / "store" / "customs_import_flows.parquet")

    cliff_report = runner.build_calibration_report([cliff_dir], sweep=True)
    assert "stockpile_months_threshold" in cliff_report.fragile_parameters
    stockpile_plus20 = [
        r for r in cliff_report.sensitivity_rows
        if r.parameter_name == "stockpile_months_threshold" and r.perturbation_label == "+20%"
    ][0]
    assert stockpile_plus20.flip_rate_pct == 100.0
    assert stockpile_plus20.is_fragile is True
