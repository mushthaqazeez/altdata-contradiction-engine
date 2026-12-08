"""Deterministic tests for Vertical Slice #2: Capex Commissioning & CWIP-to-Revenue Engine."""

from __future__ import annotations

import json
import shutil
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest
import yaml

from catalyst_registry.ingestors.capex import CapexCommissioningIngestor
from contracts import (
    DATA_LAKE_CONFIG_DIR,
    PRICED_IN_RISK_FLAG,
    AssumptionClaim,
    CapexPayload,
    CatalystEvent,
    CatalystType,
    ContradictionDirection,
    DataCatalog,
    DatasetManifest,
    DateConfidence,
    MarketExpectation,
    MarketPositioningSnapshot,
    TradeAction,
    VerificationStatus,
    write_model_atomic,
)
from contradiction_engine.evaluators.capex import CapexContradictionEvaluator
from contradiction_engine.replay import ReplayRunner, seed_calibrated_replay_cases
from contradiction_engine.scoring import score_and_build_signal
from open_data_lake.registry import OpenDataLakeRegistry, _sha256_file
from open_data_lake.updaters import (
    CapexProjectMappingUpdater,
    PariveshEcClearancesUpdater,
    SpcbCtoClearancesUpdater,
)


def _capex_catalyst(
    ticker: str,
    requires_ec: bool,
    guided_cod: date,
    capex_inr_cr: float = 1200.0,
    capacity_addition_pct: float = 40.0,
    expected_asset_turn: float = 1.8,
    trailing_annual_rev_cr: float = 2200.0,
    cwip_to_gross_block_pct: float = 34.0,
    iec_codes: list[str] | None = None,
    capex_stage: str = "ANNOUNCED",
    cto_issue_date: date | None = None,
) -> CatalystEvent:
    return CatalystEvent(
        catalyst_id=f"CAT-CAPEX-{ticker}",
        ticker=ticker,
        exchange="NSE",
        isin="INE000A01000",
        catalyst_type=CatalystType.CAPEX_COMMISSIONING,
        forcing_date=guided_cod,
        date_confidence=DateConfidence.ESTIMATED_WINDOW,
        title=f"Capex project for {ticker}",
        source_dataset_id="capex_project_mapping",
        source_url="https://www.nseindia.com/",
        payload=CapexPayload(
            project_name=f"{ticker} Expansion",
            capex_inr_cr=capex_inr_cr,
            capacity_addition_pct=capacity_addition_pct,
            plant_location="Sanand, Gujarat",
            project_id=f"PRJ-{ticker}-01",
            capex_stage=capex_stage,  # type: ignore[arg-type]
            plant_state="GUJARAT",
            guided_cod=guided_cod,
            cto_issue_date=cto_issue_date,
            expected_asset_turn=expected_asset_turn,
            trailing_annual_rev_cr=trailing_annual_rev_cr,
            cwip_to_gross_block_pct=cwip_to_gross_block_pct,
            requires_ec_clearance=requires_ec,
            requires_imported_machinery=True,
            iec_codes=["0708019876"] if iec_codes is None else iec_codes,
            capex_hs_codes=["84864000", "84798999"],
            feedstock_hs_codes=["85340000"],
        ),
    )


def _capex_expectation(
    catalyst: CatalystEvent,
    direction_assumed: str = "BULLISH",
    alpha_15d: float = 1.4,
    dar_z: float = 2.0,
) -> MarketExpectation:
    return MarketExpectation(
        expectation_id=f"EXP-{catalyst.catalyst_id}",
        catalyst_id=catalyst.catalyst_id,
        ticker=catalyst.ticker,
        captured_at_utc=datetime(2026, 4, 20, 12, 0, tzinfo=timezone.utc),
        assumptions=[
            AssumptionClaim(
                claim_id=f"CLM-{catalyst.ticker}-01",
                metric_name="ramp_utilization_pct",
                market_expected_value=60.0,
                unit="pct",
                narrative_statement="Street models timely ramp & margin contribution.",
                direction_assumed=direction_assumed,  # type: ignore[arg-type]
                verification_status=VerificationStatus.VERIFIED_FILING,
                sources=["https://www.nseindia.com/"],
            )
        ],
        positioning=MarketPositioningSnapshot(
            as_of_date=date(2026, 4, 20),
            alpha_15d_pct=alpha_15d,
            dar_zscore=dar_z,
            already_priced_in=alpha_15d > 7.0,
        ),
        ready_for_contradiction_test=True,
    )


def test_strict_iec_isolation_ignores_monthly_dgcis_and_other_iecs() -> None:
    """MONTHLY_DGCIS HS 84/85 surges and other companies' IECs must NOT pollute single-company Z-scores."""
    now_utc = datetime(2026, 4, 20, 18, 0, tzinfo=timezone.utc)
    cat = _capex_catalyst("KAYNES", requires_ec=False, guided_cod=date(2026, 6, 30), iec_codes=["0708019876"])
    exp = _capex_expectation(cat, direction_assumed="NEUTRAL")

    # Massive MONTHLY_DGCIS HS 84864000 surge + DAILY_BOE under a DIFFERENT IEC ("9999999999")
    customs_df = pl.DataFrame(
        [
            {
                "granularity": "MONTHLY_DGCIS",
                "period_date": date(2026, 3, 1),
                "hs_code": "84864000",
                "raw_hs_code": "84864000",
                "country_of_origin": "JAPAN",
                "port_of_destination": None,
                "importer_iec": "0708019876",
                "quantity": 500.0,
                "unit": "MTS",
                "assessable_value_usd": 99_000_000.0,
                "unit_cif_usd": 198000.0,
                "source_tier": "DGCIS",
            },
            {
                "granularity": "DAILY_BOE",
                "period_date": date(2026, 3, 15),
                "hs_code": "84864000",
                "raw_hs_code": "84864000",
                "country_of_origin": "JAPAN",
                "port_of_destination": "INNSA1",
                "importer_iec": "9999999999",
                "quantity": 200.0,
                "unit": "MTS",
                "assessable_value_usd": 50_000_000.0,
                "unit_cif_usd": 250000.0,
                "source_tier": "BOE",
            },
        ]
    ).with_columns(pl.col("period_date").cast(pl.Date))

    spcb_df = pl.DataFrame(
        [
            {
                "consent_id": "CTO-1",
                "project_id": "PRJ-KAYNES-01",
                "state_pcb": "GPCB",
                "consent_type": "CTO",
                "company_name": "KAYNES TECHNOLOGY",
                "plant_location": "Sanand",
                "plant_state": "GUJARAT",
                "status": "GRANTED",
                "issue_date": date(2026, 4, 15),
                "valid_until": date(2031, 4, 14),
                "approved_capacity_text": "OSAT",
                "source_url": "https://ocmms.nic.in/",
            }
        ]
    ).with_columns(pl.col("issue_date").cast(pl.Date), pl.col("valid_until").cast(pl.Date))

    ev = CapexContradictionEvaluator(allow_stale=True)
    outcome = ev.evaluate_pit(cat, exp, None, spcb_df, customs_df, now_utc, now_utc)
    assert "UNAVAILABLE_NEEDS_IEC_BOE" in outcome.risk_flags
    assert outcome.recommended_action_override == TradeAction.NO_TRADE_INSUFFICIENT_EDGE


def test_ec_applicability_separation_ems_vs_chemical() -> None:
    """EMS (requires_ec=False) with CTE+CTO has 0 slippage; Chemical (requires_ec=True) missing EC triggers >=6m."""
    now_utc = datetime(2026, 5, 1, 18, 0, tzinfo=timezone.utc)
    ev = CapexContradictionEvaluator(allow_stale=True)

    # EMS project with CTE+CTO and ZERO Parivesh EC rows -> slippage = 0.0
    ems_cat = _capex_catalyst("KAYNES", requires_ec=False, guided_cod=date(2026, 6, 30))
    spcb_ems = pl.DataFrame(
        [
            {
                "consent_id": "CTE-1",
                "project_id": "PRJ-KAYNES-01",
                "state_pcb": "GPCB",
                "consent_type": "CTE",
                "company_name": "KAYNES",
                "plant_location": "Sanand",
                "plant_state": "GUJARAT",
                "status": "GRANTED",
                "issue_date": date(2025, 10, 1),
                "valid_until": None,
                "approved_capacity_text": None,
                "source_url": None,
            },
            {
                "consent_id": "CTO-1",
                "project_id": "PRJ-KAYNES-01",
                "state_pcb": "GPCB",
                "consent_type": "CTO",
                "company_name": "KAYNES",
                "plant_location": "Sanand",
                "plant_state": "GUJARAT",
                "status": "GRANTED",
                "issue_date": date(2026, 4, 15),
                "valid_until": None,
                "approved_capacity_text": None,
                "source_url": None,
            },
        ]
    ).with_columns(pl.col("issue_date").cast(pl.Date))
    slip_ems, cto_ems, _, _ = ev._compute_slippage_and_cto(
        ems_cat.payload, "KAYNES", now_utc.date(), date(2026, 6, 30), None, spcb_ems  # type: ignore[arg-type]
    )
    assert cto_ems is True
    assert slip_ems == 0.0

    # Chemical project missing EC within 180d of COD -> slippage >= 6.0 -> Phantom Slippage Trap
    chem_cat = _capex_catalyst("DEEPAKNTR", requires_ec=True, guided_cod=date(2026, 6, 30))
    chem_exp = _capex_expectation(chem_cat, direction_assumed="BULLISH")
    slip_chem, cto_chem, _, notes = ev._compute_slippage_and_cto(
        chem_cat.payload, "DEEPAKNTR", now_utc.date(), date(2026, 6, 30), None, None  # type: ignore[arg-type]
    )
    assert cto_chem is False
    assert slip_chem >= 6.0
    assert "MISSING_EC_WITHIN_180D" in notes

    out = ev.evaluate_pit(chem_cat, chem_exp, None, None, None, now_utc, now_utc)
    sig = score_and_build_signal(chem_cat, chem_exp, out, now_utc)
    assert sig.direction == ContradictionDirection.NEGATIVE_TRAP
    assert sig.recommended_action == TradeAction.AVOID_OR_SHORT_TRAP
    assert "CAPEX_REGULATORY_SLIPPAGE" in sig.risk_flags


def test_pillar1_capex_ingestor_four_forcing_dates(tmp_path: Path) -> None:
    store_dir = tmp_path / "store"
    inbox_dir = tmp_path / "inbox"
    (inbox_dir / "parivesh_ec").mkdir(parents=True)
    (inbox_dir / "spcb_cto").mkdir(parents=True)

    (inbox_dir / "parivesh_ec" / "srf_ec.json").write_text(
        json.dumps(
            [
                {
                    "proposal_no": "IA/GJ/IND2/2026/101",
                    "project_id": "PRJ-SRF-FLUORO-01",
                    "company_name": "SRF LIMITED",
                    "project_name": "Dahej Fluoropolymer Block",
                    "plant_state": "GUJARAT",
                    "stage": "EDS_RAISED",
                    "stage_date": "2026-10-15",
                }
            ]
        ),
        encoding="utf-8",
    )
    (inbox_dir / "spcb_cto" / "kaynes_cto.json").write_text(
        json.dumps(
            [
                {
                    "consent_id": "GPCB-CTO-777",
                    "project_id": "PRJ-KAYNES-OSAT-01",
                    "state_pcb": "GPCB",
                    "consent_type": "CTO",
                    "company_name": "KAYNES TECHNOLOGY INDIA LIMITED",
                    "plant_location": "Sanand",
                    "plant_state": "GUJARAT",
                    "status": "GRANTED",
                    "issue_date": "2026-10-20",
                }
            ]
        ),
        encoding="utf-8",
    )

    # Compile config + inbox drops into store
    from httpx import Client, MockTransport, Response
    from open_data_lake.http_client import ResilientHttpClient

    empty_client = ResilientHttpClient(
        pace_range_seconds=(0.0, 0.0),
        backoff_base_seconds=0.0,
        client=Client(transport=MockTransport(lambda req: Response(404))),
    )
    OpenDataLakeRegistry(
        store_dir=store_dir,
        updaters=[
            CapexProjectMappingUpdater(config_dir=DATA_LAKE_CONFIG_DIR),
            PariveshEcClearancesUpdater(http_client=empty_client, inbox_dir=inbox_dir),
            SpcbCtoClearancesUpdater(http_client=empty_client, inbox_dir=inbox_dir),
        ],
    ).run(now_utc=datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc))

    events = CapexCommissioningIngestor().ingest(store_dir)
    ids = [e.catalyst_id for e in events]

    # Verify all 4 forcing-date archetypes are emitted
    assert any(cid.startswith("CAT-CAPEX-COD-") for cid in ids)
    assert "CAT-CAPEX-SHOCK-PRJ-SRF-FLUORO-01-SRF-20261015" in ids
    assert "CAT-CAPEX-CTO-PRJ-KAYNES-OSAT-01-KAYNES-20261020" in ids
    assert "CAT-CAPEX-RAMP-PRJ-KAYNES-OSAT-01-KAYNES" in ids

    ramp_kaynes = [e for e in events if e.catalyst_id == "CAT-CAPEX-RAMP-PRJ-KAYNES-OSAT-01-KAYNES"][0]
    assert ramp_kaynes.forcing_date == date(2026, 10, 20) + timedelta(days=60)


def test_all_five_capex_regimes_including_immaterial(tmp_path: Path) -> None:
    ev = CapexContradictionEvaluator(allow_stale=True)
    now_utc = datetime(2026, 4, 20, 18, 0, tzinfo=timezone.utc)

    # Regime 1, 2, 3, 4 via the 2 calibrated replay fixtures
    cases_dir = tmp_path / "cases"
    seed_calibrated_replay_cases(cases_dir)
    runner = ReplayRunner()
    pts = runner.run_cases(
        [
            cases_dir / "chem_phantom_capex_slippage_2025_2026",
            cases_dir / "ems_silent_cto_inflection_2025_2026",
        ]
    )
    by_key = {(p.case_slug, p.eval_date): p for p in pts}

    # Regime 1: Phantom Capex Slippage Trap
    r1 = by_key[("chem_phantom_capex_slippage_2025_2026", date(2025, 11, 15))].signal
    assert r1.direction == ContradictionDirection.NEGATIVE_TRAP
    assert r1.recommended_action == TradeAction.AVOID_OR_SHORT_TRAP
    assert "CAPEX_REGULATORY_SLIPPAGE" in r1.risk_flags

    # Regime 2: Post-COD Depreciation Cliff
    r2 = by_key[("chem_phantom_capex_slippage_2025_2026", date(2026, 4, 15))].signal
    assert r2.direction == ContradictionDirection.NEGATIVE_TRAP
    assert r2.recommended_action == TradeAction.AVOID_OR_SHORT_TRAP
    assert "DEPRECIATION_CLIFF_LOW_UTILIZATION" in r2.risk_flags

    # Regime 3: Silent CTO + Coiled Spring Long
    r3 = by_key[("ems_silent_cto_inflection_2025_2026", date(2026, 4, 20))].signal
    assert r3.direction == ContradictionDirection.POSITIVE_SURPRISE
    assert r3.recommended_action == TradeAction.HIGH_CONVICTION_LONG
    assert "SILENT_CTO_VERIFIED_RAMP" in r3.risk_flags

    # Regime 4: Crowded Capex Hype -> AVOID_PRICED_IN
    r4 = by_key[("ems_silent_cto_inflection_2025_2026", date(2026, 5, 20))].signal
    assert r4.direction == ContradictionDirection.POSITIVE_SURPRISE
    assert r4.recommended_action == TradeAction.AVOID_PRICED_IN
    assert PRICED_IN_RISK_FLAG in r4.risk_flags

    # Regime 5 (Materiality Gate): Immaterial capex (M_rev < 12% and cap_add < 15%)
    immat_cat = _capex_catalyst(
        "BHARATFORG",
        requires_ec=False,
        guided_cod=date(2026, 6, 1),
        capex_inr_cr=50.0,
        capacity_addition_pct=5.0,
        expected_asset_turn=1.0,
        trailing_annual_rev_cr=15000.0,
    )
    immat_exp = _capex_expectation(immat_cat, direction_assumed="BULLISH")
    immat_out = ev.evaluate_pit(immat_cat, immat_exp, None, None, None, now_utc, now_utc)
    immat_sig = score_and_build_signal(immat_cat, immat_exp, immat_out, now_utc)
    assert immat_sig.direction == ContradictionDirection.ALIGNED_NO_EDGE
    assert immat_sig.recommended_action == TradeAction.NO_TRADE_INSUFFICIENT_EDGE
    assert "IMMATERIAL_CAPEX_EXPOSURE" in immat_sig.risk_flags


def test_bitemporal_anti_leakage_for_spcb_cto_and_parivesh_ec(tmp_path: Path) -> None:
    """Injecting future CTO GRANTED / EC GRANTED rows (date > eval_date) must not alter signal."""
    cases_orig = tmp_path / "orig"
    seed_calibrated_replay_cases(cases_orig)
    case_orig = cases_orig / "chem_phantom_capex_slippage_2025_2026"

    spec_path = case_orig / "case_spec.yaml"
    spec_data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec_data["eval_dates"] = ["2025-11-15"]
    spec_path.write_text(yaml.safe_dump(spec_data, sort_keys=False), encoding="utf-8")

    runner = ReplayRunner()
    sig_orig = runner.run_cases([case_orig])[0].signal
    assert sig_orig.recommended_action == TradeAction.AVOID_OR_SHORT_TRAP

    # Clone and inject future CTO GRANTED on 2025-11-16 and future EC GRANTED on 2025-11-16
    case_poison = tmp_path / "poison"
    shutil.copytree(case_orig, case_poison)

    spcb_path = case_poison / "store" / "spcb_cto_clearances.parquet"
    spcb_df = pl.read_parquet(spcb_path)
    future_cto = pl.DataFrame(
        [
            {
                "consent_id": "FUTURE-CTO-LEAK",
                "project_id": "PRJ-DEEPAK-PHENOL-01",
                "state_pcb": "GPCB",
                "consent_type": "CTO",
                "company_name": "DEEPAK NITRITE LIMITED",
                "plant_location": "Dahej, Gujarat",
                "plant_state": "GUJARAT",
                "status": "GRANTED",
                "issue_date": date(2025, 11, 16),
                "valid_until": date(2030, 11, 15),
                "approved_capacity_text": "100 KTPA",
                "source_url": "https://ocmms.nic.in/",
            }
        ],
        schema=spcb_df.schema,
    )
    pl.concat([spcb_df, future_cto], how="vertical").write_parquet(spcb_path)

    ec_path = case_poison / "store" / "parivesh_ec_clearances.parquet"
    ec_df = pl.read_parquet(ec_path)
    future_ec = pl.DataFrame(
        [
            {
                "proposal_no": "IA/GJ/IND2/2025/001",
                "project_id": "PRJ-DEEPAK-PHENOL-01",
                "company_name": "DEEPAK NITRITE LIMITED",
                "project_name": "Dahej Polycarbonate & Nitric Acid Complex",
                "plant_state": "GUJARAT",
                "sector_category": "IND-2",
                "stage": "EC_GRANTED",
                "stage_date": date(2025, 11, 16),
                "approved_capacity_text": "100 KTPA",
                "source_url": "https://parivesh.nic.in/",
            }
        ],
        schema=ec_df.schema,
    )
    pl.concat([ec_df, future_ec], how="vertical").write_parquet(ec_path)

    sig_poison = runner.run_cases([case_poison])[0].signal
    assert sig_poison == sig_orig
