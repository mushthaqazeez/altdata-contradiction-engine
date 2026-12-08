"""Offline deterministic unit tests for Option A: Regulatory QCO, ADD & Customs Front-Loading."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
import polars as pl
import pytest

from catalyst_registry.ingestors.regulatory import RegulatoryQcoAddIngestor
from contracts import (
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
    RegulatoryPayload,
    TradeAction,
    VerificationStatus,
    write_model_atomic,
)
from contradiction_engine.evaluators.regulatory import RegulatoryContradictionEvaluator
from contradiction_engine.math_primitives import robust_mad_zscore
from contradiction_engine.scoring import score_and_build_signal
from open_data_lake.http_client import ResilientHttpClient
from open_data_lake.registry import OpenDataLakeRegistry, _sha256_file
from open_data_lake.updaters import (
    BisQcoRegistryUpdater,
    CustomsImportFlowsUpdater,
    DgtrTradeRemediesUpdater,
    HsEquityMappingUpdater,
)


def _write_catalog_for_files(store_dir: Path, now_utc: datetime, entries: list[tuple[str, str, int, int]]) -> DataCatalog:
    manifests = {}
    for ds_id, rel, ttl, rows in entries:
        p = store_dir / rel
        manifests[ds_id] = DatasetManifest(
            dataset_id=ds_id,
            source_name="OPTION_A_TEST",
            file_format="parquet",
            relative_path=rel,
            last_updated_utc=now_utc,
            freshness_ttl_hours=ttl,
            row_count=rows,
            sha256_checksum=_sha256_file(p),
        )
    catalog = DataCatalog(generated_at_utc=now_utc, datasets=manifests)
    write_model_atomic(store_dir / "catalog.json", catalog, DataCatalog)
    return catalog


def test_hs_alias_and_unit_normalization_prevents_zscore_spike(tmp_path: Path) -> None:
    store_dir = tmp_path / "store"
    inbox_dir = tmp_path / "inbox"
    config_dir = tmp_path / "config"
    (inbox_dir / "dgcis_monthly").mkdir(parents=True)
    (inbox_dir / "customs_boe").mkdir(parents=True)
    config_dir.mkdir(parents=True)

    (config_dir / "hs_code_alias_map.json").write_text(
        json.dumps(
            {
                "hs_aliases": {"39041010": "39041090"},
                "unit_normalization": {
                    "KGS": {"target_unit": "MTS", "multiplier": 0.001},
                    "MTS": {"target_unit": "MTS", "multiplier": 1.0},
                },
            }
        ),
        encoding="utf-8",
    )

    # First 5 months in old HS 39041010 reported in KGS (100,000 KGS = 100 MTS);
    # April 2026+ in canonical HS 39041090 reported in MTS (~100 MTS)
    dgcis_rows = [
        "PERIOD,HS_CODE,COUNTRY,QTY,UNIT,VALUE_USD",
        "2025-11,39041010,CHINA PR,100000,KGS,90000",
        "2025-12,39041010,CHINA PR,102000,KGS,91800",
        "2026-01,39041010,CHINA PR,98000,KGS,88200",
        "2026-02,39041010,CHINA PR,101000,KGS,90900",
        "2026-03,39041010,CHINA PR,99000,KGS,89100",
        "2026-04,39041090,CHINA PR,100.5,MTS,90450",
    ]
    (inbox_dir / "dgcis_monthly" / "pvc_flows.csv").write_text("\n".join(dgcis_rows), encoding="utf-8")

    # Daily BoE shipment in May 2026
    (inbox_dir / "customs_boe" / "boe_may.csv").write_text(
        "BE_DATE,HS_CODE,ORIGIN_COUNTRY,INDIAN_PORT,IMPORTER_IEC,QTY,UQC,ASS_VAL_USD\n"
        "2026-05-12,39041090,CHINA PR,INNSA1,0390001234,101000,KGS,90900\n",
        encoding="utf-8",
    )

    updater = CustomsImportFlowsUpdater(inbox_dir=inbox_dir, config_dir=config_dir)
    catalog = OpenDataLakeRegistry(store_dir=store_dir, updaters=[updater]).run(
        now_utc=datetime(2026, 5, 15, 12, 0, tzinfo=timezone.utc)
    )
    assert catalog.datasets["customs_import_flows"].row_count == 7

    df = pl.read_parquet(store_dir / "customs_import_flows.parquet").sort("period_date")
    assert set(df["hs_code"].to_list()) == {"39041090"}
    assert set(df["unit"].to_list()) == {"MTS"}
    quantities = df["quantity"].to_list()
    assert quantities == pytest.approx([100.0, 102.0, 98.0, 101.0, 99.0, 100.5, 101.0], abs=1e-6)
    # Continuous normalized MTS series yields |Z| < 1.0 (no false 1000x unit-jump spike)
    z = robust_mad_zscore(quantities[-1], quantities[:-1])
    assert abs(z) < 1.0


def test_pillar1_four_forcing_dates_and_revenue_exposure_filter(tmp_path: Path) -> None:
    store_dir = tmp_path / "store"
    inbox_dir = tmp_path / "inbox"
    config_dir = tmp_path / "config"
    (inbox_dir / "dgtr_cases").mkdir(parents=True)
    (inbox_dir / "bis_qco").mkdir(parents=True)
    config_dir.mkdir(parents=True)

    (config_dir / "hs_to_equity_map.json").write_text(
        json.dumps(
            [
                {
                    "ticker": "JINDALSTEL",
                    "applicant_aliases": ["JINDAL STEEL LIMITED"],
                    "hs_codes": ["72083900"],
                    "product_keywords": ["hot rolled coil"],
                    "company_role": "DOMESTIC_PRODUCER",
                    "revenue_exposure_pct": 65.0,
                    "target_countries": ["CHINA PR", "VIETNAM"],
                },
                {
                    "ticker": "FINPIPE",
                    "applicant_aliases": ["FINOLEX INDUSTRIES LIMITED"],
                    "hs_codes": ["39041090"],
                    "product_keywords": ["suspension pvc"],
                    "company_role": "DOMESTIC_PRODUCER",
                    "revenue_exposure_pct": 62.0,
                    "target_countries": ["CHINA PR", "USA"],
                },
                {
                    "ticker": "NOISECO",
                    "applicant_aliases": ["NOISE CORP"],
                    "hs_codes": ["39041090"],
                    "product_keywords": ["suspension pvc"],
                    "company_role": "DOMESTIC_PRODUCER",
                    "revenue_exposure_pct": 3.5,
                    "target_countries": ["CHINA PR"],
                },
            ]
        ),
        encoding="utf-8",
    )

    # Mock BIS HTML with NOTIFIED and DEFERRED QCOs, and DGTR HTML with FINAL_FINDINGS + SUNSET_REVIEW
    bis_html = """
    <table>
      <tr><th>S.No</th><th>Product</th><th>IS Standard</th><th>S.O. Number</th><th>Effective Date</th><th>HS Code</th><th>Status</th></tr>
      <tr><td>1</td><td>Hot Rolled Steel Coils</td><td>IS 2062</td><td>S.O. 111(E)</td><td>15-Dec-2026</td><td>72083900</td><td>NOTIFIED</td></tr>
    </table>
    """
    dgtr_html = """
    <table>
      <tr><th>File No</th><th>Product</th><th>Countries</th><th>Applicant</th><th>Stage</th><th>Date</th><th>HS Code</th></tr>
      <tr><td>6/1/2026</td><td>Suspension PVC Resin</td><td>China PR, USA</td><td>Finolex Industries Limited</td><td>Final Findings</td><td>01-Nov-2026</td><td>39041090</td></tr>
    </table>
    """
    # Also drop a BIS deferment JSON & DGTR sunset review JSON in inbox to test status preservation
    (inbox_dir / "bis_qco" / "deferment.json").write_text(
        json.dumps(
            [
                {
                    "qco_id": "BIS-QCO-0001",
                    "so_number": "S.O. 999(E)",
                    "product_name": "Hot Rolled Steel Coils",
                    "hs_codes": ["72083900"],
                    "status": "DEFERRED",
                    "effective_date_general": "2026-12-15",
                    "amendment_date": "2026-11-25",
                }
            ]
        ),
        encoding="utf-8",
    )
    (inbox_dir / "dgtr_cases" / "sunset.json").write_text(
        json.dumps(
            [
                {
                    "case_id": "DGTR-SSR-2026",
                    "file_no": "7/5/2026",
                    "product_name": "Suspension PVC Resin",
                    "hs_codes": ["39041090"],
                    "subject_countries": ["China PR"],
                    "applicant_names": ["Finolex Industries Limited"],
                    "investigation_type": "SUNSET_REVIEW",
                    "stage": "INITIATION",
                    "stage_date": "2026-10-01",
                    "expiry_date": "2027-03-31",
                }
            ]
        ),
        encoding="utf-8",
    )

    def handler(req: httpx.Request) -> httpx.Response:
        if "bis.gov.in" in str(req.url):
            return httpx.Response(200, text=bis_html)
        if "dgtr.gov.in" in str(req.url):
            return httpx.Response(200, text=dgtr_html)
        return httpx.Response(404)

    client = ResilientHttpClient(
        pace_range_seconds=(0.0, 0.0),
        backoff_base_seconds=0.0,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    registry = OpenDataLakeRegistry(
        store_dir=store_dir,
        updaters=[
            HsEquityMappingUpdater(config_dir=config_dir),
            BisQcoRegistryUpdater(http_client=client, inbox_dir=inbox_dir),
            DgtrTradeRemediesUpdater(http_client=client, inbox_dir=inbox_dir),
        ],
    )
    registry.run(now_utc=datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc))

    # Both NOTIFIED and DEFERRED transitions preserved in bis_qco_registry.parquet
    bis_df = pl.read_parquet(store_dir / "bis_qco_registry.parquet")
    assert set(bis_df["status"].to_list()) == {"NOTIFIED", "DEFERRED"}

    ingestor = RegulatoryQcoAddIngestor(min_revenue_exposure_pct=5.0)
    events = ingestor.ingest(store_dir)

    # NOISECO (< 5% exposure) filtered out
    assert all(e.ticker != "NOISECO" for e in events)
    assert len(events) == 4

    stages = {e.payload.regulatory_stage: e for e in events}  # type: ignore[union-attr]
    assert "QCO_NOTIFIED" in stages
    assert stages["QCO_NOTIFIED"].forcing_date == date(2026, 12, 15)

    assert "QCO_DEFERRED" in stages
    assert stages["QCO_DEFERRED"].forcing_date == date(2026, 11, 25)
    assert stages["QCO_DEFERRED"].payload.measure_status == "DEFERRED"  # type: ignore[union-attr]

    assert "FINAL_FINDINGS" in stages
    assert stages["FINAL_FINDINGS"].forcing_date == date(2026, 11, 1) + timedelta(days=90)
    assert stages["FINAL_FINDINGS"].date_confidence == DateConfidence.ESTIMATED_WINDOW

    assert "SUNSET_REVIEW" in stages
    assert stages["SUNSET_REVIEW"].forcing_date == date(2027, 3, 31)
    assert stages["SUNSET_REVIEW"].date_confidence == DateConfidence.REGULATORY_GAZETTE


def _make_regulatory_catalyst(
    ticker: str,
    hs_code: str,
    enforcement_date: date,
    target_countries: list[str],
    measure_status: str = "ACTIVE",
    company_role: str = "DOMESTIC_PRODUCER",
    revenue_exposure_pct: float = 65.0,
) -> CatalystEvent:
    return CatalystEvent(
        catalyst_id=f"CAT-TEST-{ticker}-{measure_status}",
        ticker=ticker,
        exchange="NSE",
        isin="INE000A01000",
        catalyst_type=CatalystType.REGULATORY_QCO_ADD,
        forcing_date=enforcement_date,
        date_confidence=DateConfidence.REGULATORY_GAZETTE,
        title=f"Regulatory test for {ticker}",
        source_dataset_id="bis_qco_registry",
        source_url="https://www.bis.gov.in/",
        payload=RegulatoryPayload(
            authority="BIS",
            measure_type="QCO",
            hs_codes=[hs_code],
            enforcement_date=enforcement_date,
            regulatory_stage="QCO_DEFERRED" if measure_status == "DEFERRED" else "QCO_ENFORCED",
            measure_status=measure_status,  # type: ignore[arg-type]
            revenue_exposure_pct=revenue_exposure_pct,
            target_countries=target_countries,
            company_role=company_role,  # type: ignore[arg-type]
        ),
    )


def _make_expectation(
    catalyst: CatalystEvent,
    direction_assumed: str = "BULLISH",
    alpha_15d_pct: float = 1.5,
    dar_zscore: float = 2.0,
) -> MarketExpectation:
    return MarketExpectation(
        expectation_id=f"EXP-{catalyst.catalyst_id}",
        catalyst_id=catalyst.catalyst_id,
        ticker=catalyst.ticker,
        captured_at_utc=datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc),
        assumptions=[
            AssumptionClaim(
                claim_id=f"CLM-{catalyst.ticker}-1",
                metric_name="domestic_ebitda_margin_expansion",
                market_expected_value=100.0,
                unit="MTS",
                narrative_statement="Verified consensus assumption on import protection.",
                direction_assumed=direction_assumed,  # type: ignore[arg-type]
                verification_status=VerificationStatus.VERIFIED_FILING,
                sources=["https://www.bis.gov.in/"],
            )
        ],
        positioning=MarketPositioningSnapshot(
            as_of_date=date(2026, 11, 26),
            alpha_15d_pct=alpha_15d_pct,
            dar_zscore=dar_zscore,
            already_priced_in=alpha_15d_pct > 7.0,
        ),
        ready_for_contradiction_test=True,
    )


def _write_customs_fixture(
    store_dir: Path,
    now_utc: datetime,
    rows: list[dict[str, object]],
) -> DataCatalog:
    store_dir.mkdir(parents=True, exist_ok=True)
    df = pl.DataFrame(rows).with_columns(
        pl.col("period_date").cast(pl.Date),
        pl.col("quantity").cast(pl.Float64),
        pl.col("assessable_value_usd").cast(pl.Float64),
        pl.col("unit_cif_usd").cast(pl.Float64),
    )
    df.write_parquet(store_dir / "customs_import_flows.parquet")
    # Also seed bis_qco_registry.parquet if needed for Regime 1
    pl.DataFrame({"qco_id": ["Q1"], "status": ["DEFERRED"]}).write_parquet(store_dir / "bis_qco_registry.parquet")
    return _write_catalog_for_files(
        store_dir,
        now_utc,
        [
            ("customs_import_flows", "customs_import_flows.parquet", 72, df.height),
            ("bis_qco_registry", "bis_qco_registry.parquet", 72, 1),
        ],
    )


def _baseline_12m_rows(hs_code: str, start_year: int, start_month: int, tgt_qty: float, oth_qty: float, cif: float = 1000.0) -> list[dict[str, object]]:
    rows = []
    y, m = start_year, start_month
    for i in range(12):
        # Slight oscillation so MAD > 0 cleanly
        jitter = [-2.0, 0.0, 2.0][i % 3]
        dt = date(y, m, 1)
        rows.append(
            {
                "granularity": "MONTHLY_DGCIS",
                "period_date": dt,
                "hs_code": hs_code,
                "raw_hs_code": hs_code,
                "country_of_origin": "CHINA PR",
                "port_of_destination": None,
                "importer_iec": None,
                "quantity": tgt_qty + jitter,
                "unit": "MTS",
                "assessable_value_usd": (tgt_qty + jitter) * cif,
                "unit_cif_usd": cif,
                "source_tier": "DGCIS_TRADESTAT_MEIDB",
            }
        )
        if oth_qty > 0:
            rows.append(
                {
                    "granularity": "MONTHLY_DGCIS",
                    "period_date": dt,
                    "hs_code": hs_code,
                    "raw_hs_code": hs_code,
                    "country_of_origin": "GERMANY",
                    "port_of_destination": None,
                    "importer_iec": None,
                    "quantity": oth_qty,
                    "unit": "MTS",
                    "assessable_value_usd": oth_qty * (cif * 1.2),
                    "unit_cif_usd": cif * 1.2,
                    "source_tier": "DGCIS_TRADESTAT_MEIDB",
                }
            )
        m += 1
        if m > 12:
            m = 1
            y += 1
    return rows


def test_five_regimes_and_downstream_inversion(tmp_path: Path) -> None:
    evaluator = RegulatoryContradictionEvaluator()

    # Case 1: Steel QCO Deferment Shock -> NEGATIVE_TRAP / AVOID_OR_SHORT_TRAP
    now1 = datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc)
    store1 = tmp_path / "case1"
    cat1_catalog = _write_customs_fixture(store1, now1, _baseline_12m_rows("72083900", 2025, 1, 100.0, 20.0))
    cat1 = _make_regulatory_catalyst("JINDALSTEL", "72083900", date(2026, 11, 25), ["CHINA PR"], measure_status="DEFERRED")
    exp1 = _make_expectation(cat1, direction_assumed="BULLISH")
    sig1 = score_and_build_signal(cat1, exp1, evaluator.evaluate(cat1, exp1, cat1_catalog, store1, now1), now1)
    assert sig1.direction == ContradictionDirection.NEGATIVE_TRAP
    assert sig1.recommended_action == TradeAction.AVOID_OR_SHORT_TRAP
    assert "QCO_DEFERMENT_SHOCK" in sig1.risk_flags

    # Case 2: PVC Pre-Deadline Front-Loading (M_stockpile ~ 3.2 months) -> NEGATIVE_TRAP / AVOID_OR_SHORT_TRAP
    # Enforcement date 2026-12-10, eval 2026-11-26 (T-14). Baseline = 100/mo; Pre-window (Sep, Oct, Nov) = 206.7/mo -> excess = 320 / 100 = 3.2 months
    now2 = datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc)
    rows2 = _baseline_12m_rows("39041090", 2025, 9, 100.0, 0.0)
    for dt in (date(2026, 9, 1), date(2026, 10, 1), date(2026, 11, 1)):
        rows2.append(
            {
                "granularity": "MONTHLY_DGCIS",
                "period_date": dt,
                "hs_code": "39041090",
                "raw_hs_code": "39041090",
                "country_of_origin": "CHINA PR",
                "port_of_destination": None,
                "importer_iec": None,
                "quantity": 206.7,
                "unit": "MTS",
                "assessable_value_usd": 206.7 * 950.0,
                "unit_cif_usd": 950.0,
                "source_tier": "DGCIS_TRADESTAT_MEIDB",
            }
        )
    store2 = tmp_path / "case2"
    cat2_catalog = _write_customs_fixture(store2, now2, rows2)
    cat2 = _make_regulatory_catalyst("FINPIPE", "39041090", date(2026, 12, 10), ["CHINA PR"])
    exp2 = _make_expectation(cat2, direction_assumed="BULLISH")
    sig2 = score_and_build_signal(cat2, exp2, evaluator.evaluate(cat2, exp2, cat2_catalog, store2, now2), now2)
    assert sig2.direction == ContradictionDirection.NEGATIVE_TRAP
    assert sig2.recommended_action == TradeAction.AVOID_OR_SHORT_TRAP
    assert "CUSTOMS_FRONTLOAD_TRAP" in sig2.risk_flags

    # Case 3: Solar Glass Third-Country Malaysia Rerouting (R_reroute = 0.62) & Duty Absorption (-18%)
    # Enforcement 2026-09-01, eval 2026-11-26. Baseline (Jun25-May26): China=100, Malaysia=10.
    # Pre-window (Jun26-Aug26): normal 100+10. Post-window (Sep26-Nov26): China drops 100->20 (delta=-80) at CIF 820 (-18%), Malaysia surges 10->60 (+50 -> R_reroute=50/80=0.625)
    now3 = datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc)
    rows3 = _baseline_12m_rows("70071900", 2025, 6, 100.0, 10.0, cif=1000.0)
    for dt in (date(2026, 6, 1), date(2026, 7, 1), date(2026, 8, 1)):
        rows3.append({"granularity": "MONTHLY_DGCIS", "period_date": dt, "hs_code": "70071900", "raw_hs_code": "70071900", "country_of_origin": "CHINA PR", "port_of_destination": None, "importer_iec": None, "quantity": 100.0, "unit": "MTS", "assessable_value_usd": 100000.0, "unit_cif_usd": 1000.0, "source_tier": "DGCIS_TRADESTAT_MEIDB"})
        rows3.append({"granularity": "MONTHLY_DGCIS", "period_date": dt, "hs_code": "70071900", "raw_hs_code": "70071900", "country_of_origin": "MALAYSIA", "port_of_destination": None, "importer_iec": None, "quantity": 10.0, "unit": "MTS", "assessable_value_usd": 11000.0, "unit_cif_usd": 1100.0, "source_tier": "DGCIS_TRADESTAT_MEIDB"})
    for dt in (date(2026, 9, 1), date(2026, 10, 1), date(2026, 11, 1)):
        rows3.append({"granularity": "MONTHLY_DGCIS", "period_date": dt, "hs_code": "70071900", "raw_hs_code": "70071900", "country_of_origin": "CHINA PR", "port_of_destination": None, "importer_iec": None, "quantity": 20.0, "unit": "MTS", "assessable_value_usd": 20.0 * 820.0, "unit_cif_usd": 820.0, "source_tier": "DGCIS_TRADESTAT_MEIDB"})
        rows3.append({"granularity": "MONTHLY_DGCIS", "period_date": dt, "hs_code": "70071900", "raw_hs_code": "70071900", "country_of_origin": "MALAYSIA", "port_of_destination": None, "importer_iec": None, "quantity": 60.0, "unit": "MTS", "assessable_value_usd": 60.0 * 1050.0, "unit_cif_usd": 1050.0, "source_tier": "DGCIS_TRADESTAT_MEIDB"})
    store3 = tmp_path / "case3"
    cat3_catalog = _write_customs_fixture(store3, now3, rows3)
    cat3 = _make_regulatory_catalyst("BORORENEW", "70071900", date(2026, 9, 1), ["CHINA PR"])
    exp3 = _make_expectation(cat3, direction_assumed="BULLISH")
    sig3 = score_and_build_signal(cat3, exp3, evaluator.evaluate(cat3, exp3, cat3_catalog, store3, now3), now3)
    assert sig3.direction == ContradictionDirection.NEGATIVE_TRAP
    assert sig3.recommended_action == TradeAction.AVOID_OR_SHORT_TRAP
    assert "THIRD_COUNTRY_REROUTING" in sig3.risk_flags
    assert "FOREIGN_DUTY_ABSORPTION" in sig3.risk_flags

    # Case 4: Post-Stockpile Dry-Up (Z_dryup <= -1.5, R_reroute < 0.20, Coiled Spring alpha=1.2%, DAR_Z=2.1) -> HIGH_CONVICTION_LONG
    now4 = datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc)
    rows4 = _baseline_12m_rows("70071900", 2025, 6, 100.0, 10.0, cif=1000.0)
    for dt in (date(2026, 6, 1), date(2026, 7, 1), date(2026, 8, 1)):
        rows4.append({"granularity": "MONTHLY_DGCIS", "period_date": dt, "hs_code": "70071900", "raw_hs_code": "70071900", "country_of_origin": "CHINA PR", "port_of_destination": None, "importer_iec": None, "quantity": 120.0, "unit": "MTS", "assessable_value_usd": 120000.0, "unit_cif_usd": 1000.0, "source_tier": "DGCIS_TRADESTAT_MEIDB"})
    for dt in (date(2026, 9, 1), date(2026, 10, 1), date(2026, 11, 1)):
        rows4.append({"granularity": "MONTHLY_DGCIS", "period_date": dt, "hs_code": "70071900", "raw_hs_code": "70071900", "country_of_origin": "CHINA PR", "port_of_destination": None, "importer_iec": None, "quantity": 18.0, "unit": "MTS", "assessable_value_usd": 18000.0, "unit_cif_usd": 1000.0, "source_tier": "DGCIS_TRADESTAT_MEIDB"})
        rows4.append({"granularity": "MONTHLY_DGCIS", "period_date": dt, "hs_code": "70071900", "raw_hs_code": "70071900", "country_of_origin": "GERMANY", "port_of_destination": None, "importer_iec": None, "quantity": 12.0, "unit": "MTS", "assessable_value_usd": 14400.0, "unit_cif_usd": 1200.0, "source_tier": "DGCIS_TRADESTAT_MEIDB"})
    store4 = tmp_path / "case4"
    cat4_catalog = _write_customs_fixture(store4, now4, rows4)
    cat4 = _make_regulatory_catalyst("BORORENEW", "70071900", date(2026, 9, 1), ["CHINA PR"], revenue_exposure_pct=85.0)
    exp4 = _make_expectation(cat4, direction_assumed="NEUTRAL", alpha_15d_pct=1.2, dar_zscore=2.1)
    sig4 = score_and_build_signal(cat4, exp4, evaluator.evaluate(cat4, exp4, cat4_catalog, store4, now4), now4)
    assert sig4.direction == ContradictionDirection.POSITIVE_SURPRISE
    assert sig4.recommended_action == TradeAction.HIGH_CONVICTION_LONG
    assert "POST_STOCKPILE_DRYUP" in sig4.risk_flags

    # Case 5: Same Case 4 physical setup, but alpha_15d = 9.4% -> AVOID_PRICED_IN + PRICED_IN_ALPHA_GT_7PCT
    exp5 = _make_expectation(cat4, direction_assumed="NEUTRAL", alpha_15d_pct=9.4, dar_zscore=2.1)
    sig5 = score_and_build_signal(cat4, exp5, evaluator.evaluate(cat4, exp5, cat4_catalog, store4, now4), now4)
    assert sig5.direction == ContradictionDirection.POSITIVE_SURPRISE
    assert sig5.recommended_action == TradeAction.AVOID_PRICED_IN
    assert PRICED_IN_RISK_FLAG in sig5.risk_flags

    # Case 6: Downstream user polarity inversion
    # 6a: Deferment is POSITIVE_SURPRISE relief for downstream user fearing cost inflation
    cat6a = _make_regulatory_catalyst("ASTRAL", "39041090", date(2026, 11, 25), ["CHINA PR"], measure_status="DEFERRED", company_role="DOWNSTREAM_USER")
    exp6a = _make_expectation(cat6a, direction_assumed="BEARISH", alpha_15d_pct=1.0, dar_zscore=1.8)
    sig6a = score_and_build_signal(cat6a, exp6a, evaluator.evaluate(cat6a, exp6a, cat1_catalog, store1, now1), now1)
    assert sig6a.direction == ContradictionDirection.POSITIVE_SURPRISE
    assert sig6a.recommended_action == TradeAction.HIGH_CONVICTION_LONG
    assert "DOWNSTREAM_USER" in sig6a.evidence[0].contradiction_summary

    # 6b: Post-stockpile dry-up is NEGATIVE_TRAP input squeeze for downstream user
    cat6b = _make_regulatory_catalyst("ASTRAL", "70071900", date(2026, 9, 1), ["CHINA PR"], company_role="DOWNSTREAM_USER")
    exp6b = _make_expectation(cat6b, direction_assumed="BULLISH", alpha_15d_pct=1.5, dar_zscore=1.0)
    sig6b = score_and_build_signal(cat6b, exp6b, evaluator.evaluate(cat6b, exp6b, cat4_catalog, store4, now4), now4)
    assert sig6b.direction == ContradictionDirection.NEGATIVE_TRAP
    assert sig6b.recommended_action == TradeAction.AVOID_OR_SHORT_TRAP
    assert "DOWNSTREAM_INPUT_SQUEEZE" in sig6b.risk_flags
