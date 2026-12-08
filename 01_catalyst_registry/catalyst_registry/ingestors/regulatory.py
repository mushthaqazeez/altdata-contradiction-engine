"""Regulatory QCO / Anti-Dumping / Safeguard duty ingestor and smoke provider."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from contracts import (
    CATALOG_PATH,
    CatalystEvent,
    CatalystType,
    DataCatalog,
    DateConfidence,
    RegulatoryPayload,
    read_model,
)
from catalyst_registry.ingestors.base import BaseCatalystIngestor


def _hs_overlap(record_hs: list[str], map_hs: list[str]) -> bool:
    if not record_hs or not map_hs:
        return False
    rec_norm = {str(h).strip() for h in record_hs if str(h).strip()}
    map_norm = {str(h).strip() for h in map_hs if str(h).strip()}
    if rec_norm & map_norm:
        return True
    # Match 6-digit heading prefixes when one source only provides 6-digit HS codes
    for rh in rec_norm:
        for mh in map_norm:
            if len(rh) >= 6 and len(mh) >= 6 and (rh.startswith(mh[:6]) or mh.startswith(rh[:6])):
                return True
    return False


def _match_mappings(
    mappings: list[dict[str, Any]],
    record_hs: list[str],
    product_name: str,
    applicant_names: list[str] | None = None,
) -> list[dict[str, Any]]:
    prod_lower = product_name.lower()
    app_upper = [a.upper() for a in (applicant_names or [])]
    matched: list[dict[str, Any]] = []
    for m in mappings:
        hs_hit = _hs_overlap(record_hs, m.get("hs_codes", []))
        applicant_hit = any(
            alias in app or app in alias
            for alias in m.get("applicant_aliases", [])
            for app in app_upper
            if alias and app
        )
        keyword_hit = any(kw in prod_lower for kw in m.get("product_keywords", []) if kw)
        if hs_hit or applicant_hit or keyword_hit:
            matched.append(m)
    return matched


class RegulatoryQcoAddIngestor(BaseCatalystIngestor):
    """Reads catalog.json -> hs_equity_mapping, dgtr_trade_remedies, bis_qco_registry -> emits 4 forcing dates."""

    ingestor_id = "regulatory_qco_add_ingestor"

    def __init__(self, min_revenue_exposure_pct: float = 5.0) -> None:
        self.min_revenue_exposure_pct = min_revenue_exposure_pct

    def _load_isin_lookup(self, catalog: DataCatalog, store_dir: Path) -> dict[str, str]:
        eq_manifest = catalog.datasets.get("equity_master")
        if eq_manifest is None:
            return {}
        eq_path = store_dir / eq_manifest.relative_path
        if not eq_path.exists():
            return {}
        df = pl.read_parquet(eq_path)
        return {
            str(row["ticker"]).upper(): str(row["isin"]).upper()
            for row in df.select(["ticker", "isin"]).iter_rows(named=True)
            if row.get("isin") and len(str(row["isin"]).strip()) == 12
        }

    def ingest(self, store_dir: Path) -> list[CatalystEvent]:
        catalog_path = store_dir / CATALOG_PATH.name
        if not catalog_path.exists():
            return []
        catalog = read_model(catalog_path, DataCatalog)

        map_manifest = catalog.datasets.get("hs_equity_mapping")
        if map_manifest is None or not (store_dir / map_manifest.relative_path).exists():
            return []

        mappings_df = pl.read_parquet(store_dir / map_manifest.relative_path)
        mappings = [
            row
            for row in mappings_df.iter_rows(named=True)
            if row.get("revenue_exposure_pct") is None
            or float(row["revenue_exposure_pct"]) >= self.min_revenue_exposure_pct
        ]
        if not mappings:
            return []

        isin_by_ticker = self._load_isin_lookup(catalog, store_dir)
        events: list[CatalystEvent] = []

        # 1 & 2. BIS QCO Registry: QCO_ENFORCEMENT_DEADLINE and QCO_DEFERMENT_SHOCK
        bis_manifest = catalog.datasets.get("bis_qco_registry")
        if bis_manifest is not None and (store_dir / bis_manifest.relative_path).exists():
            bis_df = pl.read_parquet(store_dir / bis_manifest.relative_path)
            for row in bis_df.iter_rows(named=True):
                status = str(row["status"]).upper()
                matched = _match_mappings(
                    mappings,
                    record_hs=row.get("hs_codes") or [],
                    product_name=str(row.get("product_name") or ""),
                )
                for m in matched:
                    ticker = str(m["ticker"]).upper()
                    isin = isin_by_ticker.get(ticker, "INE000000000")
                    hs_codes = list(row.get("hs_codes") or []) or list(m.get("hs_codes") or [])
                    if not hs_codes:
                        continue
                    eff_gen: date | None = row.get("effective_date_general")
                    amend_dt: date | None = row.get("amendment_date")
                    source_url = row.get("source_url") or "https://www.bis.gov.in/"
                    role = m.get("company_role") or "DOMESTIC_PRODUCER"
                    exposure = m.get("revenue_exposure_pct")
                    targets = list(m.get("target_countries") or [])

                    if status in ("NOTIFIED", "ENFORCED") and eff_gen is not None:
                        events.append(
                            CatalystEvent(
                                catalyst_id=f"CAT-QCO-ENF-{row['qco_id']}-{ticker}",
                                ticker=ticker,
                                exchange="NSE",
                                isin=isin,
                                catalyst_type=CatalystType.REGULATORY_QCO_ADD,
                                forcing_date=eff_gen,
                                date_confidence=DateConfidence.REGULATORY_GAZETTE,
                                title=f"QCO Enforcement Deadline: {row['product_name']}",
                                source_dataset_id="bis_qco_registry",
                                source_url=source_url,
                                payload=RegulatoryPayload(
                                    authority="BIS",
                                    measure_type="QCO",
                                    hs_codes=hs_codes,
                                    enforcement_date=eff_gen,
                                    regulatory_stage="QCO_NOTIFIED" if status == "NOTIFIED" else "QCO_ENFORCED",
                                    measure_status="PENDING" if status == "NOTIFIED" else "ACTIVE",
                                    revenue_exposure_pct=exposure,
                                    target_countries=targets,
                                    company_role=role,
                                ),
                            )
                        )
                    elif status in ("DEFERRED", "RESCINDED"):
                        forcing_dt = amend_dt or eff_gen
                        if forcing_dt is None:
                            continue
                        events.append(
                            CatalystEvent(
                                catalyst_id=f"CAT-QCO-DEF-{row['qco_id']}-{ticker}-{status}",
                                ticker=ticker,
                                exchange="NSE",
                                isin=isin,
                                catalyst_type=CatalystType.REGULATORY_QCO_ADD,
                                forcing_date=forcing_dt,
                                date_confidence=DateConfidence.REGULATORY_GAZETTE,
                                title=f"QCO {status.title()} Shock: {row['product_name']}",
                                source_dataset_id="bis_qco_registry",
                                source_url=source_url,
                                payload=RegulatoryPayload(
                                    authority="BIS",
                                    measure_type="QCO",
                                    hs_codes=hs_codes,
                                    enforcement_date=eff_gen or forcing_dt,
                                    regulatory_stage="QCO_DEFERRED",
                                    measure_status=status,  # type: ignore[arg-type]
                                    revenue_exposure_pct=exposure,
                                    target_countries=targets,
                                    company_role=role,
                                ),
                            )
                        )

        # 3 & 4. DGTR Trade Remedies: DGTR_FINAL_FINDING_WINDOW (+90d) & ADD_SUNSET_REVIEW_EXPIRY
        dgtr_manifest = catalog.datasets.get("dgtr_trade_remedies")
        if dgtr_manifest is not None and (store_dir / dgtr_manifest.relative_path).exists():
            dgtr_df = pl.read_parquet(store_dir / dgtr_manifest.relative_path)
            for row in dgtr_df.iter_rows(named=True):
                stage = str(row["stage"]).upper()
                inv_type = str(row["investigation_type"]).upper()
                stage_date: date = row["stage_date"]
                expiry_date: date | None = row.get("expiry_date")
                matched = _match_mappings(
                    mappings,
                    record_hs=row.get("hs_codes") or [],
                    product_name=str(row.get("product_name") or ""),
                    applicant_names=row.get("applicant_names") or [],
                )
                for m in matched:
                    ticker = str(m["ticker"]).upper()
                    isin = isin_by_ticker.get(ticker, "INE000000000")
                    hs_codes = list(row.get("hs_codes") or []) or list(m.get("hs_codes") or [])
                    if not hs_codes:
                        continue
                    source_url = row.get("pdf_url") or "https://www.dgtr.gov.in/"
                    role = m.get("company_role") or "DOMESTIC_PRODUCER"
                    exposure = m.get("revenue_exposure_pct")
                    targets = list(row.get("subject_countries") or []) or list(m.get("target_countries") or [])

                    if stage == "FINAL_FINDINGS":
                        forcing_dt = stage_date + timedelta(days=90)
                        events.append(
                            CatalystEvent(
                                catalyst_id=f"CAT-DGTR-FF-{row['case_id']}-{ticker}",
                                ticker=ticker,
                                exchange="NSE",
                                isin=isin,
                                catalyst_type=CatalystType.REGULATORY_QCO_ADD,
                                forcing_date=forcing_dt,
                                date_confidence=DateConfidence.ESTIMATED_WINDOW,
                                title=f"DGTR Final Finding CBIC Window: {row['product_name']}",
                                source_dataset_id="dgtr_trade_remedies",
                                source_url=source_url,
                                payload=RegulatoryPayload(
                                    authority="DGTR",
                                    measure_type="ANTI_DUMPING",
                                    hs_codes=hs_codes,
                                    enforcement_date=forcing_dt,
                                    regulatory_stage="FINAL_FINDINGS",
                                    measure_status="PENDING",
                                    revenue_exposure_pct=exposure,
                                    target_countries=targets,
                                    company_role=role,
                                ),
                            )
                        )

                    if inv_type == "SUNSET_REVIEW":
                        if expiry_date is not None:
                            ssr_forcing = expiry_date
                            ssr_conf = DateConfidence.REGULATORY_GAZETTE
                        else:
                            ssr_forcing = stage_date + timedelta(days=180)
                            ssr_conf = DateConfidence.ESTIMATED_WINDOW
                        events.append(
                            CatalystEvent(
                                catalyst_id=f"CAT-DGTR-SSR-{row['case_id']}-{ticker}",
                                ticker=ticker,
                                exchange="NSE",
                                isin=isin,
                                catalyst_type=CatalystType.REGULATORY_QCO_ADD,
                                forcing_date=ssr_forcing,
                                date_confidence=ssr_conf,
                                title=f"ADD Sunset Review Expiry: {row['product_name']}",
                                source_dataset_id="dgtr_trade_remedies",
                                source_url=source_url,
                                payload=RegulatoryPayload(
                                    authority="DGTR",
                                    measure_type="ANTI_DUMPING",
                                    hs_codes=hs_codes,
                                    enforcement_date=ssr_forcing,
                                    regulatory_stage="SUNSET_REVIEW",
                                    measure_status="ACTIVE",
                                    revenue_exposure_pct=exposure,
                                    target_countries=targets,
                                    company_role=role,
                                ),
                            )
                        )

        return events


class SmokeRegulatoryIngestor(BaseCatalystIngestor):
    """Deterministic smoke-test ingestor reading seeded DGTR regulatory notices."""

    ingestor_id = "smoke_regulatory_ingestor"

    def ingest(self, store_dir: Path) -> list[CatalystEvent]:
        feed_path = store_dir / "dgtr_notifications_feed.json"
        if not feed_path.exists():
            return []
        records = json.loads(feed_path.read_text(encoding="utf-8"))
        events: list[CatalystEvent] = []
        for rec in records:
            enforcement = (
                date.fromisoformat(rec["enforcement_date"])
                if rec.get("enforcement_date")
                else None
            )
            events.append(
                CatalystEvent(
                    catalyst_id=f"CAT-{rec['notification_id']}",
                    ticker=rec["ticker"],
                    exchange=rec["exchange"],
                    isin=rec["isin"],
                    catalyst_type=CatalystType.REGULATORY_QCO_ADD,
                    forcing_date=date.fromisoformat(rec["forcing_date"]),
                    date_confidence=DateConfidence.REGULATORY_GAZETTE,
                    title=rec["title"],
                    source_dataset_id="dgtr_notifications_feed",
                    source_url=rec["source_url"],
                    payload=RegulatoryPayload(
                        authority=rec["authority"],
                        measure_type=rec["measure_type"],
                        hs_codes=rec["hs_codes"],
                        enforcement_date=enforcement,
                    ),
                )
            )
        return events
