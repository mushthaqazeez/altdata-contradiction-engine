"""Capex commissioning catalyst ingestor (4 forcing dates) and smoke-test provider."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from contracts import (
    CATALOG_PATH,
    CapexPayload,
    CatalystEvent,
    CatalystType,
    DataCatalog,
    DateConfidence,
    read_model,
)
from catalyst_registry.ingestors.base import BaseCatalystIngestor


def _match_project_rows(
    df: pl.DataFrame | None,
    project: dict[str, Any],
) -> list[dict[str, Any]]:
    if df is None or df.is_empty():
        return []
    proj_id = str(project["project_id"]).strip()
    aliases = [str(a).strip().upper() for a in (project.get("company_aliases") or []) if str(a).strip()]
    plant_state = str(project.get("plant_state") or "").strip().upper()

    matched: list[dict[str, Any]] = []
    for row in df.iter_rows(named=True):
        row_pid = str(row.get("project_id") or "").strip()
        if row_pid and row_pid == proj_id:
            matched.append(row)
            continue
        comp = str(row.get("company_name") or "").strip().upper()
        row_state = str(row.get("plant_state") or "").strip().upper()
        alias_hit = any(alias in comp or comp in alias for alias in aliases if alias and comp)
        state_hit = (not plant_state) or (not row_state) or (row_state == "UNKNOWN") or (row_state == plant_state)
        if alias_hit and state_hit:
            matched.append(row)
    return matched


class CapexCommissioningIngestor(BaseCatalystIngestor):
    """Reads catalog.json -> capex_project_mapping, parivesh_ec, spcb_cto -> emits 4 forcing dates."""

    ingestor_id = "capex_commissioning_ingestor"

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

    def _load_optional_parquet(
        self,
        catalog: DataCatalog,
        store_dir: Path,
        dataset_id: str,
    ) -> pl.DataFrame | None:
        manifest = catalog.datasets.get(dataset_id)
        if manifest is None:
            return None
        path = store_dir / manifest.relative_path
        if not path.exists():
            return None
        return pl.read_parquet(path)

    def _build_payload(
        self,
        proj: dict[str, Any],
        capex_stage: str,
        cto_issue_date: date | None,
    ) -> CapexPayload:
        return CapexPayload(
            project_name=str(proj["project_name"]),
            capex_inr_cr=float(proj["capex_inr_cr"]),
            capacity_addition_pct=float(proj["capacity_addition_pct"]),
            plant_location=str(proj["plant_location"]),
            project_id=str(proj["project_id"]),
            capex_stage=capex_stage,  # type: ignore[arg-type]
            plant_state=proj.get("plant_state"),
            guided_cod=proj.get("guided_cod"),
            cto_issue_date=cto_issue_date,
            expected_asset_turn=proj.get("expected_asset_turn"),
            trailing_annual_rev_cr=proj.get("trailing_annual_rev_cr"),
            cwip_to_gross_block_pct=proj.get("cwip_to_gross_block_pct"),
            requires_ec_clearance=bool(proj.get("requires_ec_clearance", True)),
            requires_imported_machinery=bool(proj.get("requires_imported_machinery", True)),
            iec_codes=list(proj.get("iec_codes") or []),
            capex_hs_codes=list(proj.get("capex_hs_codes") or []),
            feedstock_hs_codes=list(proj.get("feedstock_hs_codes") or []),
        )

    def ingest(self, store_dir: Path) -> list[CatalystEvent]:
        catalog_path = store_dir / CATALOG_PATH.name
        if not catalog_path.exists():
            return []
        catalog = read_model(catalog_path, DataCatalog)

        proj_df = self._load_optional_parquet(catalog, store_dir, "capex_project_mapping")
        if proj_df is None or proj_df.is_empty():
            return []

        ec_df = self._load_optional_parquet(catalog, store_dir, "parivesh_ec_clearances")
        spcb_df = self._load_optional_parquet(catalog, store_dir, "spcb_cto_clearances")
        isin_by_ticker = self._load_isin_lookup(catalog, store_dir)

        events: list[CatalystEvent] = []
        for proj in proj_df.iter_rows(named=True):
            ticker = str(proj["ticker"]).strip().upper()
            project_id = str(proj["project_id"]).strip()
            isin = isin_by_ticker.get(ticker, "INE000000000")
            guided_cod: date | None = proj.get("guided_cod")
            requires_ec = bool(proj.get("requires_ec_clearance", True))

            ec_rows = sorted(
                _match_project_rows(ec_df, proj),
                key=lambda r: r["stage_date"],
            )
            spcb_rows = sorted(
                _match_project_rows(spcb_df, proj),
                key=lambda r: r["issue_date"],
            )

            granted_ctos = [
                r for r in spcb_rows
                if str(r["consent_type"]).upper() == "CTO" and str(r["status"]).upper() == "GRANTED"
            ]
            latest_cto_date: date | None = granted_ctos[-1]["issue_date"] if granted_ctos else None
            has_cte = any(
                str(r["consent_type"]).upper() == "CTE" and str(r["status"]).upper() == "GRANTED"
                for r in spcb_rows
            )
            has_ec_granted = any(str(r["stage"]).upper() == "EC_GRANTED" for r in ec_rows)

            bottleneck_events: list[tuple[date, str, str]] = []
            for r in ec_rows:
                st = str(r["stage"]).upper()
                if st in ("EDS_RAISED", "DELISTED"):
                    dt: date = r["stage_date"]
                    if guided_cod is None or abs((guided_cod - dt).days) <= 180:
                        bottleneck_events.append((dt, "parivesh_ec_clearances", r.get("source_url") or "https://parivesh.nic.in/"))
            for r in spcb_rows:
                st = str(r["status"]).upper()
                if st in ("QUERY_RAISED", "REJECTED"):
                    dt = r["issue_date"]
                    if guided_cod is None or abs((guided_cod - dt).days) <= 180:
                        bottleneck_events.append((dt, "spcb_cto_clearances", r.get("source_url") or "https://ocmms.nic.in/"))

            if latest_cto_date is not None:
                latest_stage = "CTO_GRANTED"
            elif bottleneck_events:
                latest_stage = "DELAYED"
            elif has_cte:
                latest_stage = "CTE_GRANTED"
            elif requires_ec and has_ec_granted:
                latest_stage = "EC_GRANTED"
            elif requires_ec and ec_rows:
                latest_stage = "EC_APPLIED"
            else:
                latest_stage = "ANNOUNCED"

            # 1. GUIDED_COD_DEADLINE
            if guided_cod is not None:
                events.append(
                    CatalystEvent(
                        catalyst_id=f"CAT-CAPEX-COD-{project_id}-{ticker}",
                        ticker=ticker,
                        exchange="NSE",
                        isin=isin,
                        catalyst_type=CatalystType.CAPEX_COMMISSIONING,
                        forcing_date=guided_cod,
                        date_confidence=DateConfidence.ESTIMATED_WINDOW,
                        title=f"Guided COD Deadline: {proj['project_name']}",
                        source_dataset_id="capex_project_mapping",
                        source_url="https://www.nseindia.com/companies-listing/corporate-filings-announcements",
                        payload=self._build_payload(proj, latest_stage, latest_cto_date),
                    )
                )

            # 2. REGULATORY_BOTTLENECK_SHOCK
            for dt, src_ds, src_url in bottleneck_events:
                events.append(
                    CatalystEvent(
                        catalyst_id=f"CAT-CAPEX-SHOCK-{project_id}-{ticker}-{dt.strftime('%Y%m%d')}",
                        ticker=ticker,
                        exchange="NSE",
                        isin=isin,
                        catalyst_type=CatalystType.CAPEX_COMMISSIONING,
                        forcing_date=dt,
                        date_confidence=DateConfidence.REGULATORY_GAZETTE,
                        title=f"Capex Regulatory Bottleneck Shock: {proj['project_name']}",
                        source_dataset_id=src_ds,
                        source_url=src_url,
                        payload=self._build_payload(proj, "DELAYED", latest_cto_date),
                    )
                )

            # 3. SILENT_CTO_GRANT
            for cto_row in granted_ctos:
                cto_dt: date = cto_row["issue_date"]
                events.append(
                    CatalystEvent(
                        catalyst_id=f"CAT-CAPEX-CTO-{project_id}-{ticker}-{cto_dt.strftime('%Y%m%d')}",
                        ticker=ticker,
                        exchange="NSE",
                        isin=isin,
                        catalyst_type=CatalystType.CAPEX_COMMISSIONING,
                        forcing_date=cto_dt,
                        date_confidence=DateConfidence.REGULATORY_GAZETTE,
                        title=f"Silent SPCB CTO Grant: {proj['project_name']}",
                        source_dataset_id="spcb_cto_clearances",
                        source_url=cto_row.get("source_url") or "https://ocmms.nic.in/",
                        payload=self._build_payload(proj, "CTO_GRANTED", cto_dt),
                    )
                )

            # 4. POST_COD_RAMP_AUDIT
            ramp_dt: date | None = (
                latest_cto_date + timedelta(days=60)
                if latest_cto_date is not None
                else (guided_cod + timedelta(days=90) if guided_cod is not None else None)
            )
            if ramp_dt is not None:
                events.append(
                    CatalystEvent(
                        catalyst_id=f"CAT-CAPEX-RAMP-{project_id}-{ticker}",
                        ticker=ticker,
                        exchange="NSE",
                        isin=isin,
                        catalyst_type=CatalystType.CAPEX_COMMISSIONING,
                        forcing_date=ramp_dt,
                        date_confidence=DateConfidence.ESTIMATED_WINDOW,
                        title=f"Post-COD Ramp & CWIP Audit: {proj['project_name']}",
                        source_dataset_id="spcb_cto_clearances" if latest_cto_date else "capex_project_mapping",
                        source_url="https://ocmms.nic.in/" if latest_cto_date else "https://www.nseindia.com/",
                        payload=self._build_payload(
                            proj,
                            "COMMISSIONED" if latest_cto_date is not None else latest_stage,
                            latest_cto_date,
                        ),
                    )
                )

        return events


class SmokeCapexIngestor(BaseCatalystIngestor):
    """Deterministic smoke-test ingestor reading seeded NSE capex commissioning notices."""

    ingestor_id = "smoke_capex_ingestor"

    def ingest(self, store_dir: Path) -> list[CatalystEvent]:
        feed_path = store_dir / "nse_corporate_announcements.json"
        if not feed_path.exists():
            return []
        records = json.loads(feed_path.read_text(encoding="utf-8"))
        events: list[CatalystEvent] = []
        for rec in records:
            if rec.get("category") != CatalystType.CAPEX_COMMISSIONING:
                continue
            events.append(
                CatalystEvent(
                    catalyst_id=f"CAT-{rec['announcement_id']}",
                    ticker=rec["ticker"],
                    exchange=rec["exchange"],
                    isin=rec["isin"],
                    catalyst_type=CatalystType.CAPEX_COMMISSIONING,
                    forcing_date=date.fromisoformat(rec["forcing_date"]),
                    date_confidence=DateConfidence.CONFIRMED_EXCHANGE,
                    title=rec["title"],
                    source_dataset_id="nse_corporate_announcements",
                    source_url=rec["source_url"],
                    payload=CapexPayload(
                        project_name=rec["project_name"],
                        capex_inr_cr=rec["capex_inr_cr"],
                        capacity_addition_pct=rec["capacity_addition_pct"],
                        plant_location=rec["plant_location"],
                    ),
                )
            )
        return events
