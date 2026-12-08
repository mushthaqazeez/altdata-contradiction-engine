"""State PCB Consent to Establish / Operate (CTE/CTO) updater with inbox/spcb_cto fallback."""

from __future__ import annotations

import json
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any

import polars as pl
from bs4 import BeautifulSoup

from contracts import DATA_LAKE_INBOX_DIR
from open_data_lake.http_client import HttpFetchError, ResilientHttpClient
from open_data_lake.updaters._common import (
    atomic_write_parquet,
    clean_str,
    parse_csv_rows,
    parse_trade_date,
)
from open_data_lake.updaters.base import BaseDatasetUpdater, iter_inbox_files

logger = logging.getLogger(__name__)

OCMMS_DEFAULT_URL = "https://ocmms.nic.in/"
VALID_CONSENT_TYPES = frozenset({"CTE", "CTO", "CCA_RENEWAL"})
VALID_SPCB_STATUSES = frozenset({"APPLIED", "QUERY_RAISED", "GRANTED", "REJECTED"})

SPCB_CTO_SCHEMA: dict[str, pl.DataType] = {
    "consent_id": pl.Utf8,
    "project_id": pl.Utf8,
    "state_pcb": pl.Utf8,
    "consent_type": pl.Utf8,
    "company_name": pl.Utf8,
    "plant_location": pl.Utf8,
    "plant_state": pl.Utf8,
    "status": pl.Utf8,
    "issue_date": pl.Date,
    "valid_until": pl.Date,
    "approved_capacity_text": pl.Utf8,
    "source_url": pl.Utf8,
}


def _normalize_consent_type(val: object) -> str:
    text = (clean_str(val) or "CTO").upper()
    if text in VALID_CONSENT_TYPES:
        return text
    if "CTE" in text or "ESTABLISH" in text:
        return "CTE"
    if "RENEW" in text or "CCA" in text:
        return "CCA_RENEWAL"
    return "CTO"


def _normalize_spcb_status(val: object) -> str:
    text = (clean_str(val) or "APPLIED").upper()
    if text in VALID_SPCB_STATUSES:
        return text
    if "REJECT" in text or "REFUS" in text:
        return "REJECTED"
    if "QUERY" in text or "DEFICIEN" in text or "SHOW CAUSE" in text:
        return "QUERY_RAISED"
    if "GRANT" in text or "APPROV" in text or "ISSUED" in text:
        return "GRANTED"
    return "APPLIED"


def _normalize_spcb_row(raw: dict[str, Any], fallback_date: date) -> dict[str, Any] | None:
    consent_id = clean_str(raw.get("consent_id") or raw.get("CONSENT_ID"))
    company_name = clean_str(raw.get("company_name") or raw.get("COMPANY_NAME"))
    if not consent_id or not company_name:
        return None
    issue_raw = clean_str(raw.get("issue_date") or raw.get("ISSUE_DATE"))
    issue_dt = parse_trade_date(issue_raw, fallback=fallback_date) if issue_raw else fallback_date
    valid_raw = clean_str(raw.get("valid_until") or raw.get("VALID_UNTIL"))
    valid_dt = parse_trade_date(valid_raw) if valid_raw else None
    return {
        "consent_id": consent_id,
        "project_id": clean_str(raw.get("project_id")),
        "state_pcb": (clean_str(raw.get("state_pcb")) or "OCMMS").upper(),
        "consent_type": _normalize_consent_type(raw.get("consent_type")),
        "company_name": company_name.upper(),
        "plant_location": clean_str(raw.get("plant_location")) or "",
        "plant_state": (clean_str(raw.get("plant_state")) or "UNKNOWN").upper(),
        "status": _normalize_spcb_status(raw.get("status")),
        "issue_date": issue_dt,
        "valid_until": valid_dt,
        "approved_capacity_text": clean_str(raw.get("approved_capacity_text")),
        "source_url": clean_str(raw.get("source_url")),
    }


def parse_spcb_html(html_text: str, fallback_date: date) -> list[dict[str, Any]]:
    soup = BeautifulSoup(html_text, "html.parser")
    rows: list[dict[str, Any]] = []
    for table in soup.find_all("table"):
        trs = table.find_all("tr")
        if len(trs) < 2:
            continue
        headers = [th.get_text(" ", strip=True).lower() for th in trs[0].find_all(["th", "td"])]
        for tr in trs[1:]:
            cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
            if len(cells) < 3:
                continue
            rmap = {headers[i]: cells[i] for i in range(min(len(headers), len(cells)))}
            norm = _normalize_spcb_row(
                {
                    "consent_id": next((v for k, v in rmap.items() if "consent" in k or "id" in k), cells[0]),
                    "company_name": next((v for k, v in rmap.items() if "unit" in k or "company" in k or "industry" in k), cells[1]),
                    "consent_type": next((v for k, v in rmap.items() if "type" in k), "CTO"),
                    "status": next((v for k, v in rmap.items() if "status" in k), "APPLIED"),
                    "issue_date": next((v for k, v in rmap.items() if "date" in k), ""),
                },
                fallback_date=fallback_date,
            )
            if norm is not None:
                rows.append(norm)
    return rows


class SpcbCtoClearancesUpdater(BaseDatasetUpdater):
    """Fetches State PCB CTE/CTO consent status rows and merges inbox/spcb_cto drops."""

    dataset_id = "spcb_cto_clearances"
    source_name = "SPCB_OCMMS_CONSENTS"
    file_format = "parquet"
    relative_path = "spcb_cto_clearances.parquet"
    freshness_ttl_hours = 48

    def __init__(
        self,
        http_client: ResilientHttpClient | None = None,
        inbox_dir: Path | None = None,
        portal_url: str = OCMMS_DEFAULT_URL,
    ) -> None:
        self._http_client = http_client
        self.inbox_dir = inbox_dir or DATA_LAKE_INBOX_DIR
        self.portal_url = portal_url

    def _load_inbox(self, fallback_date: date) -> list[dict[str, Any]]:
        spcb_inbox = self.inbox_dir / "spcb_cto"
        rows: list[dict[str, Any]] = []
        for json_path in iter_inbox_files(spcb_inbox, (".json",)):
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            items = payload if isinstance(payload, list) else payload.get("consents", [])
            for item in items:
                norm = _normalize_spcb_row(item, fallback_date)
                if norm is not None:
                    rows.append(norm)
        for csv_path in iter_inbox_files(spcb_inbox, (".csv",)):
            for item in parse_csv_rows(csv_path.read_text(encoding="utf-8", errors="replace")):
                norm = _normalize_spcb_row(item, fallback_date)
                if norm is not None:
                    rows.append(norm)
        return rows

    def update(self, store_dir: Path, as_of_utc: datetime) -> tuple[Path, int]:
        out_path = store_dir / self.relative_path
        fallback_date = as_of_utc.date()
        records: list[dict[str, Any]] = []

        def _fetch(client: ResilientHttpClient) -> str | None:
            try:
                return client.get_text(self.portal_url, allow_404=True)
            except HttpFetchError as exc:
                logger.warning("SPCB OCMMS live fetch failed (%s); using inbox/spcb_cto fallback.", exc)
                return None

        if self._http_client is not None:
            html_text = _fetch(self._http_client)
        else:
            with ResilientHttpClient() as client:
                html_text = _fetch(client)

        if html_text:
            records.extend(parse_spcb_html(html_text, fallback_date))

        records.extend(self._load_inbox(fallback_date))

        new_df = (
            pl.DataFrame(records, schema=SPCB_CTO_SCHEMA)
            if records
            else pl.DataFrame(schema=SPCB_CTO_SCHEMA)
        )

        if out_path.exists():
            existing = pl.read_parquet(out_path)
            if not existing.is_empty():
                combined = pl.concat([existing.cast(SPCB_CTO_SCHEMA), new_df], how="vertical")
            else:
                combined = new_df
        else:
            combined = new_df

        if not combined.is_empty():
            combined = (
                combined.unique(
                    subset=["consent_id", "consent_type", "status", "issue_date"],
                    keep="last",
                )
                .sort(["issue_date", "consent_id"], descending=[True, False])
            )

        atomic_write_parquet(out_path, combined)
        return out_path, combined.height
