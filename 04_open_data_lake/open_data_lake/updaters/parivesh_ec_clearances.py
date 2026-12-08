"""MoEFCC PARIVESH 2.0 Environmental Clearance updater with inbox/parivesh_ec fallback."""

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

PARIVESH_SEARCH_URL = "https://parivesh.nic.in/newupgrade/#/trackYourProposal"
VALID_EC_STAGES = frozenset(
    {
        "TOR_APPLIED",
        "TOR_GRANTED",
        "EC_APPLIED",
        "EDS_RAISED",
        "EAC_RECOMMENDED",
        "EC_GRANTED",
        "DELISTED",
    }
)

PARIVESH_EC_SCHEMA: dict[str, pl.DataType] = {
    "proposal_no": pl.Utf8,
    "project_id": pl.Utf8,
    "company_name": pl.Utf8,
    "project_name": pl.Utf8,
    "plant_state": pl.Utf8,
    "sector_category": pl.Utf8,
    "stage": pl.Utf8,
    "stage_date": pl.Date,
    "approved_capacity_text": pl.Utf8,
    "source_url": pl.Utf8,
}


def _normalize_stage(raw_stage: object) -> str:
    text = (clean_str(raw_stage) or "EC_APPLIED").upper()
    if text in VALID_EC_STAGES:
        return text
    if "DELIST" in text:
        return "DELISTED"
    if "EDS" in text or "ESSENTIAL DETAIL" in text or "QUERY" in text:
        return "EDS_RAISED"
    if "EC" in text and ("GRANT" in text or "APPROV" in text or "CLEAR" in text):
        return "EC_GRANTED"
    if "EAC" in text or "RECOMMEND" in text:
        return "EAC_RECOMMENDED"
    if "TOR" in text and "GRANT" in text:
        return "TOR_GRANTED"
    if "TOR" in text:
        return "TOR_APPLIED"
    return "EC_APPLIED"


def _normalize_ec_row(raw: dict[str, Any], fallback_date: date) -> dict[str, Any] | None:
    proposal_no = clean_str(raw.get("proposal_no") or raw.get("PROPOSAL_NO"))
    company_name = clean_str(raw.get("company_name") or raw.get("COMPANY_NAME"))
    project_name = clean_str(raw.get("project_name") or raw.get("PROJECT_NAME"))
    if not proposal_no or not company_name or not project_name:
        return None
    dt_raw = clean_str(raw.get("stage_date") or raw.get("STAGE_DATE"))
    stage_dt = parse_trade_date(dt_raw, fallback=fallback_date) if dt_raw else fallback_date
    return {
        "proposal_no": proposal_no,
        "project_id": clean_str(raw.get("project_id")),
        "company_name": company_name.upper(),
        "project_name": project_name,
        "plant_state": (clean_str(raw.get("plant_state") or raw.get("STATE")) or "UNKNOWN").upper(),
        "sector_category": clean_str(raw.get("sector_category")) or "IND-2",
        "stage": _normalize_stage(raw.get("stage") or raw.get("STAGE")),
        "stage_date": stage_dt,
        "approved_capacity_text": clean_str(raw.get("approved_capacity_text")),
        "source_url": clean_str(raw.get("source_url")),
    }


def parse_parivesh_html(html_text: str, fallback_date: date) -> list[dict[str, Any]]:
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
            norm = _normalize_ec_row(
                {
                    "proposal_no": next((v for k, v in rmap.items() if "proposal" in k), cells[0]),
                    "company_name": next((v for k, v in rmap.items() if "proponent" in k or "company" in k), cells[1]),
                    "project_name": next((v for k, v in rmap.items() if "project" in k), cells[2]),
                    "plant_state": next((v for k, v in rmap.items() if "state" in k), "UNKNOWN"),
                    "stage": next((v for k, v in rmap.items() if "stage" in k or "status" in k), "EC_APPLIED"),
                    "stage_date": next((v for k, v in rmap.items() if "date" in k), ""),
                },
                fallback_date=fallback_date,
            )
            if norm is not None:
                rows.append(norm)
    return rows


class PariveshEcClearancesUpdater(BaseDatasetUpdater):
    """Fetches MoEFCC PARIVESH EC status rows and merges inbox/parivesh_ec drops."""

    dataset_id = "parivesh_ec_clearances"
    source_name = "MOEFCC_PARIVESH_EC"
    file_format = "parquet"
    relative_path = "parivesh_ec_clearances.parquet"
    freshness_ttl_hours = 72

    def __init__(
        self,
        http_client: ResilientHttpClient | None = None,
        inbox_dir: Path | None = None,
    ) -> None:
        self._http_client = http_client
        self.inbox_dir = inbox_dir or DATA_LAKE_INBOX_DIR

    def _load_inbox(self, fallback_date: date) -> list[dict[str, Any]]:
        ec_inbox = self.inbox_dir / "parivesh_ec"
        rows: list[dict[str, Any]] = []
        for json_path in iter_inbox_files(ec_inbox, (".json",)):
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            items = payload if isinstance(payload, list) else payload.get("proposals", [])
            for item in items:
                norm = _normalize_ec_row(item, fallback_date)
                if norm is not None:
                    rows.append(norm)
        for csv_path in iter_inbox_files(ec_inbox, (".csv",)):
            for item in parse_csv_rows(csv_path.read_text(encoding="utf-8", errors="replace")):
                norm = _normalize_ec_row(item, fallback_date)
                if norm is not None:
                    rows.append(norm)
        return rows

    def update(self, store_dir: Path, as_of_utc: datetime) -> tuple[Path, int]:
        out_path = store_dir / self.relative_path
        fallback_date = as_of_utc.date()
        records: list[dict[str, Any]] = []

        def _fetch(client: ResilientHttpClient) -> str | None:
            try:
                return client.get_text(PARIVESH_SEARCH_URL, allow_404=True)
            except HttpFetchError as exc:
                logger.warning("PARIVESH live fetch failed (%s); using inbox/parivesh_ec fallback.", exc)
                return None

        if self._http_client is not None:
            html_text = _fetch(self._http_client)
        else:
            with ResilientHttpClient() as client:
                html_text = _fetch(client)

        if html_text:
            records.extend(parse_parivesh_html(html_text, fallback_date))

        records.extend(self._load_inbox(fallback_date))

        new_df = (
            pl.DataFrame(records, schema=PARIVESH_EC_SCHEMA)
            if records
            else pl.DataFrame(schema=PARIVESH_EC_SCHEMA)
        )

        if out_path.exists():
            existing = pl.read_parquet(out_path)
            if not existing.is_empty():
                combined = pl.concat([existing.cast(PARIVESH_EC_SCHEMA), new_df], how="vertical")
            else:
                combined = new_df
        else:
            combined = new_df

        if not combined.is_empty():
            combined = (
                combined.unique(subset=["proposal_no", "stage", "stage_date"], keep="last")
                .sort(["stage_date", "proposal_no"], descending=[True, False])
            )

        atomic_write_parquet(out_path, combined)
        return out_path, combined.height
