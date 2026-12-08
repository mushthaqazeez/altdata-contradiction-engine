"""CPPP / GeM / IREPS bid sheets & BOQ award updater with inbox/cppp_gem fallback."""

from __future__ import annotations

import json
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from bs4 import BeautifulSoup

from contracts import DATA_LAKE_INBOX_DIR
from open_data_lake.http_client import HttpFetchError, ResilientHttpClient
from open_data_lake.updaters._common import (
    atomic_write_parquet,
    clean_float,
    clean_int,
    clean_str,
    parse_csv_rows,
    parse_trade_date,
)
from open_data_lake.updaters.base import BaseDatasetUpdater, iter_inbox_files

logger = logging.getLogger(__name__)

CPPP_AWARDS_URL = "https://eprocure.gov.in/cppp/resultoftenders"
VALID_TENDER_STATUSES = frozenset({"L1_DECLARED", "LOA_ISSUED", "CANCELLED", "RETENDERED"})

CPPP_GEM_SCHEMA: dict[str, pl.DataType] = {
    "tender_id": pl.Utf8,
    "portal": pl.Utf8,
    "issuing_authority": pl.Utf8,
    "authority_key": pl.Utf8,
    "counterparty_tier": pl.Utf8,
    "bid_open_date": pl.Date,
    "loa_date": pl.Date,
    "status_date": pl.Date,
    "department_estimate_inr_cr": pl.Float64,
    "qualified_bidder_count": pl.Int64,
    "l1_bidder_name": pl.Utf8,
    "l1_bid_inr_cr": pl.Float64,
    "l2_bidder_name": pl.Utf8,
    "l2_bid_inr_cr": pl.Float64,
    "l3_bid_inr_cr": pl.Float64,
    "median_bid_inr_cr": pl.Float64,
    "contract_pricing_type": pl.Utf8,
    "is_jv_consortium": pl.Boolean,
    "jv_share_pct": pl.Float64,
    "execution_months": pl.Int64,
    "status": pl.Utf8,
    "source_url": pl.Utf8,
}


def _parse_bool(val: object) -> bool:
    if isinstance(val, bool):
        return val
    return str(val or "").strip().lower() in ("1", "true", "yes", "y")


def _parse_optional_date(val: object) -> date | None:
    text = clean_str(val)
    if text is None:
        return None
    try:
        return parse_trade_date(text)
    except ValueError:
        return None


def _normalize_status(val: object) -> str:
    text = (clean_str(val) or "L1_DECLARED").upper()
    if text in VALID_TENDER_STATUSES:
        return text
    if "RETEND" in text or "RE-TEND" in text:
        return "RETENDERED"
    if "CANCEL" in text or "SCRAP" in text or "WITHDRAW" in text:
        return "CANCELLED"
    if "LOA" in text or "AWARD" in text or "AOC" in text:
        return "LOA_ISSUED"
    return "L1_DECLARED"


def _normalize_bid_row(raw: dict[str, Any], fallback_date: date) -> dict[str, Any] | None:
    tender_id = clean_str(raw.get("tender_id") or raw.get("TENDER_ID"))
    l1_bidder = clean_str(raw.get("l1_bidder_name") or raw.get("L1_BIDDER"))
    l1_bid = clean_float(raw.get("l1_bid_inr_cr") or raw.get("L1_BID_INR_CR"))
    if not tender_id or not l1_bidder or l1_bid is None:
        return None

    bid_open_dt = _parse_optional_date(raw.get("bid_open_date") or raw.get("BID_OPEN_DATE")) or fallback_date
    loa_dt = _parse_optional_date(raw.get("loa_date") or raw.get("LOA_DATE"))
    status_dt = _parse_optional_date(raw.get("status_date") or raw.get("STATUS_DATE")) or loa_dt or bid_open_dt

    l2_bid = clean_float(raw.get("l2_bid_inr_cr") or raw.get("L2_BID_INR_CR"))
    l3_bid = clean_float(raw.get("l3_bid_inr_cr") or raw.get("L3_BID_INR_CR"))
    median_bid = clean_float(raw.get("median_bid_inr_cr"))
    if median_bid is None:
        bids = [b for b in (l1_bid, l2_bid, l3_bid) if b is not None]
        median_bid = float(np.median(bids)) if bids else None

    jv_flag = _parse_bool(raw.get("is_jv_consortium", False)) or any(
        tok in l1_bidder.upper() for tok in (" JV", "JV-", "CONSORTIUM", "JOINT VENTURE")
    )
    jv_share = clean_float(raw.get("jv_share_pct"))
    if jv_share is None:
        jv_share = 100.0

    return {
        "tender_id": tender_id,
        "portal": (clean_str(raw.get("portal")) or "CPPP_GEPNIC").upper(),
        "issuing_authority": clean_str(raw.get("issuing_authority") or raw.get("AUTHORITY")) or "UNKNOWN_AUTHORITY",
        "authority_key": clean_str(raw.get("authority_key")),
        "counterparty_tier": clean_str(raw.get("counterparty_tier")),
        "bid_open_date": bid_open_dt,
        "loa_date": loa_dt,
        "status_date": status_dt,
        "department_estimate_inr_cr": clean_float(raw.get("department_estimate_inr_cr")),
        "qualified_bidder_count": clean_int(raw.get("qualified_bidder_count")),
        "l1_bidder_name": l1_bidder,
        "l1_bid_inr_cr": l1_bid,
        "l2_bidder_name": clean_str(raw.get("l2_bidder_name")),
        "l2_bid_inr_cr": l2_bid,
        "l3_bid_inr_cr": l3_bid,
        "median_bid_inr_cr": median_bid,
        "contract_pricing_type": clean_str(raw.get("contract_pricing_type")),
        "is_jv_consortium": jv_flag,
        "jv_share_pct": jv_share,
        "execution_months": clean_int(raw.get("execution_months")),
        "status": _normalize_status(raw.get("status")),
        "source_url": clean_str(raw.get("source_url")),
    }


def parse_cppp_html(html_text: str, fallback_date: date) -> list[dict[str, Any]]:
    soup = BeautifulSoup(html_text, "html.parser")
    rows: list[dict[str, Any]] = []
    for table in soup.find_all("table"):
        trs = table.find_all("tr")
        if len(trs) < 2:
            continue
        headers = [th.get_text(" ", strip=True).lower() for th in trs[0].find_all(["th", "td"])]
        for tr in trs[1:]:
            cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
            if len(cells) < 4:
                continue
            rmap = {headers[i]: cells[i] for i in range(min(len(headers), len(cells)))}
            norm = _normalize_bid_row(
                {
                    "tender_id": next((v for k, v in rmap.items() if "tender" in k or "id" in k), cells[0]),
                    "issuing_authority": next((v for k, v in rmap.items() if "org" in k or "auth" in k), cells[1]),
                    "l1_bidder_name": next((v for k, v in rmap.items() if "bidder" in k or "award" in k), cells[2]),
                    "l1_bid_inr_cr": next((v for k, v in rmap.items() if "value" in k or "amount" in k), cells[3]),
                    "status": next((v for k, v in rmap.items() if "status" in k), "LOA_ISSUED"),
                    "bid_open_date": next((v for k, v in rmap.items() if "date" in k), ""),
                },
                fallback_date=fallback_date,
            )
            if norm is not None:
                rows.append(norm)
    return rows


class CpppGemBidSheetsUpdater(BaseDatasetUpdater):
    """Fetches CPPP/GeM/IREPS comparative bid sheets and merges inbox/cppp_gem drops."""

    dataset_id = "cppp_gem_bid_sheets"
    source_name = "CPPP_GEM_IREPS_AWARDS"
    file_format = "parquet"
    relative_path = "cppp_gem_bid_sheets.parquet"
    freshness_ttl_hours = 24

    def __init__(
        self,
        http_client: ResilientHttpClient | None = None,
        inbox_dir: Path | None = None,
        portal_url: str = CPPP_AWARDS_URL,
    ) -> None:
        self._http_client = http_client
        self.inbox_dir = inbox_dir or DATA_LAKE_INBOX_DIR
        self.portal_url = portal_url

    def _load_inbox(self, fallback_date: date) -> list[dict[str, Any]]:
        cppp_inbox = self.inbox_dir / "cppp_gem"
        rows: list[dict[str, Any]] = []
        for json_path in iter_inbox_files(cppp_inbox, (".json",)):
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            items = payload if isinstance(payload, list) else payload.get("tenders", [])
            for item in items:
                norm = _normalize_bid_row(item, fallback_date)
                if norm is not None:
                    rows.append(norm)
        for csv_path in iter_inbox_files(cppp_inbox, (".csv",)):
            for item in parse_csv_rows(csv_path.read_text(encoding="utf-8", errors="replace")):
                norm = _normalize_bid_row(item, fallback_date)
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
                logger.warning("CPPP/GeM live fetch failed (%s); using inbox/cppp_gem fallback.", exc)
                return None

        if self._http_client is not None:
            html_text = _fetch(self._http_client)
        else:
            with ResilientHttpClient() as client:
                html_text = _fetch(client)

        if html_text:
            records.extend(parse_cppp_html(html_text, fallback_date))

        records.extend(self._load_inbox(fallback_date))

        new_df = (
            pl.DataFrame(records, schema=CPPP_GEM_SCHEMA)
            if records
            else pl.DataFrame(schema=CPPP_GEM_SCHEMA)
        )

        if out_path.exists():
            existing = pl.read_parquet(out_path)
            if not existing.is_empty():
                combined = pl.concat([existing.cast(CPPP_GEM_SCHEMA), new_df], how="vertical")
            else:
                combined = new_df
        else:
            combined = new_df

        if not combined.is_empty():
            combined = (
                combined.unique(subset=["tender_id", "status", "status_date"], keep="last")
                .sort(["status_date", "tender_id"], descending=[True, False])
            )

        atomic_write_parquet(out_path, combined)
        return out_path, combined.height
