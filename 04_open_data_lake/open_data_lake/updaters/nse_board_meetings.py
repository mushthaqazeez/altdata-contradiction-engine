"""Live NSE Corporate Board Meetings & Event Calendar updater with BSE/inbox enrichment."""

from __future__ import annotations

import json
import logging
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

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

NSE_HOME_URL = "https://www.nseindia.com/"
NSE_BOARD_MEETINGS_URL = "https://www.nseindia.com/api/corporate-board-meetings"
NSE_EVENT_CALENDAR_URL = "https://www.nseindia.com/api/event-calendar"
NSE_API_HEADERS: dict[str, str] = {
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.nseindia.com/companies-listing/corporate-filings-board-meetings",
}

RESULTS_PURPOSE_RE = re.compile(
    r"(?:FINANCIAL\s+RESULTS|QUARTERLY|HALF\s+YEARLY|ANNUAL|AUDITED|UNAUDITED)",
    re.IGNORECASE,
)
BSE_MEETING_DATE_RE = re.compile(
    r"\b(\d{4}-\d{2}-\d{2}|\d{2}[-/]\d{2}[-/]\d{4}|\d{2}-[A-Za-z]{3}-\d{4})\b"
)

BOARD_MEETINGS_SCHEMA: dict[str, pl.DataType] = {
    "ticker": pl.Utf8,
    "meeting_date": pl.Date,
    "intimation_date": pl.Date,
    "purpose": pl.Utf8,
    "fiscal_quarter": pl.Utf8,
    "is_annual_audit": pl.Boolean,
    "source_url": pl.Utf8,
}


def _infer_indian_fiscal_quarter(meeting_date: date) -> tuple[str, bool]:
    """Infer latest completed Indian fiscal quarter reported around meeting_date."""
    m = meeting_date.month
    y = meeting_date.year
    if m in (4, 5, 6):
        fy = str(y % 100).zfill(2)
        return f"Q4FY{fy}", True
    if m in (7, 8, 9):
        fy = str((y + 1) % 100).zfill(2)
        return f"Q1FY{fy}", False
    if m in (10, 11, 12):
        fy = str((y + 1) % 100).zfill(2)
        return f"Q2FY{fy}", False
    fy = str(y % 100).zfill(2)
    return f"Q3FY{fy}", False


def _parse_bool(val: object) -> bool | None:
    if val is None or str(val).strip() == "":
        return None
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"1", "true", "yes", "y"}


def _parse_opt_date(val: object) -> date | None:
    text = clean_str(val)
    if text is None:
        return None
    try:
        return parse_trade_date(text.replace("/", "-"))
    except ValueError:
        return None


def _normalize_meeting_row(
    raw: dict[str, Any],
    *,
    default_source_url: str,
) -> dict[str, Any] | None:
    ticker = (
        clean_str(raw.get("ticker") or raw.get("symbol") or raw.get("bm_symbol")) or ""
    ).upper()
    purpose = clean_str(
        raw.get("purpose") or raw.get("bm_desc") or raw.get("bm_purpose") or raw.get("headline")
    )
    meeting_dt = _parse_opt_date(
        raw.get("meeting_date") or raw.get("bm_date") or raw.get("date")
    )
    if not ticker or not purpose or meeting_dt is None:
        return None
    if not RESULTS_PURPOSE_RE.search(purpose):
        return None

    intimation_dt = _parse_opt_date(
        raw.get("intimation_date") or raw.get("bm_timestamp") or raw.get("dissemination_date")
    )
    inferred_q, inferred_audit = _infer_indian_fiscal_quarter(meeting_dt)
    fiscal_quarter = clean_str(raw.get("fiscal_quarter")) or inferred_q
    explicit_audit = _parse_bool(raw.get("is_annual_audit"))
    is_annual = (
        explicit_audit
        if explicit_audit is not None
        else (inferred_audit or ("AUDITED" in purpose.upper() and "UNAUDITED" not in purpose.upper()))
    )
    src_url = clean_str(raw.get("source_url") or raw.get("attachment") or raw.get("pdf_url")) or default_source_url

    return {
        "ticker": ticker,
        "meeting_date": meeting_dt,
        "intimation_date": intimation_dt,
        "purpose": purpose,
        "fiscal_quarter": fiscal_quarter,
        "is_annual_audit": is_annual,
        "source_url": src_url,
    }


class NseBoardMeetingsUpdater(BaseDatasetUpdater):
    """Fetches upcoming NSE board meetings / event calendar for financial results + BSE/inbox fallback."""

    dataset_id = "nse_board_meetings"
    source_name = "NSE_BOARD_MEETINGS_API"
    file_format = "parquet"
    relative_path = "nse_board_meetings.parquet"
    freshness_ttl_hours = 24

    def __init__(
        self,
        lookahead_days: int = 45,
        lookback_days: int = 15,
        http_client: ResilientHttpClient | None = None,
        inbox_dir: Path | None = None,
    ) -> None:
        self.lookahead_days = lookahead_days
        self.lookback_days = lookback_days
        self._http_client = http_client
        self.inbox_dir = inbox_dir or DATA_LAKE_INBOX_DIR

    def _fetch_live_nse(self, as_of_date: date) -> list[dict[str, Any]]:
        client = self._http_client or ResilientHttpClient()
        own_client = self._http_client is None
        from_str = (as_of_date - timedelta(days=self.lookback_days)).strftime("%d-%m-%Y")
        to_str = (as_of_date + timedelta(days=self.lookahead_days)).strftime("%d-%m-%Y")
        params = {"index": "equities", "from_date": from_str, "to_date": to_str}
        rows: list[dict[str, Any]] = []
        try:
            if own_client:
                try:
                    client.get_text(NSE_HOME_URL, allow_404=True)
                except HttpFetchError:
                    pass
            for url in (NSE_BOARD_MEETINGS_URL, NSE_EVENT_CALENDAR_URL):
                try:
                    payload = client.get_json(url, params=params, headers=NSE_API_HEADERS)
                    items = payload if isinstance(payload, list) else payload.get("data", [])
                    for item in items:
                        norm = _normalize_meeting_row(item, default_source_url=url)
                        if norm is not None:
                            rows.append(norm)
                except HttpFetchError as exc:
                    logger.warning("NSE endpoint %s failed (%s); falling back.", url, exc)
        finally:
            if own_client:
                client.close()
        return rows

    def _load_bse_announcements(self, store_dir: Path) -> list[dict[str, Any]]:
        ann_path = store_dir / "exchange_announcements.parquet"
        if not ann_path.exists():
            return []
        ann_df = pl.read_parquet(ann_path)
        if ann_df.is_empty():
            return []
        rows: list[dict[str, Any]] = []
        for rec in ann_df.iter_rows(named=True):
            ticker = clean_str(rec.get("ticker"))
            headline = clean_str(rec.get("headline")) or ""
            cat = clean_str(rec.get("category")) or ""
            subcat = clean_str(rec.get("subcategory")) or ""
            if not ticker:
                continue
            combined = f"{cat} {subcat} {headline}"
            if "BOARD MEETING" not in combined.upper() or not RESULTS_PURPOSE_RE.search(combined):
                continue
            m = BSE_MEETING_DATE_RE.search(headline)
            if not m:
                continue
            meeting_dt = _parse_opt_date(m.group(1))
            if meeting_dt is None:
                continue
            pub_ts = rec.get("published_at_utc")
            intimation_dt = pub_ts.date() if isinstance(pub_ts, datetime) else None
            norm = _normalize_meeting_row(
                {
                    "ticker": ticker,
                    "meeting_date": meeting_dt.isoformat(),
                    "intimation_date": intimation_dt.isoformat() if intimation_dt else None,
                    "purpose": headline,
                    "source_url": rec.get("pdf_url") or "https://www.bseindia.com/",
                },
                default_source_url="https://www.bseindia.com/",
            )
            if norm is not None:
                rows.append(norm)
        return rows

    def _load_inbox(self) -> list[dict[str, Any]]:
        folder = self.inbox_dir / "board_meetings"
        rows: list[dict[str, Any]] = []
        for path in iter_inbox_files(folder, (".csv", ".json")):
            if path.suffix.lower() == ".json":
                payload = json.loads(path.read_text(encoding="utf-8"))
                items = payload if isinstance(payload, list) else payload.get("meetings", [])
            else:
                items = parse_csv_rows(path.read_text(encoding="utf-8", errors="replace"))
            for item in items:
                norm = _normalize_meeting_row(
                    item,
                    default_source_url="https://www.nseindia.com/companies-listing/corporate-filings-board-meetings",
                )
                if norm is not None:
                    rows.append(norm)
        return rows

    def update(self, store_dir: Path, as_of_utc: datetime) -> tuple[Path, int]:
        out_path = store_dir / self.relative_path
        frames: list[pl.DataFrame] = []
        if out_path.exists():
            frames.append(pl.read_parquet(out_path))

        new_rows = self._fetch_live_nse(as_of_utc.date())
        new_rows.extend(self._load_bse_announcements(store_dir))
        new_rows.extend(self._load_inbox())

        if new_rows:
            frames.append(pl.DataFrame(new_rows, schema=BOARD_MEETINGS_SCHEMA))

        if frames:
            df = (
                pl.concat(frames, how="vertical")
                .unique(subset=["ticker", "meeting_date"], keep="last")
                .sort(["meeting_date", "ticker"])
            )
        else:
            df = pl.DataFrame(schema=BOARD_MEETINGS_SCHEMA)

        atomic_write_parquet(out_path, df)
        return out_path, df.height
