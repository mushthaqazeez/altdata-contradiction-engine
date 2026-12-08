"""Live BSE Corporate Announcements REST API updater with equity_master join enrichment."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from contracts import DATA_LAKE_INBOX_DIR
from open_data_lake.http_client import HttpFetchError, ResilientHttpClient
from open_data_lake.updaters._common import (
    atomic_write_parquet,
    clean_str,
    parse_bse_timestamp_utc,
    parse_csv_rows,
)
from open_data_lake.updaters.base import BaseDatasetUpdater, iter_inbox_files

logger = logging.getLogger(__name__)

BSE_HOME_URL = "https://www.bseindia.com/"
BSE_ANNOUNCEMENTS_URL = "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w"
BSE_ATTACH_BASE_URL = "https://www.bseindia.com/xml-data/corpfiling/AttachLive/"
BSE_HEADERS: dict[str, str] = {
    "Origin": "https://www.bseindia.com",
    "Referer": "https://www.bseindia.com/",
    "Accept": "application/json, text/plain, */*",
}

NSE_HOME_URL = "https://www.nseindia.com/"
NSE_ANNOUNCEMENTS_URL = "https://www.nseindia.com/api/corporate-announcements"
NSE_API_HEADERS: dict[str, str] = {
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.nseindia.com/companies-listing/corporate-filings-announcements",
}

ANNOUNCEMENTS_SCHEMA: dict[str, pl.DataType] = {
    "announcement_id": pl.Utf8,
    "published_at_utc": pl.Datetime("us", "UTC"),
    "bse_scrip_code": pl.Utf8,
    "ticker": pl.Utf8,
    "isin": pl.Utf8,
    "company_name": pl.Utf8,
    "category": pl.Utf8,
    "subcategory": pl.Utf8,
    "headline": pl.Utf8,
    "pdf_url": pl.Utf8,
}


def _normalize_bse_row(raw: dict[str, Any]) -> dict[str, Any] | None:
    ann_id = clean_str(raw.get("NEWSID") or raw.get("announcement_id"))
    if not ann_id:
        return None
    scrip_code = clean_str(raw.get("SCRIP_CD") or raw.get("bse_scrip_code")) or ""
    company_name = clean_str(raw.get("SLONGNAME") or raw.get("company_name")) or ""
    category = clean_str(raw.get("CATEGORYNAME") or raw.get("category")) or "CORPORATE_ANNOUNCEMENT"
    subcategory = clean_str(raw.get("SUBCATNAME") or raw.get("subcategory"))
    headline = clean_str(raw.get("HEADLINE") or raw.get("NEWSSUB") or raw.get("headline")) or ""
    dt_raw = clean_str(raw.get("NEWS_DT") or raw.get("DT_TM") or raw.get("DissemDT") or raw.get("published_at_utc"))
    published_utc = parse_bse_timestamp_utc(dt_raw)

    attachment = clean_str(raw.get("ATTACHMENTNAME"))
    pdf_url = clean_str(raw.get("pdf_url"))
    if pdf_url is None and attachment is not None:
        pdf_url = f"{BSE_ATTACH_BASE_URL}{attachment.lstrip('/')}"

    return {
        "announcement_id": ann_id,
        "published_at_utc": published_utc,
        "bse_scrip_code": scrip_code,
        "ticker": clean_str(raw.get("ticker")),
        "isin": clean_str(raw.get("isin")),
        "company_name": company_name,
        "category": category,
        "subcategory": subcategory,
        "headline": headline,
        "pdf_url": pdf_url,
    }


def _normalize_nse_row(raw: dict[str, Any]) -> dict[str, Any] | None:
    ticker_raw = clean_str(raw.get("symbol") or raw.get("ticker"))
    ticker = ticker_raw.upper() if ticker_raw else None
    headline = (
        clean_str(raw.get("attchmntText") or raw.get("headline") or raw.get("subject") or raw.get("desc"))
        or ""
    )
    if not ticker and not headline:
        return None
    dt_raw = clean_str(
        raw.get("sort_date") or raw.get("an_dt") or raw.get("exchdisstime") or raw.get("published_at_utc")
    )
    published_utc = parse_bse_timestamp_utc(dt_raw)
    seq_id = clean_str(raw.get("seq_id") or raw.get("announcement_id"))
    if seq_id:
        ann_id = seq_id if seq_id.upper().startswith("NSE-") else f"NSE-{seq_id}"
    else:
        ann_id = f"NSE-{ticker or 'UNK'}-{published_utc.strftime('%Y%m%d%H%M%S')}-{headline[:24]}"
    isin_raw = clean_str(raw.get("sm_isin") or raw.get("isin"))
    isin = isin_raw.upper() if isin_raw else None
    company_name = clean_str(raw.get("sm_name") or raw.get("company_name")) or (ticker or "")
    category = clean_str(raw.get("desc") or raw.get("category")) or "CORPORATE_ANNOUNCEMENT"
    subcategory = clean_str(raw.get("smIndustry") or raw.get("subcategory"))
    pdf_url = clean_str(raw.get("attchmntFile") or raw.get("pdf_url"))

    return {
        "announcement_id": ann_id,
        "published_at_utc": published_utc,
        "bse_scrip_code": "",
        "ticker": ticker,
        "isin": isin,
        "company_name": company_name,
        "category": category,
        "subcategory": subcategory,
        "headline": headline,
        "pdf_url": pdf_url,
    }


class ExchangeAnnouncementsUpdater(BaseDatasetUpdater):
    """Fetches BSE Corporate Announcements in date chunks and enriches via equity_master.parquet."""

    dataset_id = "exchange_announcements"
    source_name = "BSE_CORP_ANNOUNCEMENTS_API"
    file_format = "parquet"
    relative_path = "exchange_announcements.parquet"
    freshness_ttl_hours = 24

    def __init__(
        self,
        ann_days: int = 30,
        chunk_days: int = 7,
        max_pages_per_chunk: int = 20,
        http_client: ResilientHttpClient | None = None,
        inbox_dir: Path | None = None,
    ) -> None:
        self.ann_days = ann_days
        self.chunk_days = chunk_days
        self.max_pages_per_chunk = max_pages_per_chunk
        self._http_client = http_client
        self.inbox_dir = inbox_dir or DATA_LAKE_INBOX_DIR

    def _fetch_chunk(
        self,
        client: ResilientHttpClient,
        prev_yyyymmdd: str,
        to_yyyymmdd: str,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for pageno in range(1, self.max_pages_per_chunk + 1):
            params = {
                "pageno": pageno,
                "strCat": -1,
                "strPrevDate": prev_yyyymmdd,
                "strToDate": to_yyyymmdd,
                "strSearch": "P",
                "strType": "C",
                "subcategory": -1,
            }
            payload = client.get_json(BSE_ANNOUNCEMENTS_URL, params=params, headers=BSE_HEADERS)
            table = payload.get("Table", []) if isinstance(payload, dict) else []
            if not table:
                break
            for item in table:
                normalized = _normalize_bse_row(item)
                if normalized is not None:
                    rows.append(normalized)
            if len(table) < 50:
                break
        return rows

    def _fetch_nse_chunk(
        self,
        client: ResilientHttpClient,
        from_ddmmyyyy: str,
        to_ddmmyyyy: str,
    ) -> list[dict[str, Any]]:
        params = {
            "index": "equities",
            "from_date": from_ddmmyyyy,
            "to_date": to_ddmmyyyy,
        }
        payload = client.get_json(NSE_ANNOUNCEMENTS_URL, params=params, headers=NSE_API_HEADERS)
        items = payload if isinstance(payload, list) else (payload.get("data", []) if isinstance(payload, dict) else [])
        rows: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            normalized = _normalize_nse_row(item)
            if normalized is not None:
                rows.append(normalized)
        return rows

    def _load_inbox_announcements(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for json_file in iter_inbox_files(self.inbox_dir, (".json",)):
            if not json_file.name.startswith("bse_announcements_"):
                continue
            data = json.loads(json_file.read_text(encoding="utf-8"))
            items = data.get("Table", data) if isinstance(data, dict) else data
            if isinstance(items, list):
                for item in items:
                    normalized = _normalize_bse_row(item)
                    if normalized is not None:
                        rows.append(normalized)
        for csv_file in iter_inbox_files(self.inbox_dir, (".csv",)):
            if not csv_file.name.startswith("bse_announcements_"):
                continue
            for raw in parse_csv_rows(csv_file.read_text(encoding="utf-8", errors="replace")):
                normalized = _normalize_bse_row(raw)
                if normalized is not None:
                    rows.append(normalized)
        return rows

    def _enrich_with_equity_master(self, df: pl.DataFrame, store_dir: Path) -> pl.DataFrame:
        if df.is_empty():
            return df
        eq_path = store_dir / "equity_master.parquet"
        if not eq_path.exists():
            return df
        eq_df = pl.read_parquet(eq_path)
        if eq_df.is_empty():
            return df

        by_bse = (
            eq_df.filter(pl.col("bse_scrip_code").is_not_null() & (pl.col("bse_scrip_code") != ""))
            .select(["bse_scrip_code", pl.col("ticker").alias("eq_ticker"), pl.col("isin").alias("eq_isin")])
            .unique(subset=["bse_scrip_code"], keep="first")
        )
        enriched = df.join(by_bse, on="bse_scrip_code", how="left")
        enriched = enriched.with_columns(
            pl.coalesce([pl.col("ticker"), pl.col("eq_ticker")]).alias("ticker"),
            pl.coalesce([pl.col("isin"), pl.col("eq_isin")]).alias("isin"),
        ).drop(["eq_ticker", "eq_isin"])

        # Fallback join on normalized company_name for rows still missing ticker
        by_name = (
            eq_df.with_columns(
                pl.col("company_name").str.to_uppercase().str.strip_chars().alias("_norm_name")
            )
            .select(["_norm_name", pl.col("ticker").alias("name_ticker"), pl.col("isin").alias("name_isin")])
            .unique(subset=["_norm_name"], keep="first")
        )
        enriched = (
            enriched.with_columns(
                pl.col("company_name").str.to_uppercase().str.strip_chars().alias("_norm_name")
            )
            .join(by_name, on="_norm_name", how="left")
            .with_columns(
                pl.coalesce([pl.col("ticker"), pl.col("name_ticker")]).alias("ticker"),
                pl.coalesce([pl.col("isin"), pl.col("name_isin")]).alias("isin"),
            )
            .drop(["_norm_name", "name_ticker", "name_isin"])
        )
        return enriched

    def update(self, store_dir: Path, as_of_utc: datetime) -> tuple[Path, int]:
        out_path = store_dir / self.relative_path
        end_date = as_of_utc.date()
        start_date = end_date - timedelta(days=max(0, self.ann_days - 1))

        chunks: list[tuple[date, date]] = []
        cur = start_date
        while cur <= end_date:
            chunk_end = min(end_date, cur + timedelta(days=self.chunk_days - 1))
            chunks.append((cur, chunk_end))
            cur = chunk_end + timedelta(days=1)

        fetched_rows: list[dict[str, Any]] = []
        any_http_failure = False

        def _warmup(client: ResilientHttpClient, url: str) -> None:
            try:
                client.get_text(url, allow_404=True)
            except HttpFetchError:
                pass

        def _run_chunks(client: ResilientHttpClient) -> None:
            nonlocal any_http_failure
            _warmup(client, BSE_HOME_URL)
            for c_start, c_end in chunks:
                prev_dt = c_start.strftime("%Y%m%d")
                to_dt = c_end.strftime("%Y%m%d")
                try:
                    fetched_rows.extend(self._fetch_chunk(client, prev_dt, to_dt))
                except HttpFetchError as exc:
                    any_http_failure = True
                    logger.warning("BSE announcements chunk %s-%s failed (%s).", prev_dt, to_dt, exc)

            _warmup(client, NSE_HOME_URL)
            for c_start, c_end in chunks:
                nse_from = c_start.strftime("%d-%m-%Y")
                nse_to = c_end.strftime("%d-%m-%Y")
                try:
                    fetched_rows.extend(self._fetch_nse_chunk(client, nse_from, nse_to))
                except HttpFetchError as exc:
                    any_http_failure = True
                    logger.warning("NSE announcements chunk %s-%s failed (%s).", nse_from, nse_to, exc)

        if self._http_client is not None:
            _run_chunks(self._http_client)
        else:
            with ResilientHttpClient() as client:
                _run_chunks(client)

        if any_http_failure or not fetched_rows:
            fetched_rows.extend(self._load_inbox_announcements())

        new_df = (
            pl.DataFrame(fetched_rows, schema=ANNOUNCEMENTS_SCHEMA)
            if fetched_rows
            else pl.DataFrame(schema=ANNOUNCEMENTS_SCHEMA)
        )

        if out_path.exists():
            existing_df = pl.read_parquet(out_path)
            if not existing_df.is_empty():
                combined = pl.concat([existing_df.cast(ANNOUNCEMENTS_SCHEMA), new_df], how="vertical")
            else:
                combined = new_df
        else:
            combined = new_df

        if not combined.is_empty():
            combined = combined.unique(subset=["announcement_id"], keep="last")
            combined = self._enrich_with_equity_master(combined, store_dir)
            combined = combined.sort("published_at_utc", descending=True)

        atomic_write_parquet(out_path, combined)
        return out_path, combined.height
