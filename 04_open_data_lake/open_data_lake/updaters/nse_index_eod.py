"""Live NSE Index EOD incremental updater (ind_close_all_DDMMYYYY.csv)."""

from __future__ import annotations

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
    clean_float,
    clean_str,
    compute_incremental_weekdays,
    parse_csv_rows,
    parse_trade_date,
)
from open_data_lake.updaters.base import BaseDatasetUpdater, iter_inbox_files

logger = logging.getLogger(__name__)

NSE_INDEX_URL_TEMPLATE = "https://nsearchives.nseindia.com/content/indices/ind_close_all_{ddmmyyyy}.csv"
INDEX_FILENAME_RE = re.compile(r"ind_close_all_(\d{8})\.csv$", re.IGNORECASE)

INDEX_EOD_SCHEMA: dict[str, pl.DataType] = {
    "trade_date": pl.Date,
    "index_name": pl.Utf8,
    "close_value": pl.Float64,
    "pct_change": pl.Float64,
}


def _parse_index_csv(csv_text: str, fallback_date: date) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in parse_csv_rows(csv_text):
        index_name = (clean_str(row.get("Index Name")) or clean_str(row.get("INDEX NAME")) or "").upper()
        if not index_name:
            continue
        close_val = clean_float(row.get("Closing Index Value") or row.get("CLOSING INDEX VALUE"))
        if close_val is None:
            continue
        trade_dt = parse_trade_date(
            row.get("Index Date") or row.get("INDEX DATE"),
            fallback=fallback_date,
        )
        pct_change = clean_float(row.get("Change(%)") or row.get("CHANGE(%)"))
        records.append(
            {
                "trade_date": trade_dt,
                "index_name": index_name,
                "close_value": close_val,
                "pct_change": pct_change,
            }
        )
    return records


class NseIndexEodUpdater(BaseDatasetUpdater):
    """Incrementally fetches NSE ind_close_all_DDMMYYYY.csv across sectoral & broad indices."""

    dataset_id = "nse_index_eod"
    source_name = "NSE_IND_CLOSE_ALL"
    file_format = "parquet"
    relative_path = "nse_index_eod.parquet"
    freshness_ttl_hours = 36

    def __init__(
        self,
        lookback_days: int = 130,
        http_client: ResilientHttpClient | None = None,
        inbox_dir: Path | None = None,
        full_backfill: bool = False,
    ) -> None:
        self.lookback_days = lookback_days
        self._http_client = http_client
        self.inbox_dir = inbox_dir or DATA_LAKE_INBOX_DIR
        self.full_backfill = full_backfill

    def _fetch_date_csv(self, client: ResilientHttpClient, target_date: date) -> str | None:
        ddmmyyyy = target_date.strftime("%d%m%Y")
        url = NSE_INDEX_URL_TEMPLATE.format(ddmmyyyy=ddmmyyyy)
        inbox_file = self.inbox_dir / f"ind_close_all_{ddmmyyyy}.csv"
        try:
            text = client.get_text(url, allow_404=True)
            if text is not None:
                return text
            if inbox_file.exists():
                return inbox_file.read_text(encoding="utf-8", errors="replace")
            return None
        except HttpFetchError as exc:
            logger.warning("Index EOD HTTP failed for %s (%s); checking inbox.", target_date, exc)
            if inbox_file.exists():
                return inbox_file.read_text(encoding="utf-8", errors="replace")
            return None

    def _load_unmatched_inbox_files(self, already_fetched_dates: set[date]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for path in iter_inbox_files(self.inbox_dir, (".csv",)):
            if not path.name.lower().startswith("ind_close_all_"):
                continue
            match = INDEX_FILENAME_RE.search(path.name)
            if not match:
                continue
            file_dt = datetime.strptime(match.group(1), "%d%m%Y").date()
            if file_dt in already_fetched_dates:
                continue
            rows.extend(_parse_index_csv(path.read_text(encoding="utf-8", errors="replace"), file_dt))
        return rows

    def update(self, store_dir: Path, as_of_utc: datetime) -> tuple[Path, int]:
        out_path = store_dir / self.relative_path
        end_date = as_of_utc.date()
        target_start_date = end_date - timedelta(days=self.lookback_days)

        existing_df: pl.DataFrame | None = None
        existing_min: date | None = None
        existing_max: date | None = None
        if out_path.exists():
            existing_df = pl.read_parquet(out_path)
            if not existing_df.is_empty():
                existing_min = existing_df["trade_date"].min()
                existing_max = existing_df["trade_date"].max()

        missing_weekdays = compute_incremental_weekdays(
            existing_min,
            existing_max,
            target_start_date,
            end_date,
            full_backfill=self.full_backfill,
        )
        new_records: list[dict[str, Any]] = []
        fetched_dates: set[date] = set()

        if missing_weekdays:
            if self._http_client is not None:
                for day in missing_weekdays:
                    csv_text = self._fetch_date_csv(self._http_client, day)
                    if csv_text:
                        new_records.extend(_parse_index_csv(csv_text, day))
                        fetched_dates.add(day)
            else:
                with ResilientHttpClient() as client:
                    for day in missing_weekdays:
                        csv_text = self._fetch_date_csv(client, day)
                        if csv_text:
                            new_records.extend(_parse_index_csv(csv_text, day))
                            fetched_dates.add(day)

            existing_dates: set[date] = set()
            if existing_df is not None and not existing_df.is_empty():
                existing_dates = set(existing_df["trade_date"].unique().to_list())
            new_records.extend(self._load_unmatched_inbox_files(fetched_dates | existing_dates))

        new_df = (
            pl.DataFrame(new_records, schema=INDEX_EOD_SCHEMA)
            if new_records
            else pl.DataFrame(schema=INDEX_EOD_SCHEMA)
        )

        if existing_df is not None and not existing_df.is_empty():
            combined = pl.concat([existing_df.cast(INDEX_EOD_SCHEMA), new_df], how="vertical")
        else:
            combined = new_df

        if not combined.is_empty():
            combined = (
                combined.unique(subset=["trade_date", "index_name"], keep="last")
                .sort(["index_name", "trade_date"])
            )

        atomic_write_parquet(out_path, combined)
        return out_path, combined.height
