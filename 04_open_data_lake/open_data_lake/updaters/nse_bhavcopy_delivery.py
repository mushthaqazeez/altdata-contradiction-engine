"""Live NSE Full Bhavcopy + Deliverable Data incremental updater."""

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
    clean_int,
    clean_str,
    compute_incremental_weekdays,
    parse_csv_rows,
    parse_trade_date,
)
from open_data_lake.updaters.base import BaseDatasetUpdater, iter_inbox_files

logger = logging.getLogger(__name__)

NSE_BHAVCOPY_URL_TEMPLATE = "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{ddmmyyyy}.csv"
FILENAME_DATE_RE = re.compile(r"sec_bhavdata_full_(\d{8})\.csv$", re.IGNORECASE)

BHAVCOPY_SCHEMA: dict[str, pl.DataType] = {
    "trade_date": pl.Date,
    "ticker": pl.Utf8,
    "series": pl.Utf8,
    "open_price": pl.Float64,
    "high_price": pl.Float64,
    "low_price": pl.Float64,
    "close_price": pl.Float64,
    "prev_close": pl.Float64,
    "total_traded_qty": pl.Int64,
    "turnover_lacs": pl.Float64,
    "delivery_qty": pl.Int64,
    "delivery_pct": pl.Float64,
}


def _parse_bhavcopy_csv(csv_text: str, fallback_date: date) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in parse_csv_rows(csv_text):
        series = (clean_str(row.get("SERIES")) or "").upper()
        if series != "EQ":
            continue
        ticker = (clean_str(row.get("SYMBOL")) or "").upper()
        if not ticker:
            continue
        trade_dt = parse_trade_date(row.get("DATE1"), fallback=fallback_date)
        records.append(
            {
                "trade_date": trade_dt,
                "ticker": ticker,
                "series": "EQ",
                "open_price": clean_float(row.get("OPEN_PRICE")),
                "high_price": clean_float(row.get("HIGH_PRICE")),
                "low_price": clean_float(row.get("LOW_PRICE")),
                "close_price": clean_float(row.get("CLOSE_PRICE")),
                "prev_close": clean_float(row.get("PREV_CLOSE")),
                "total_traded_qty": clean_int(row.get("TTL_TRD_QNTY")),
                "turnover_lacs": clean_float(row.get("TURNOVER_LACS")),
                "delivery_qty": clean_int(row.get("DELIV_QTY")),
                "delivery_pct": clean_float(row.get("DELIV_PER")),
            }
        )
    return records


class NseBhavcopyDeliveryUpdater(BaseDatasetUpdater):
    """Incrementally fetches NSE sec_bhavdata_full_DDMMYYYY.csv across all EQ symbols."""

    dataset_id = "nse_bhavcopy_delivery"
    source_name = "NSE_SEC_BHAVDATA_FULL"
    file_format = "parquet"
    relative_path = "nse_bhavcopy_delivery.parquet"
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
        url = NSE_BHAVCOPY_URL_TEMPLATE.format(ddmmyyyy=ddmmyyyy)
        inbox_file = self.inbox_dir / f"sec_bhavdata_full_{ddmmyyyy}.csv"
        try:
            text = client.get_text(url, allow_404=True)
            if text is not None:
                return text
            # 404 usually means NSE holiday; still check inbox just in case an override file was dropped.
            if inbox_file.exists():
                return inbox_file.read_text(encoding="utf-8", errors="replace")
            return None
        except HttpFetchError as exc:
            logger.warning("Bhavcopy HTTP failed for %s (%s); checking inbox.", target_date, exc)
            if inbox_file.exists():
                return inbox_file.read_text(encoding="utf-8", errors="replace")
            return None

    def _load_unmatched_inbox_files(self, already_fetched_dates: set[date]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for path in iter_inbox_files(self.inbox_dir, (".csv",)):
            if not path.name.lower().startswith("sec_bhavdata_full_"):
                continue
            match = FILENAME_DATE_RE.search(path.name)
            if not match:
                continue
            file_dt = datetime.strptime(match.group(1), "%d%m%Y").date()
            if file_dt in already_fetched_dates:
                continue
            rows.extend(_parse_bhavcopy_csv(path.read_text(encoding="utf-8", errors="replace"), file_dt))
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
                        new_records.extend(_parse_bhavcopy_csv(csv_text, day))
                        fetched_dates.add(day)
            else:
                with ResilientHttpClient() as client:
                    for day in missing_weekdays:
                        csv_text = self._fetch_date_csv(client, day)
                        if csv_text:
                            new_records.extend(_parse_bhavcopy_csv(csv_text, day))
                            fetched_dates.add(day)

            # Fallback: pick up any extra inbox files not yet covered by existing data
            existing_dates: set[date] = set()
            if existing_df is not None and not existing_df.is_empty():
                existing_dates = set(existing_df["trade_date"].unique().to_list())
            new_records.extend(self._load_unmatched_inbox_files(fetched_dates | existing_dates))

        new_df = (
            pl.DataFrame(new_records, schema=BHAVCOPY_SCHEMA)
            if new_records
            else pl.DataFrame(schema=BHAVCOPY_SCHEMA)
        )

        if existing_df is not None and not existing_df.is_empty():
            combined = pl.concat([existing_df.cast(BHAVCOPY_SCHEMA), new_df], how="vertical")
        else:
            combined = new_df

        if not combined.is_empty():
            combined = (
                combined.unique(subset=["trade_date", "ticker"], keep="last")
                .sort(["ticker", "trade_date"])
            )

        atomic_write_parquet(out_path, combined)
        return out_path, combined.height
