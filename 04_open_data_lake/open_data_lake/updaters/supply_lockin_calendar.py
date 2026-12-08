"""Supply lock-in expiry calendar updater compiling lockin_pe_tracker.json + inbox drops."""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import polars as pl

from contracts import DATA_LAKE_CONFIG_DIR, DATA_LAKE_INBOX_DIR
from open_data_lake.updaters._common import (
    atomic_write_parquet,
    clean_float,
    clean_int,
    clean_str,
    parse_csv_rows,
    parse_trade_date,
)
from open_data_lake.updaters.base import BaseDatasetUpdater, iter_inbox_files

LOCKIN_CALENDAR_SCHEMA: dict[str, pl.DataType] = {
    "lockin_id": pl.Utf8,
    "ticker": pl.Utf8,
    "subtype": pl.Utf8,
    "holder_name": pl.Utf8,
    "seller_archetype": pl.Utf8,
    "fund_vintage_years": pl.Float64,
    "cost_basis_inr": pl.Float64,
    "shares_unlocked": pl.Int64,
    "pct_total_equity": pl.Float64,
    "pct_free_float": pl.Float64,
    "expiry_date": pl.Date,
    "listing_date": pl.Date,
    "estimated_flow_inr_cr": pl.Float64,
    "estimated_moic": pl.Float64,
    "source_url": pl.Utf8,
}


def _normalize_lockin_row(raw: dict[str, Any]) -> dict[str, Any] | None:
    lockin_id = clean_str(raw.get("lockin_id"))
    ticker = (clean_str(raw.get("ticker")) or "").upper()
    if not lockin_id or not ticker:
        return None
    expiry_raw = clean_str(raw.get("expiry_date"))
    if not expiry_raw:
        return None
    expiry_dt = parse_trade_date(expiry_raw)
    listing_raw = clean_str(raw.get("listing_date"))
    listing_dt: date | None = parse_trade_date(listing_raw) if listing_raw else None

    return {
        "lockin_id": lockin_id,
        "ticker": ticker,
        "subtype": (clean_str(raw.get("subtype")) or "PE_LOCKIN").upper(),
        "holder_name": clean_str(raw.get("holder_name")) or "UNKNOWN_HOLDER",
        "seller_archetype": (clean_str(raw.get("seller_archetype")) or "PE_VC_EARLY_VINTAGE").upper(),
        "fund_vintage_years": clean_float(raw.get("fund_vintage_years")),
        "cost_basis_inr": clean_float(raw.get("cost_basis_inr")),
        "shares_unlocked": clean_int(raw.get("shares_unlocked")),
        "pct_total_equity": clean_float(raw.get("pct_total_equity")),
        "pct_free_float": clean_float(raw.get("pct_free_float")) or 1.0,
        "expiry_date": expiry_dt,
        "listing_date": listing_dt,
        "estimated_flow_inr_cr": clean_float(raw.get("estimated_flow_inr_cr")),
        "estimated_moic": clean_float(raw.get("estimated_moic")),
        "source_url": clean_str(raw.get("source_url")) or "https://www.sebi.gov.in/",
    }


class SupplyLockinCalendarUpdater(BaseDatasetUpdater):
    """Publishes tracked IPO anchor & PE/VC lock-in expiry calendar."""

    dataset_id = "supply_lockin_calendar"
    source_name = "OPEN_DATA_LAKE_LOCKIN_CALENDAR"
    file_format = "parquet"
    relative_path = "supply_lockin_calendar.parquet"
    freshness_ttl_hours = 72

    def __init__(
        self,
        inbox_dir: Path | None = None,
        config_dir: Path | None = None,
    ) -> None:
        self.inbox_dir = inbox_dir or DATA_LAKE_INBOX_DIR
        self.config_dir = config_dir or DATA_LAKE_CONFIG_DIR

    def update(self, store_dir: Path, as_of_utc: datetime) -> tuple[Path, int]:
        rows: list[dict[str, Any]] = []
        seed_path = self.config_dir / "lockin_pe_tracker.json"
        if seed_path.exists():
            for raw in json.loads(seed_path.read_text(encoding="utf-8")):
                norm = _normalize_lockin_row(raw)
                if norm is not None:
                    rows.append(norm)

        inbox_folder = self.inbox_dir / "lockin_schedules"
        for path in iter_inbox_files(inbox_folder, (".json", ".csv")):
            if path.suffix.lower() == ".json":
                payload = json.loads(path.read_text(encoding="utf-8"))
                items = payload if isinstance(payload, list) else payload.get("records", [])
            else:
                items = parse_csv_rows(path.read_text(encoding="utf-8", errors="replace"))
            for raw in items:
                norm = _normalize_lockin_row(raw)
                if norm is not None:
                    rows.append(norm)

        df = (
            pl.DataFrame(rows, schema=LOCKIN_CALENDAR_SCHEMA)
            .unique(subset=["lockin_id"], keep="last")
            .sort(["expiry_date", "ticker"])
            if rows
            else pl.DataFrame(schema=LOCKIN_CALENDAR_SCHEMA)
        )
        out_path = store_dir / self.relative_path
        atomic_write_parquet(out_path, df)
        return out_path, df.height
