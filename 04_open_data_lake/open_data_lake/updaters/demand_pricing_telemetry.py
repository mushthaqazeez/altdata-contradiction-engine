"""Observed channel demand & pricing telemetry updater from inbox/demand_telemetry drops."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

from contracts import DATA_LAKE_INBOX_DIR
from open_data_lake.updaters._common import (
    atomic_write_parquet,
    clean_float,
    clean_str,
    parse_csv_rows,
    parse_trade_date,
)
from open_data_lake.updaters.base import BaseDatasetUpdater, iter_inbox_files

DEMAND_TELEMETRY_SCHEMA: dict[str, pl.DataType] = {
    "obs_date": pl.Date,
    "ticker": pl.Utf8,
    "channel": pl.Utf8,
    "region_tier": pl.Utf8,
    "sku_or_asin": pl.Utf8,
    "raw_bsr": pl.Float64,
    "stockout_pct": pl.Float64,
    "dispatch_volume": pl.Float64,
    "mrp_inr": pl.Float64,
    "realized_price_inr": pl.Float64,
    "proxy_weight": pl.Float64,
}

DEDUP_KEYS: list[str] = ["obs_date", "ticker", "channel", "region_tier", "sku_or_asin"]


def _normalize_telemetry_row(raw: dict[str, Any]) -> dict[str, Any] | None:
    obs_raw = clean_str(raw.get("obs_date"))
    ticker = (clean_str(raw.get("ticker")) or "").upper()
    channel = (clean_str(raw.get("channel")) or "").upper()
    if not obs_raw or not ticker or not channel:
        return None
    obs_dt = parse_trade_date(obs_raw)
    region = (clean_str(raw.get("region_tier")) or "ALL_INDIA").upper()
    sku = clean_str(raw.get("sku_or_asin")) or "DEFAULT"
    proxy_w = clean_float(raw.get("proxy_weight"))
    return {
        "obs_date": obs_dt,
        "ticker": ticker,
        "channel": channel,
        "region_tier": region,
        "sku_or_asin": sku,
        "raw_bsr": clean_float(raw.get("raw_bsr")),
        "stockout_pct": clean_float(raw.get("stockout_pct")),
        "dispatch_volume": clean_float(raw.get("dispatch_volume")),
        "mrp_inr": clean_float(raw.get("mrp_inr")),
        "realized_price_inr": clean_float(raw.get("realized_price_inr")),
        "proxy_weight": proxy_w if proxy_w is not None else 1.0,
    }


class DemandPricingTelemetryUpdater(BaseDatasetUpdater):
    """Ingests observed marketplace BSR, Q-commerce darkstore, and physical dispatch telemetry."""

    dataset_id = "demand_pricing_telemetry"
    source_name = "OPEN_DATA_LAKE_DEMAND_TELEMETRY"
    file_format = "parquet"
    relative_path = "demand_pricing_telemetry.parquet"
    freshness_ttl_hours = 48

    def __init__(self, inbox_dir: Path | None = None) -> None:
        self.inbox_dir = inbox_dir or DATA_LAKE_INBOX_DIR

    def update(self, store_dir: Path, as_of_utc: datetime) -> tuple[Path, int]:
        out_path = store_dir / self.relative_path
        frames: list[pl.DataFrame] = []
        if out_path.exists():
            frames.append(pl.read_parquet(out_path))

        new_rows: list[dict[str, Any]] = []
        folder = self.inbox_dir / "demand_telemetry"
        for path in iter_inbox_files(folder, (".csv", ".json")):
            if path.suffix.lower() == ".json":
                payload = json.loads(path.read_text(encoding="utf-8"))
                items = payload if isinstance(payload, list) else payload.get("records", [])
            else:
                items = parse_csv_rows(path.read_text(encoding="utf-8", errors="replace"))
            for item in items:
                norm = _normalize_telemetry_row(item)
                if norm is not None:
                    new_rows.append(norm)

        if new_rows:
            frames.append(pl.DataFrame(new_rows, schema=DEMAND_TELEMETRY_SCHEMA))

        if frames:
            df = (
                pl.concat(frames, how="vertical")
                .unique(subset=DEDUP_KEYS, keep="last")
                .sort(["obs_date", "ticker", "channel", "sku_or_asin"])
            )
        else:
            df = pl.DataFrame(schema=DEMAND_TELEMETRY_SCHEMA)

        atomic_write_parquet(out_path, df)
        return out_path, df.height
