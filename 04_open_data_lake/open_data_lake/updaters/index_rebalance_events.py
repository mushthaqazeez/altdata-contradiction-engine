"""Index rebalance events updater compiling index_rebalance_seed.json + inbox drops."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

from contracts import DATA_LAKE_CONFIG_DIR, DATA_LAKE_INBOX_DIR
from open_data_lake.updaters._common import (
    atomic_write_parquet,
    clean_float,
    clean_str,
    parse_csv_rows,
    parse_trade_date,
)
from open_data_lake.updaters.base import BaseDatasetUpdater, iter_inbox_files

INDEX_REBALANCE_SCHEMA: dict[str, pl.DataType] = {
    "rebalance_id": pl.Utf8,
    "index_family": pl.Utf8,
    "ticker": pl.Utf8,
    "action_type": pl.Utf8,
    "announcement_date": pl.Date,
    "effective_date": pl.Date,
    "estimated_passive_flow_inr_cr": pl.Float64,
    "source_url": pl.Utf8,
}


def _normalize_rebalance_row(raw: dict[str, Any]) -> dict[str, Any] | None:
    reb_id = clean_str(raw.get("rebalance_id"))
    ticker = (clean_str(raw.get("ticker")) or "").upper()
    ann_raw = clean_str(raw.get("announcement_date"))
    eff_raw = clean_str(raw.get("effective_date"))
    if not reb_id or not ticker or not ann_raw or not eff_raw:
        return None
    return {
        "rebalance_id": reb_id,
        "index_family": (clean_str(raw.get("index_family")) or "MSCI_INDIA").upper(),
        "ticker": ticker,
        "action_type": (clean_str(raw.get("action_type")) or "ADDITION").upper(),
        "announcement_date": parse_trade_date(ann_raw),
        "effective_date": parse_trade_date(eff_raw),
        "estimated_passive_flow_inr_cr": clean_float(raw.get("estimated_passive_flow_inr_cr")) or 100.0,
        "source_url": clean_str(raw.get("source_url")) or "https://www.msci.com/index-review",
    }


class IndexRebalanceEventsUpdater(BaseDatasetUpdater):
    """Publishes MSCI / FTSE / Nifty passive index rebalance events."""

    dataset_id = "index_rebalance_events"
    source_name = "OPEN_DATA_LAKE_INDEX_REBALANCES"
    file_format = "parquet"
    relative_path = "index_rebalance_events.parquet"
    freshness_ttl_hours = 48

    def __init__(
        self,
        inbox_dir: Path | None = None,
        config_dir: Path | None = None,
    ) -> None:
        self.inbox_dir = inbox_dir or DATA_LAKE_INBOX_DIR
        self.config_dir = config_dir or DATA_LAKE_CONFIG_DIR

    def update(self, store_dir: Path, as_of_utc: datetime) -> tuple[Path, int]:
        rows: list[dict[str, Any]] = []
        seed_path = self.config_dir / "index_rebalance_seed.json"
        if seed_path.exists():
            for raw in json.loads(seed_path.read_text(encoding="utf-8")):
                norm = _normalize_rebalance_row(raw)
                if norm is not None:
                    rows.append(norm)

        inbox_folder = self.inbox_dir / "index_rebalances"
        for path in iter_inbox_files(inbox_folder, (".json", ".csv")):
            if path.suffix.lower() == ".json":
                payload = json.loads(path.read_text(encoding="utf-8"))
                items = payload if isinstance(payload, list) else payload.get("records", [])
            else:
                items = parse_csv_rows(path.read_text(encoding="utf-8", errors="replace"))
            for raw in items:
                norm = _normalize_rebalance_row(raw)
                if norm is not None:
                    rows.append(norm)

        df = (
            pl.DataFrame(rows, schema=INDEX_REBALANCE_SCHEMA)
            .unique(subset=["rebalance_id"], keep="last")
            .sort(["effective_date", "ticker"])
            if rows
            else pl.DataFrame(schema=INDEX_REBALANCE_SCHEMA)
        )
        out_path = store_dir / self.relative_path
        atomic_write_parquet(out_path, df)
        return out_path, df.height
