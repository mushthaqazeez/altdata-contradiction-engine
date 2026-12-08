"""Compiles config/tender_tracker_map.json into store/tender_entity_mapping.parquet."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

from contracts import DATA_LAKE_CONFIG_DIR
from open_data_lake.updaters._common import atomic_write_parquet
from open_data_lake.updaters.base import BaseDatasetUpdater

TENDER_ENTITY_SCHEMA: dict[str, pl.DataType] = {
    "ticker": pl.Utf8,
    "bidder_aliases": pl.List(pl.Utf8),
    "sector_niche": pl.Utf8,
    "trailing_annual_rev_cr": pl.Float64,
    "historical_ebitda_margin_pct": pl.Float64,
    "typical_receivable_days": pl.Float64,
}


class TenderEntityMappingUpdater(BaseDatasetUpdater):
    """Publishes tracked public-procurement equity bidder aliases and financials."""

    dataset_id = "tender_entity_mapping"
    source_name = "OPEN_DATA_LAKE_TENDER_CONFIG"
    file_format = "parquet"
    relative_path = "tender_entity_mapping.parquet"
    freshness_ttl_hours = 168

    def __init__(self, config_dir: Path | None = None) -> None:
        self.config_dir = config_dir or DATA_LAKE_CONFIG_DIR

    def update(self, store_dir: Path, as_of_utc: datetime) -> tuple[Path, int]:
        config_path = self.config_dir / "tender_tracker_map.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Tender tracker config not found at {config_path}")

        entries: list[dict[str, Any]] = json.loads(config_path.read_text(encoding="utf-8"))
        rows: list[dict[str, Any]] = []
        for item in entries:
            rows.append(
                {
                    "ticker": str(item["ticker"]).strip().upper(),
                    "bidder_aliases": [str(a).strip().upper() for a in item.get("bidder_aliases", []) if str(a).strip()],
                    "sector_niche": str(item.get("sector_niche", "GENERAL_EPC")).strip().upper(),
                    "trailing_annual_rev_cr": float(item["trailing_annual_rev_cr"]),
                    "historical_ebitda_margin_pct": float(item["historical_ebitda_margin_pct"]),
                    "typical_receivable_days": float(item["typical_receivable_days"]),
                }
            )

        df = (
            pl.DataFrame(rows, schema=TENDER_ENTITY_SCHEMA).sort("ticker")
            if rows
            else pl.DataFrame(schema=TENDER_ENTITY_SCHEMA)
        )
        out_path = store_dir / self.relative_path
        atomic_write_parquet(out_path, df)
        return out_path, df.height
