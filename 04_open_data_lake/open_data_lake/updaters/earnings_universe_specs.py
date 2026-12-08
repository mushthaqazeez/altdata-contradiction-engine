"""Compiles config/earnings_universe_map.json into store/earnings_universe_specs.parquet."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

from contracts import DATA_LAKE_CONFIG_DIR
from open_data_lake.updaters._common import atomic_write_parquet
from open_data_lake.updaters.base import BaseDatasetUpdater

EARNINGS_UNIVERSE_SCHEMA: dict[str, pl.DataType] = {
    "ticker": pl.Utf8,
    "sector": pl.Utf8,
    "eligible_for_altdata": pl.Boolean,
    "median_q1_offset_days": pl.Int64,
    "median_q2_offset_days": pl.Int64,
    "median_q3_offset_days": pl.Int64,
    "median_q4_offset_days": pl.Int64,
    "base_dol": pl.Float64,
    "revenue_weight": pl.Float64,
    "fifo_lag_days": pl.Int64,
    "tier1_weight": pl.Float64,
    "iec_codes": pl.List(pl.Utf8),
    "bom_weights_json": pl.Utf8,
}


class EarningsUniverseSpecsUpdater(BaseDatasetUpdater):
    """Publishes observable earnings universe DOL, FIFO lag, IEC, and BOM weight specs."""

    dataset_id = "earnings_universe_specs"
    source_name = "OPEN_DATA_LAKE_EARNINGS_UNIVERSE"
    file_format = "parquet"
    relative_path = "earnings_universe_specs.parquet"
    freshness_ttl_hours = 168

    def __init__(self, config_dir: Path | None = None) -> None:
        self.config_dir = config_dir or DATA_LAKE_CONFIG_DIR

    def update(self, store_dir: Path, as_of_utc: datetime) -> tuple[Path, int]:
        config_path = self.config_dir / "earnings_universe_map.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Earnings universe config not found at {config_path}")

        entries: list[dict[str, Any]] = json.loads(config_path.read_text(encoding="utf-8"))
        rows: list[dict[str, Any]] = []
        for item in entries:
            bom = {
                str(k).strip(): float(v)
                for k, v in (item.get("bom_weights") or {}).items()
            }
            iecs = [str(code).strip().upper() for code in (item.get("iec_codes") or []) if str(code).strip()]
            rows.append(
                {
                    "ticker": str(item["ticker"]).strip().upper(),
                    "sector": str(item["sector"]).strip().upper(),
                    "eligible_for_altdata": bool(item.get("eligible_for_altdata", True)),
                    "median_q1_offset_days": int(item.get("median_q1_offset_days", 30)),
                    "median_q2_offset_days": int(item.get("median_q2_offset_days", 30)),
                    "median_q3_offset_days": int(item.get("median_q3_offset_days", 30)),
                    "median_q4_offset_days": int(item.get("median_q4_offset_days", 42)),
                    "base_dol": float(item.get("base_dol", 1.8)),
                    "revenue_weight": float(item.get("revenue_weight", 0.8)),
                    "fifo_lag_days": int(item.get("fifo_lag_days", 45)),
                    "tier1_weight": float(item.get("tier1_weight", 0.50)),
                    "iec_codes": iecs,
                    "bom_weights_json": json.dumps(bom, sort_keys=True),
                }
            )

        df = (
            pl.DataFrame(rows, schema=EARNINGS_UNIVERSE_SCHEMA).sort("ticker")
            if rows
            else pl.DataFrame(schema=EARNINGS_UNIVERSE_SCHEMA)
        )
        out_path = store_dir / self.relative_path
        atomic_write_parquet(out_path, df)
        return out_path, df.height
