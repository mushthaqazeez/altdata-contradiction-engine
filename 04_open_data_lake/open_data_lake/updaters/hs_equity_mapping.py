"""Compiles config/hs_to_equity_map.json into store/hs_equity_mapping.parquet."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

from contracts import DATA_LAKE_CONFIG_DIR
from open_data_lake.updaters._common import atomic_write_parquet
from open_data_lake.updaters.base import BaseDatasetUpdater

HS_EQUITY_MAPPING_SCHEMA: dict[str, pl.DataType] = {
    "ticker": pl.Utf8,
    "applicant_aliases": pl.List(pl.Utf8),
    "hs_codes": pl.List(pl.Utf8),
    "product_keywords": pl.List(pl.Utf8),
    "company_role": pl.Utf8,
    "revenue_exposure_pct": pl.Float64,
    "target_countries": pl.List(pl.Utf8),
}


class HsEquityMappingUpdater(BaseDatasetUpdater):
    """Publishes HS-code and applicant-alias equity mappings into the Open Data Lake."""

    dataset_id = "hs_equity_mapping"
    source_name = "OPEN_DATA_LAKE_HS_CONFIG"
    file_format = "parquet"
    relative_path = "hs_equity_mapping.parquet"
    freshness_ttl_hours = 168

    def __init__(self, config_dir: Path | None = None) -> None:
        self.config_dir = config_dir or DATA_LAKE_CONFIG_DIR

    def update(self, store_dir: Path, as_of_utc: datetime) -> tuple[Path, int]:
        config_path = self.config_dir / "hs_to_equity_map.json"
        if not config_path.exists():
            raise FileNotFoundError(f"HS equity mapping config not found at {config_path}")

        raw_entries: list[dict[str, Any]] = json.loads(config_path.read_text(encoding="utf-8"))
        rows: list[dict[str, Any]] = []
        for entry in raw_entries:
            rows.append(
                {
                    "ticker": str(entry["ticker"]).strip().upper(),
                    "applicant_aliases": [str(a).strip().upper() for a in entry.get("applicant_aliases", []) if str(a).strip()],
                    "hs_codes": [str(h).strip() for h in entry.get("hs_codes", []) if str(h).strip()],
                    "product_keywords": [str(k).strip().lower() for k in entry.get("product_keywords", []) if str(k).strip()],
                    "company_role": str(entry.get("company_role", "DOMESTIC_PRODUCER")).strip().upper(),
                    "revenue_exposure_pct": (
                        float(entry["revenue_exposure_pct"])
                        if entry.get("revenue_exposure_pct") is not None
                        else None
                    ),
                    "target_countries": [str(c).strip().upper() for c in entry.get("target_countries", []) if str(c).strip()],
                }
            )

        df = (
            pl.DataFrame(rows, schema=HS_EQUITY_MAPPING_SCHEMA).sort("ticker")
            if rows
            else pl.DataFrame(schema=HS_EQUITY_MAPPING_SCHEMA)
        )
        out_path = store_dir / self.relative_path
        atomic_write_parquet(out_path, df)
        return out_path, df.height
