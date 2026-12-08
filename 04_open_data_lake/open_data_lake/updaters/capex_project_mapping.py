"""Compiles config/capex_tracker_map.json into store/capex_project_mapping.parquet."""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import polars as pl

from contracts import DATA_LAKE_CONFIG_DIR
from open_data_lake.updaters._common import atomic_write_parquet
from open_data_lake.updaters.base import BaseDatasetUpdater

CAPEX_PROJECT_SCHEMA: dict[str, pl.DataType] = {
    "project_id": pl.Utf8,
    "ticker": pl.Utf8,
    "company_aliases": pl.List(pl.Utf8),
    "iec_codes": pl.List(pl.Utf8),
    "project_name": pl.Utf8,
    "plant_location": pl.Utf8,
    "plant_state": pl.Utf8,
    "guided_cod": pl.Date,
    "capex_inr_cr": pl.Float64,
    "capacity_addition_pct": pl.Float64,
    "trailing_annual_rev_cr": pl.Float64,
    "cwip_to_gross_block_pct": pl.Float64,
    "expected_asset_turn": pl.Float64,
    "requires_ec_clearance": pl.Boolean,
    "requires_imported_machinery": pl.Boolean,
    "capex_hs_codes": pl.List(pl.Utf8),
    "feedstock_hs_codes": pl.List(pl.Utf8),
}


class CapexProjectMappingUpdater(BaseDatasetUpdater):
    """Publishes tracked CWIP & industrial capex project metadata to the Open Data Lake."""

    dataset_id = "capex_project_mapping"
    source_name = "OPEN_DATA_LAKE_CAPEX_CONFIG"
    file_format = "parquet"
    relative_path = "capex_project_mapping.parquet"
    freshness_ttl_hours = 168

    def __init__(self, config_dir: Path | None = None) -> None:
        self.config_dir = config_dir or DATA_LAKE_CONFIG_DIR

    def update(self, store_dir: Path, as_of_utc: datetime) -> tuple[Path, int]:
        config_path = self.config_dir / "capex_tracker_map.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Capex tracker config not found at {config_path}")

        entries: list[dict[str, Any]] = json.loads(config_path.read_text(encoding="utf-8"))
        rows: list[dict[str, Any]] = []
        for item in entries:
            guided_raw = item.get("guided_cod")
            rows.append(
                {
                    "project_id": str(item["project_id"]).strip(),
                    "ticker": str(item["ticker"]).strip().upper(),
                    "company_aliases": [str(a).strip().upper() for a in item.get("company_aliases", []) if str(a).strip()],
                    "iec_codes": [str(c).strip().upper() for c in item.get("iec_codes", []) if str(c).strip()],
                    "project_name": str(item["project_name"]).strip(),
                    "plant_location": str(item["plant_location"]).strip(),
                    "plant_state": str(item.get("plant_state", "")).strip().upper(),
                    "guided_cod": date.fromisoformat(guided_raw) if guided_raw else None,
                    "capex_inr_cr": float(item["capex_inr_cr"]),
                    "capacity_addition_pct": float(item["capacity_addition_pct"]),
                    "trailing_annual_rev_cr": float(item["trailing_annual_rev_cr"]) if item.get("trailing_annual_rev_cr") is not None else None,
                    "cwip_to_gross_block_pct": float(item["cwip_to_gross_block_pct"]) if item.get("cwip_to_gross_block_pct") is not None else None,
                    "expected_asset_turn": float(item["expected_asset_turn"]) if item.get("expected_asset_turn") is not None else None,
                    "requires_ec_clearance": bool(item.get("requires_ec_clearance", True)),
                    "requires_imported_machinery": bool(item.get("requires_imported_machinery", True)),
                    "capex_hs_codes": [str(h).strip() for h in item.get("capex_hs_codes", []) if str(h).strip()],
                    "feedstock_hs_codes": [str(h).strip() for h in item.get("feedstock_hs_codes", []) if str(h).strip()],
                }
            )

        df = (
            pl.DataFrame(rows, schema=CAPEX_PROJECT_SCHEMA).sort(["ticker", "project_id"])
            if rows
            else pl.DataFrame(schema=CAPEX_PROJECT_SCHEMA)
        )
        out_path = store_dir / self.relative_path
        atomic_write_parquet(out_path, df)
        return out_path, df.height
