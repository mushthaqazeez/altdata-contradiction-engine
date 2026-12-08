"""Compiles config/counterparty_risk_map.json merged with inbox/counterparty_health overrides."""

from __future__ import annotations

import json
import re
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
)
from open_data_lake.updaters.base import BaseDatasetUpdater, iter_inbox_files

COUNTERPARTY_HEALTH_SCHEMA: dict[str, pl.DataType] = {
    "authority_key": pl.Utf8,
    "authority_aliases": pl.List(pl.Utf8),
    "counterparty_tier": pl.Utf8,
    "avg_receivable_days": pl.Float64,
    "budget_payment_stress_score": pl.Float64,
    "alb_apsd_trigger_discount_pct": pl.Float64,
    "active_dispute_flag": pl.Boolean,
}


def _split_aliases(val: object) -> list[str]:
    if val is None:
        return []
    if isinstance(val, list):
        return [str(v).strip().upper() for v in val if str(v).strip()]
    return [part.strip().upper() for part in re.split(r"[;|,]", str(val)) if part.strip()]


def _parse_bool(val: object) -> bool:
    if isinstance(val, bool):
        return val
    return str(val or "").strip().lower() in ("1", "true", "yes", "y")


def _normalize_counterparty_row(raw: dict[str, Any]) -> dict[str, Any] | None:
    key = (clean_str(raw.get("authority_key")) or "").upper()
    if not key:
        return None
    return {
        "authority_key": key,
        "authority_aliases": _split_aliases(raw.get("authority_aliases")),
        "counterparty_tier": (clean_str(raw.get("counterparty_tier")) or "STATE_DEPT_HIGH_STRESS").upper(),
        "avg_receivable_days": clean_float(raw.get("avg_receivable_days")) or 90.0,
        "budget_payment_stress_score": clean_float(raw.get("budget_payment_stress_score")) or 50.0,
        "alb_apsd_trigger_discount_pct": clean_float(raw.get("alb_apsd_trigger_discount_pct")) or 12.0,
        "active_dispute_flag": _parse_bool(raw.get("active_dispute_flag", False)),
    }


class CounterpartyPaymentHealthUpdater(BaseDatasetUpdater):
    """Publishes procuring authority payment stress & ALB/APSD triggers (inbox overrides win)."""

    dataset_id = "counterparty_payment_health"
    source_name = "OPEN_DATA_LAKE_COUNTERPARTY_RISK"
    file_format = "parquet"
    relative_path = "counterparty_payment_health.parquet"
    freshness_ttl_hours = 168

    def __init__(
        self,
        config_dir: Path | None = None,
        inbox_dir: Path | None = None,
    ) -> None:
        self.config_dir = config_dir or DATA_LAKE_CONFIG_DIR
        self.inbox_dir = inbox_dir or DATA_LAKE_INBOX_DIR

    def update(self, store_dir: Path, as_of_utc: datetime) -> tuple[Path, int]:
        config_path = self.config_dir / "counterparty_risk_map.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Counterparty risk config not found at {config_path}")

        merged: dict[str, dict[str, Any]] = {}
        for item in json.loads(config_path.read_text(encoding="utf-8")):
            norm = _normalize_counterparty_row(item)
            if norm is not None:
                merged[norm["authority_key"]] = norm

        override_dir = self.inbox_dir / "counterparty_health"
        for json_path in iter_inbox_files(override_dir, (".json",)):
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            items = payload if isinstance(payload, list) else payload.get("authorities", [])
            for item in items:
                norm = _normalize_counterparty_row(item)
                if norm is not None:
                    merged[norm["authority_key"]] = norm
        for csv_path in iter_inbox_files(override_dir, (".csv",)):
            for item in parse_csv_rows(csv_path.read_text(encoding="utf-8", errors="replace")):
                norm = _normalize_counterparty_row(item)
                if norm is not None:
                    merged[norm["authority_key"]] = norm

        rows = [merged[k] for k in sorted(merged.keys())]
        df = (
            pl.DataFrame(rows, schema=COUNTERPARTY_HEALTH_SCHEMA)
            if rows
            else pl.DataFrame(schema=COUNTERPARTY_HEALTH_SCHEMA)
        )
        out_path = store_dir / self.relative_path
        atomic_write_parquet(out_path, df)
        return out_path, df.height
