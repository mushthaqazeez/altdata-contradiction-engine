"""Two-tier Customs & DGCIS import flows updater with HS alias & unit normalization."""

from __future__ import annotations

import json
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any

import polars as pl
from bs4 import BeautifulSoup

from contracts import DATA_LAKE_CONFIG_DIR, DATA_LAKE_INBOX_DIR
from open_data_lake.updaters._common import (
    atomic_write_parquet,
    clean_float,
    clean_str,
    parse_csv_rows,
    parse_trade_date,
)
from open_data_lake.updaters.base import BaseDatasetUpdater, iter_inbox_files

logger = logging.getLogger(__name__)

CUSTOMS_FLOWS_SCHEMA: dict[str, pl.DataType] = {
    "granularity": pl.Utf8,
    "period_date": pl.Date,
    "hs_code": pl.Utf8,
    "raw_hs_code": pl.Utf8,
    "country_of_origin": pl.Utf8,
    "port_of_destination": pl.Utf8,
    "importer_iec": pl.Utf8,
    "quantity": pl.Float64,
    "unit": pl.Utf8,
    "assessable_value_usd": pl.Float64,
    "unit_cif_usd": pl.Float64,
    "source_tier": pl.Utf8,
}


def _parse_period_date(val: object) -> date | None:
    text = clean_str(val)
    if text is None:
        return None
    # Handle YYYY-MM or Mon-YYYY monthly formats cleanly
    for fmt in ("%Y-%m", "%b-%Y", "%B-%Y", "%Y/%m"):
        try:
            return datetime.strptime(text, fmt).date().replace(day=1)
        except ValueError:
            continue
    try:
        return parse_trade_date(text)
    except ValueError:
        return None


def _load_alias_and_units(config_dir: Path) -> tuple[dict[str, str], dict[str, tuple[str, float]]]:
    cfg_path = config_dir / "hs_code_alias_map.json"
    if not cfg_path.exists():
        return {}, {}
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    aliases = {str(k).strip(): str(v).strip() for k, v in data.get("hs_aliases", {}).items()}
    units: dict[str, tuple[str, float]] = {}
    for raw_unit, spec in data.get("unit_normalization", {}).items():
        units[str(raw_unit).strip().upper()] = (
            str(spec["target_unit"]).strip().upper(),
            float(spec["multiplier"]),
        )
    return aliases, units


def _normalize_flow_row(
    raw: dict[str, Any],
    granularity: str,
    source_tier: str,
    hs_aliases: dict[str, str],
    unit_map: dict[str, tuple[str, float]],
) -> dict[str, Any] | None:
    raw_hs = clean_str(
        raw.get("hs_code")
        or raw.get("HS_CODE")
        or raw.get("ITC_HS")
        or raw.get("HSCode")
        or raw.get("raw_hs_code")
    )
    if not raw_hs:
        return None
    canonical_hs = hs_aliases.get(raw_hs, raw_hs)

    period_dt = _parse_period_date(
        raw.get("period_date") or raw.get("DATE") or raw.get("BE_DATE") or raw.get("MONTH") or raw.get("PERIOD")
    )
    if period_dt is None:
        return None

    country = (
        clean_str(raw.get("country_of_origin") or raw.get("COUNTRY") or raw.get("ORIGIN_COUNTRY")) or "UNKNOWN"
    ).upper()
    port = clean_str(raw.get("port_of_destination") or raw.get("PORT") or raw.get("INDIAN_PORT"))
    iec = clean_str(raw.get("importer_iec") or raw.get("IEC") or raw.get("IMPORTER_IEC"))

    raw_qty = clean_float(raw.get("quantity") or raw.get("QTY") or raw.get("QUANTITY"))
    if raw_qty is None:
        raw_qty = 0.0
    raw_unit = (clean_str(raw.get("unit") or raw.get("UNIT") or raw.get("UQC")) or "MTS").upper()
    target_unit, multiplier = unit_map.get(raw_unit, (raw_unit, 1.0))
    norm_qty = raw_qty * multiplier

    val_usd = clean_float(
        raw.get("assessable_value_usd") or raw.get("VALUE_USD") or raw.get("ASS_VAL_USD") or raw.get("CIF_USD")
    )
    if val_usd is None:
        val_usd = 0.0

    unit_cif = (val_usd / norm_qty) if norm_qty > 0.0 else 0.0

    return {
        "granularity": granularity,
        "period_date": period_dt,
        "hs_code": canonical_hs,
        "raw_hs_code": raw_hs,
        "country_of_origin": country,
        "port_of_destination": port.upper() if port else None,
        "importer_iec": iec.upper() if iec else None,
        "quantity": round(norm_qty, 6),
        "unit": target_unit,
        "assessable_value_usd": round(val_usd, 4),
        "unit_cif_usd": round(unit_cif, 4),
        "source_tier": source_tier,
    }


def _parse_dgcis_html(html_text: str) -> list[dict[str, Any]]:
    soup = BeautifulSoup(html_text, "html.parser")
    out: list[dict[str, Any]] = []
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if len(rows) < 2:
            continue
        headers = [th.get_text(" ", strip=True) for th in rows[0].find_all(["th", "td"])]
        for tr in rows[1:]:
            cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
            if len(cells) == len(headers):
                out.append(dict(zip(headers, cells)))
    return out


class CustomsImportFlowsUpdater(BaseDatasetUpdater):
    """Two-tier Customs & DGCIS import flows updater (MONTHLY_DGCIS + DAILY_BOE)."""

    dataset_id = "customs_import_flows"
    source_name = "DGCIS_AND_CUSTOMS_BOE"
    file_format = "parquet"
    relative_path = "customs_import_flows.parquet"
    freshness_ttl_hours = 72

    def __init__(
        self,
        inbox_dir: Path | None = None,
        config_dir: Path | None = None,
    ) -> None:
        self.inbox_dir = inbox_dir or DATA_LAKE_INBOX_DIR
        self.config_dir = config_dir or DATA_LAKE_CONFIG_DIR

    def _ingest_folder(
        self,
        folder: Path,
        granularity: str,
        source_tier: str,
        hs_aliases: dict[str, str],
        unit_map: dict[str, tuple[str, float]],
    ) -> list[dict[str, Any]]:
        if not folder.exists():
            return []
        normalized_rows: list[dict[str, Any]] = []

        for csv_path in iter_inbox_files(folder, (".csv",)):
            for raw in parse_csv_rows(csv_path.read_text(encoding="utf-8", errors="replace")):
                norm = _normalize_flow_row(raw, granularity, source_tier, hs_aliases, unit_map)
                if norm is not None:
                    normalized_rows.append(norm)

        for json_path in iter_inbox_files(folder, (".json",)):
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            items = payload if isinstance(payload, list) else payload.get("flows", [])
            for raw in items:
                norm = _normalize_flow_row(raw, granularity, source_tier, hs_aliases, unit_map)
                if norm is not None:
                    normalized_rows.append(norm)

        for html_path in iter_inbox_files(folder, (".html",)):
            for raw in _parse_dgcis_html(html_path.read_text(encoding="utf-8", errors="replace")):
                norm = _normalize_flow_row(raw, granularity, source_tier, hs_aliases, unit_map)
                if norm is not None:
                    normalized_rows.append(norm)

        return normalized_rows

    def update(self, store_dir: Path, as_of_utc: datetime) -> tuple[Path, int]:
        out_path = store_dir / self.relative_path
        hs_aliases, unit_map = _load_alias_and_units(self.config_dir)

        rows: list[dict[str, Any]] = []
        rows.extend(
            self._ingest_folder(
                self.inbox_dir / "dgcis_monthly",
                granularity="MONTHLY_DGCIS",
                source_tier="DGCIS_TRADESTAT_MEIDB",
                hs_aliases=hs_aliases,
                unit_map=unit_map,
            )
        )
        rows.extend(
            self._ingest_folder(
                self.inbox_dir / "customs_boe",
                granularity="DAILY_BOE",
                source_tier="CUSTOMS_BOE_SHIPMENT",
                hs_aliases=hs_aliases,
                unit_map=unit_map,
            )
        )

        new_df = (
            pl.DataFrame(rows, schema=CUSTOMS_FLOWS_SCHEMA)
            if rows
            else pl.DataFrame(schema=CUSTOMS_FLOWS_SCHEMA)
        )

        if out_path.exists():
            existing_df = pl.read_parquet(out_path)
            if not existing_df.is_empty():
                combined = pl.concat([existing_df.cast(CUSTOMS_FLOWS_SCHEMA), new_df], how="vertical")
            else:
                combined = new_df
        else:
            combined = new_df

        if not combined.is_empty():
            combined = (
                combined.unique(
                    subset=[
                        "granularity",
                        "period_date",
                        "raw_hs_code",
                        "country_of_origin",
                        "port_of_destination",
                        "importer_iec",
                    ],
                    keep="last",
                )
                .sort(["hs_code", "period_date", "country_of_origin"])
            )

        atomic_write_parquet(out_path, combined)
        return out_path, combined.height
