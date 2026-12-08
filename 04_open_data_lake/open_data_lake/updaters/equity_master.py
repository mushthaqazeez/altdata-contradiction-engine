"""Live NSE Equity Master updater (EQUITY_L.csv + entity_overrides.json)."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

from contracts import DATA_LAKE_CONFIG_DIR, DATA_LAKE_INBOX_DIR
from open_data_lake.http_client import HttpFetchError, ResilientHttpClient
from open_data_lake.updaters._common import atomic_write_parquet, clean_str, parse_csv_rows
from open_data_lake.updaters.base import BaseDatasetUpdater, iter_inbox_files

logger = logging.getLogger(__name__)

NSE_EQUITY_L_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"

EQUITY_MASTER_SCHEMA: dict[str, pl.DataType] = {
    "ticker": pl.Utf8,
    "company_name": pl.Utf8,
    "series": pl.Utf8,
    "isin": pl.Utf8,
    "bse_scrip_code": pl.Utf8,
    "sector_index": pl.Utf8,
    "iec_codes": pl.List(pl.Utf8),
}


class EquityMasterUpdater(BaseDatasetUpdater):
    """Fetches NSE EQUITY_L.csv, enriches with entity_overrides.json, writes equity_master.parquet."""

    dataset_id = "equity_master"
    source_name = "NSE_EQUITY_L_CSV"
    file_format = "parquet"
    relative_path = "equity_master.parquet"
    freshness_ttl_hours = 168

    def __init__(
        self,
        http_client: ResilientHttpClient | None = None,
        inbox_dir: Path | None = None,
        config_dir: Path | None = None,
    ) -> None:
        self._http_client = http_client
        self.inbox_dir = inbox_dir or DATA_LAKE_INBOX_DIR
        self.config_dir = config_dir or DATA_LAKE_CONFIG_DIR

    def _load_overrides(self) -> dict[str, dict[str, Any]]:
        overrides_path = self.config_dir / "entity_overrides.json"
        if not overrides_path.exists():
            return {}
        raw = json.loads(overrides_path.read_text(encoding="utf-8"))
        return {str(k).strip().upper(): v for k, v in raw.items()}

    def _fetch_csv_text(self) -> str:
        inbox_file = self.inbox_dir / "EQUITY_L.csv"
        if self._http_client is not None:
            try:
                text = self._http_client.get_text(NSE_EQUITY_L_URL)
                if text:
                    return text
            except HttpFetchError as exc:
                logger.warning("Live EQUITY_L.csv fetch failed (%s); checking inbox fallback.", exc)
        else:
            with ResilientHttpClient() as client:
                try:
                    text = client.get_text(NSE_EQUITY_L_URL)
                    if text:
                        return text
                except HttpFetchError as exc:
                    logger.warning("Live EQUITY_L.csv fetch failed (%s); checking inbox fallback.", exc)

        inbox_matches = [
            p for p in iter_inbox_files(self.inbox_dir, (".csv",)) if p.name == "EQUITY_L.csv"
        ]
        if inbox_matches:
            inbox_file = inbox_matches[0]
            logger.info("Loading EQUITY_L.csv from local inbox fallback: %s", inbox_file)
            return inbox_file.read_text(encoding="utf-8", errors="replace")

        raise RuntimeError(
            f"Unable to fetch {NSE_EQUITY_L_URL} and no fallback file found at {inbox_file}"
        )

    def update(self, store_dir: Path, as_of_utc: datetime) -> tuple[Path, int]:
        csv_text = self._fetch_csv_text()
        parsed_rows = parse_csv_rows(csv_text)
        overrides = self._load_overrides()

        records: dict[str, dict[str, Any]] = {}
        for row in parsed_rows:
            series = (clean_str(row.get("SERIES")) or "").upper()
            if series not in ("EQ", "BE"):
                continue
            ticker = (clean_str(row.get("SYMBOL")) or "").upper()
            if not ticker:
                continue
            company_name = clean_str(row.get("NAME OF COMPANY")) or clean_str(row.get("COMPANY NAME")) or ticker
            isin = (clean_str(row.get("ISIN NUMBER")) or clean_str(row.get("ISIN")) or "").upper()
            override = overrides.get(ticker, {})
            bse_code = clean_str(override.get("bse_scrip_code"))
            sector_index = (clean_str(override.get("sector_index")) or "NIFTY 50").upper()
            iec_codes = [str(code).strip() for code in override.get("iec_codes", []) if str(code).strip()]

            records.setdefault(
                ticker,
                {
                    "ticker": ticker,
                    "company_name": company_name,
                    "series": series,
                    "isin": isin,
                    "bse_scrip_code": bse_code,
                    "sector_index": sector_index,
                    "iec_codes": iec_codes,
                },
            )

        sorted_records = [records[k] for k in sorted(records.keys())]
        df = (
            pl.DataFrame(sorted_records, schema=EQUITY_MASTER_SCHEMA)
            if sorted_records
            else pl.DataFrame(schema=EQUITY_MASTER_SCHEMA)
        )
        out_path = store_dir / self.relative_path
        atomic_write_parquet(out_path, df)
        return out_path, df.height
