"""Live NSE Bulk & Block Deals incremental updater with client archetype & discount enrichment."""

from __future__ import annotations

import json
import logging
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

import polars as pl

from contracts import DATA_LAKE_CONFIG_DIR, DATA_LAKE_INBOX_DIR
from open_data_lake.http_client import HttpFetchError, ResilientHttpClient
from open_data_lake.updaters._common import (
    atomic_write_parquet,
    clean_float,
    clean_int,
    clean_str,
    parse_csv_rows,
    parse_trade_date,
)
from open_data_lake.updaters.base import BaseDatasetUpdater, iter_inbox_files

logger = logging.getLogger(__name__)

NSE_BULK_DEALS_URL = "https://nsearchives.nseindia.com/content/equities/bulk.csv"
NSE_BLOCK_DEALS_URL = "https://nsearchives.nseindia.com/content/equities/block.csv"

BULK_BLOCK_SCHEMA: dict[str, pl.DataType] = {
    "trade_date": pl.Date,
    "ticker": pl.Utf8,
    "deal_type": pl.Utf8,
    "client_name": pl.Utf8,
    "client_archetype": pl.Utf8,
    "side": pl.Utf8,
    "quantity": pl.Int64,
    "trade_price": pl.Float64,
    "deal_value_inr_cr": pl.Float64,
    "prev_close": pl.Float64,
    "discount_to_prev_close_pct": pl.Float64,
}

DEDUP_KEYS: list[str] = [
    "trade_date",
    "ticker",
    "deal_type",
    "client_name",
    "side",
    "quantity",
    "trade_price",
]


def load_archetype_classifier(
    config_dir: Path | None = None,
) -> tuple[list[str], dict[str, list[re.Pattern[str]]]]:
    """Load and compile regex rules from config/client_archetype_rules.json."""
    cfg_path = (config_dir or DATA_LAKE_CONFIG_DIR) / "client_archetype_rules.json"
    if not cfg_path.exists():
        return [], {}
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    order = [str(k) for k in raw.get("evaluation_order", [])]
    patterns: dict[str, list[re.Pattern[str]]] = {}
    for archetype, pat_list in (raw.get("archetype_patterns") or {}).items():
        patterns[str(archetype)] = [re.compile(str(p), re.IGNORECASE) for p in pat_list]
    return order, patterns


def classify_client_archetype(
    client_name: str,
    order: list[str],
    patterns: dict[str, list[re.Pattern[str]]],
) -> str:
    """Classify an NSE/BSE bulk or block deal client name into a canonical archetype."""
    upper_name = client_name.strip().upper()
    for archetype in order:
        for pat in patterns.get(archetype, []):
            if pat.search(upper_name):
                return archetype
    return "UNKNOWN"


def _pick(row: dict[str, Any], *keys: str) -> Any:
    lower_map = {str(k).strip().lower(): v for k, v in row.items()}
    for k in keys:
        val = lower_map.get(k.strip().lower())
        if val is not None and str(val).strip() != "":
            return val
    return None


def _normalize_side(val: object) -> str | None:
    s = (clean_str(val) or "").upper()
    if s in {"BUY", "B"}:
        return "BUY"
    if s in {"SELL", "S"}:
        return "SELL"
    return None


def _normalize_deal_type(val: object, default_type: str) -> str:
    s = (clean_str(val) or default_type).upper()
    return "BLOCK" if "BLOCK" in s else "BULK"


def _parse_deal_records(
    raw_rows: list[dict[str, Any]],
    default_deal_type: str,
    fallback_date: date,
    order: list[str],
    patterns: dict[str, list[re.Pattern[str]]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in raw_rows:
        ticker = (clean_str(_pick(row, "ticker", "symbol", "SYMBOL", "Ticker")) or "").upper()
        client_name = clean_str(_pick(row, "client_name", "Client Name", "CLIENT_NAME", "client"))
        side = _normalize_side(_pick(row, "side", "Buy / Sell", "Buy/Sell", "BUY_SELL", "deal_side"))
        quantity = clean_int(_pick(row, "quantity", "Quantity Traded", "QUANTITY", "qty"))
        trade_price = clean_float(
            _pick(row, "trade_price", "Trade Price / Wght. Avg. Price", "TRADE_PRICE", "price")
        )
        if not ticker or not client_name or not side or quantity is None or trade_price is None:
            continue

        raw_dt = _pick(row, "trade_date", "Date", "TRADE_DATE", "Deal Date")
        try:
            trade_dt = parse_trade_date(str(raw_dt), fallback=fallback_date) if raw_dt else fallback_date
        except ValueError:
            trade_dt = fallback_date

        deal_type = _normalize_deal_type(_pick(row, "deal_type", "DEAL_TYPE"), default_deal_type)
        archetype = clean_str(_pick(row, "client_archetype")) or classify_client_archetype(
            client_name, order, patterns
        )
        deal_val_cr = round((float(quantity) * float(trade_price)) / 1e7, 6)
        prev_close = clean_float(_pick(row, "prev_close", "PREV_CLOSE"))
        discount_pct: float | None = None
        if prev_close is not None and prev_close > 0.0:
            discount_pct = round(((prev_close - float(trade_price)) / prev_close) * 100.0, 4)

        records.append(
            {
                "trade_date": trade_dt,
                "ticker": ticker,
                "deal_type": deal_type,
                "client_name": client_name.upper(),
                "client_archetype": archetype.upper(),
                "side": side,
                "quantity": int(quantity),
                "trade_price": float(trade_price),
                "deal_value_inr_cr": deal_val_cr,
                "prev_close": prev_close,
                "discount_to_prev_close_pct": discount_pct,
            }
        )
    return records


class NseBulkBlockDealsUpdater(BaseDatasetUpdater):
    """Incrementally ingests NSE Bulk & Block deals and enriches archetype + prev_close discount."""

    dataset_id = "nse_bulk_block_deals"
    source_name = "NSE_BULK_BLOCK_ARCHIVES"
    file_format = "parquet"
    relative_path = "nse_bulk_block_deals.parquet"
    freshness_ttl_hours = 24

    def __init__(
        self,
        http_client: ResilientHttpClient | None = None,
        inbox_dir: Path | None = None,
        config_dir: Path | None = None,
    ) -> None:
        self._http_client = http_client
        self.inbox_dir = inbox_dir or DATA_LAKE_INBOX_DIR
        self.config_dir = config_dir or DATA_LAKE_CONFIG_DIR

    def _fetch_live(
        self,
        fallback_date: date,
        order: list[str],
        patterns: dict[str, list[re.Pattern[str]]],
    ) -> list[dict[str, Any]]:
        client = self._http_client or ResilientHttpClient()
        own_client = self._http_client is None
        rows: list[dict[str, Any]] = []
        try:
            for url, default_type in (
                (NSE_BULK_DEALS_URL, "BULK"),
                (NSE_BLOCK_DEALS_URL, "BLOCK"),
            ):
                try:
                    csv_text = client.get_text(url, allow_404=True)
                    if csv_text:
                        rows.extend(
                            _parse_deal_records(
                                parse_csv_rows(csv_text),
                                default_deal_type=default_type,
                                fallback_date=fallback_date,
                                order=order,
                                patterns=patterns,
                            )
                        )
                except HttpFetchError as exc:
                    logger.warning("NSE %s fetch failed (%s); will check inbox fallback.", default_type, exc)
        finally:
            if own_client:
                client.close()
        return rows

    def _load_inbox(
        self,
        fallback_date: date,
        order: list[str],
        patterns: dict[str, list[re.Pattern[str]]],
    ) -> list[dict[str, Any]]:
        folder = self.inbox_dir / "bulk_block_deals"
        rows: list[dict[str, Any]] = []
        for path in iter_inbox_files(folder, (".csv", ".json")):
            default_type = "BLOCK" if "block" in path.stem.lower() else "BULK"
            if path.suffix.lower() == ".csv":
                rows.extend(
                    _parse_deal_records(
                        parse_csv_rows(path.read_text(encoding="utf-8")),
                        default_deal_type=default_type,
                        fallback_date=fallback_date,
                        order=order,
                        patterns=patterns,
                    )
                )
            elif path.suffix.lower() == ".json":
                payload = json.loads(path.read_text(encoding="utf-8"))
                raw_list = payload if isinstance(payload, list) else payload.get("records", [])
                rows.extend(
                    _parse_deal_records(
                        raw_list,
                        default_deal_type=default_type,
                        fallback_date=fallback_date,
                        order=order,
                        patterns=patterns,
                    )
                )
        return rows

    def _enrich_prev_close(self, df: pl.DataFrame, store_dir: Path) -> pl.DataFrame:
        if df.is_empty():
            return df
        bhav_path = store_dir / "nse_bhavcopy_delivery.parquet"
        if not bhav_path.exists():
            return df
        bhav_df = pl.read_parquet(bhav_path)
        if bhav_df.is_empty() or "prev_close" not in bhav_df.columns:
            return df

        ref = (
            bhav_df.select(
                [
                    pl.col("trade_date").cast(pl.Date),
                    pl.col("ticker").cast(pl.Utf8).str.to_uppercase(),
                    pl.col("prev_close").cast(pl.Float64).alias("_bhav_prev_close"),
                ]
            )
            .unique(subset=["trade_date", "ticker"], keep="last")
        )
        joined = df.join(ref, on=["trade_date", "ticker"], how="left")
        joined = joined.with_columns(
            pl.coalesce([pl.col("prev_close"), pl.col("_bhav_prev_close")]).alias("prev_close")
        ).drop("_bhav_prev_close")
        joined = joined.with_columns(
            pl.when(
                pl.col("discount_to_prev_close_pct").is_null()
                & pl.col("prev_close").is_not_null()
                & (pl.col("prev_close") > 0.0)
            )
            .then(((pl.col("prev_close") - pl.col("trade_price")) / pl.col("prev_close")) * 100.0)
            .otherwise(pl.col("discount_to_prev_close_pct"))
            .round(4)
            .alias("discount_to_prev_close_pct")
        )
        return joined

    def update(self, store_dir: Path, as_of_utc: datetime) -> tuple[Path, int]:
        fallback_date = as_of_utc.date()
        order, patterns = load_archetype_classifier(self.config_dir)

        new_rows = self._fetch_live(fallback_date, order, patterns)
        if not new_rows:
            new_rows = self._load_inbox(fallback_date, order, patterns)

        out_path = store_dir / self.relative_path
        frames: list[pl.DataFrame] = []
        if out_path.exists():
            frames.append(pl.read_parquet(out_path))
        if new_rows:
            frames.append(pl.DataFrame(new_rows, schema=BULK_BLOCK_SCHEMA))

        if frames:
            combined = (
                pl.concat(frames, how="vertical")
                .unique(subset=DEDUP_KEYS, keep="last")
                .sort(["trade_date", "ticker", "client_name"])
            )
        else:
            combined = pl.DataFrame(schema=BULK_BLOCK_SCHEMA)

        combined = self._enrich_prev_close(combined, store_dir)
        atomic_write_parquet(out_path, combined)
        return out_path, combined.height
