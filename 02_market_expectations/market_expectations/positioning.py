"""Pre-catalyst market positioning calculators (alpha_15d_pct and smoothed DAR_Z)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date, datetime, timezone
from pathlib import Path

import polars as pl

from contracts import CATALOG_PATH, DataCatalog, MarketPositioningSnapshot, read_model

MAD_CONSTANT = 0.6745
MAD_EPSILON = 1e-9
DEFAULT_BENCHMARK = "NIFTY 50"


class StaleDatasetError(RuntimeError):
    """Raised when required Pillar 4 datasets exceed their freshness TTL."""


class InsufficientHistoryError(ValueError):
    """Raised when a ticker or benchmark index lacks enough trading days."""


class BasePositioningCalculator(ABC):
    """Abstract interface for computing pre-catalyst price/volume positioning."""

    @abstractmethod
    def compute(
        self,
        ticker: str,
        store_dir: Path,
        as_of_date: date | None = None,
        now_utc: datetime | None = None,
    ) -> MarketPositioningSnapshot:
        """Compute alpha_15d_pct, dar_zscore, and priced-in status for ticker."""


class SmokePositioningCalculator(BasePositioningCalculator):
    """Reads deterministic smoke-seed snapshots from market_positioning_snapshots.parquet."""

    def compute(
        self,
        ticker: str,
        store_dir: Path,
        as_of_date: date | None = None,
        now_utc: datetime | None = None,
    ) -> MarketPositioningSnapshot:
        parquet_path = store_dir / "market_positioning_snapshots.parquet"
        if not parquet_path.exists():
            raise FileNotFoundError(
                f"Smoke positioning dataset not found at {parquet_path}. Run Pillar 4 --smoke-test first."
            )

        df = pl.read_parquet(parquet_path).filter(pl.col("ticker") == ticker.upper())
        if df.is_empty():
            raise KeyError(f"No positioning snapshot found for ticker '{ticker}' in {parquet_path}")

        row = df.row(0, named=True)
        alpha_15d = float(row["alpha_15d_pct"])
        dar_z = float(row["dar_zscore"])
        snap_date = date.fromisoformat(str(row["as_of_date"])) if as_of_date is None else as_of_date
        return MarketPositioningSnapshot(
            as_of_date=snap_date,
            alpha_15d_pct=alpha_15d,
            dar_zscore=dar_z,
            already_priced_in=alpha_15d > 7.0,
        )


class ParquetPositioningCalculator(BasePositioningCalculator):
    """Live Polars positioning calculator over Bhavcopy, Index EOD, and Equity Master."""

    REQUIRED_DATASETS: tuple[str, ...] = (
        "nse_bhavcopy_delivery",
        "nse_index_eod",
        "equity_master",
    )

    def __init__(self, allow_stale: bool = False) -> None:
        self.allow_stale = allow_stale

    def _resolve_validated_paths(
        self,
        store_dir: Path,
        now_utc: datetime,
    ) -> dict[str, Path]:
        catalog_path = store_dir / CATALOG_PATH.name
        if not catalog_path.exists():
            raise FileNotFoundError(
                f"Open Data Lake catalog not found at {catalog_path}. Run Pillar 4 first."
            )
        catalog = read_model(catalog_path, DataCatalog)

        resolved: dict[str, Path] = {}
        for dataset_id in self.REQUIRED_DATASETS:
            manifest = catalog.datasets.get(dataset_id)
            if manifest is None:
                raise KeyError(f"Required dataset '{dataset_id}' missing from {catalog_path}")
            if manifest.is_stale(now_utc) and not self.allow_stale:
                raise StaleDatasetError(
                    f"Dataset '{dataset_id}' is stale (last_updated={manifest.last_updated_utc.isoformat()}, "
                    f"ttl={manifest.freshness_ttl_hours}h). Re-run Pillar 4 or pass --allow-stale."
                )
            ds_path = store_dir / manifest.relative_path
            if not ds_path.exists():
                raise FileNotFoundError(f"Dataset file for '{dataset_id}' not found at {ds_path}")
            resolved[dataset_id] = ds_path
        return resolved

    def _lookup_sector_index(self, eq_path: Path, ticker: str) -> str:
        eq_df = pl.read_parquet(eq_path).filter(pl.col("ticker") == ticker)
        if eq_df.is_empty():
            return DEFAULT_BENCHMARK
        sector_val = eq_df.row(0, named=True).get("sector_index")
        if sector_val is None or not str(sector_val).strip():
            return DEFAULT_BENCHMARK
        return str(sector_val).strip().upper()

    def _lookup_index_return(
        self,
        index_df: pl.DataFrame,
        candidate_index: str,
        date_t: date,
        date_t15: date,
    ) -> tuple[str, float]:
        for idx_name in (candidate_index, DEFAULT_BENCHMARK) if candidate_index != DEFAULT_BENCHMARK else (DEFAULT_BENCHMARK,):
            sub = index_df.filter(
                (pl.col("index_name") == idx_name)
                & (pl.col("trade_date").is_in([date_t, date_t15]))
            )
            by_date = {row["trade_date"]: float(row["close_value"]) for row in sub.iter_rows(named=True)}
            if date_t in by_date and date_t15 in by_date and by_date[date_t15] > 0:
                return idx_name, (by_date[date_t] / by_date[date_t15]) - 1.0

        raise InsufficientHistoryError(
            f"Missing index closes for '{candidate_index}' (and fallback '{DEFAULT_BENCHMARK}') "
            f"on exact dates {date_t15} and {date_t}."
        )

    def compute(
        self,
        ticker: str,
        store_dir: Path,
        as_of_date: date | None = None,
        now_utc: datetime | None = None,
    ) -> MarketPositioningSnapshot:
        norm_ticker = ticker.strip().upper()
        ref_now = now_utc or datetime.now(timezone.utc)
        effective_as_of = as_of_date or ref_now.date()

        paths = self._resolve_validated_paths(store_dir, ref_now)

        stock_df = (
            pl.read_parquet(paths["nse_bhavcopy_delivery"])
            .filter(
                (pl.col("ticker") == norm_ticker)
                & (pl.col("trade_date") <= effective_as_of)
                & pl.col("close_price").is_not_null()
            )
            .sort("trade_date")
        )

        if stock_df.height < 16:
            raise InsufficientHistoryError(
                f"Ticker '{norm_ticker}' has only {stock_df.height} trading days <= {effective_as_of}; "
                f"need at least 16 for 15-day alpha."
            )

        dq_df = stock_df.filter(pl.col("delivery_qty").is_not_null())
        if dq_df.height < 25:
            raise InsufficientHistoryError(
                f"Ticker '{norm_ticker}' has only {dq_df.height} non-null delivery_qty days <= {effective_as_of}; "
                f"need at least 25 (ideally 60+) for DAR_Z."
            )

        # 15-day sector-relative drift
        date_t: date = stock_df["trade_date"][-1]
        date_t15: date = stock_df["trade_date"][-16]
        p_t = float(stock_df["close_price"][-1])
        p_t15 = float(stock_df["close_price"][-16])
        if p_t15 <= 0:
            raise InsufficientHistoryError(f"Non-positive historical close for '{norm_ticker}' on {date_t15}")
        r_stock = (p_t / p_t15) - 1.0

        sector_index = self._lookup_sector_index(paths["equity_master"], norm_ticker)
        index_df = pl.read_parquet(paths["nse_index_eod"])
        benchmark_used, r_index = self._lookup_index_return(index_df, sector_index, date_t, date_t15)
        alpha_15d_pct = (r_stock - r_index) * 100.0

        # 5-day smoothed delivery quantity Robust MAD Z-score over trailing 60 trading days
        dq_series = dq_df.tail(60)["delivery_qty"].cast(pl.Float64)
        dq_5d_mean = float(dq_series.tail(5).mean())  # type: ignore[arg-type]
        dq_t = float(dq_series.tail(1).item())
        med = float(dq_series.median())  # type: ignore[arg-type]
        mad = float((dq_series - med).abs().median())  # type: ignore[arg-type]

        dar_zscore = MAD_CONSTANT * (dq_5d_mean - med) / (mad + MAD_EPSILON)
        single_day_dar_z = MAD_CONSTANT * (dq_t - med) / (mad + MAD_EPSILON)

        return MarketPositioningSnapshot(
            as_of_date=date_t,
            alpha_15d_pct=round(alpha_15d_pct, 4),
            dar_zscore=round(dar_zscore, 4),
            already_priced_in=alpha_15d_pct > 7.0,
            benchmark_index=benchmark_used,
            single_day_dar_zscore=round(single_day_dar_z, 4),
        )
