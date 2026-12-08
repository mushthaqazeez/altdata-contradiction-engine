"""Strict anti-leakage Point-in-Time slicer for isolated historical replay cases."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl
import yaml

from contracts import (
    CatalystEvent,
    DataCatalog,
    MarketExpectation,
    read_model,
    read_model_list,
)
from contradiction_engine.replay.models import (
    DatedCatalystSnapshot,
    DatedExpectationSnapshot,
    ForwardOutcome,
    ReplayCaseSpec,
)


class PointInTimeCaseStore:
    """Self-contained PIT reader for replay_cases/<slug>/; never touches live store or workspace_state."""

    def __init__(self, case_dir: Path) -> None:
        self.case_dir = case_dir
        self.store_dir = case_dir / "store"

        spec_path = case_dir / "case_spec.yaml"
        if not spec_path.exists():
            raise FileNotFoundError(f"Missing case_spec.yaml at {spec_path}")
        self.spec = ReplayCaseSpec.model_validate(yaml.safe_load(spec_path.read_text(encoding="utf-8")))

        cat_timeline_path = case_dir / "catalysts_timeline.json"
        if not cat_timeline_path.exists():
            raise FileNotFoundError(f"Missing catalysts_timeline.json at {cat_timeline_path}")
        self.catalysts_timeline = sorted(
            read_model_list(cat_timeline_path, DatedCatalystSnapshot),
            key=lambda s: s.as_of_date,
        )

        exp_timeline_path = case_dir / "expectations_timeline.json"
        if not exp_timeline_path.exists():
            raise FileNotFoundError(f"Missing expectations_timeline.json at {exp_timeline_path}")
        self.expectations_timeline = sorted(
            read_model_list(exp_timeline_path, DatedExpectationSnapshot),
            key=lambda s: s.as_of_date,
        )

        catalog_path = self.store_dir / "catalog.json"
        if not catalog_path.exists():
            raise FileNotFoundError(f"Missing isolated store/catalog.json at {catalog_path}")
        self.catalog = read_model(catalog_path, DataCatalog)

        self._customs_df = self._load_required_parquet("customs_import_flows")
        self._bhavcopy_df = self._load_required_parquet("nse_bhavcopy_delivery")
        self._index_df = self._load_required_parquet("nse_index_eod")
        self._bis_df = self._load_optional_parquet("bis_qco_registry")
        self._dgtr_df = self._load_optional_parquet("dgtr_trade_remedies")
        self._parivesh_df = self._load_optional_parquet("parivesh_ec_clearances")
        self._spcb_df = self._load_optional_parquet("spcb_cto_clearances")
        self._tenders_df = self._load_optional_parquet("cppp_gem_bid_sheets")
        self._counterparty_df = self._load_optional_parquet("counterparty_payment_health")
        self._deals_df = self._load_optional_parquet("nse_bulk_block_deals")
        self._demand_df = self._load_optional_parquet("demand_pricing_telemetry")

    def _load_required_parquet(self, dataset_id: str) -> pl.DataFrame:
        manifest = self.catalog.datasets.get(dataset_id)
        if manifest is None:
            raise KeyError(f"Required dataset '{dataset_id}' missing in {self.store_dir / 'catalog.json'}")
        path = self.store_dir / manifest.relative_path
        if not path.exists():
            raise FileNotFoundError(f"Dataset file missing at {path}")
        return pl.read_parquet(path)

    def _load_optional_parquet(self, dataset_id: str) -> pl.DataFrame | None:
        manifest = self.catalog.datasets.get(dataset_id)
        if manifest is None:
            return None
        path = self.store_dir / manifest.relative_path
        if not path.exists():
            return None
        return pl.read_parquet(path)

    def get_customs_as_of_utc(self) -> datetime:
        return self.catalog.datasets["customs_import_flows"].last_updated_utc

    def get_pit_customs(
        self,
        eval_date: date,
        dgcis_lag_days: int | None = None,
        boe_lag_days: int | None = None,
    ) -> pl.DataFrame:
        """Return only customs rows whose publication date (period_date + lag) <= eval_date."""
        if self._customs_df.is_empty():
            return self._customs_df

        d_lag = dgcis_lag_days if dgcis_lag_days is not None else self.spec.dgcis_lag_days
        b_lag = boe_lag_days if boe_lag_days is not None else self.spec.boe_lag_days
        dgcis_cutoff = eval_date - timedelta(days=d_lag)
        boe_cutoff = eval_date - timedelta(days=b_lag)

        return self._customs_df.filter(
            (
                (pl.col("granularity") == "MONTHLY_DGCIS")
                & (pl.col("period_date") <= dgcis_cutoff)
            )
            | (
                (pl.col("granularity") == "DAILY_BOE")
                & (pl.col("period_date") <= boe_cutoff)
            )
        )

    def get_pit_parivesh(self, eval_date: date) -> pl.DataFrame | None:
        """Return only PARIVESH EC rows with stage_date <= eval_date."""
        if self._parivesh_df is None or self._parivesh_df.is_empty():
            return self._parivesh_df
        return self._parivesh_df.filter(pl.col("stage_date") <= eval_date)

    def get_pit_spcb(self, eval_date: date) -> pl.DataFrame | None:
        """Return only SPCB CTE/CTO rows with issue_date <= eval_date."""
        if self._spcb_df is None or self._spcb_df.is_empty():
            return self._spcb_df
        return self._spcb_df.filter(pl.col("issue_date") <= eval_date)

    def get_pit_tenders(self, eval_date: date) -> pl.DataFrame | None:
        """Return tender rows visible on eval_date, masking any future LoA dates/statuses."""
        if self._tenders_df is None or self._tenders_df.is_empty():
            return self._tenders_df
        filtered = self._tenders_df.filter(
            (pl.col("bid_open_date") <= eval_date) & (pl.col("status_date") <= eval_date)
        )
        if filtered.is_empty():
            return filtered
        return filtered.with_columns(
            pl.when(pl.col("loa_date").is_not_null() & (pl.col("loa_date") > eval_date))
            .then(pl.lit(None, dtype=pl.Date))
            .otherwise(pl.col("loa_date"))
            .alias("loa_date"),
            pl.when(
                pl.col("loa_date").is_not_null()
                & (pl.col("loa_date") > eval_date)
                & (pl.col("status") == "LOA_ISSUED")
            )
            .then(pl.lit("L1_DECLARED"))
            .otherwise(pl.col("status"))
            .alias("status"),
        )

    def get_pit_counterparty_health(self) -> pl.DataFrame | None:
        """Return counterparty payment health table for the replay case."""
        return self._counterparty_df

    def get_pit_bulk_block_deals(self, eval_date: date) -> pl.DataFrame | None:
        """Return only bulk/block deal rows with trade_date <= eval_date."""
        if self._deals_df is None or self._deals_df.is_empty():
            return self._deals_df
        return self._deals_df.filter(pl.col("trade_date").cast(pl.Date) <= eval_date)

    def get_pit_bhavcopy(self, eval_date: date) -> pl.DataFrame | None:
        """Return only Bhavcopy delivery rows with trade_date <= eval_date."""
        if self._bhavcopy_df is None or self._bhavcopy_df.is_empty():
            return self._bhavcopy_df
        return self._bhavcopy_df.filter(pl.col("trade_date").cast(pl.Date) <= eval_date)

    def get_pit_demand_telemetry(self, eval_date: date) -> pl.DataFrame | None:
        """Return only demand pricing telemetry rows with obs_date <= eval_date."""
        if self._demand_df is None or self._demand_df.is_empty():
            return self._demand_df
        return self._demand_df.filter(pl.col("obs_date").cast(pl.Date) <= eval_date)

    def get_pit_catalyst(self, eval_date: date) -> CatalystEvent:
        """Select latest DatedCatalystSnapshot with as_of_date <= eval_date."""
        eligible = [s for s in self.catalysts_timeline if s.as_of_date <= eval_date]
        if not eligible:
            raise KeyError(
                f"No DatedCatalystSnapshot found on or before {eval_date} in {self.case_dir}"
            )
        return eligible[-1].event

    def get_pit_expectation(self, eval_date: date) -> MarketExpectation:
        """Select latest DatedExpectationSnapshot with as_of_date <= eval_date."""
        eligible = [s for s in self.expectations_timeline if s.as_of_date <= eval_date]
        if not eligible:
            raise KeyError(
                f"No DatedExpectationSnapshot found on or before {eval_date} in {self.case_dir}"
            )
        return eligible[-1].expectation

    def _index_return(
        self,
        benchmark_index: str,
        entry_date: date,
        target_date: date,
    ) -> float | None:
        if self._index_df.is_empty():
            return None
        candidates = (
            (benchmark_index.strip().upper(), "NIFTY 50")
            if benchmark_index.strip().upper() != "NIFTY 50"
            else ("NIFTY 50",)
        )
        for idx_name in candidates:
            sub = self._index_df.filter(
                (pl.col("index_name") == idx_name)
                & (pl.col("trade_date").is_in([entry_date, target_date]))
            )
            by_dt = {row["trade_date"]: float(row["close_value"]) for row in sub.iter_rows(named=True)}
            if entry_date in by_dt and target_date in by_dt and by_dt[entry_date] > 0.0:
                return (by_dt[target_date] / by_dt[entry_date]) - 1.0
        return None

    def compute_forward_outcome(
        self,
        ticker: str,
        benchmark_index: str,
        eval_date: date,
    ) -> ForwardOutcome:
        """Compute forward benchmark-relative alpha and MFE/MAE entering on t_eval + 1 trading day."""
        norm_ticker = ticker.strip().upper()
        stock_df = (
            self._bhavcopy_df.filter(
                (pl.col("ticker") == norm_ticker)
                & (pl.col("trade_date") > eval_date)
                & pl.col("close_price").is_not_null()
            )
            .sort("trade_date")
        )
        if stock_df.is_empty():
            return ForwardOutcome()

        entry_date: date = stock_df["trade_date"][0]
        entry_price = float(stock_df["close_price"][0])
        if entry_price <= 0.0:
            return ForwardOutcome(entry_date=entry_date, entry_price=entry_price)

        alphas: dict[int, float | None] = {15: None, 30: None, 60: None}
        mfes: dict[int, float | None] = {30: None, 60: None}
        maes: dict[int, float | None] = {30: None, 60: None}

        for h in (15, 30, 60):
            if stock_df.height <= h:
                continue
            target_dt: date = stock_df["trade_date"][h]
            target_px = float(stock_df["close_price"][h])
            r_stock = (target_px / entry_price) - 1.0
            r_bench = self._index_return(benchmark_index, entry_date, target_dt)
            if r_bench is not None:
                alphas[h] = round((r_stock - r_bench) * 100.0, 4)

            if h in (30, 60):
                bar_prices = stock_df.slice(1, h)["close_price"].to_list()
                rel_pcts = [((float(p) / entry_price) - 1.0) * 100.0 for p in bar_prices]
                mfes[h] = round(max(rel_pcts), 4)
                maes[h] = round(min(rel_pcts), 4)

        return ForwardOutcome(
            entry_date=entry_date,
            entry_price=round(entry_price, 4),
            alpha_fwd_15d_pct=alphas[15],
            alpha_fwd_30d_pct=alphas[30],
            alpha_fwd_60d_pct=alphas[60],
            mfe_30d_pct=mfes[30],
            mae_30d_pct=maes[30],
            mfe_60d_pct=mfes[60],
            mae_60d_pct=maes[60],
        )
