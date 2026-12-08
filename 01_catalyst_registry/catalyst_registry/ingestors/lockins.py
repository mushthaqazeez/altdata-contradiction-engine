"""Supply lock-in expiry, PE liquidation block clearance, and index rebalance catalyst ingestor."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from contracts import (
    CATALOG_PATH,
    CatalystEvent,
    CatalystType,
    DataCatalog,
    DateConfidence,
    SupplyLockinPayload,
    read_model,
)
from catalyst_registry.ingestors.base import BaseCatalystIngestor

VALID_INDEX_FAMILIES = frozenset(
    {"MSCI_INDIA", "FTSE_ALL_WORLD", "NIFTY_50", "NIFTY_NEXT_50", "NIFTY_MIDCAP_150"}
)
VALID_SELLER_ARCHETYPES = frozenset(
    {
        "PE_VC_END_OF_LIFE",
        "PE_VC_EARLY_VINTAGE",
        "DII_ANCHOR_MF",
        "PROMOTER_HOLDCO",
        "PASSIVE_INDEX_FLOW",
    }
)


def _clamp_pct(val: float | None, default: float = 1.0) -> float:
    if val is None or val <= 0.0:
        return default
    return min(float(val), 100.0)


def _to_date(val: Any) -> date:
    if isinstance(val, date):
        return val
    return date.fromisoformat(str(val).strip()[:10])


class SupplyLockinIngestor(BaseCatalystIngestor):
    """Reads catalog.json -> supply_lockin_calendar, index_rebalance_events, nse_bulk_block_deals."""

    ingestor_id = "supply_lockin_ingestor"

    def _load_optional_parquet(
        self,
        catalog: DataCatalog,
        store_dir: Path,
        dataset_id: str,
    ) -> pl.DataFrame | None:
        manifest = catalog.datasets.get(dataset_id)
        if manifest is None:
            return None
        path = store_dir / manifest.relative_path
        if not path.exists():
            return None
        return pl.read_parquet(path)

    def _load_isin_lookup(self, catalog: DataCatalog, store_dir: Path) -> dict[str, str]:
        eq_df = self._load_optional_parquet(catalog, store_dir, "equity_master")
        if eq_df is None or eq_df.is_empty():
            return {}
        return {
            str(row["ticker"]).upper(): str(row["isin"]).upper()
            for row in eq_df.select(["ticker", "isin"]).iter_rows(named=True)
            if row.get("isin") and len(str(row["isin"]).strip()) == 12
        }

    def ingest(
        self,
        store_dir: Path,
        today: date | None = None,
    ) -> list[CatalystEvent]:
        catalog_path = store_dir / CATALOG_PATH.name
        if not catalog_path.exists():
            return []
        catalog = read_model(catalog_path, DataCatalog)

        ref_today = today or date.today()
        isin_by_ticker = self._load_isin_lookup(catalog, store_dir)

        lockin_df = self._load_optional_parquet(catalog, store_dir, "supply_lockin_calendar")
        rebal_df = self._load_optional_parquet(catalog, store_dir, "index_rebalance_events")
        deals_df = self._load_optional_parquet(catalog, store_dir, "nse_bulk_block_deals")

        events: list[CatalystEvent] = []

        # 1 & 2: LOCKIN_EXPIRY_DATE and BLOCK_CLEARANCE_EVENT
        if lockin_df is not None and not lockin_df.is_empty():
            for row in lockin_df.iter_rows(named=True):
                lockin_id = str(row["lockin_id"]).strip()
                ticker = str(row["ticker"]).strip().upper()
                isin = isin_by_ticker.get(ticker, "INE000A01000")
                expiry_dt = _to_date(row["expiry_date"])
                subtype_raw = str(row.get("subtype") or "PE_LOCKIN").upper()
                subtype = subtype_raw if subtype_raw in {"ANCHOR_LOCKIN", "PE_LOCKIN"} else "PE_LOCKIN"
                seller_arch = row.get("seller_archetype")
                seller_arch_norm = (
                    str(seller_arch).upper()
                    if seller_arch and str(seller_arch).upper() in VALID_SELLER_ARCHETYPES
                    else None
                )
                est_flow = float(row["estimated_flow_inr_cr"]) if row.get("estimated_flow_inr_cr") else None
                est_moic = float(row["estimated_moic"]) if row.get("estimated_moic") else None
                vintage = float(row["fund_vintage_years"]) if row.get("fund_vintage_years") is not None else None
                pct_eq = _clamp_pct(row.get("pct_total_equity"), default=1.0) if row.get("pct_total_equity") else None
                pct_ff = _clamp_pct(row.get("pct_free_float"), default=(pct_eq or 1.0))
                holder = str(row.get("holder_name") or "UNKNOWN_HOLDER").strip()
                src_url = str(row.get("source_url") or "https://www.sebi.gov.in/")

                lockin_stage = "PRE_EXPIRY_OVERHANG" if expiry_dt >= ref_today else "POST_EXPIRY_CLEARED"
                events.append(
                    CatalystEvent(
                        catalyst_id=f"CAT-LOCKIN-{lockin_id}",
                        ticker=ticker,
                        exchange="NSE",
                        isin=isin,
                        catalyst_type=CatalystType.SUPPLY_LOCKIN_EXPIRY,
                        forcing_date=expiry_dt,
                        date_confidence=DateConfidence.REGULATORY_GAZETTE,
                        title=f"{ticker} {subtype} expiry ({holder}) on {expiry_dt.isoformat()}",
                        source_dataset_id="supply_lockin_calendar",
                        source_url=src_url,
                        payload=SupplyLockinPayload(
                            subtype=subtype,  # type: ignore[arg-type]
                            shares_unlocked_pct_float=pct_ff,
                            lockin_stage=lockin_stage,  # type: ignore[arg-type]
                            seller_archetype=seller_arch_norm,  # type: ignore[arg-type]
                            flow_direction="SUPPLY_OVERHANG",
                            holder_name=holder,
                            fund_vintage_years=vintage,
                            estimated_moic=est_moic,
                            estimated_flow_inr_cr=est_flow,
                            pct_total_equity=pct_eq,
                        ),
                    )
                )

                # Forcing Date 2: Cross-check bulk/block deals in [expiry_dt - 5d, expiry_dt + 45d]
                if deals_df is not None and not deals_df.is_empty() and est_flow and est_flow > 0.0:
                    win_start = expiry_dt - timedelta(days=5)
                    win_end = expiry_dt + timedelta(days=45)
                    sponsor_deals = deals_df.filter(
                        (pl.col("ticker") == ticker)
                        & (pl.col("trade_date") >= win_start)
                        & (pl.col("trade_date") <= win_end)
                        & (pl.col("client_archetype").is_in(["PE_VC_FUND", "PROMOTER"]))
                    )
                    if not sponsor_deals.is_empty():
                        by_date = (
                            sponsor_deals.with_columns(
                                pl.when(pl.col("side") == "SELL")
                                .then(pl.col("deal_value_inr_cr"))
                                .otherwise(-pl.col("deal_value_inr_cr"))
                                .alias("signed_sell_cr")
                            )
                            .group_by("trade_date")
                            .agg(pl.col("signed_sell_cr").sum().alias("net_sell_cr"))
                            .sort("trade_date")
                        )
                        for drow in by_date.iter_rows(named=True):
                            net_sell_cr = float(drow["net_sell_cr"] or 0.0)
                            if net_sell_cr >= 0.35 * est_flow:
                                t_dt = _to_date(drow["trade_date"])
                                events.append(
                                    CatalystEvent(
                                        catalyst_id=f"CAT-BLOCK-{lockin_id}-{t_dt.strftime('%Y%m%d')}",
                                        ticker=ticker,
                                        exchange="NSE",
                                        isin=isin,
                                        catalyst_type=CatalystType.SUPPLY_LOCKIN_EXPIRY,
                                        forcing_date=t_dt,
                                        date_confidence=DateConfidence.CONFIRMED_EXCHANGE,
                                        title=f"{ticker} Block Clearance Event ({net_sell_cr:.1f} Cr / {holder})",
                                        source_dataset_id="nse_bulk_block_deals",
                                        source_url="https://nsearchives.nseindia.com/content/equities/block.csv",
                                        payload=SupplyLockinPayload(
                                            subtype=subtype,  # type: ignore[arg-type]
                                            shares_unlocked_pct_float=pct_ff,
                                            lockin_stage="BLOCK_ABSORPTION_ACTIVE",
                                            seller_archetype=seller_arch_norm,  # type: ignore[arg-type]
                                            flow_direction="SUPPLY_OVERHANG",
                                            holder_name=holder,
                                            fund_vintage_years=vintage,
                                            estimated_moic=est_moic,
                                            estimated_flow_inr_cr=est_flow,
                                            pct_total_equity=pct_eq,
                                        ),
                                    )
                                )

        # 3 & 4: INDEX_REBALANCE_ANNOUNCEMENT and INDEX_REBALANCE_EFFECTIVE
        if rebal_df is not None and not rebal_df.is_empty():
            for row in rebal_df.iter_rows(named=True):
                reb_id = str(row["rebalance_id"]).strip()
                ticker = str(row["ticker"]).strip().upper()
                isin = isin_by_ticker.get(ticker, "INE000A01000")
                idx_fam_raw = str(row.get("index_family") or "MSCI_INDIA").upper()
                idx_fam = idx_fam_raw if idx_fam_raw in VALID_INDEX_FAMILIES else None
                action_type = str(row.get("action_type") or "ADDITION").upper()
                flow_dir = (
                    "PASSIVE_OUTFLOW"
                    if action_type in {"DELETION", "WEIGHT_DOWN"}
                    else "PASSIVE_INFLOW"
                )
                ann_dt = _to_date(row["announcement_date"])
                eff_dt = _to_date(row["effective_date"])
                est_flow = (
                    float(row["estimated_passive_flow_inr_cr"])
                    if row.get("estimated_passive_flow_inr_cr")
                    else None
                )
                src_url = str(row.get("source_url") or "https://www.msci.com/index-review")

                events.append(
                    CatalystEvent(
                        catalyst_id=f"CAT-REBAL-ANN-{reb_id}",
                        ticker=ticker,
                        exchange="NSE",
                        isin=isin,
                        catalyst_type=CatalystType.SUPPLY_LOCKIN_EXPIRY,
                        forcing_date=ann_dt,
                        date_confidence=DateConfidence.CONFIRMED_EXCHANGE,
                        title=f"{ticker} {idx_fam_raw} {action_type} Announcement",
                        source_dataset_id="index_rebalance_events",
                        source_url=src_url,
                        payload=SupplyLockinPayload(
                            subtype="INDEX_REBALANCE",
                            shares_unlocked_pct_float=1.0,
                            lockin_stage="INDEX_ANNOUNCED",
                            seller_archetype="PASSIVE_INDEX_FLOW",
                            flow_direction=flow_dir,  # type: ignore[arg-type]
                            estimated_flow_inr_cr=est_flow,
                            index_family=idx_fam,  # type: ignore[arg-type]
                        ),
                    )
                )
                events.append(
                    CatalystEvent(
                        catalyst_id=f"CAT-REBAL-EFF-{reb_id}",
                        ticker=ticker,
                        exchange="NSE",
                        isin=isin,
                        catalyst_type=CatalystType.SUPPLY_LOCKIN_EXPIRY,
                        forcing_date=eff_dt,
                        date_confidence=DateConfidence.CONFIRMED_EXCHANGE,
                        title=f"{ticker} {idx_fam_raw} {action_type} Effective Close",
                        source_dataset_id="index_rebalance_events",
                        source_url=src_url,
                        payload=SupplyLockinPayload(
                            subtype="INDEX_REBALANCE",
                            shares_unlocked_pct_float=1.0,
                            lockin_stage="INDEX_EFFECTIVE",
                            seller_archetype="PASSIVE_INDEX_FLOW",
                            flow_direction=flow_dir,  # type: ignore[arg-type]
                            estimated_flow_inr_cr=est_flow,
                            index_family=idx_fam,  # type: ignore[arg-type]
                        ),
                    )
                )

        return events
