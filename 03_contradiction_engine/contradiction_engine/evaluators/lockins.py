"""Pillar 3 Supply Lock-in, PE Liquidation & Index Rebalance Contradiction Evaluator."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl

from contracts import (
    PRICED_IN_RISK_FLAG,
    CatalystEvent,
    CatalystType,
    ContradictionDirection,
    DataCatalog,
    EmpiricalEvidence,
    MarketExpectation,
    SupplyLockinPayload,
    TradeAction,
)
from contradiction_engine.evaluators.base import BaseContradictionEvaluator, EvaluationOutcome
from contradiction_engine.thresholds import LockinThresholds, load_lockin_thresholds

PRICED_IN_THRESHOLD_BREACH_FLAG = "PRICED_IN_THRESHOLD_BREACH"

CLEAN_DEALS_SCHEMA: dict[str, pl.DataType] = {
    "trade_date": pl.Date,
    "client_name": pl.Utf8,
    "client_archetype": pl.Utf8,
    "buy_qty": pl.Int64,
    "sell_qty": pl.Int64,
    "gross_qty": pl.Int64,
    "net_qty": pl.Int64,
    "net_value_cr": pl.Float64,
    "discount_to_prev_close_pct": pl.Float64,
}


def strip_hft_wash_deals(
    deals_df: pl.DataFrame | None,
    ticker: str,
    start_date: date,
    end_date: date,
    hft_netting_ratio_min: float = 0.20,
) -> pl.DataFrame:
    """Group intraday deals per client and drop HFT/prop desks or symmetrical intraday wash churn."""
    if deals_df is None or deals_df.is_empty() or end_date < start_date:
        return pl.DataFrame(schema=CLEAN_DEALS_SCHEMA)

    norm_ticker = ticker.strip().upper()
    filtered = deals_df.filter(
        (pl.col("ticker").cast(pl.Utf8).str.to_uppercase() == norm_ticker)
        & (pl.col("trade_date").cast(pl.Date) >= start_date)
        & (pl.col("trade_date").cast(pl.Date) <= end_date)
    )
    if filtered.is_empty():
        return pl.DataFrame(schema=CLEAN_DEALS_SCHEMA)

    has_disc = "discount_to_prev_close_pct" in filtered.columns
    prep = filtered.with_columns(
        pl.col("trade_date").cast(pl.Date),
        pl.col("client_name").cast(pl.Utf8),
        pl.col("client_archetype").cast(pl.Utf8),
        pl.when(pl.col("side") == "BUY").then(pl.col("quantity").cast(pl.Int64)).otherwise(0).alias("_buy_qty"),
        pl.when(pl.col("side") == "SELL").then(pl.col("quantity").cast(pl.Int64)).otherwise(0).alias("_sell_qty"),
        pl.when(pl.col("side") == "BUY").then(pl.col("deal_value_inr_cr").cast(pl.Float64)).otherwise(0.0).alias("_buy_val"),
        pl.when(pl.col("side") == "SELL").then(pl.col("deal_value_inr_cr").cast(pl.Float64)).otherwise(0.0).alias("_sell_val"),
        (
            pl.when(pl.col("discount_to_prev_close_pct").is_not_null())
            .then(pl.col("discount_to_prev_close_pct").cast(pl.Float64) * pl.col("deal_value_inr_cr").cast(pl.Float64))
            .otherwise(0.0)
            if has_disc
            else pl.lit(0.0)
        ).alias("_disc_num"),
        (
            pl.when(pl.col("discount_to_prev_close_pct").is_not_null())
            .then(pl.col("deal_value_inr_cr").cast(pl.Float64))
            .otherwise(0.0)
            if has_disc
            else pl.lit(0.0)
        ).alias("_disc_den"),
    )

    grouped = (
        prep.group_by(["trade_date", "client_name", "client_archetype"])
        .agg(
            pl.col("_buy_qty").sum().alias("buy_qty"),
            pl.col("_sell_qty").sum().alias("sell_qty"),
            pl.col("_buy_val").sum().alias("_buy_val_cr"),
            pl.col("_sell_val").sum().alias("_sell_val_cr"),
            pl.col("_disc_num").sum().alias("_disc_num_sum"),
            pl.col("_disc_den").sum().alias("_disc_den_sum"),
        )
        .with_columns(
            (pl.col("buy_qty") + pl.col("sell_qty")).alias("gross_qty"),
            (pl.col("buy_qty") - pl.col("sell_qty")).alias("net_qty"),
            (pl.col("_buy_val_cr") - pl.col("_sell_val_cr")).alias("net_value_cr"),
            pl.when(pl.col("_disc_den_sum") > 0.0)
            .then(pl.col("_disc_num_sum") / pl.col("_disc_den_sum"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("discount_to_prev_close_pct"),
        )
        .with_columns(
            (
                pl.col("net_qty").abs().cast(pl.Float64)
                / pl.max_horizontal([pl.col("gross_qty").cast(pl.Float64), pl.lit(1.0)])
            ).alias("_netting_ratio")
        )
        .filter(
            (pl.col("client_archetype") != "HFT_PROP_DESK")
            & (pl.col("_netting_ratio") >= hft_netting_ratio_min)
        )
        .select(list(CLEAN_DEALS_SCHEMA.keys()))
        .sort(["trade_date", "client_name"])
    )
    return grouped


def compute_forcedness_score(payload: SupplyLockinPayload) -> float:
    """Compute Seller Forcedness Score in [0, 100] from seller archetype, vintage, and MOIC."""
    base_map = {
        "PE_VC_END_OF_LIFE": 60.0,
        "PE_VC_EARLY_VINTAGE": 30.0,
        "DII_ANCHOR_MF": 15.0,
        "PROMOTER_HOLDCO": 10.0,
    }
    score = base_map.get(payload.seller_archetype or "", 40.0)

    if payload.fund_vintage_years is not None:
        if payload.fund_vintage_years >= 7.0:
            score += 25.0
        elif payload.fund_vintage_years >= 5.0:
            score += 10.0

    if payload.estimated_moic is not None:
        if payload.estimated_moic >= 3.0:
            score += 15.0
        elif payload.estimated_moic < 0.9:
            score -= 15.0

    return round(max(0.0, min(100.0, score)), 2)


def compute_days_of_delivery_supply(
    bhavcopy_df: pl.DataFrame | None,
    ticker: str,
    eval_date: date,
    estimated_flow_inr_cr: float | None,
) -> tuple[float | None, float | None]:
    """Compute D_supply using strictly trailing 20d median delivery turnover (delivery_qty * close / 1e7)."""
    if (
        estimated_flow_inr_cr is None
        or bhavcopy_df is None
        or bhavcopy_df.is_empty()
        or "delivery_qty" not in bhavcopy_df.columns
        or "close_price" not in bhavcopy_df.columns
    ):
        return None, None

    norm_ticker = ticker.strip().upper()
    tdf = (
        bhavcopy_df.filter(
            (pl.col("ticker").cast(pl.Utf8).str.to_uppercase() == norm_ticker)
            & (pl.col("trade_date").cast(pl.Date) <= eval_date)
            & pl.col("delivery_qty").is_not_null()
            & pl.col("close_price").is_not_null()
            & (pl.col("delivery_qty") > 0)
            & (pl.col("close_price") > 0.0)
        )
        .sort("trade_date")
        .tail(20)
    )
    if tdf.is_empty():
        return None, None

    deliv_turn = (
        (tdf["delivery_qty"].cast(pl.Float64) * tdf["close_price"].cast(pl.Float64)) / 1e7
    )
    med_20d_deliv_cr = float(deliv_turn.median())
    d_supply = float(estimated_flow_inr_cr) / max(med_20d_deliv_cr, 1e-6)
    return round(d_supply, 4), round(med_20d_deliv_cr, 4)


class LockinContradictionEvaluator(BaseContradictionEvaluator):
    """Evaluates SUPPLY_LOCKIN_EXPIRY catalysts against HFT-stripped institutional blocks & delivery supply."""

    catalyst_type = CatalystType.SUPPLY_LOCKIN_EXPIRY
    deals_dataset_id = "nse_bulk_block_deals"
    bhavcopy_dataset_id = "nse_bhavcopy_delivery"

    def __init__(
        self,
        allow_stale: bool = False,
        thresholds: LockinThresholds | None = None,
        deals_df: pl.DataFrame | None = None,
        bhavcopy_df: pl.DataFrame | None = None,
    ) -> None:
        self.allow_stale = allow_stale
        self.thresholds = thresholds or load_lockin_thresholds()
        self._injected_deals_df = deals_df
        self._injected_bhavcopy_df = bhavcopy_df

    def _compute_long_action_and_score(
        self,
        base_score: float,
        expectation: MarketExpectation,
        risk_flags: list[str],
    ) -> tuple[TradeAction, float, list[str]]:
        flags = list(risk_flags)
        alpha = expectation.positioning.alpha_15d_pct
        dar_z = expectation.positioning.dar_zscore

        if expectation.positioning.already_priced_in or alpha > 7.0:
            if PRICED_IN_RISK_FLAG not in flags:
                flags.append(PRICED_IN_RISK_FLAG)
            return TradeAction.AVOID_PRICED_IN, round(min(100.0, base_score), 2), flags

        if alpha > self.thresholds.priced_in_alpha_pct:
            if PRICED_IN_THRESHOLD_BREACH_FLAG not in flags:
                flags.append(PRICED_IN_THRESHOLD_BREACH_FLAG)
            return TradeAction.AVOID_PRICED_IN, round(min(100.0, base_score), 2), flags

        score = base_score
        if (
            alpha <= self.thresholds.coiled_spring_max_alpha_pct
            and dar_z >= self.thresholds.coiled_spring_min_dar_z
        ):
            score = min(100.0, score + self.thresholds.coiled_spring_score_boost)
            return TradeAction.HIGH_CONVICTION_LONG, round(score, 2), flags

        if score >= 55.0:
            return TradeAction.WATCHLIST_LONG, round(min(100.0, score), 2), flags
        return TradeAction.NO_TRADE_INSUFFICIENT_EDGE, round(min(100.0, score), 2), flags

    def _evaluate_with_dataframes(
        self,
        catalyst: CatalystEvent,
        expectation: MarketExpectation,
        deals_df: pl.DataFrame | None,
        bhavcopy_df: pl.DataFrame | None,
        dataset_as_of_utc: datetime,
        now_utc: datetime,
    ) -> EvaluationOutcome:
        if not expectation.ready_for_contradiction_test:
            return EvaluationOutcome(
                evidence=[],
                implied_direction=ContradictionDirection.BLOCKED_UNVERIFIED,
                risk_flags=["UNVERIFIED_EXPECTATION_GATE"],
                recommended_action_override=TradeAction.HALTED_NEEDS_VERIFICATION,
                conviction_score_override=0.0,
            )

        if not isinstance(catalyst.payload, SupplyLockinPayload):
            return EvaluationOutcome(
                evidence=[],
                implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
                risk_flags=["INVALID_PAYLOAD_TYPE"],
                recommended_action_override=TradeAction.NO_TRADE_INSUFFICIENT_EDGE,
                conviction_score_override=0.0,
            )

        payload = catalyst.payload
        eval_date = expectation.positioning.as_of_date
        days_since_forcing = (eval_date - catalyst.forcing_date).days
        alpha = expectation.positioning.alpha_15d_pct
        dar_z = expectation.positioning.dar_zscore

        forcedness = compute_forcedness_score(payload)
        d_supply, med_20d_deliv_cr = compute_days_of_delivery_supply(
            bhavcopy_df=bhavcopy_df,
            ticker=catalyst.ticker,
            eval_date=eval_date,
            estimated_flow_inr_cr=payload.estimated_flow_inr_cr,
        )

        win_start = catalyst.forcing_date - timedelta(days=5)
        clean_deals = strip_hft_wash_deals(
            deals_df=deals_df,
            ticker=catalyst.ticker,
            start_date=win_start,
            end_date=eval_date,
            hft_netting_ratio_min=self.thresholds.hft_netting_ratio_min,
        )

        inst_net_buy_cr = 0.0
        sponsor_net_sell_cr = 0.0
        weighted_block_discount_pct: float | None = None
        if not clean_deals.is_empty():
            inst_buys = clean_deals.filter(
                pl.col("client_archetype").is_in(["DII_MF", "FII_LONG_ONLY"])
                & (pl.col("net_value_cr") > 0.0)
            )
            if not inst_buys.is_empty():
                inst_net_buy_cr = float(inst_buys["net_value_cr"].sum())
                disc_rows = inst_buys.filter(pl.col("discount_to_prev_close_pct").is_not_null())
                if not disc_rows.is_empty():
                    val_sum = float(disc_rows["net_value_cr"].sum())
                    if val_sum > 0.0:
                        weighted_block_discount_pct = round(
                            float(
                                (disc_rows["discount_to_prev_close_pct"] * disc_rows["net_value_cr"]).sum()
                            )
                            / val_sum,
                            4,
                        )

            sponsor_sells = clean_deals.filter(
                pl.col("client_archetype").is_in(["PE_VC_FUND", "PROMOTER"])
                & (pl.col("net_value_cr") < 0.0)
            )
            if not sponsor_sells.is_empty():
                sponsor_net_sell_cr = float(sponsor_sells["net_value_cr"].abs().sum())

        denom_cr = max(sponsor_net_sell_cr, payload.estimated_flow_inr_cr or 0.0, 1e-6)
        absorption_ratio = round(inst_net_buy_cr / denom_cr, 4)

        ref_claim = expectation.assumptions[0]
        bullish_or_neutral_claims = [
            c for c in expectation.assumptions if c.direction_assumed in ("BULLISH", "NEUTRAL")
        ]
        bullish_claims = [c for c in expectation.assumptions if c.direction_assumed == "BULLISH"]
        bearish_claims = [c for c in expectation.assumptions if c.direction_assumed == "BEARISH"]

        cal_dataset_id = (
            "index_rebalance_events"
            if payload.subtype == "INDEX_REBALANCE"
            else "supply_lockin_calendar"
        )

        # Materiality filter
        if d_supply is not None and d_supply < self.thresholds.supply_days_material_min:
            ev = EmpiricalEvidence(
                claim_id=ref_claim.claim_id,
                dataset_id=self.bhavcopy_dataset_id,
                dataset_as_of_utc=dataset_as_of_utc,
                observed_value=d_supply,
                robust_mad_zscore=round(d_supply - self.thresholds.supply_days_material_min, 2),
                contradiction_summary=(
                    f"Immaterial supply/flow ({d_supply:.2f}x 20d median delivery turnover of "
                    f"Rs {med_20d_deliv_cr or 0.0:.2f} Cr/day < {self.thresholds.supply_days_material_min:.2f}x)."
                ),
                contradicts_market=False,
            )
            return EvaluationOutcome(
                evidence=[ev],
                implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
                risk_flags=["IMMATERIAL_SUPPLY_OVERHANG"],
                recommended_action_override=TradeAction.NO_TRADE_INSUFFICIENT_EDGE,
                conviction_score_override=35.0,
                invalidation_override="Re-evaluate only if tranche size increases above 1.5 days of median delivery turnover.",
            )

        # Regime 1: Unpriced Forced PE Liquidation Trap
        if (
            payload.flow_direction == "SUPPLY_OVERHANG"
            and -20 <= days_since_forcing <= 10
            and forcedness >= self.thresholds.forcedness_trap_min
            and d_supply is not None
            and d_supply >= self.thresholds.supply_days_trap_min
            and absorption_ratio < self.thresholds.absorption_weak_max
            and bullish_or_neutral_claims
        ):
            claim = bullish_or_neutral_claims[0]
            trap_score = round(
                min(
                    100.0,
                    max(
                        65.0,
                        0.45 * forcedness + 4.5 * min(d_supply, 10.0) + 15.0 * (1.0 - absorption_ratio),
                    ),
                ),
                2,
            )
            ev1 = EmpiricalEvidence(
                claim_id=claim.claim_id,
                dataset_id=cal_dataset_id,
                dataset_as_of_utc=dataset_as_of_utc,
                observed_value=forcedness,
                robust_mad_zscore=-round((forcedness - self.thresholds.forcedness_trap_min) / 10.0 + 1.5, 2),
                contradiction_summary=(
                    f"Forced {payload.seller_archetype or 'PE'} seller score={forcedness:.1f}/100 "
                    f"with D_supply={d_supply:.2f}d vs Rs {med_20d_deliv_cr or 0.0:.2f} Cr/d median delivery."
                ),
                contradicts_market=True,
            )
            ev2 = EmpiricalEvidence(
                claim_id=claim.claim_id,
                dataset_id=self.deals_dataset_id,
                dataset_as_of_utc=dataset_as_of_utc,
                observed_value=absorption_ratio,
                robust_mad_zscore=-2.4,
                contradiction_summary=(
                    f"Clean DII/FII absorption={absorption_ratio:.2f} (Rs {inst_net_buy_cr:.1f} Cr bought) "
                    f"far below {self.thresholds.absorption_weak_max:.2f} threshold."
                ),
                contradicts_market=True,
            )
            return EvaluationOutcome(
                evidence=[ev1, ev2],
                implied_direction=ContradictionDirection.NEGATIVE_TRAP,
                risk_flags=["FORCED_PE_LIQUIDATION_OVERHANG"],
                recommended_action_override=TradeAction.AVOID_OR_SHORT_TRAP,
                conviction_score_override=trap_score,
                invalidation_override=(
                    "Trap invalidated if HFT-stripped DII/FII net absorption rises >= 60% of tranche within 10 trading days."
                ),
            )

        # Regime 2: Crowded Index Front-Run Exit Trap
        if (
            payload.subtype == "INDEX_REBALANCE"
            and payload.flow_direction == "PASSIVE_INFLOW"
            and -5 <= days_since_forcing <= 0
            and alpha > self.thresholds.priced_in_alpha_pct
            and dar_z < self.thresholds.index_frontrun_dar_z_max
            and bullish_claims
        ):
            claim = bullish_claims[0]
            flags = ["INDEX_FRONTRUN_EXIT_LIQUIDITY"]
            if alpha > 7.0 or expectation.positioning.already_priced_in:
                flags.append(PRICED_IN_RISK_FLAG)
            trap_score = round(min(100.0, max(70.0, 68.0 + (alpha - 7.0) * 3.0)), 2)
            ev = EmpiricalEvidence(
                claim_id=claim.claim_id,
                dataset_id=self.bhavcopy_dataset_id,
                dataset_as_of_utc=dataset_as_of_utc,
                observed_value=alpha,
                robust_mad_zscore=round(dar_z, 2),
                contradiction_summary=(
                    f"Crowded index front-run ahead of {payload.index_family or 'INDEX'} effective close: "
                    f"alpha_15d={alpha:+.2f}% with weak delivery DAR_Z={dar_z:+.2f}."
                ),
                contradicts_market=True,
            )
            return EvaluationOutcome(
                evidence=[ev],
                implied_direction=ContradictionDirection.NEGATIVE_TRAP,
                risk_flags=flags,
                recommended_action_override=TradeAction.AVOID_OR_SHORT_TRAP,
                conviction_score_override=trap_score,
                invalidation_override=(
                    "Invalidated if DAR_Z surges >= 1.5 with follow-through buying after effective close."
                ),
            )

        # Regime 3: Phantom Overhang / False Panic Long
        if (
            payload.flow_direction == "SUPPLY_OVERHANG"
            and -15 <= days_since_forcing <= 15
            and bearish_claims
            and forcedness <= self.thresholds.forcedness_phantom_max
            and alpha <= self.thresholds.panic_exhaustion_alpha_max_pct
        ):
            claim = bearish_claims[0]
            base_score = 76.0
            action, final_score, flags = self._compute_long_action_and_score(
                base_score, expectation, ["PHANTOM_OVERHANG_FALSE_PANIC"]
            )
            ev = EmpiricalEvidence(
                claim_id=claim.claim_id,
                dataset_id=cal_dataset_id,
                dataset_as_of_utc=dataset_as_of_utc,
                observed_value=forcedness,
                robust_mad_zscore=round(dar_z, 2),
                contradiction_summary=(
                    f"Phantom overhang: seller forcedness={forcedness:.1f} <= {self.thresholds.forcedness_phantom_max:.0f} "
                    f"while stock sold off {alpha:+.2f}% (15d alpha) with DAR_Z={dar_z:+.2f}."
                ),
                contradicts_market=True,
            )
            return EvaluationOutcome(
                evidence=[ev],
                implied_direction=ContradictionDirection.POSITIVE_SURPRISE,
                risk_flags=flags,
                recommended_action_override=action,
                conviction_score_override=final_score,
                invalidation_override=(
                    "Long invalidated if holder announces an unscheduled secondary block sale below market."
                ),
            )

        # Regime 4: Clean Block Clearance Snapback (with Regime 5 Crowded Gate)
        is_distressed = (
            weighted_block_discount_pct is not None
            and weighted_block_discount_pct >= self.thresholds.block_discount_distressed_min_pct
        )
        discount_ok = (
            weighted_block_discount_pct is None
            or weighted_block_discount_pct <= self.thresholds.block_discount_clean_max_pct
        )
        if (
            payload.flow_direction == "SUPPLY_OVERHANG"
            and (0 <= days_since_forcing <= 30 or payload.lockin_stage == "BLOCK_ABSORPTION_ACTIVE")
            and d_supply is not None
            and d_supply >= self.thresholds.supply_days_snapback_min
            and absorption_ratio >= self.thresholds.absorption_clean_min
            and discount_ok
        ):
            base_score = min(92.0, 68.0 + 18.0 * min(absorption_ratio, 1.0) + 1.5 * min(d_supply, 6.0))
            action, final_score, flags = self._compute_long_action_and_score(
                base_score, expectation, ["CLEAN_BLOCK_CLEARANCE_SNAPBACK"]
            )
            ev = EmpiricalEvidence(
                claim_id=ref_claim.claim_id,
                dataset_id=self.deals_dataset_id,
                dataset_as_of_utc=dataset_as_of_utc,
                observed_value=absorption_ratio,
                robust_mad_zscore=round(max(2.0, 1.5 + absorption_ratio * 2.0), 2),
                contradiction_summary=(
                    f"Clean institutional clearance: DII/FII absorbed {absorption_ratio * 100.0:.1f}% "
                    f"(Rs {inst_net_buy_cr:.1f} Cr) across {d_supply:.2f}d delivery supply at "
                    f"{weighted_block_discount_pct if weighted_block_discount_pct is not None else 0.0:.2f}% discount."
                ),
                contradicts_market=True,
            )
            return EvaluationOutcome(
                evidence=[ev],
                implied_direction=ContradictionDirection.POSITIVE_SURPRISE,
                risk_flags=flags,
                recommended_action_override=action,
                conviction_score_override=final_score,
                invalidation_override=(
                    "Exit if block clearance price is breached on high volume or follow-on sponsor selling resumes."
                ),
            )

        # Default: Aligned / Insufficient Edge
        default_flags = ["DISTRESSED_BLOCK_DISCOUNT"] if is_distressed else []
        ev_default = EmpiricalEvidence(
            claim_id=ref_claim.claim_id,
            dataset_id=self.deals_dataset_id,
            dataset_as_of_utc=dataset_as_of_utc,
            observed_value=absorption_ratio,
            robust_mad_zscore=round(dar_z, 2),
            contradiction_summary=(
                f"No decisive lock-in/rebalance contradiction: forcedness={forcedness:.1f}, "
                f"D_supply={d_supply if d_supply is not None else 'N/A'}, absorption={absorption_ratio:.2f}."
            ),
            contradicts_market=False,
        )
        return EvaluationOutcome(
            evidence=[ev_default],
            implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
            risk_flags=default_flags,
            recommended_action_override=TradeAction.NO_TRADE_INSUFFICIENT_EDGE,
            conviction_score_override=45.0,
            invalidation_override="Monitor for confirmed institutional block clearance or passive flow shock.",
        )

    def _load_optional_store_df(
        self,
        catalog: DataCatalog,
        store_dir: Path,
        dataset_id: str,
        now_utc: datetime,
    ) -> tuple[pl.DataFrame | None, datetime | None, str | None]:
        manifest = catalog.datasets.get(dataset_id)
        if manifest is None:
            return None, None, None
        if not self.allow_stale and manifest.is_stale(now_utc):
            return None, manifest.last_updated_utc, f"STALE_DATASET:{dataset_id}"
        path = store_dir / manifest.relative_path
        if not path.exists():
            return None, manifest.last_updated_utc, f"MISSING_DATASET_FILE:{dataset_id}"
        return pl.read_parquet(path), manifest.last_updated_utc, None

    def evaluate_pit(
        self,
        catalyst: CatalystEvent,
        expectation: MarketExpectation,
        pit_deals_df: pl.DataFrame | None,
        pit_bhavcopy_df: pl.DataFrame | None,
        dataset_as_of_utc: datetime,
        now_utc: datetime,
    ) -> EvaluationOutcome:
        """Bi-temporal Point-in-Time evaluation using caller-sliced DataFrames."""
        return self._evaluate_with_dataframes(
            catalyst=catalyst,
            expectation=expectation,
            deals_df=pit_deals_df,
            bhavcopy_df=pit_bhavcopy_df,
            dataset_as_of_utc=dataset_as_of_utc,
            now_utc=now_utc,
        )

    def evaluate(
        self,
        catalyst: CatalystEvent,
        expectation: MarketExpectation,
        catalog: DataCatalog,
        store_dir: Path,
        now_utc: datetime,
    ) -> EvaluationOutcome:
        if self._injected_deals_df is not None or self._injected_bhavcopy_df is not None:
            return self._evaluate_with_dataframes(
                catalyst=catalyst,
                expectation=expectation,
                deals_df=self._injected_deals_df,
                bhavcopy_df=self._injected_bhavcopy_df,
                dataset_as_of_utc=now_utc,
                now_utc=now_utc,
            )

        deals_df, deals_ts, deals_err = self._load_optional_store_df(
            catalog, store_dir, self.deals_dataset_id, now_utc
        )
        bhav_df, bhav_ts, bhav_err = self._load_optional_store_df(
            catalog, store_dir, self.bhavcopy_dataset_id, now_utc
        )
        primary_ds = (
            "index_rebalance_events"
            if isinstance(catalyst.payload, SupplyLockinPayload)
            and catalyst.payload.subtype == "INDEX_REBALANCE"
            else "supply_lockin_calendar"
        )
        _, primary_ts, primary_err = self._load_optional_store_df(
            catalog, store_dir, primary_ds, now_utc
        )

        err = deals_err or bhav_err or primary_err
        if err is not None:
            return EvaluationOutcome(
                evidence=[],
                implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
                risk_flags=[err, "STALE_OR_MISSING_DATASET"],
            )

        as_of_ts = deals_ts or bhav_ts or primary_ts or now_utc
        return self._evaluate_with_dataframes(
            catalyst=catalyst,
            expectation=expectation,
            deals_df=deals_df,
            bhavcopy_df=bhav_df,
            dataset_as_of_utc=as_of_ts,
            now_utc=now_utc,
        )
