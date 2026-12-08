"""Pillar 3 Earnings Print Contradiction Evaluator (Stratified Demand, UEEF, FIFO-BOM, Binary Cap)."""

from __future__ import annotations

import math
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl

from contracts import (
    PRICED_IN_RISK_FLAG,
    CatalystEvent,
    CatalystType,
    ContradictionDirection,
    DataCatalog,
    EarningsPayload,
    EmpiricalEvidence,
    MarketExpectation,
    TradeAction,
)
from contradiction_engine.evaluators.base import BaseContradictionEvaluator, EvaluationOutcome
from contradiction_engine.math_primitives import robust_mad_zscore
from contradiction_engine.thresholds import EarningsThresholds, load_earnings_thresholds

PRICED_IN_THRESHOLD_BREACH_FLAG = "PRICED_IN_THRESHOLD_BREACH"


def pareto_log_bsr(raw_bsr: float, alpha: float = 0.85) -> float:
    """Convert raw marketplace Best Seller Rank into Pareto log-velocity: -alpha * ln(max(BSR, 1))."""
    return -float(alpha) * math.log(max(float(raw_bsr), 1.0))


def _weighted_daily_series(
    df: pl.DataFrame,
    val_col: str,
) -> list[tuple[date, float]]:
    if df.is_empty():
        return []
    sub = df.filter(pl.col(val_col).is_not_null())
    if sub.is_empty():
        return []
    w_col = (
        pl.when(pl.col("proxy_weight").is_not_null() & (pl.col("proxy_weight") > 0.0))
        .then(pl.col("proxy_weight").cast(pl.Float64))
        .otherwise(1.0)
        if "proxy_weight" in sub.columns
        else pl.lit(1.0)
    )
    grouped = (
        sub.with_columns(w_col.alias("_w"))
        .group_by("obs_date")
        .agg(
            (pl.col(val_col).cast(pl.Float64) * pl.col("_w")).sum().alias("_num"),
            pl.col("_w").sum().alias("_den"),
        )
        .filter(pl.col("_den") > 0.0)
        .with_columns((pl.col("_num") / pl.col("_den")).alias("_val"))
        .sort("obs_date")
    )
    return [(r["obs_date"], float(r["_val"])) for r in grouped.iter_rows(named=True)]


def _channel_mad_zscore(
    daily_series: list[tuple[date, float]],
    eval_date: date,
) -> float | None:
    if not daily_series:
        return None
    curr_start = eval_date - timedelta(days=13)
    base_end = eval_date - timedelta(days=14)
    curr_vals = [v for dt, v in daily_series if curr_start <= dt <= eval_date]
    base_vals = [v for dt, v in daily_series if dt <= base_end]
    if not curr_vals or len(base_vals) < 3:
        return None
    obs_mean = sum(curr_vals) / len(curr_vals)
    return round(robust_mad_zscore(obs_mean, base_vals), 4)


def _weighted_unit_cif(df: pl.DataFrame) -> float | None:
    if df.is_empty():
        return None
    if "quantity" in df.columns and "assessable_value_usd" in df.columns:
        tot_qty = float(df["quantity"].cast(pl.Float64).sum() or 0.0)
        tot_val = float(df["assessable_value_usd"].cast(pl.Float64).sum() or 0.0)
        if tot_qty > 0.0 and tot_val > 0.0:
            return tot_val / tot_qty
    if "unit_cif_usd" in df.columns:
        sub = df.filter(pl.col("unit_cif_usd").is_not_null() & (pl.col("unit_cif_usd") > 0.0))
        if not sub.is_empty():
            return float(sub["unit_cif_usd"].cast(pl.Float64).mean())
    return None


class EarningsContradictionEvaluator(BaseContradictionEvaluator):
    """Evaluates EARNINGS_PRINT catalysts across demand velocity, UEEF, FIFO BOM CIF, and binary cap."""

    catalyst_type = CatalystType.EARNINGS_PRINT
    demand_dataset_id = "demand_pricing_telemetry"
    customs_dataset_id = "customs_import_flows"

    def __init__(
        self,
        allow_stale: bool = False,
        thresholds: EarningsThresholds | None = None,
        demand_df: pl.DataFrame | None = None,
        customs_df: pl.DataFrame | None = None,
    ) -> None:
        self.allow_stale = allow_stale
        self.thresholds = thresholds or load_earnings_thresholds()
        self._injected_demand_df = demand_df
        self._injected_customs_df = customs_df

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
            self.thresholds.coiled_spring_min_alpha_pct
            <= alpha
            <= self.thresholds.coiled_spring_max_alpha_pct
            and dar_z >= self.thresholds.coiled_spring_min_dar_z
        ):
            score = min(100.0, score + self.thresholds.coiled_spring_score_boost)
            return TradeAction.HIGH_CONVICTION_LONG, round(score, 2), flags

        if score >= 55.0:
            return TradeAction.WATCHLIST_LONG, round(min(100.0, score), 2), flags
        return TradeAction.NO_TRADE_INSUFFICIENT_EDGE, round(min(100.0, score), 2), flags

    def _compute_demand_and_ueef(
        self,
        demand_df: pl.DataFrame | None,
        ticker: str,
        tier1_weight: float,
        eval_date: date,
    ) -> tuple[float | None, float, float, bool, list[str]]:
        flags: list[str] = []
        if demand_df is None or demand_df.is_empty():
            flags.append("DEMAND_TELEMETRY_MISSING")
            return None, 0.0, 0.0, True, flags

        win_start = eval_date - timedelta(days=59)
        tdf = demand_df.filter(
            (pl.col("ticker").cast(pl.Utf8).str.to_uppercase() == ticker.strip().upper())
            & (pl.col("obs_date").cast(pl.Date) >= win_start)
            & (pl.col("obs_date").cast(pl.Date) <= eval_date)
        ).with_columns(pl.col("obs_date").cast(pl.Date))

        if tdf.is_empty():
            flags.append("DEMAND_TELEMETRY_MISSING")
            return None, 0.0, 0.0, True, flags

        channel_zs: list[float] = []

        # 1. MARKETPLACE_BSR (Pareto Log-BSR velocity)
        bsr_df = tdf.filter(
            (pl.col("channel").cast(pl.Utf8).str.to_uppercase() == "MARKETPLACE_BSR")
            & pl.col("raw_bsr").is_not_null()
        )
        if not bsr_df.is_empty():
            alpha_bsr = self.thresholds.pareto_bsr_alpha
            bsr_log_df = bsr_df.with_columns(
                (-pl.lit(alpha_bsr) * pl.max_horizontal([pl.col("raw_bsr").cast(pl.Float64), pl.lit(1.0)]).log()).alias(
                    "_v_log"
                )
            )
            z_bsr = _channel_mad_zscore(_weighted_daily_series(bsr_log_df, "_v_log"), eval_date)
            if z_bsr is not None:
                channel_zs.append(z_bsr)

        # 2. QCOMMERCE_DARKSTORE (Stratified Tier-1 Metro vs Tier-2 Bharat stockout_pct)
        q_df = tdf.filter(
            (pl.col("channel").cast(pl.Utf8).str.to_uppercase() == "QCOMMERCE_DARKSTORE")
            & pl.col("stockout_pct").is_not_null()
        )
        if not q_df.is_empty():
            z_t1 = _channel_mad_zscore(
                _weighted_daily_series(
                    q_df.filter(pl.col("region_tier").cast(pl.Utf8).str.to_uppercase() == "TIER1_METRO"),
                    "stockout_pct",
                ),
                eval_date,
            )
            z_t2 = _channel_mad_zscore(
                _weighted_daily_series(
                    q_df.filter(pl.col("region_tier").cast(pl.Utf8).str.to_uppercase() == "TIER2_BHARAT"),
                    "stockout_pct",
                ),
                eval_date,
            )
            if z_t1 is not None and z_t2 is not None:
                channel_zs.append(round(tier1_weight * z_t1 + (1.0 - tier1_weight) * z_t2, 4))
            elif z_t1 is not None:
                channel_zs.append(z_t1)
            elif z_t2 is not None:
                channel_zs.append(z_t2)
            else:
                z_all = _channel_mad_zscore(_weighted_daily_series(q_df, "stockout_pct"), eval_date)
                if z_all is not None:
                    channel_zs.append(z_all)

        # 3. PHYSICAL_DISPATCH
        disp_df = tdf.filter(
            (pl.col("channel").cast(pl.Utf8).str.to_uppercase() == "PHYSICAL_DISPATCH")
            & pl.col("dispatch_volume").is_not_null()
        )
        if not disp_df.is_empty():
            z_disp = _channel_mad_zscore(_weighted_daily_series(disp_df, "dispatch_volume"), eval_date)
            if z_disp is not None:
                channel_zs.append(z_disp)

        if channel_zs:
            z_demand: float | None = round(sum(channel_zs) / len(channel_zs), 4)
        else:
            flags.append("DEMAND_TELEMETRY_MISSING")
            z_demand = None

        # Unit Economics Erosion Factor (UEEF)
        delta_ueef = 0.0
        delta_p_realized = 0.0
        pricing_intact = True
        if "mrp_inr" in tdf.columns and "realized_price_inr" in tdf.columns:
            p_df = tdf.filter(
                pl.col("mrp_inr").is_not_null()
                & pl.col("realized_price_inr").is_not_null()
                & (pl.col("mrp_inr") > 0.0)
                & (pl.col("realized_price_inr") > 0.0)
            ).with_columns(
                ((pl.col("mrp_inr").cast(pl.Float64) - pl.col("realized_price_inr").cast(pl.Float64)) / pl.col("mrp_inr").cast(pl.Float64)).alias("_ueef")
            )
            ueef_series = _weighted_daily_series(p_df, "_ueef")
            curr_start = eval_date - timedelta(days=13)
            base_end = eval_date - timedelta(days=14)
            u_curr = [v for dt, v in ueef_series if curr_start <= dt <= eval_date]
            u_base = [v for dt, v in ueef_series if dt <= base_end]
            if u_curr and u_base:
                delta_ueef = round((sum(u_curr) / len(u_curr)) - (sum(u_base) / len(u_base)), 6)
                delta_p_realized = round(-delta_ueef, 6)
                pricing_intact = delta_ueef < self.thresholds.ueef_erosion_pct_threshold

        return z_demand, delta_ueef, delta_p_realized, pricing_intact, flags

    def _compute_fifo_bom_drag(
        self,
        customs_df: pl.DataFrame | None,
        payload: EarningsPayload,
        eval_date: date,
    ) -> tuple[float, list[str]]:
        if not payload.bom_weights:
            return 0.0, []
        if customs_df is None or customs_df.is_empty():
            return 0.0, ["BOM_IEC_DATA_UNAVAILABLE"] if payload.iec_codes else []

        boe_cutoff = eval_date - timedelta(days=self.thresholds.boe_publication_lag_days)
        dgcis_cutoff = eval_date - timedelta(days=self.thresholds.dgcis_publication_lag_days)
        pit_df = customs_df.with_columns(pl.col("period_date").cast(pl.Date)).filter(
            ((pl.col("granularity") == "DAILY_BOE") & (pl.col("period_date") <= boe_cutoff))
            | ((pl.col("granularity") == "MONTHLY_DGCIS") & (pl.col("period_date") <= dgcis_cutoff))
        )

        # Strict Consignee IEC Isolation
        if payload.iec_codes:
            iec_set = [c.strip().upper() for c in payload.iec_codes if c.strip()]
            pit_df = pit_df.filter(
                (pl.col("granularity") == "DAILY_BOE")
                & pl.col("importer_iec").is_not_null()
                & pl.col("importer_iec").cast(pl.Utf8).str.to_uppercase().is_in(iec_set)
            )
            if pit_df.is_empty():
                return 0.0, ["BOM_IEC_DATA_UNAVAILABLE"]

        tau = payload.fifo_lag_days
        curr_end = eval_date - timedelta(days=tau)
        curr_start = eval_date - timedelta(days=tau + 45)
        base_end = eval_date - timedelta(days=tau + 46)
        base_start = eval_date - timedelta(days=tau + 180)

        window_df = pit_df.filter(
            (pl.col("period_date") >= base_start) & (pl.col("period_date") <= curr_end)
        )
        if window_df.is_empty():
            return 0.0, ["BOM_IEC_DATA_UNAVAILABLE"] if payload.iec_codes else []

        hs_col = pl.col("hs_code").cast(pl.Utf8).str.replace_all(r"\D", "")
        window_df = window_df.with_columns(hs_col.alias("_clean_hs"))

        bom_drag = 0.0
        matched_any_hs = False
        for raw_hs, weight in payload.bom_weights.items():
            hs_prefix = re.sub(r"\D", "", str(raw_hs))
            if not hs_prefix:
                continue
            hs_rows = window_df.filter(pl.col("_clean_hs").str.starts_with(hs_prefix))
            if hs_rows.is_empty():
                continue
            matched_any_hs = True
            cif_curr = _weighted_unit_cif(
                hs_rows.filter((pl.col("period_date") >= curr_start) & (pl.col("period_date") <= curr_end))
            )
            cif_base = _weighted_unit_cif(
                hs_rows.filter((pl.col("period_date") >= base_start) & (pl.col("period_date") <= base_end))
            )
            if cif_curr is not None and cif_base is not None and cif_base > 0.0:
                bom_drag += float(weight) * ((cif_curr - cif_base) / cif_base)

        if not matched_any_hs and payload.iec_codes:
            return 0.0, ["BOM_IEC_DATA_UNAVAILABLE"]

        return round(bom_drag, 6), []

    def _evaluate_with_dataframes(
        self,
        catalyst: CatalystEvent,
        expectation: MarketExpectation,
        demand_df: pl.DataFrame | None,
        customs_df: pl.DataFrame | None,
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

        if not isinstance(catalyst.payload, EarningsPayload):
            return EvaluationOutcome(
                evidence=[],
                implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
                risk_flags=["INVALID_PAYLOAD_TYPE"],
                recommended_action_override=TradeAction.NO_TRADE_INSUFFICIENT_EDGE,
                conviction_score_override=0.0,
            )

        payload = catalyst.payload
        eval_date = expectation.positioning.as_of_date
        days_to_print = (catalyst.forcing_date - eval_date).days
        if days_to_print <= 1:
            effective_window = "BINARY_EVENT_HOLD"
        elif days_to_print <= 12:
            effective_window = "INTIMATION_DRIFT"
        else:
            effective_window = "STEALTH_ACCUMULATION"

        z_demand, delta_ueef, delta_p_realized, pricing_intact, demand_flags = self._compute_demand_and_ueef(
            demand_df=demand_df,
            ticker=catalyst.ticker,
            tier1_weight=payload.tier1_weight,
            eval_date=eval_date,
        )
        bom_cif_drag, bom_flags = self._compute_fifo_bom_drag(
            customs_df=customs_df,
            payload=payload,
            eval_date=eval_date,
        )
        delta_gms = round(delta_p_realized - bom_cif_drag, 6)

        base_pi = payload.base_pi or ((payload.base_dol or 1.5) * (payload.revenue_weight or 0.7))
        pi_mult = max(
            self.thresholds.pi_clip_min,
            min(self.thresholds.pi_clip_max, 1.0 + 2.0 * delta_gms),
        )
        pi_eff = round(base_pi * pi_mult, 4)

        all_flags = demand_flags + bom_flags
        bullish_claims = [c for c in expectation.assumptions if c.direction_assumed == "BULLISH"]
        ref_claim = expectation.assumptions[0]
        cal_ds = catalyst.source_dataset_id or "earnings_universe_specs"

        # Regime 1: BOM Margin Squeeze Trap (active across ALL windows including Binary Hold)
        if (
            z_demand is not None
            and z_demand >= self.thresholds.demand_surge_z_threshold
            and pricing_intact
            and delta_gms < self.thresholds.bom_trap_gms_pct
            and bullish_claims
        ):
            claim = bullish_claims[0]
            trap_score = round(
                min(100.0, max(72.0, 70.0 + abs(delta_gms) * 200.0 + min(z_demand, 4.0) * 3.0)),
                2,
            )
            ev1 = EmpiricalEvidence(
                claim_id=claim.claim_id,
                dataset_id=self.demand_dataset_id,
                dataset_as_of_utc=dataset_as_of_utc,
                observed_value=z_demand,
                robust_mad_zscore=z_demand,
                contradiction_summary=(
                    f"Channel demand Z={z_demand:+.2f} is surging while pricing remains intact (dUEEF={delta_ueef:+.3f})."
                ),
                contradicts_market=False,
            )
            ev2 = EmpiricalEvidence(
                claim_id=claim.claim_id,
                dataset_id=self.customs_dataset_id,
                dataset_as_of_utc=dataset_as_of_utc,
                observed_value=delta_gms,
                robust_mad_zscore=-round(max(2.0, abs(delta_gms) * 40.0), 2),
                contradiction_summary=(
                    f"FIFO-lagged ({payload.fifo_lag_days}d) IEC-isolated BOM CIF inflation creates gross margin "
                    f"squeeze delta_gms={delta_gms * 100.0:+.2f}% (< {self.thresholds.bom_trap_gms_pct * 100.0:.1f}%)."
                ),
                contradicts_market=True,
            )
            return EvaluationOutcome(
                evidence=[ev1, ev2],
                implied_direction=ContradictionDirection.NEGATIVE_TRAP,
                risk_flags=all_flags + ["BOM_MARGIN_SQUEEZE_TRAP"],
                recommended_action_override=TradeAction.AVOID_OR_SHORT_TRAP,
                conviction_score_override=trap_score,
                invalidation_override=(
                    f"Trap invalidated if consolidated gross margin expands YoY on {payload.fiscal_quarter} print."
                ),
            )

        # Regime 2: Promotional Margin Erosion Trap (active across ALL windows including Binary Hold)
        if (
            z_demand is not None
            and z_demand >= self.thresholds.demand_surge_z_threshold
            and not pricing_intact
            and bullish_claims
        ):
            claim = bullish_claims[0]
            trap_score = round(
                min(100.0, max(70.0, 68.0 + delta_ueef * 350.0 + min(z_demand, 4.0) * 3.0)),
                2,
            )
            ev = EmpiricalEvidence(
                claim_id=claim.claim_id,
                dataset_id=self.demand_dataset_id,
                dataset_as_of_utc=dataset_as_of_utc,
                observed_value=delta_ueef,
                robust_mad_zscore=-round(max(2.0, delta_ueef * 50.0), 2),
                contradiction_summary=(
                    f"Promotional erosion trap: demand Z={z_demand:+.2f} bought via discounting dUEEF={delta_ueef * 100.0:+.2f}% "
                    f"(>= {self.thresholds.ueef_erosion_pct_threshold * 100.0:.1f}%)."
                ),
                contradicts_market=True,
            )
            return EvaluationOutcome(
                evidence=[ev],
                implied_direction=ContradictionDirection.NEGATIVE_TRAP,
                risk_flags=all_flags + ["UEEF_PROMOTIONAL_EROSION_TRAP"],
                recommended_action_override=TradeAction.AVOID_OR_SHORT_TRAP,
                conviction_score_override=trap_score,
                invalidation_override=(
                    f"Trap invalidated if realized selling price recovers without channel de-stocking on {payload.fiscal_quarter}."
                ),
            )

        # Hard Binary Window Cap for Fresh Longs
        if effective_window == "BINARY_EVENT_HOLD":
            ev_bin = EmpiricalEvidence(
                claim_id=ref_claim.claim_id,
                dataset_id=cal_ds,
                dataset_as_of_utc=dataset_as_of_utc,
                observed_value=float(days_to_print),
                robust_mad_zscore=round(z_demand or 0.0, 2),
                contradiction_summary=(
                    f"Binary event hold window ({days_to_print}d to {payload.fiscal_quarter} print): fresh long entries capped."
                ),
                contradicts_market=False,
            )
            return EvaluationOutcome(
                evidence=[ev_bin],
                implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
                risk_flags=all_flags + ["BINARY_EVENT_HOLD_LONG_BLOCKED"],
                recommended_action_override=TradeAction.NO_TRADE_INSUFFICIENT_EDGE,
                conviction_score_override=40.0,
                invalidation_override="Re-evaluate post-earnings reaction after actual quarterly print is published.",
            )

        # Regime 3: Stealth Volume + Margin Inflection (Long Edge -> with Regime 4 Crowding Gate)
        if (
            effective_window in ("STEALTH_ACCUMULATION", "INTIMATION_DRIFT")
            and z_demand is not None
            and z_demand >= self.thresholds.demand_surge_z_threshold
            and pricing_intact
            and delta_gms >= self.thresholds.long_min_gms_pct
            and pi_eff >= self.thresholds.min_effective_pi
        ):
            base_score = min(
                90.0,
                68.0 + min(z_demand, 4.0) * 4.0 + max(0.0, delta_gms) * 80.0 + (pi_eff - 1.0) * 4.0,
            )
            action, final_score, long_flags = self._compute_long_action_and_score(
                base_score, expectation, all_flags + ["EARNINGS_BEAT_INFLECTION"]
            )
            ev1 = EmpiricalEvidence(
                claim_id=ref_claim.claim_id,
                dataset_id=self.demand_dataset_id,
                dataset_as_of_utc=dataset_as_of_utc,
                observed_value=z_demand,
                robust_mad_zscore=z_demand,
                contradiction_summary=(
                    f"Stratified demand surge Z={z_demand:+.2f} with intact pricing (dUEEF={delta_ueef:+.3f})."
                ),
                contradicts_market=True,
            )
            ev2 = EmpiricalEvidence(
                claim_id=ref_claim.claim_id,
                dataset_id=self.customs_dataset_id,
                dataset_as_of_utc=dataset_as_of_utc,
                observed_value=pi_eff,
                robust_mad_zscore=round(pi_eff, 2),
                contradiction_summary=(
                    f"Benign FIFO-lagged BOM bridge delta_gms={delta_gms * 100.0:+.2f}% yields Pi_eff={pi_eff:.2f}x."
                ),
                contradicts_market=True,
            )
            return EvaluationOutcome(
                evidence=[ev1, ev2],
                implied_direction=ContradictionDirection.POSITIVE_SURPRISE,
                risk_flags=long_flags,
                recommended_action_override=action,
                conviction_score_override=final_score,
                invalidation_override=(
                    f"Exit before print if channel UEEF widens >= {self.thresholds.ueef_erosion_pct_threshold * 100.0:.1f}% or 15d alpha > 7%."
                ),
            )

        # Default: Aligned / Insufficient Edge
        ev_def = EmpiricalEvidence(
            claim_id=ref_claim.claim_id,
            dataset_id=self.demand_dataset_id,
            dataset_as_of_utc=dataset_as_of_utc,
            observed_value=z_demand if z_demand is not None else 0.0,
            robust_mad_zscore=z_demand if z_demand is not None else 0.0,
            contradiction_summary=(
                f"Insufficient earnings edge ({effective_window}): z_demand={z_demand}, delta_gms={delta_gms:+.4f}, Pi_eff={pi_eff:.2f}."
            ),
            contradicts_market=False,
        )
        return EvaluationOutcome(
            evidence=[ev_def],
            implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
            risk_flags=all_flags,
            recommended_action_override=TradeAction.NO_TRADE_INSUFFICIENT_EDGE,
            conviction_score_override=45.0,
            invalidation_override="Monitor updated darkstore/BSR and IEC customs prints before next trading session.",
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
        pit_demand_df: pl.DataFrame | None,
        pit_customs_df: pl.DataFrame | None,
        dataset_as_of_utc: datetime,
        now_utc: datetime,
    ) -> EvaluationOutcome:
        """Bi-temporal Point-in-Time evaluation using caller-sliced DataFrames."""
        return self._evaluate_with_dataframes(
            catalyst=catalyst,
            expectation=expectation,
            demand_df=pit_demand_df,
            customs_df=pit_customs_df,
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
        if self._injected_demand_df is not None or self._injected_customs_df is not None:
            return self._evaluate_with_dataframes(
                catalyst=catalyst,
                expectation=expectation,
                demand_df=self._injected_demand_df,
                customs_df=self._injected_customs_df,
                dataset_as_of_utc=now_utc,
                now_utc=now_utc,
            )

        demand_df, demand_ts, demand_err = self._load_optional_store_df(
            catalog, store_dir, self.demand_dataset_id, now_utc
        )
        customs_df, customs_ts, customs_err = self._load_optional_store_df(
            catalog, store_dir, self.customs_dataset_id, now_utc
        )
        err = demand_err or customs_err
        if err is not None:
            return EvaluationOutcome(
                evidence=[],
                implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
                risk_flags=[err, "STALE_OR_MISSING_DATASET"],
            )

        as_of_ts = demand_ts or customs_ts or now_utc
        return self._evaluate_with_dataframes(
            catalyst=catalyst,
            expectation=expectation,
            demand_df=demand_df,
            customs_df=customs_df,
            dataset_as_of_utc=as_of_ts,
            now_utc=now_utc,
        )
