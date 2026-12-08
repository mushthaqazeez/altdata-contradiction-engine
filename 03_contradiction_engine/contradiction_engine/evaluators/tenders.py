"""Pillar 3 Government Tenders & Winner's Curse evaluator (5-regime matrix)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

from contracts import (
    PRICED_IN_RISK_FLAG,
    CatalystEvent,
    CatalystType,
    ContradictionDirection,
    DataCatalog,
    EmpiricalEvidence,
    MarketExpectation,
    TenderPayload,
    TradeAction,
)
from contradiction_engine.evaluators.base import BaseContradictionEvaluator, EvaluationOutcome
from contradiction_engine.thresholds import TenderThresholds, load_tender_thresholds

PRICED_IN_THRESHOLD_BREACH_FLAG = "PRICED_IN_THRESHOLD_BREACH"


class TenderContradictionEvaluator(BaseContradictionEvaluator):
    """Evaluates GOVT_TENDER_AWARD catalysts for Winner's Curse, ALB, and counterparty traps."""

    catalyst_type = CatalystType.GOVT_TENDER_AWARD
    tenders_dataset_id = "cppp_gem_bid_sheets"
    counterparty_dataset_id = "counterparty_payment_health"

    def __init__(
        self,
        allow_stale: bool = False,
        thresholds: TenderThresholds | None = None,
    ) -> None:
        self.allow_stale = allow_stale
        self.thresholds = thresholds or load_tender_thresholds()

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

    def _match_tender_row(self, tenders_df: pl.DataFrame | None, tender_id: str) -> dict[str, Any] | None:
        if tenders_df is None or tenders_df.is_empty():
            return None
        sub = tenders_df.filter(pl.col("tender_id") == tender_id)
        if sub.is_empty():
            return None
        if "status_date" in sub.columns:
            sub = sub.sort("status_date", descending=True)
        return sub.row(0, named=True)

    def _match_counterparty_row(
        self,
        counterparty_df: pl.DataFrame | None,
        authority_key: str | None,
        issuing_authority: str,
    ) -> dict[str, Any] | None:
        if counterparty_df is None or counterparty_df.is_empty():
            return None
        if authority_key:
            sub = counterparty_df.filter(pl.col("authority_key") == authority_key.upper())
            if not sub.is_empty():
                return sub.row(0, named=True)
        auth_upper = issuing_authority.upper()
        for row in counterparty_df.iter_rows(named=True):
            for alias in row.get("authority_aliases") or []:
                if str(alias).upper() in auth_upper:
                    return row
        return None

    def compute_implied_ebitda_erosion(
        self,
        s_l1_l2_pct: float | None,
        d_est_pct: float | None,
        contract_pricing_type: str | None,
    ) -> float:
        """Compute implied EBITDA margin erosion (%) from bid spreads and pricing clause."""
        if contract_pricing_type == "FIXED_PRICE":
            gamma = self.thresholds.fixed_price_erosion_multiplier
        elif contract_pricing_type == "WITH_PVC_ESCALATION":
            gamma = self.thresholds.pvc_erosion_multiplier
        else:
            gamma = 1.0
        spread_term = max(0.0, (s_l1_l2_pct or 0.0) - 3.0) * 0.65
        undercut_term = max(0.0, (d_est_pct or 0.0) - 8.0) * 0.50
        return round((spread_term + undercut_term) * gamma, 4)

    def _evaluate_with_dataframes(
        self,
        catalyst: CatalystEvent,
        expectation: MarketExpectation,
        tenders_df: pl.DataFrame | None,
        counterparty_df: pl.DataFrame | None,
        dataset_as_of_utc: datetime,
        now_utc: datetime,
    ) -> EvaluationOutcome:
        if not expectation.ready_for_contradiction_test:
            return EvaluationOutcome(
                evidence=[],
                implied_direction=ContradictionDirection.BLOCKED_UNVERIFIED,
                risk_flags=["UNVERIFIED_EXPECTATIONS_DRAFT"],
                recommended_action_override=TradeAction.HALTED_NEEDS_VERIFICATION,
                conviction_score_override=0.0,
            )

        assert isinstance(catalyst.payload, TenderPayload)
        payload = catalyst.payload
        claim = expectation.assumptions[0]
        t = self.thresholds

        tender_row = self._match_tender_row(tenders_df, payload.tender_id)
        eff_auth_key = payload.authority_key or (tender_row.get("authority_key") if tender_row else None)
        cp_row = self._match_counterparty_row(counterparty_df, eff_auth_key, payload.issuing_authority)

        # Resolve bid sheet fields with payload fallback
        l1_bid = float(tender_row["l1_bid_inr_cr"]) if (tender_row and tender_row.get("l1_bid_inr_cr") is not None) else payload.order_value_inr_cr
        l2_bid = float(tender_row["l2_bid_inr_cr"]) if (tender_row and tender_row.get("l2_bid_inr_cr") is not None) else None
        dept_est = (
            float(tender_row["department_estimate_inr_cr"])
            if (tender_row and tender_row.get("department_estimate_inr_cr") is not None)
            else payload.department_estimate_inr_cr
        )
        bidder_count = (
            int(tender_row["qualified_bidder_count"])
            if (tender_row and tender_row.get("qualified_bidder_count") is not None)
            else payload.qualified_bidder_count
        )
        pricing_type = payload.contract_pricing_type or (tender_row.get("contract_pricing_type") if tender_row else None)
        cp_tier = payload.counterparty_tier or (cp_row.get("counterparty_tier") if cp_row else (tender_row.get("counterparty_tier") if tender_row else None))
        pit_status = str(tender_row["status"]).upper() if (tender_row and tender_row.get("status")) else None

        # Four auction metrics
        s_l1_l2_pct = ((l2_bid - l1_bid) / l2_bid) * 100.0 if (l2_bid is not None and l2_bid > 0.0) else None
        d_est_pct = ((dept_est - l1_bid) / dept_est) * 100.0 if (dept_est is not None and dept_est > 0.0) else None
        eff_alb_cutoff = (
            min(t.estimate_undercut_alb_pct, float(cp_row["alb_apsd_trigger_discount_pct"]))
            if (cp_row and cp_row.get("alb_apsd_trigger_discount_pct") is not None)
            else t.estimate_undercut_alb_pct
        )

        effective_order_cr = payload.order_value_inr_cr * (payload.company_jv_share_pct / 100.0)
        order_mat_pct = (
            (effective_order_cr / payload.trailing_annual_rev_cr) * 100.0
            if payload.trailing_annual_rev_cr is not None
            else None
        )

        base_flags: list[str] = []
        if payload.is_jv_consortium and payload.company_jv_share_pct < t.jv_inflation_share_threshold_pct:
            base_flags.append("JV_HEADLINE_INFLATION")

        erosion_pct = self.compute_implied_ebitda_erosion(s_l1_l2_pct, d_est_pct, pricing_type)

        # Regime 1: Tender Cancellation / Retender Shock
        is_cancelled = payload.tender_stage == "CANCELLED_RETENDER" or pit_status in ("CANCELLED", "RETENDERED")
        if is_cancelled and claim.direction_assumed == "BULLISH":
            ev = EmpiricalEvidence(
                claim_id=claim.claim_id,
                dataset_id=self.tenders_dataset_id,
                dataset_as_of_utc=dataset_as_of_utc,
                observed_value=0.0,
                robust_mad_zscore=-4.0,
                contradiction_summary=(
                    f"Tender {payload.tender_id} status is {pit_status or payload.tender_stage}; "
                    f"invalidates bullish order-book accretion."
                ),
                contradicts_market=True,
            )
            return EvaluationOutcome(
                evidence=[ev],
                implied_direction=ContradictionDirection.NEGATIVE_TRAP,
                risk_flags=base_flags + ["TENDER_CANCELLED_OR_RETENDERED"],
                recommended_action_override=TradeAction.AVOID_OR_SHORT_TRAP,
                conviction_score_override=86.0,
                invalidation_override="Trap invalidated only if authority re-awards identical scope without rebidding.",
            )

        # Materiality Filter (Immaterial Orders)
        if order_mat_pct is not None and order_mat_pct < t.min_order_materiality_trap_pct:
            ev = EmpiricalEvidence(
                claim_id=claim.claim_id,
                dataset_id="tender_entity_mapping",
                dataset_as_of_utc=dataset_as_of_utc,
                observed_value=round(order_mat_pct, 2),
                robust_mad_zscore=0.0,
                contradiction_summary=(
                    f"Effective JV-adjusted order materiality is {order_mat_pct:.2f}% (< {t.min_order_materiality_trap_pct:.1f}% threshold)."
                ),
                contradicts_market=False,
            )
            return EvaluationOutcome(
                evidence=[ev],
                implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
                risk_flags=base_flags + ["IMMATERIAL_ORDER_SIZE"],
                recommended_action_override=TradeAction.NO_TRADE_INSUFFICIENT_EDGE,
                conviction_score_override=0.0,
                invalidation_override="Upgrade only if cumulative package awards lift effective materiality above 15%.",
            )

        # Regime 2: Winner's Curse & ALB Margin Trap
        spread_trap = s_l1_l2_pct is not None and s_l1_l2_pct >= t.l1_l2_curse_spread_pct
        alb_trap = (
            d_est_pct is not None
            and d_est_pct >= eff_alb_cutoff
            and (pricing_type == "FIXED_PRICE" or (bidder_count or 0) >= t.crowded_bidder_count_threshold)
        )
        if claim.direction_assumed == "BULLISH" and (spread_trap or alb_trap):
            trap_flags = list(base_flags)
            if spread_trap:
                trap_flags.append("WINNERS_CURSE_L1_L2_SPREAD")
            if alb_trap:
                trap_flags.append("ABNORMALLY_LOW_BID_APSD")

            jv_bonus = 4.0 if "JV_HEADLINE_INFLATION" in base_flags else 0.0
            alpha_bonus = 4.0 if expectation.positioning.alpha_15d_pct > 0.0 else 0.0
            score = round(
                min(94.0, 68.0 + erosion_pct * 2.5 + jv_bonus + alpha_bonus),
                2,
            )
            ev = EmpiricalEvidence(
                claim_id=claim.claim_id,
                dataset_id=self.tenders_dataset_id,
                dataset_as_of_utc=dataset_as_of_utc,
                observed_value=round(s_l1_l2_pct if spread_trap and s_l1_l2_pct is not None else (d_est_pct or 0.0), 4),
                robust_mad_zscore=round(-max(2.0, erosion_pct / 2.0), 4),
                contradiction_summary=(
                    f"Winner's curse / ALB margin trap: S_L1_L2={s_l1_l2_pct}, D_est={d_est_pct} "
                    f"(cutoff={eff_alb_cutoff:.1f}%), implied_ebitda_erosion={erosion_pct:.2f}%."
                ),
                contradicts_market=True,
            )
            return EvaluationOutcome(
                evidence=[ev],
                implied_direction=ContradictionDirection.NEGATIVE_TRAP,
                risk_flags=trap_flags,
                recommended_action_override=TradeAction.AVOID_OR_SHORT_TRAP,
                conviction_score_override=score,
                invalidation_override="Trap invalidated if scope variation orders or PVC price-escalation clause offset margin erosion.",
            )

        # Regime 3: Counterparty Working-Capital Trap
        avg_rec_days = float(cp_row["avg_receivable_days"]) if (cp_row and cp_row.get("avg_receivable_days") is not None) else 0.0
        if (
            cp_tier in ("STATE_DEPT_HIGH_STRESS", "MUNICIPAL_ULB")
            and avg_rec_days >= t.high_stress_receivable_days
            and d_est_pct is not None
            and d_est_pct >= t.counterparty_trap_min_undercut_pct
            and claim.direction_assumed == "BULLISH"
        ):
            ev = EmpiricalEvidence(
                claim_id=claim.claim_id,
                dataset_id=self.counterparty_dataset_id,
                dataset_as_of_utc=dataset_as_of_utc,
                observed_value=round(avg_rec_days, 1),
                robust_mad_zscore=-2.8,
                contradiction_summary=(
                    f"High-stress counterparty ({cp_tier}, avg_receivable_days={avg_rec_days:.0f}d) "
                    f"combined with {d_est_pct:.1f}% undercut traps working capital."
                ),
                contradicts_market=True,
            )
            return EvaluationOutcome(
                evidence=[ev],
                implied_direction=ContradictionDirection.NEGATIVE_TRAP,
                risk_flags=base_flags + ["COUNTERPARTY_RECEIVABLE_STRESS"],
                recommended_action_override=TradeAction.AVOID_OR_SHORT_TRAP,
                conviction_score_override=round(min(90.0, 68.0 + (avg_rec_days - 140.0) * 0.3), 2),
                invalidation_override="Working-capital trap invalidated if escrow/LC-backed milestone payments drop DSO below 120d.",
            )

        # Regime 4 & 5: Silent Disciplined L1 Inflection / Crowded Order-Win Chase
        long_mat_ok = order_mat_pct is None or order_mat_pct >= t.min_order_materiality_long_pct
        disciplined_bid = (
            s_l1_l2_pct is not None
            and s_l1_l2_pct <= t.disciplined_l1_l2_max_pct
            and (d_est_pct is None or d_est_pct <= t.disciplined_estimate_undercut_max_pct)
        )
        niche_ok = bidder_count is None or bidder_count <= t.niche_bidder_count_max
        quality_cp = cp_tier in ("CENTRAL_PSU_DEFENSE", "MULTILATERAL_FUNDED")
        if long_mat_ok and disciplined_bid and niche_ok and quality_cp and pricing_type == "WITH_PVC_ESCALATION":
            base_score = min(
                90.0,
                72.0
                + max(0.0, t.disciplined_l1_l2_max_pct - s_l1_l2_pct) * 3.0
                + min(8.0, max(0.0, expectation.positioning.dar_zscore) * 3.0),
            )
            action, final_score, final_flags = self._compute_long_action_and_score(
                base_score, expectation, base_flags + ["DISCIPLINED_L1_PVC_PROTECTED"]
            )
            ev = EmpiricalEvidence(
                claim_id=claim.claim_id,
                dataset_id=self.tenders_dataset_id,
                dataset_as_of_utc=dataset_as_of_utc,
                observed_value=round(s_l1_l2_pct, 4),
                robust_mad_zscore=round(2.5 + max(0.0, (t.disciplined_l1_l2_max_pct - s_l1_l2_pct) * 0.5), 4),
                contradiction_summary=(
                    f"Disciplined niche L1 clearing (S_L1_L2={s_l1_l2_pct:.2f}%, D_est={d_est_pct}, "
                    f"bidders={bidder_count}, {cp_tier}, WITH_PVC_ESCALATION)."
                ),
                contradicts_market=True,
            )
            return EvaluationOutcome(
                evidence=[ev],
                implied_direction=ContradictionDirection.POSITIVE_SURPRISE,
                risk_flags=final_flags,
                recommended_action_override=action,
                conviction_score_override=final_score,
                invalidation_override="Inflection invalidated if tender is cancelled prior to LoA or PVC clause is removed.",
            )

        # Default: Aligned / Insufficient Edge
        ev = EmpiricalEvidence(
            claim_id=claim.claim_id,
            dataset_id=self.tenders_dataset_id,
            dataset_as_of_utc=dataset_as_of_utc,
            observed_value=round(s_l1_l2_pct if s_l1_l2_pct is not None else 0.0, 4),
            robust_mad_zscore=0.0,
            contradiction_summary=(
                f"Auction clearing metrics (S_L1_L2={s_l1_l2_pct}, D_est={d_est_pct}, pricing={pricing_type}) "
                f"show insufficient edge."
            ),
            contradicts_market=False,
        )
        return EvaluationOutcome(
            evidence=[ev],
            implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
            risk_flags=base_flags,
            recommended_action_override=TradeAction.NO_TRADE_INSUFFICIENT_EDGE,
            conviction_score_override=0.0,
            invalidation_override="Re-evaluate upon comparative BOQ sheet publication or tender status change.",
        )

    def evaluate_pit(
        self,
        catalyst: CatalystEvent,
        expectation: MarketExpectation,
        pit_tenders_df: pl.DataFrame | None,
        pit_counterparty_df: pl.DataFrame | None,
        dataset_as_of_utc: datetime,
        now_utc: datetime,
    ) -> EvaluationOutcome:
        """Evaluate directly on isolated Point-in-Time DataFrames (bypassing staleness)."""
        return self._evaluate_with_dataframes(
            catalyst=catalyst,
            expectation=expectation,
            tenders_df=pit_tenders_df,
            counterparty_df=pit_counterparty_df,
            dataset_as_of_utc=dataset_as_of_utc,
            now_utc=now_utc,
        )

    def _load_optional_catalog_df(
        self,
        dataset_id: str,
        catalog: DataCatalog,
        store_dir: Path,
        now_utc: datetime,
    ) -> tuple[pl.DataFrame | None, datetime | None, str | None]:
        manifest = catalog.datasets.get(dataset_id)
        if manifest is None:
            return None, None, None
        if manifest.is_stale(now_utc) and not self.allow_stale:
            return None, manifest.last_updated_utc, f"STALE_DATASET:{dataset_id}"
        path = store_dir / manifest.relative_path
        if not path.exists():
            return None, manifest.last_updated_utc, None
        return pl.read_parquet(path), manifest.last_updated_utc, None

    def evaluate(
        self,
        catalyst: CatalystEvent,
        expectation: MarketExpectation,
        catalog: DataCatalog,
        store_dir: Path,
        now_utc: datetime,
    ) -> EvaluationOutcome:
        tenders_df, t_as_of, t_err = self._load_optional_catalog_df(
            self.tenders_dataset_id, catalog, store_dir, now_utc
        )
        cp_df, cp_as_of, cp_err = self._load_optional_catalog_df(
            self.counterparty_dataset_id, catalog, store_dir, now_utc
        )
        stale_errs = [e for e in (t_err, cp_err) if e is not None]
        if stale_errs:
            return EvaluationOutcome(
                evidence=[],
                implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
                risk_flags=stale_errs + ["STALE_OR_MISSING_DATASET"],
            )

        as_of_utc = t_as_of or cp_as_of or now_utc
        return self._evaluate_with_dataframes(
            catalyst=catalyst,
            expectation=expectation,
            tenders_df=tenders_df,
            counterparty_df=cp_df,
            dataset_as_of_utc=as_of_utc,
            now_utc=now_utc,
        )
