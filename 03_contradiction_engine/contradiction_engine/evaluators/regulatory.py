"""Pillar 3 Regulatory QCO / Anti-Dumping / Customs Front-Loading evaluator (5-regime matrix)."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from contracts import (
    PRICED_IN_RISK_FLAG,
    CatalystEvent,
    CatalystType,
    ContradictionDirection,
    DataCatalog,
    EmpiricalEvidence,
    MarketExpectation,
    RegulatoryPayload,
    TradeAction,
)
from contradiction_engine.evaluators.base import (
    BaseContradictionEvaluator,
    EvaluationOutcome,
    _check_dataset_freshness,
)
from contradiction_engine.math_primitives import robust_mad_zscore
from contradiction_engine.thresholds import RegulatoryThresholds, load_regulatory_thresholds

PRICED_IN_THRESHOLD_BREACH_FLAG = "PRICED_IN_THRESHOLD_BREACH"


def _month_start(d: date) -> date:
    return d.replace(day=1)


class RegulatoryContradictionEvaluator(BaseContradictionEvaluator):
    """Evaluates REGULATORY_QCO_ADD catalysts across the 5-regime physical customs matrix."""

    catalyst_type = CatalystType.REGULATORY_QCO_ADD
    customs_dataset_id = "customs_import_flows"
    bis_dataset_id = "bis_qco_registry"

    def __init__(
        self,
        allow_stale: bool = False,
        thresholds: RegulatoryThresholds | None = None,
    ) -> None:
        self.allow_stale = allow_stale
        self.thresholds = thresholds or load_regulatory_thresholds()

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

    def _evaluate_with_customs_df(
        self,
        catalyst: CatalystEvent,
        expectation: MarketExpectation,
        customs_df: pl.DataFrame,
        dataset_as_of_utc: datetime,
        now_utc: datetime,
    ) -> EvaluationOutcome:
        assert isinstance(catalyst.payload, RegulatoryPayload)
        payload = catalyst.payload
        claim = expectation.assumptions[0]
        is_downstream = payload.company_role == "DOWNSTREAM_USER"
        role_note = f"company_role={payload.company_role}"

        df = customs_df.filter(pl.col("hs_code").is_in(payload.hs_codes))
        if df.is_empty():
            return EvaluationOutcome(
                evidence=[],
                implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
                risk_flags=[f"NO_CUSTOMS_ROWS_FOR_HS:{','.join(payload.hs_codes)}"],
            )

        df = df.with_columns(
            pl.col("period_date").dt.truncate("1mo").alias("month_date"),
            pl.col("country_of_origin").str.to_uppercase().alias("country_upper"),
        )
        target_set = {c.strip().upper() for c in payload.target_countries if c.strip()}
        df = df.with_columns(
            (
                pl.col("country_upper").is_in(list(target_set))
                if target_set
                else pl.lit(True)
            ).alias("is_target")
        )

        month_grans = df.group_by("month_date").agg(pl.col("granularity").unique().alias("grans"))
        prefer_boe_months = month_grans.filter(pl.col("grans").list.contains("DAILY_BOE"))["month_date"].to_list()
        if prefer_boe_months:
            df = df.filter(
                (~pl.col("month_date").is_in(prefer_boe_months))
                | (pl.col("granularity") == "DAILY_BOE")
            )

        monthly_tot = df.group_by("month_date").agg(pl.col("quantity").sum().alias("q_total")).sort("month_date")
        monthly_tgt = (
            df.filter(pl.col("is_target"))
            .group_by("month_date")
            .agg(
                pl.col("quantity").sum().alias("q_target"),
                pl.col("assessable_value_usd").sum().alias("val_target"),
            )
        )
        monthly_oth = (
            df.filter(~pl.col("is_target"))
            .group_by("month_date")
            .agg(pl.col("quantity").sum().alias("q_other"))
        )

        merged = (
            monthly_tot.join(monthly_tgt, on="month_date", how="left")
            .join(monthly_oth, on="month_date", how="left")
            .with_columns(
                pl.col("q_target").fill_null(0.0),
                pl.col("val_target").fill_null(0.0),
                pl.col("q_other").fill_null(0.0),
            )
            .sort("month_date")
        )

        enforcement_date = payload.enforcement_date or catalyst.forcing_date
        eval_date = now_utc.date()
        days_since_enforcement = (eval_date - enforcement_date).days

        enf_month = _month_start(enforcement_date)
        pre_start = _month_start(enforcement_date - timedelta(days=90))

        all_rows = merged.to_dicts()
        baseline_rows = [r for r in all_rows if r["month_date"] < pre_start][-12:]
        if days_since_enforcement < 0:
            pre_rows = [r for r in all_rows if pre_start <= r["month_date"] <= enf_month]
            post_rows = []
        else:
            pre_rows = [r for r in all_rows if pre_start <= r["month_date"] < enf_month]
            post_rows = [r for r in all_rows if r["month_date"] >= enf_month]

        if len(baseline_rows) < 3:
            return EvaluationOutcome(
                evidence=[],
                implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
                risk_flags=["INSUFFICIENT_CUSTOMS_BASELINE"],
            )

        base_totals = [float(r["q_total"]) for r in baseline_rows]
        q_base_monthly = float(np.mean(base_totals))
        pre_totals = [float(r["q_total"]) for r in pre_rows]
        q_pre_monthly = float(np.mean(pre_totals)) if pre_totals else q_base_monthly
        z_frontload = robust_mad_zscore(q_pre_monthly, base_totals, eps=1e-9) if pre_totals else 0.0
        m_stockpile = (
            sum(max(q - q_base_monthly, 0.0) for q in pre_totals) / max(q_base_monthly, 1e-9)
            if pre_totals
            else 0.0
        )

        q_target_base = float(np.mean([float(r["q_target"]) for r in baseline_rows]))
        q_other_base = float(np.mean([float(r["q_other"]) for r in baseline_rows]))
        q_target_post = float(np.mean([float(r["q_target"]) for r in post_rows])) if post_rows else q_target_base
        q_other_post = float(np.mean([float(r["q_other"]) for r in post_rows])) if post_rows else q_other_base

        if post_rows and q_target_base > q_target_post:
            r_reroute = max(q_other_post - q_other_base, 0.0) / max(q_target_base - q_target_post, 1e-9)
        else:
            r_reroute = 0.0

        base_tgt_qty = sum(float(r["q_target"]) for r in baseline_rows)
        base_tgt_val = sum(float(r["val_target"]) for r in baseline_rows)
        post_tgt_qty = sum(float(r["q_target"]) for r in post_rows)
        post_tgt_val = sum(float(r["val_target"]) for r in post_rows)
        cif_base = (base_tgt_val / base_tgt_qty) if base_tgt_qty > 0 else 0.0
        cif_post = (post_tgt_val / post_tgt_qty) if post_tgt_qty > 0 else 0.0
        absorption_drop_pct = (
            ((cif_post - cif_base) / cif_base) * 100.0
            if (post_rows and cif_base > 0 and cif_post > 0)
            else 0.0
        )

        # Regime 3: Third-Country Rerouting or Foreign Duty Absorption Leak
        if days_since_enforcement > 0 and post_rows and (
            r_reroute >= self.thresholds.reroute_ratio_threshold
            or absorption_drop_pct <= self.thresholds.absorption_drop_pct_threshold
        ):
            leak_flags: list[str] = []
            if r_reroute >= self.thresholds.reroute_ratio_threshold:
                leak_flags.append("THIRD_COUNTRY_REROUTING")
            if absorption_drop_pct <= self.thresholds.absorption_drop_pct_threshold:
                leak_flags.append("FOREIGN_DUTY_ABSORPTION")

            summary = (
                f"Post-enforcement leak detected (R_reroute={r_reroute:.2f}, "
                f"CIF absorption={absorption_drop_pct:.1f}%, {role_note})."
            )
            if not is_downstream:
                ev = EmpiricalEvidence(
                    claim_id=claim.claim_id,
                    dataset_id=self.customs_dataset_id,
                    dataset_as_of_utc=dataset_as_of_utc,
                    observed_value=round(
                        r_reroute if r_reroute >= self.thresholds.reroute_ratio_threshold else absorption_drop_pct,
                        4,
                    ),
                    robust_mad_zscore=round(max(2.5, r_reroute * 5.0, abs(absorption_drop_pct) / 4.0), 4),
                    contradiction_summary=summary,
                    contradicts_market=True,
                )
                return EvaluationOutcome(
                    evidence=[ev],
                    implied_direction=ContradictionDirection.NEGATIVE_TRAP,
                    risk_flags=leak_flags,
                    recommended_action_override=TradeAction.AVOID_OR_SHORT_TRAP,
                    conviction_score_override=round(
                        min(92.0, 68.0 + r_reroute * 20.0 + abs(min(0.0, absorption_drop_pct)) * 0.5),
                        2,
                    ),
                    invalidation_override=(
                        "Leak thesis invalidated if DGTR initiates anti-absorption/circumvention probe or R_reroute drops below 0.20."
                    ),
                )
            if claim.direction_assumed in ("BEARISH", "NEUTRAL"):
                ev = EmpiricalEvidence(
                    claim_id=claim.claim_id,
                    dataset_id=self.customs_dataset_id,
                    dataset_as_of_utc=dataset_as_of_utc,
                    observed_value=round(
                        r_reroute if r_reroute >= self.thresholds.reroute_ratio_threshold else absorption_drop_pct,
                        4,
                    ),
                    robust_mad_zscore=round(max(2.5, r_reroute * 5.0), 4),
                    contradiction_summary=f"{summary} (polarity inverted: cheap inputs continue)",
                    contradicts_market=True,
                )
                action, score, flags = self._compute_long_action_and_score(72.0, expectation, leak_flags)
                return EvaluationOutcome(
                    evidence=[ev],
                    implied_direction=ContradictionDirection.POSITIVE_SURPRISE,
                    risk_flags=flags,
                    recommended_action_override=action,
                    conviction_score_override=score,
                    invalidation_override=(
                        "Input relief thesis invalidated if non-target imports tighten and R_reroute falls below 0.20."
                    ),
                )

        # Regime 2: Pre-Deadline Front-Loading Margin Trap (T-60 to T+45)
        if -60 <= days_since_enforcement <= 45 and (
            m_stockpile >= self.thresholds.stockpile_months_threshold
            or z_frontload >= self.thresholds.frontload_z_threshold
        ):
            summary = (
                f"Pre-enforcement import surge: M_stockpile={m_stockpile:.2f} mos, "
                f"Z_frontload={z_frontload:.2f} ({role_note})."
            )
            if not is_downstream and claim.direction_assumed == "BULLISH":
                ev = EmpiricalEvidence(
                    claim_id=claim.claim_id,
                    dataset_id=self.customs_dataset_id,
                    dataset_as_of_utc=dataset_as_of_utc,
                    observed_value=round(q_pre_monthly, 4),
                    robust_mad_zscore=round(z_frontload, 4),
                    contradiction_summary=summary,
                    contradicts_market=True,
                )
                score = round(
                    min(92.0, 62.0 + min(20.0, m_stockpile * 4.5) + min(10.0, max(0.0, z_frontload) * 1.5)),
                    2,
                )
                return EvaluationOutcome(
                    evidence=[ev],
                    implied_direction=ContradictionDirection.NEGATIVE_TRAP,
                    risk_flags=["CUSTOMS_FRONTLOAD_TRAP"],
                    recommended_action_override=TradeAction.AVOID_OR_SHORT_TRAP,
                    conviction_score_override=score,
                    invalidation_override=(
                        f"Trap invalidated once excess stockpile (~{m_stockpile:.1f} months) clears and total imports drop Z <= -1.5."
                    ),
                )
            if is_downstream and claim.direction_assumed in ("BEARISH", "NEUTRAL"):
                ev = EmpiricalEvidence(
                    claim_id=claim.claim_id,
                    dataset_id=self.customs_dataset_id,
                    dataset_as_of_utc=dataset_as_of_utc,
                    observed_value=round(q_pre_monthly, 4),
                    robust_mad_zscore=round(z_frontload, 4),
                    contradiction_summary=f"{summary} (polarity inverted: front-loaded cheap inventory)",
                    contradicts_market=True,
                )
                action, score, flags = self._compute_long_action_and_score(
                    70.0, expectation, ["CUSTOMS_FRONTLOAD_INPUT_BUFFER"]
                )
                return EvaluationOutcome(
                    evidence=[ev],
                    implied_direction=ContradictionDirection.POSITIVE_SURPRISE,
                    risk_flags=flags,
                    recommended_action_override=action,
                    conviction_score_override=score,
                    invalidation_override=(
                        "Buffer thesis invalidated if domestic input prices spike immediately after inventory depletion."
                    ),
                )

        # Regime 4 & 5: Post-Stockpile Dry-Up Margin Inflection / Priced-In Chase
        clearance_days = max(30, int(30 * m_stockpile))
        if days_since_enforcement >= clearance_days and post_rows:
            clearance_month = _month_start(enforcement_date + timedelta(days=int(30 * m_stockpile)))
            dryup_rows = [r for r in post_rows if r["month_date"] >= clearance_month] or [post_rows[-1]]
            q_post_dryup = float(np.mean([float(r["q_total"]) for r in dryup_rows]))
            z_dryup = robust_mad_zscore(q_post_dryup, base_totals, eps=1e-9)

            exposure_ok = (
                payload.revenue_exposure_pct is None
                or payload.revenue_exposure_pct >= self.thresholds.min_revenue_exposure_pct
            )
            if (
                z_dryup <= self.thresholds.dryup_z_threshold
                and r_reroute < self.thresholds.reroute_clean_ceiling
                and exposure_ok
            ):
                summary = (
                    f"Post-stockpile import dry-up: Z_dryup={z_dryup:.2f}, R_reroute={r_reroute:.2f}, "
                    f"mean post vol={q_post_dryup:.1f} vs base={q_base_monthly:.1f} ({role_note})."
                )
                if not is_downstream:
                    base_score = min(
                        90.0,
                        62.0
                        + min(20.0, abs(z_dryup) * 6.0)
                        + min(8.0, expectation.positioning.dar_zscore * 3.0),
                    )
                    action, final_score, flags = self._compute_long_action_and_score(
                        base_score, expectation, ["POST_STOCKPILE_DRYUP"]
                    )
                    ev = EmpiricalEvidence(
                        claim_id=claim.claim_id,
                        dataset_id=self.customs_dataset_id,
                        dataset_as_of_utc=dataset_as_of_utc,
                        observed_value=round(q_post_dryup, 4),
                        robust_mad_zscore=round(z_dryup, 4),
                        contradiction_summary=summary,
                        contradicts_market=True,
                    )
                    return EvaluationOutcome(
                        evidence=[ev],
                        implied_direction=ContradictionDirection.POSITIVE_SURPRISE,
                        risk_flags=flags,
                        recommended_action_override=action,
                        conviction_score_override=final_score,
                        invalidation_override=(
                            "Inflection invalidated if total monthly imports rebound above Z > -0.5 or R_reroute >= 0.30."
                        ),
                    )
                ev = EmpiricalEvidence(
                    claim_id=claim.claim_id,
                    dataset_id=self.customs_dataset_id,
                    dataset_as_of_utc=dataset_as_of_utc,
                    observed_value=round(q_post_dryup, 4),
                    robust_mad_zscore=round(z_dryup, 4),
                    contradiction_summary=f"{summary} (polarity inverted: input supply squeeze for downstream user)",
                    contradicts_market=True,
                )
                return EvaluationOutcome(
                    evidence=[ev],
                    implied_direction=ContradictionDirection.NEGATIVE_TRAP,
                    risk_flags=["DOWNSTREAM_INPUT_SQUEEZE"],
                    recommended_action_override=TradeAction.AVOID_OR_SHORT_TRAP,
                    conviction_score_override=round(min(90.0, 65.0 + min(20.0, abs(z_dryup) * 5.0)), 2),
                    invalidation_override=(
                        "Squeeze thesis invalidated if import supply recovers above baseline (Z_dryup > -0.5)."
                    ),
                )

        # Default Regime: Aligned / Insufficient Edge
        latest_q = float(all_rows[-1]["q_total"])
        latest_z = robust_mad_zscore(latest_q, base_totals, eps=1e-9)
        ev = EmpiricalEvidence(
            claim_id=claim.claim_id,
            dataset_id=self.customs_dataset_id,
            dataset_as_of_utc=dataset_as_of_utc,
            observed_value=round(latest_q, 4),
            robust_mad_zscore=round(latest_z, 4),
            contradiction_summary=(
                f"Customs import volume ({latest_q:.1f}, Z={latest_z:.2f}, R_reroute={r_reroute:.2f}) "
                f"shows insufficient statistical divergence ({role_note})."
            ),
            contradicts_market=False,
        )
        return EvaluationOutcome(
            evidence=[ev],
            implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
            recommended_action_override=TradeAction.NO_TRADE_INSUFFICIENT_EDGE,
            conviction_score_override=0.0,
            invalidation_override=(
                "Re-evaluate if customs import divergence reaches |Z| >= 2.0 or R_reroute crosses 0.45."
            ),
        )

    def _check_regime1_deferment(
        self,
        catalyst: CatalystEvent,
        expectation: MarketExpectation,
        catalog: DataCatalog | None,
        now_utc: datetime,
    ) -> EvaluationOutcome | None:
        assert isinstance(catalyst.payload, RegulatoryPayload)
        payload = catalyst.payload
        if payload.measure_status not in ("DEFERRED", "RESCINDED"):
            return None

        claim = expectation.assumptions[0]
        is_downstream = payload.company_role == "DOWNSTREAM_USER"
        role_note = f"company_role={payload.company_role}"

        if catalog is not None:
            bis_ds_id = (
                self.bis_dataset_id
                if self.bis_dataset_id in catalog.datasets
                else catalyst.source_dataset_id
            )
            bis_as_of = (
                catalog.datasets[bis_ds_id].last_updated_utc
                if bis_ds_id in catalog.datasets
                else now_utc
            )
            if not self.allow_stale and bis_ds_id in catalog.datasets:
                if catalog.datasets[bis_ds_id].is_stale(now_utc):
                    return EvaluationOutcome(
                        evidence=[],
                        implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
                        risk_flags=[f"STALE_DATASET:{bis_ds_id}", "STALE_OR_MISSING_DATASET"],
                    )
        else:
            bis_ds_id = self.bis_dataset_id
            bis_as_of = now_utc

        if not is_downstream and claim.direction_assumed == "BULLISH":
            ev = EmpiricalEvidence(
                claim_id=claim.claim_id,
                dataset_id=bis_ds_id,
                dataset_as_of_utc=bis_as_of,
                observed_value=0.0,
                robust_mad_zscore=-4.0,
                contradiction_summary=(
                    f"QCO status transitioned to {payload.measure_status}, invalidating bullish "
                    f"import-restriction thesis ({role_note})."
                ),
                contradicts_market=True,
            )
            return EvaluationOutcome(
                evidence=[ev],
                implied_direction=ContradictionDirection.NEGATIVE_TRAP,
                risk_flags=["QCO_DEFERMENT_SHOCK"],
                recommended_action_override=TradeAction.AVOID_OR_SHORT_TRAP,
                conviction_score_override=86.0,
                invalidation_override=(
                    "Trap invalidated if BIS re-notifies immediate enforcement without further extension."
                ),
            )
        if is_downstream and claim.direction_assumed in ("BEARISH", "NEUTRAL"):
            ev = EmpiricalEvidence(
                claim_id=claim.claim_id,
                dataset_id=bis_ds_id,
                dataset_as_of_utc=bis_as_of,
                observed_value=1.0,
                robust_mad_zscore=3.5,
                contradiction_summary=(
                    f"QCO status {payload.measure_status} removes input-cost squeeze risk ({role_note}, polarity inverted)."
                ),
                contradicts_market=True,
            )
            action, score, flags = self._compute_long_action_and_score(
                78.0, expectation, ["QCO_DEFERMENT_RELIEF"]
            )
            return EvaluationOutcome(
                evidence=[ev],
                implied_direction=ContradictionDirection.POSITIVE_SURPRISE,
                risk_flags=flags,
                recommended_action_override=action,
                conviction_score_override=score,
                invalidation_override=(
                    "Downstream relief thesis invalidated if BIS enforces QCO ahead of revised schedule."
                ),
            )
        return None

    def evaluate_pit(
        self,
        catalyst: CatalystEvent,
        expectation: MarketExpectation,
        pit_customs_df: pl.DataFrame,
        dataset_as_of_utc: datetime,
        now_utc: datetime,
    ) -> EvaluationOutcome:
        """Evaluate directly on an isolated Point-in-Time customs DataFrame (bypassing staleness)."""
        regime1 = self._check_regime1_deferment(catalyst, expectation, catalog=None, now_utc=now_utc)
        if regime1 is not None:
            return regime1
        return self._evaluate_with_customs_df(
            catalyst=catalyst,
            expectation=expectation,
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
        regime1 = self._check_regime1_deferment(catalyst, expectation, catalog=catalog, now_utc=now_utc)
        if regime1 is not None:
            return regime1

        dataset_path, as_of_utc, err_flag = _check_dataset_freshness(
            self.customs_dataset_id, catalog, store_dir, now_utc
        )
        if err_flag is not None and not (self.allow_stale and err_flag.startswith("STALE_DATASET:")):
            return EvaluationOutcome(
                evidence=[],
                implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
                risk_flags=[err_flag, "STALE_OR_MISSING_DATASET"],
            )
        if dataset_path is None:
            manifest = catalog.datasets.get(self.customs_dataset_id)
            if manifest is None:
                return EvaluationOutcome(
                    evidence=[],
                    implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
                    risk_flags=[f"MISSING_DATASET:{self.customs_dataset_id}", "STALE_OR_MISSING_DATASET"],
                )
            dataset_path = store_dir / manifest.relative_path
            as_of_utc = manifest.last_updated_utc
            if not dataset_path.exists():
                return EvaluationOutcome(
                    evidence=[],
                    implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
                    risk_flags=[f"MISSING_DATASET_FILE:{self.customs_dataset_id}", "STALE_OR_MISSING_DATASET"],
                )
        assert as_of_utc is not None

        df = pl.read_parquet(dataset_path)
        return self._evaluate_with_customs_df(
            catalyst=catalyst,
            expectation=expectation,
            customs_df=df,
            dataset_as_of_utc=as_of_utc,
            now_utc=now_utc,
        )
