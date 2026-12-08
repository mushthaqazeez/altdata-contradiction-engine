"""Pillar 3 Capex Commissioning & CWIP-to-Revenue evaluator (5-regime matrix + strict IEC BoE isolation)."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from contracts import (
    PRICED_IN_RISK_FLAG,
    CapexPayload,
    CatalystEvent,
    CatalystType,
    ContradictionDirection,
    DataCatalog,
    EmpiricalEvidence,
    MarketExpectation,
    TradeAction,
)
from contradiction_engine.evaluators.base import BaseContradictionEvaluator, EvaluationOutcome
from contradiction_engine.math_primitives import robust_mad_zscore
from contradiction_engine.thresholds import CapexThresholds, load_capex_thresholds

PRICED_IN_THRESHOLD_BREACH_FLAG = "PRICED_IN_THRESHOLD_BREACH"


def _month_start(d: date) -> date:
    return d.replace(day=1)


def _hs_matches_prefixes(hs_series: pl.Series, prefixes: list[str]) -> pl.Series:
    norm_prefixes = [p.strip() for p in prefixes if p.strip()]
    if not norm_prefixes:
        return pl.Series([False] * len(hs_series), dtype=pl.Boolean)
    return pl.Series(
        [
            any(str(code).strip().startswith(pref) for pref in norm_prefixes)
            for code in hs_series.to_list()
        ],
        dtype=pl.Boolean,
    )


def _match_clearance_rows(
    df: pl.DataFrame | None,
    payload: CapexPayload,
    ticker: str,
) -> list[dict[str, Any]]:
    if df is None or df.is_empty():
        return []
    proj_id = (payload.project_id or "").strip()
    plant_state = (payload.plant_state or "").strip().upper()
    matched: list[dict[str, Any]] = []
    for row in df.iter_rows(named=True):
        row_pid = str(row.get("project_id") or "").strip()
        if proj_id and row_pid and row_pid == proj_id:
            matched.append(row)
            continue
        comp = str(row.get("company_name") or "").strip().upper()
        row_state = str(row.get("plant_state") or "").strip().upper()
        if ticker in comp and ((not plant_state) or (not row_state) or row_state == "UNKNOWN" or row_state == plant_state):
            matched.append(row)
    return matched


class CapexContradictionEvaluator(BaseContradictionEvaluator):
    """Evaluates CAPEX_COMMISSIONING catalysts with strict IEC DAILY_BOE isolation."""

    catalyst_type = CatalystType.CAPEX_COMMISSIONING
    customs_dataset_id = "customs_import_flows"
    parivesh_dataset_id = "parivesh_ec_clearances"
    spcb_dataset_id = "spcb_cto_clearances"

    def __init__(
        self,
        allow_stale: bool = False,
        thresholds: CapexThresholds | None = None,
    ) -> None:
        self.allow_stale = allow_stale
        self.thresholds = thresholds or load_capex_thresholds()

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

    def _compute_slippage_and_cto(
        self,
        payload: CapexPayload,
        ticker: str,
        eval_date: date,
        cod_date: date,
        parivesh_df: pl.DataFrame | None,
        spcb_df: pl.DataFrame | None,
    ) -> tuple[float, bool, date | None, list[str]]:
        ec_rows = _match_clearance_rows(parivesh_df, payload, ticker)
        spcb_rows = _match_clearance_rows(spcb_df, payload, ticker)

        granted_ctos = sorted(
            [
                r for r in spcb_rows
                if str(r["consent_type"]).upper() == "CTO" and str(r["status"]).upper() == "GRANTED"
            ],
            key=lambda r: r["issue_date"],
        )
        cto_granted = bool(granted_ctos) or payload.capex_stage == "CTO_GRANTED" or payload.cto_issue_date is not None
        cto_dt: date | None = (
            granted_ctos[-1]["issue_date"]
            if granted_ctos
            else payload.cto_issue_date
        )

        notes: list[str] = []
        if cto_granted:
            notes.append(f"CTO_GRANTED({cto_dt.isoformat() if cto_dt else 'payload'})")
            return 0.0, True, cto_dt, notes

        days_to_cod = (cod_date - eval_date).days
        ec_granted = any(str(r["stage"]).upper() == "EC_GRANTED" for r in ec_rows) or payload.capex_stage in ("EC_GRANTED", "CTE_GRANTED", "CTO_GRANTED", "COMMISSIONED")
        cte_granted = any(
            str(r["consent_type"]).upper() == "CTE" and str(r["status"]).upper() == "GRANTED"
            for r in spcb_rows
        ) or payload.capex_stage in ("CTE_GRANTED", "CTO_GRANTED", "COMMISSIONED")

        has_bottleneck = (
            any(str(r["stage"]).upper() in ("EDS_RAISED", "DELISTED") for r in ec_rows)
            or any(str(r["status"]).upper() in ("QUERY_RAISED", "REJECTED") for r in spcb_rows)
            or payload.capex_stage == "DELAYED"
        )

        slippage = 0.0
        if payload.requires_ec_clearance and not ec_granted and days_to_cod <= 180:
            slippage = max(slippage, 6.0)
            notes.append("MISSING_EC_WITHIN_180D")
        if has_bottleneck:
            slippage += 3.5
            notes.append("REGULATORY_QUERY_OR_EDS")
        if not cte_granted and days_to_cod <= 120:
            slippage = max(slippage, 4.0)
            notes.append("MISSING_CTE_WITHIN_120D")
        if cte_granted and not cto_granted and days_to_cod <= 30:
            slippage = max(slippage, 2.0)
            notes.append("PENDING_CTO_WITHIN_30D")

        return slippage, False, None, notes

    def _compute_iec_machinery_metrics(
        self,
        payload: CapexPayload,
        customs_df: pl.DataFrame | None,
        eval_date: date,
    ) -> tuple[float | None, float | None, bool]:
        """Strictly filter DAILY_BOE + importer_iec + Ch.84/85/90 HS prefixes."""
        iec_set = {c.strip().upper() for c in payload.iec_codes if c.strip()}
        if customs_df is None or customs_df.is_empty() or not iec_set:
            return None, None, True

        hs_prefixes = list(payload.capex_hs_codes) if payload.capex_hs_codes else ["84", "85", "90"]
        boe_df = customs_df.filter(
            (pl.col("granularity") == "DAILY_BOE")
            & (pl.col("importer_iec").fill_null("").str.to_uppercase().is_in(list(iec_set)))
        )
        if boe_df.is_empty():
            return None, None, True

        hs_mask = _hs_matches_prefixes(boe_df["hs_code"], hs_prefixes)
        mach_df = boe_df.filter(hs_mask)
        if mach_df.is_empty():
            return None, None, True

        monthly = (
            mach_df.with_columns(pl.col("period_date").dt.truncate("1mo").alias("month_date"))
            .group_by("month_date")
            .agg(pl.col("assessable_value_usd").sum().alias("val_usd"))
            .sort("month_date")
        )
        rows = monthly.to_dicts()
        cutoff_6m = _month_start(eval_date - timedelta(days=180))
        recent_rows = [r for r in rows if r["month_date"] >= cutoff_6m]
        base_rows = [r for r in rows if r["month_date"] < cutoff_6m]

        recent_sum = sum(float(r["val_usd"]) for r in recent_rows)
        if len(base_rows) >= 6:
            base_vals = [float(r["val_usd"]) for r in base_rows]
            rolling_6m = [sum(base_vals[i : i + 6]) for i in range(len(base_vals) - 5)]
            machinery_z = robust_mad_zscore(recent_sum, rolling_6m, eps=1e-9)
        elif base_rows:
            base_monthly = [float(r["val_usd"]) for r in base_rows]
            recent_avg = recent_sum / max(1, len(recent_rows)) if recent_rows else 0.0
            machinery_z = robust_mad_zscore(recent_avg, base_monthly, eps=1e-9)
        else:
            machinery_z = 0.0

        peak_row = max(rows, key=lambda r: float(r["val_usd"]))
        peak_dt: date = peak_row["month_date"]
        erection_lag_months = round(max(0.0, (eval_date - peak_dt).days / 30.0), 2)
        return round(machinery_z, 4), erection_lag_months, False

    def _compute_feedstock_pulse(
        self,
        payload: CapexPayload,
        customs_df: pl.DataFrame | None,
        eval_date: date,
        cod_date: date,
    ) -> float | None:
        """Strictly filter DAILY_BOE + importer_iec + feedstock_hs_codes."""
        iec_set = {c.strip().upper() for c in payload.iec_codes if c.strip()}
        if (
            customs_df is None
            or customs_df.is_empty()
            or not iec_set
            or not payload.feedstock_hs_codes
        ):
            return None

        boe_df = customs_df.filter(
            (pl.col("granularity") == "DAILY_BOE")
            & (pl.col("importer_iec").fill_null("").str.to_uppercase().is_in(list(iec_set)))
        )
        if boe_df.is_empty():
            return None

        hs_mask = _hs_matches_prefixes(boe_df["hs_code"], list(payload.feedstock_hs_codes))
        feed_df = boe_df.filter(hs_mask)
        if feed_df.is_empty():
            return None

        cutoff_60d = eval_date - timedelta(days=60)
        pre_cod_start = cod_date - timedelta(days=365)

        recent_qty = float(
            feed_df.filter((pl.col("period_date") > cutoff_60d) & (pl.col("period_date") <= eval_date))["quantity"].sum()
        )
        baseline_df = (
            feed_df.filter((pl.col("period_date") >= pre_cod_start) & (pl.col("period_date") < cod_date))
            .with_columns(pl.col("period_date").dt.truncate("1mo").alias("month_date"))
            .group_by("month_date")
            .agg(pl.col("quantity").sum().alias("qty"))
            .sort("month_date")
        )
        if baseline_df.height < 2:
            return None

        # Compare trailing 60-day monthly run-rate (recent_qty / 2.0) against pre-COD monthly baseline
        base_qtys = [float(v) for v in baseline_df["qty"].to_list()]
        run_rate_monthly = recent_qty / 2.0
        return round(robust_mad_zscore(run_rate_monthly, base_qtys, eps=1e-9), 4)

    def _evaluate_with_dataframes(
        self,
        catalyst: CatalystEvent,
        expectation: MarketExpectation,
        parivesh_df: pl.DataFrame | None,
        spcb_df: pl.DataFrame | None,
        customs_df: pl.DataFrame | None,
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

        assert isinstance(catalyst.payload, CapexPayload)
        payload = catalyst.payload
        claim = expectation.assumptions[0]
        eval_date = now_utc.date()
        cod_date = payload.guided_cod or catalyst.forcing_date
        days_to_cod = (cod_date - eval_date).days

        # Revenue materiality gate
        rev_mat: float | None = None
        if payload.expected_asset_turn is not None and payload.trailing_annual_rev_cr is not None:
            rev_mat = (payload.capex_inr_cr * payload.expected_asset_turn / payload.trailing_annual_rev_cr) * 100.0
        is_material = (
            (rev_mat is not None and rev_mat >= self.thresholds.min_revenue_materiality_pct)
            or (payload.capacity_addition_pct >= self.thresholds.min_capacity_addition_pct)
        )
        if not is_material:
            ev = EmpiricalEvidence(
                claim_id=claim.claim_id,
                dataset_id="capex_project_mapping",
                dataset_as_of_utc=dataset_as_of_utc,
                observed_value=round(rev_mat if rev_mat is not None else payload.capacity_addition_pct, 2),
                robust_mad_zscore=0.0,
                contradiction_summary=(
                    f"Immaterial capex exposure (rev_mat={rev_mat}, cap_add={payload.capacity_addition_pct:.1f}%)."
                ),
                contradicts_market=False,
            )
            return EvaluationOutcome(
                evidence=[ev],
                implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
                risk_flags=["IMMATERIAL_CAPEX_EXPOSURE"],
                recommended_action_override=TradeAction.NO_TRADE_INSUFFICIENT_EDGE,
                conviction_score_override=0.0,
                invalidation_override="Upgrade only if project scope expands above materiality threshold.",
            )

        slippage_months, cto_granted, cto_dt, slippage_notes = self._compute_slippage_and_cto(
            payload, catalyst.ticker, eval_date, cod_date, parivesh_df, spcb_df
        )
        machinery_z, erection_lag_months, missing_iec_boe = self._compute_iec_machinery_metrics(
            payload, customs_df, eval_date
        )

        risk_flags: list[str] = []
        if missing_iec_boe:
            risk_flags.append("UNAVAILABLE_NEEDS_IEC_BOE")

        feedstock_z: float | None = None
        if cto_granted or eval_date >= cod_date:
            feedstock_z = self._compute_feedstock_pulse(payload, customs_df, eval_date, cod_date)

        # Regime 1: Phantom Capex / Slippage Trap
        slippage_hit = slippage_months >= self.thresholds.slippage_trap_months_threshold
        machinery_missing_hit = (
            payload.requires_imported_machinery
            and machinery_z is not None
            and machinery_z < self.thresholds.machinery_missing_z_ceiling
        )
        if claim.direction_assumed == "BULLISH" and days_to_cod <= 120 and (slippage_hit or machinery_missing_hit):
            trap_flags = list(risk_flags)
            if slippage_hit:
                trap_flags.append("CAPEX_REGULATORY_SLIPPAGE")
            if machinery_missing_hit:
                trap_flags.append("MISSING_MACHINERY_IMPORTS")
            primary_ds = self.parivesh_dataset_id if slippage_hit else self.customs_dataset_id
            ev = EmpiricalEvidence(
                claim_id=claim.claim_id,
                dataset_id=primary_ds,
                dataset_as_of_utc=dataset_as_of_utc,
                observed_value=round(slippage_months if slippage_hit else (machinery_z or 0.0), 4),
                robust_mad_zscore=round(-max(2.0, slippage_months / 1.5) if slippage_hit else (machinery_z or -2.0), 4),
                contradiction_summary=(
                    f"Phantom capex trap: slippage_months={slippage_months:.1f} ({', '.join(slippage_notes) or 'none'}), "
                    f"machinery_z={machinery_z}."
                ),
                contradicts_market=True,
            )
            score = round(min(92.0, 68.0 + slippage_months * 2.5 + (6.0 if machinery_missing_hit else 0.0)), 2)
            return EvaluationOutcome(
                evidence=[ev],
                implied_direction=ContradictionDirection.NEGATIVE_TRAP,
                risk_flags=trap_flags,
                recommended_action_override=TradeAction.AVOID_OR_SHORT_TRAP,
                conviction_score_override=score,
                invalidation_override=(
                    "Trap invalidated if pending EC/SPCB consents and CTO are granted before guided COD."
                ),
            )

        # Regime 2: Post-COD Depreciation Cliff
        ref_cod = cto_dt or cod_date
        days_since_cod = (eval_date - ref_cod).days
        if (
            (cto_granted or eval_date >= cod_date)
            and 0 <= days_since_cod <= 90
            and payload.cwip_to_gross_block_pct is not None
            and payload.cwip_to_gross_block_pct >= self.thresholds.depreciation_cliff_cwip_pct
            and claim.direction_assumed == "BULLISH"
            and feedstock_z is not None
            and feedstock_z <= self.thresholds.feedstock_weak_z_ceiling
        ):
            cliff_flags = list(risk_flags) + ["DEPRECIATION_CLIFF_LOW_UTILIZATION"]
            ev = EmpiricalEvidence(
                claim_id=claim.claim_id,
                dataset_id=self.customs_dataset_id,
                dataset_as_of_utc=dataset_as_of_utc,
                observed_value=round(feedstock_z, 4),
                robust_mad_zscore=round(feedstock_z, 4),
                contradiction_summary=(
                    f"Depreciation cliff: CWIP/GrossBlock={payload.cwip_to_gross_block_pct:.1f}% capitalized, "
                    f"but IEC feedstock pulse is weak (feedstock_z={feedstock_z:.2f})."
                ),
                contradicts_market=True,
            )
            score = round(min(90.0, 68.0 + (payload.cwip_to_gross_block_pct - 20.0) * 0.6), 2)
            return EvaluationOutcome(
                evidence=[ev],
                implied_direction=ContradictionDirection.NEGATIVE_TRAP,
                risk_flags=cliff_flags,
                recommended_action_override=TradeAction.AVOID_OR_SHORT_TRAP,
                conviction_score_override=score,
                invalidation_override=(
                    "Depreciation cliff invalidated if IEC feedstock imports accelerate above Z >= 1.5."
                ),
            )

        # Regime 3 & 4: Silent CTO + Verified Ramp (Long Edge / Crowded Capex Hype)
        machinery_ramp_ok = (
            machinery_z is not None
            and machinery_z >= self.thresholds.machinery_surge_z_threshold
            and erection_lag_months is not None
            and self.thresholds.erection_lag_min_months <= erection_lag_months <= self.thresholds.erection_lag_max_months
        )
        feedstock_ramp_ok = (
            feedstock_z is not None
            and feedstock_z >= self.thresholds.feedstock_ramp_z_threshold
        )
        if cto_granted and is_material and (machinery_ramp_ok or feedstock_ramp_ok):
            ramp_flags = list(risk_flags) + ["SILENT_CTO_VERIFIED_RAMP"]
            z_best = max(
                v for v in (machinery_z, feedstock_z) if v is not None
            )
            base_score = min(
                90.0,
                65.0 + min(18.0, z_best * 4.5) + min(7.0, max(0.0, expectation.positioning.dar_zscore) * 3.0),
            )
            action, final_score, final_flags = self._compute_long_action_and_score(
                base_score, expectation, ramp_flags
            )
            ev = EmpiricalEvidence(
                claim_id=claim.claim_id,
                dataset_id=self.spcb_dataset_id,
                dataset_as_of_utc=dataset_as_of_utc,
                observed_value=round(z_best, 4),
                robust_mad_zscore=round(z_best, 4),
                contradiction_summary=(
                    f"Silent CTO granted with verified physical ramp (machinery_z={machinery_z}, "
                    f"erection_lag={erection_lag_months}m, feedstock_z={feedstock_z})."
                ),
                contradicts_market=True,
            )
            return EvaluationOutcome(
                evidence=[ev],
                implied_direction=ContradictionDirection.POSITIVE_SURPRISE,
                risk_flags=final_flags,
                recommended_action_override=action,
                conviction_score_override=final_score,
                invalidation_override=(
                    "Ramp thesis invalidated if IEC feedstock utilization falls below Z <= 0.25 or CTO is suspended."
                ),
            )

        # Regime 5: Aligned / Insufficient Edge
        ev = EmpiricalEvidence(
            claim_id=claim.claim_id,
            dataset_id=self.spcb_dataset_id if spcb_df is not None else "capex_project_mapping",
            dataset_as_of_utc=dataset_as_of_utc,
            observed_value=round(slippage_months, 4),
            robust_mad_zscore=round(feedstock_z if feedstock_z is not None else (machinery_z or 0.0), 4),
            contradiction_summary=(
                f"Capex milestones aligned or insufficient physical signal "
                f"(cto_granted={cto_granted}, slippage={slippage_months:.1f}m, machinery_z={machinery_z}, feedstock_z={feedstock_z})."
            ),
            contradicts_market=False,
        )
        return EvaluationOutcome(
            evidence=[ev],
            implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
            risk_flags=risk_flags,
            recommended_action_override=TradeAction.NO_TRADE_INSUFFICIENT_EDGE,
            conviction_score_override=0.0,
            invalidation_override="Re-evaluate upon CTO grant, EDS/query shock, or IEC BoE surge.",
        )

    def evaluate_pit(
        self,
        catalyst: CatalystEvent,
        expectation: MarketExpectation,
        pit_parivesh_df: pl.DataFrame | None,
        pit_spcb_df: pl.DataFrame | None,
        pit_customs_df: pl.DataFrame | None,
        dataset_as_of_utc: datetime,
        now_utc: datetime,
    ) -> EvaluationOutcome:
        """Evaluate directly on isolated Point-in-Time DataFrames (bypassing staleness)."""
        return self._evaluate_with_dataframes(
            catalyst=catalyst,
            expectation=expectation,
            parivesh_df=pit_parivesh_df,
            spcb_df=pit_spcb_df,
            customs_df=pit_customs_df,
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
        parivesh_df, ec_as_of, ec_err = self._load_optional_catalog_df(
            self.parivesh_dataset_id, catalog, store_dir, now_utc
        )
        spcb_df, spcb_as_of, spcb_err = self._load_optional_catalog_df(
            self.spcb_dataset_id, catalog, store_dir, now_utc
        )
        customs_df, cust_as_of, cust_err = self._load_optional_catalog_df(
            self.customs_dataset_id, catalog, store_dir, now_utc
        )
        stale_errs = [e for e in (ec_err, spcb_err, cust_err) if e is not None]
        if stale_errs:
            return EvaluationOutcome(
                evidence=[],
                implied_direction=ContradictionDirection.ALIGNED_NO_EDGE,
                risk_flags=stale_errs + ["STALE_OR_MISSING_DATASET"],
            )

        as_of_utc = spcb_as_of or cust_as_of or ec_as_of or now_utc
        return self._evaluate_with_dataframes(
            catalyst=catalyst,
            expectation=expectation,
            parivesh_df=parivesh_df,
            spcb_df=spcb_df,
            customs_df=customs_df,
            dataset_as_of_utc=as_of_utc,
            now_utc=now_utc,
        )
