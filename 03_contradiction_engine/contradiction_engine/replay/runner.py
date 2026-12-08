"""Point-in-Time replay execution engine, economic grading, and 5-slice OAT sensitivity sweep."""

from __future__ import annotations

from datetime import datetime, time, timezone
from pathlib import Path

from contracts import CatalystType, TradeAction
from contradiction_engine.evaluators.capex import CapexContradictionEvaluator
from contradiction_engine.evaluators.earnings import EarningsContradictionEvaluator
from contradiction_engine.evaluators.lockins import LockinContradictionEvaluator
from contradiction_engine.evaluators.regulatory import RegulatoryContradictionEvaluator
from contradiction_engine.evaluators.tenders import TenderContradictionEvaluator
from contradiction_engine.replay.models import (
    CalibrationReport,
    ForwardOutcome,
    ParameterSensitivityRow,
    ReplayEvalPoint,
)
from contradiction_engine.replay.pit_loader import PointInTimeCaseStore
from contradiction_engine.scoring import score_and_build_signal
from contradiction_engine.thresholds import (
    CapexThresholds,
    EarningsThresholds,
    LockinThresholds,
    RegulatoryThresholds,
    TenderThresholds,
    load_capex_thresholds,
    load_earnings_thresholds,
    load_lockin_thresholds,
    load_regulatory_thresholds,
    load_tender_thresholds,
)

REGULATORY_OAT_PARAMETERS: tuple[str, ...] = (
    "stockpile_months_threshold",
    "reroute_ratio_threshold",
    "absorption_drop_pct_threshold",
    "dryup_z_threshold",
    "priced_in_alpha_pct",
)

CAPEX_OAT_PARAMETERS: tuple[str, ...] = (
    "slippage_trap_months_threshold",
    "machinery_surge_z_threshold",
    "feedstock_ramp_z_threshold",
    "depreciation_cliff_cwip_pct",
    "priced_in_alpha_pct",
)

TENDER_OAT_PARAMETERS: tuple[str, ...] = (
    "l1_l2_curse_spread_pct",
    "estimate_undercut_alb_pct",
    "high_stress_receivable_days",
    "disciplined_l1_l2_max_pct",
    "priced_in_alpha_pct",
)

LOCKIN_OAT_PARAMETERS: tuple[str, ...] = (
    "forcedness_trap_min",
    "supply_days_trap_min",
    "absorption_clean_min",
    "block_discount_clean_max_pct",
    "priced_in_alpha_pct",
)

EARNINGS_OAT_PARAMETERS: tuple[str, ...] = (
    "demand_surge_z_threshold",
    "bom_trap_gms_pct",
    "ueef_erosion_pct_threshold",
    "min_effective_pi",
    "priced_in_alpha_pct",
)


def grade_eval_point(
    action: TradeAction,
    outcome: ForwardOutcome,
) -> tuple[bool | None, str | None]:
    """Grade whether a TradeAction aligned with forward benchmark-relative alpha."""
    if action in (TradeAction.HIGH_CONVICTION_LONG, TradeAction.WATCHLIST_LONG):
        if outcome.alpha_fwd_30d_pct is None and outcome.alpha_fwd_60d_pct is None:
            return None, None
        aligned = (
            (outcome.alpha_fwd_30d_pct is not None and outcome.alpha_fwd_30d_pct >= 5.0)
            or (outcome.alpha_fwd_60d_pct is not None and outcome.alpha_fwd_60d_pct >= 5.0)
        )
        return aligned, (None if aligned else "FALSE_POSITIVE_LONG")

    if action == TradeAction.AVOID_OR_SHORT_TRAP:
        if outcome.alpha_fwd_30d_pct is None and outcome.alpha_fwd_60d_pct is None:
            return None, None
        aligned = (
            (outcome.alpha_fwd_30d_pct is not None and outcome.alpha_fwd_30d_pct < 0.0)
            or (outcome.alpha_fwd_60d_pct is not None and outcome.alpha_fwd_60d_pct < 0.0)
        )
        return aligned, (None if aligned else "FALSE_TRAP_MISSED_BREAKOUT")

    if action == TradeAction.AVOID_PRICED_IN:
        if outcome.alpha_fwd_30d_pct is None:
            return None, None
        aligned = outcome.alpha_fwd_30d_pct <= 2.0
        return aligned, (None if aligned else "MISSED_CONTINUATION_CAP_TOO_TIGHT")

    return None, None


class ReplayRunner:
    """Executes Point-in-Time historical replays and One-at-a-Time sensitivity sweeps."""

    def _run_cases_with_types(
        self,
        case_dirs: list[Path],
        reg_thresholds: RegulatoryThresholds,
        capex_thresholds: CapexThresholds,
        tender_thresholds: TenderThresholds,
        lockin_thresholds: LockinThresholds | None = None,
        earnings_thresholds: EarningsThresholds | None = None,
    ) -> list[tuple[CatalystType, ReplayEvalPoint]]:
        reg_evaluator = RegulatoryContradictionEvaluator(allow_stale=True, thresholds=reg_thresholds)
        capex_evaluator = CapexContradictionEvaluator(allow_stale=True, thresholds=capex_thresholds)
        tender_evaluator = TenderContradictionEvaluator(allow_stale=True, thresholds=tender_thresholds)
        lockin_evaluator = LockinContradictionEvaluator(
            allow_stale=True,
            thresholds=lockin_thresholds or load_lockin_thresholds(),
        )
        earnings_evaluator = EarningsContradictionEvaluator(
            allow_stale=True,
            thresholds=earnings_thresholds or load_earnings_thresholds(),
        )

        results: list[tuple[CatalystType, ReplayEvalPoint]] = []
        for case_dir in sorted(case_dirs, key=lambda p: p.name):
            store = PointInTimeCaseStore(case_dir)
            as_of_utc = store.get_customs_as_of_utc()

            for eval_dt in store.spec.eval_dates:
                catalyst = store.get_pit_catalyst(eval_dt)
                expectation = store.get_pit_expectation(eval_dt)
                pit_customs = store.get_pit_customs(eval_dt)
                now_utc = datetime.combine(eval_dt, time(18, 0), tzinfo=timezone.utc)

                if not expectation.ready_for_contradiction_test:
                    eval_outcome = None
                elif catalyst.catalyst_type == CatalystType.REGULATORY_QCO_ADD:
                    eval_outcome = reg_evaluator.evaluate_pit(
                        catalyst=catalyst,
                        expectation=expectation,
                        pit_customs_df=pit_customs,
                        dataset_as_of_utc=as_of_utc,
                        now_utc=now_utc,
                    )
                elif catalyst.catalyst_type == CatalystType.CAPEX_COMMISSIONING:
                    eval_outcome = capex_evaluator.evaluate_pit(
                        catalyst=catalyst,
                        expectation=expectation,
                        pit_parivesh_df=store.get_pit_parivesh(eval_dt),
                        pit_spcb_df=store.get_pit_spcb(eval_dt),
                        pit_customs_df=pit_customs,
                        dataset_as_of_utc=as_of_utc,
                        now_utc=now_utc,
                    )
                elif catalyst.catalyst_type == CatalystType.GOVT_TENDER_AWARD:
                    eval_outcome = tender_evaluator.evaluate_pit(
                        catalyst=catalyst,
                        expectation=expectation,
                        pit_tenders_df=store.get_pit_tenders(eval_dt),
                        pit_counterparty_df=store.get_pit_counterparty_health(),
                        dataset_as_of_utc=as_of_utc,
                        now_utc=now_utc,
                    )
                elif catalyst.catalyst_type == CatalystType.SUPPLY_LOCKIN_EXPIRY:
                    eval_outcome = lockin_evaluator.evaluate_pit(
                        catalyst=catalyst,
                        expectation=expectation,
                        pit_deals_df=store.get_pit_bulk_block_deals(eval_dt),
                        pit_bhavcopy_df=store.get_pit_bhavcopy(eval_dt),
                        dataset_as_of_utc=as_of_utc,
                        now_utc=now_utc,
                    )
                elif catalyst.catalyst_type == CatalystType.EARNINGS_PRINT:
                    eval_outcome = earnings_evaluator.evaluate_pit(
                        catalyst=catalyst,
                        expectation=expectation,
                        pit_demand_df=store.get_pit_demand_telemetry(eval_dt),
                        pit_customs_df=pit_customs,
                        dataset_as_of_utc=as_of_utc,
                        now_utc=now_utc,
                    )
                else:
                    eval_outcome = None

                signal = score_and_build_signal(
                    catalyst=catalyst,
                    expectation=expectation,
                    outcome=eval_outcome,
                    now_utc=now_utc,
                )
                fwd_outcome = store.compute_forward_outcome(
                    ticker=store.spec.ticker,
                    benchmark_index=store.spec.benchmark_index,
                    eval_date=eval_dt,
                )
                aligned, failure_mode = grade_eval_point(signal.recommended_action, fwd_outcome)
                results.append(
                    (
                        catalyst.catalyst_type,
                        ReplayEvalPoint(
                            case_slug=store.spec.slug,
                            eval_date=eval_dt,
                            ticker=store.spec.ticker,
                            signal=signal,
                            outcome=fwd_outcome,
                            verdict_aligned=aligned,
                            failure_mode=failure_mode,
                        ),
                    )
                )
        return results

    def run_cases(
        self,
        case_dirs: list[Path],
        thresholds: RegulatoryThresholds | None = None,
        capex_thresholds: CapexThresholds | None = None,
        tender_thresholds: TenderThresholds | None = None,
        lockin_thresholds: LockinThresholds | None = None,
        earnings_thresholds: EarningsThresholds | None = None,
    ) -> list[ReplayEvalPoint]:
        reg_cfg = thresholds or load_regulatory_thresholds()
        capex_cfg = capex_thresholds or load_capex_thresholds()
        tender_cfg = tender_thresholds or load_tender_thresholds()
        lockin_cfg = lockin_thresholds or load_lockin_thresholds()
        earn_cfg = earnings_thresholds or load_earnings_thresholds()
        return [
            pt
            for _, pt in self._run_cases_with_types(
                case_dirs, reg_cfg, capex_cfg, tender_cfg, lockin_cfg, earn_cfg
            )
        ]

    def _sweep_slice(
        self,
        case_dirs: list[Path],
        slice_type: CatalystType,
        slice_label: str,
        params: tuple[str, ...],
        base_points: list[ReplayEvalPoint],
        reg_cfg: RegulatoryThresholds,
        capex_cfg: CapexThresholds,
        tender_cfg: TenderThresholds,
        lockin_cfg: LockinThresholds,
        earn_cfg: EarningsThresholds,
        multi_slice: bool,
    ) -> list[ParameterSensitivityRow]:
        total = len(base_points)
        rows: list[ParameterSensitivityRow] = []
        if slice_type == CatalystType.REGULATORY_QCO_ADD:
            active_cfg = reg_cfg
        elif slice_type == CatalystType.CAPEX_COMMISSIONING:
            active_cfg = capex_cfg
        elif slice_type == CatalystType.GOVT_TENDER_AWARD:
            active_cfg = tender_cfg
        elif slice_type == CatalystType.SUPPLY_LOCKIN_EXPIRY:
            active_cfg = lockin_cfg
        else:
            active_cfg = earn_cfg

        for param_name in params:
            base_val = float(getattr(active_cfg, param_name))
            disp_name = f"{slice_label}.{param_name}" if (multi_slice and param_name == "priced_in_alpha_pct") else param_name
            for label, factor in (("-20%", 0.8), ("+20%", 1.2)):
                perturbed_val = round(base_val * factor, 6)
                p_reg, p_cap, p_tnd, p_lck, p_ern = reg_cfg, capex_cfg, tender_cfg, lockin_cfg, earn_cfg
                if slice_type == CatalystType.REGULATORY_QCO_ADD:
                    p_reg = reg_cfg.model_copy(update={param_name: perturbed_val})
                elif slice_type == CatalystType.CAPEX_COMMISSIONING:
                    p_cap = capex_cfg.model_copy(update={param_name: perturbed_val})
                elif slice_type == CatalystType.GOVT_TENDER_AWARD:
                    p_tnd = tender_cfg.model_copy(update={param_name: perturbed_val})
                elif slice_type == CatalystType.SUPPLY_LOCKIN_EXPIRY:
                    p_lck = lockin_cfg.model_copy(update={param_name: perturbed_val})
                else:
                    p_ern = earn_cfg.model_copy(update={param_name: perturbed_val})

                perturbed_pts = [
                    pt
                    for ctype, pt in self._run_cases_with_types(
                        case_dirs, p_reg, p_cap, p_tnd, p_lck, p_ern
                    )
                    if ctype == slice_type
                ]
                flips = sum(
                    1
                    for b, p in zip(base_points, perturbed_pts)
                    if b.signal.recommended_action != p.signal.recommended_action
                )
                flip_rate = round((flips / total) * 100.0, 2)
                rows.append(
                    ParameterSensitivityRow(
                        parameter_name=disp_name,
                        baseline_value=base_val,
                        perturbed_value=perturbed_val,
                        perturbation_label=label,  # type: ignore[arg-type]
                        total_points=total,
                        action_flips=flips,
                        flip_rate_pct=flip_rate,
                        is_fragile=flip_rate > 25.0,
                    )
                )
        return rows

    def run_sensitivity_sweep(
        self,
        case_dirs: list[Path],
        baseline_thresholds: RegulatoryThresholds | None = None,
        baseline_capex_thresholds: CapexThresholds | None = None,
        baseline_tender_thresholds: TenderThresholds | None = None,
        baseline_lockin_thresholds: LockinThresholds | None = None,
        baseline_earnings_thresholds: EarningsThresholds | None = None,
        baseline_points: list[ReplayEvalPoint] | None = None,
    ) -> tuple[list[ParameterSensitivityRow], list[str]]:
        reg_cfg = baseline_thresholds or load_regulatory_thresholds()
        capex_cfg = baseline_capex_thresholds or load_capex_thresholds()
        tender_cfg = baseline_tender_thresholds or load_tender_thresholds()
        lockin_cfg = baseline_lockin_thresholds or load_lockin_thresholds()
        earn_cfg = baseline_earnings_thresholds or load_earnings_thresholds()

        typed_baseline = self._run_cases_with_types(
            case_dirs, reg_cfg, capex_cfg, tender_cfg, lockin_cfg, earn_cfg
        )
        reg_base = [pt for ctype, pt in typed_baseline if ctype == CatalystType.REGULATORY_QCO_ADD]
        capex_base = [pt for ctype, pt in typed_baseline if ctype == CatalystType.CAPEX_COMMISSIONING]
        tender_base = [pt for ctype, pt in typed_baseline if ctype == CatalystType.GOVT_TENDER_AWARD]
        lockin_base = [pt for ctype, pt in typed_baseline if ctype == CatalystType.SUPPLY_LOCKIN_EXPIRY]
        earn_base = [pt for ctype, pt in typed_baseline if ctype == CatalystType.EARNINGS_PRINT]

        active_slices = sum(1 for grp in (reg_base, capex_base, tender_base, lockin_base, earn_base) if grp)
        multi_slice = active_slices > 1
        rows: list[ParameterSensitivityRow] = []

        if reg_base:
            rows.extend(
                self._sweep_slice(
                    case_dirs, CatalystType.REGULATORY_QCO_ADD, "reg",
                    REGULATORY_OAT_PARAMETERS, reg_base, reg_cfg, capex_cfg, tender_cfg, lockin_cfg, earn_cfg, multi_slice,
                )
            )
        if capex_base:
            rows.extend(
                self._sweep_slice(
                    case_dirs, CatalystType.CAPEX_COMMISSIONING, "capex",
                    CAPEX_OAT_PARAMETERS, capex_base, reg_cfg, capex_cfg, tender_cfg, lockin_cfg, earn_cfg, multi_slice,
                )
            )
        if tender_base:
            rows.extend(
                self._sweep_slice(
                    case_dirs, CatalystType.GOVT_TENDER_AWARD, "tender",
                    TENDER_OAT_PARAMETERS, tender_base, reg_cfg, capex_cfg, tender_cfg, lockin_cfg, earn_cfg, multi_slice,
                )
            )
        if lockin_base:
            rows.extend(
                self._sweep_slice(
                    case_dirs, CatalystType.SUPPLY_LOCKIN_EXPIRY, "lockin",
                    LOCKIN_OAT_PARAMETERS, lockin_base, reg_cfg, capex_cfg, tender_cfg, lockin_cfg, earn_cfg, multi_slice,
                )
            )
        if earn_base:
            rows.extend(
                self._sweep_slice(
                    case_dirs, CatalystType.EARNINGS_PRINT, "earnings",
                    EARNINGS_OAT_PARAMETERS, earn_base, reg_cfg, capex_cfg, tender_cfg, lockin_cfg, earn_cfg, multi_slice,
                )
            )

        fragile_params = sorted({r.parameter_name for r in rows if r.is_fragile})
        return rows, fragile_params

    def build_calibration_report(
        self,
        case_dirs: list[Path],
        sweep: bool = False,
        thresholds: RegulatoryThresholds | None = None,
        capex_thresholds: CapexThresholds | None = None,
        tender_thresholds: TenderThresholds | None = None,
        lockin_thresholds: LockinThresholds | None = None,
        earnings_thresholds: EarningsThresholds | None = None,
        now_utc: datetime | None = None,
    ) -> CalibrationReport:
        reg_cfg = thresholds or load_regulatory_thresholds()
        capex_cfg = capex_thresholds or load_capex_thresholds()
        tender_cfg = tender_thresholds or load_tender_thresholds()
        lockin_cfg = lockin_thresholds or load_lockin_thresholds()
        earn_cfg = earnings_thresholds or load_earnings_thresholds()
        eval_points = self.run_cases(
            case_dirs,
            thresholds=reg_cfg,
            capex_thresholds=capex_cfg,
            tender_thresholds=tender_cfg,
            lockin_thresholds=lockin_cfg,
            earnings_thresholds=earn_cfg,
        )
        sensitivity_rows: list[ParameterSensitivityRow] = []
        fragile_params: list[str] = []
        if sweep:
            sensitivity_rows, fragile_params = self.run_sensitivity_sweep(
                case_dirs,
                baseline_thresholds=reg_cfg,
                baseline_capex_thresholds=capex_cfg,
                baseline_tender_thresholds=tender_cfg,
                baseline_lockin_thresholds=lockin_cfg,
                baseline_earnings_thresholds=earn_cfg,
                baseline_points=eval_points,
            )
        return CalibrationReport(
            generated_at_utc=now_utc or datetime.now(timezone.utc),
            cases_evaluated=[p.name for p in sorted(case_dirs, key=lambda d: d.name)],
            eval_points=eval_points,
            sensitivity_rows=sensitivity_rows,
            fragile_parameters=fragile_params,
        )
