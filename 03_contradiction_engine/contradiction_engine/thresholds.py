"""Externalized regulatory & capex threshold contracts and loaders."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field

from contracts import REPO_ROOT, ContractBase, read_model

DEFAULT_REGULATORY_THRESHOLDS_PATH: Path = (
    REPO_ROOT / "03_contradiction_engine" / "config" / "regulatory_thresholds.json"
)
DEFAULT_CAPEX_THRESHOLDS_PATH: Path = (
    REPO_ROOT / "03_contradiction_engine" / "config" / "capex_thresholds.json"
)
DEFAULT_TENDER_THRESHOLDS_PATH: Path = (
    REPO_ROOT / "03_contradiction_engine" / "config" / "tender_thresholds.json"
)
DEFAULT_LOCKIN_THRESHOLDS_PATH: Path = (
    REPO_ROOT / "03_contradiction_engine" / "config" / "lockin_thresholds.json"
)
DEFAULT_EARNINGS_THRESHOLDS_PATH: Path = (
    REPO_ROOT / "03_contradiction_engine" / "config" / "earnings_thresholds.json"
)
DEFAULT_DESK_BRIEF_RULES_PATH: Path = (
    REPO_ROOT / "03_contradiction_engine" / "config" / "desk_brief_rules.json"
)


class RegulatoryThresholds(ContractBase):
    """Calibrated threshold configuration for Pillar 3 RegulatoryContradictionEvaluator."""

    stockpile_months_threshold: float = Field(default=2.0, gt=0.0)
    frontload_z_threshold: float = Field(default=2.0, gt=0.0)
    reroute_ratio_threshold: float = Field(default=0.45, gt=0.0)
    reroute_clean_ceiling: float = Field(default=0.20, ge=0.0)
    absorption_drop_pct_threshold: float = Field(default=-12.0, lt=0.0)
    dryup_z_threshold: float = Field(default=-1.5, lt=0.0)
    min_revenue_exposure_pct: float = Field(default=15.0, ge=0.0, le=100.0)
    priced_in_alpha_pct: float = Field(default=7.0, gt=0.0)
    coiled_spring_max_alpha_pct: float = Field(default=2.5)
    coiled_spring_min_dar_z: float = Field(default=1.5)
    coiled_spring_score_boost: float = Field(default=10.0, ge=0.0)
    dgcis_publication_lag_days: int = Field(default=45, ge=0)
    boe_publication_lag_days: int = Field(default=10, ge=0)


class CapexThresholds(ContractBase):
    """Calibrated threshold configuration for Pillar 3 CapexContradictionEvaluator."""

    slippage_trap_months_threshold: float = Field(default=3.0, gt=0.0)
    machinery_surge_z_threshold: float = Field(default=1.5, gt=0.0)
    machinery_missing_z_ceiling: float = Field(default=1.0)
    erection_lag_min_months: float = Field(default=3.0, ge=0.0)
    erection_lag_max_months: float = Field(default=9.0, gt=0.0)
    feedstock_ramp_z_threshold: float = Field(default=1.5, gt=0.0)
    feedstock_weak_z_ceiling: float = Field(default=0.25)
    depreciation_cliff_cwip_pct: float = Field(default=25.0, gt=0.0)
    min_revenue_materiality_pct: float = Field(default=12.0, ge=0.0, le=100.0)
    min_capacity_addition_pct: float = Field(default=15.0, ge=0.0)
    priced_in_alpha_pct: float = Field(default=7.0, gt=0.0)
    coiled_spring_max_alpha_pct: float = Field(default=2.5)
    coiled_spring_min_dar_z: float = Field(default=1.5)
    coiled_spring_score_boost: float = Field(default=10.0, ge=0.0)
    boe_publication_lag_days: int = Field(default=10, ge=0)


class TenderThresholds(ContractBase):
    """Calibrated threshold configuration for Pillar 3 TenderContradictionEvaluator."""

    l1_l2_curse_spread_pct: float = Field(default=8.0, gt=0.0)
    disciplined_l1_l2_max_pct: float = Field(default=3.5, gt=0.0)
    estimate_undercut_alb_pct: float = Field(default=12.0, gt=0.0)
    disciplined_estimate_undercut_max_pct: float = Field(default=5.0, gt=0.0)
    crowded_bidder_count_threshold: int = Field(default=6, ge=1)
    niche_bidder_count_max: int = Field(default=4, ge=1)
    high_stress_receivable_days: float = Field(default=150.0, gt=0.0)
    counterparty_trap_min_undercut_pct: float = Field(default=8.0, ge=0.0)
    min_order_materiality_trap_pct: float = Field(default=10.0, ge=0.0)
    min_order_materiality_long_pct: float = Field(default=15.0, ge=0.0)
    jv_inflation_share_threshold_pct: float = Field(default=60.0, ge=0.0, le=100.0)
    fixed_price_erosion_multiplier: float = Field(default=1.25, gt=0.0)
    pvc_erosion_multiplier: float = Field(default=0.70, gt=0.0)
    priced_in_alpha_pct: float = Field(default=7.0, gt=0.0)
    coiled_spring_max_alpha_pct: float = Field(default=2.5)
    coiled_spring_min_dar_z: float = Field(default=1.5)
    coiled_spring_score_boost: float = Field(default=10.0, ge=0.0)


class DeskBriefRules(ContractBase):
    """Portfolio sizing, timing decay, liquidity cap, and theme cap rules for Desk Briefs."""

    tier1_min_desk_score: float = Field(default=78.0, ge=0.0, le=100.0)
    tier2_min_desk_score: float = Field(default=65.0, ge=0.0, le=100.0)
    tier1_base_weight_pct: float = Field(default=8.0, gt=0.0)
    tier2_base_weight_pct: float = Field(default=4.0, gt=0.0)
    max_single_name_weight_pct: float = Field(default=10.0, gt=0.0)
    min_median_turnover_cr: float = Field(default=5.0, ge=0.0)
    low_liquidity_weight_cap_pct: float = Field(default=4.0, gt=0.0)
    max_sector_weight_pct: float = Field(default=20.0, gt=0.0)
    max_hs6_theme_weight_pct: float = Field(default=12.0, gt=0.0)
    max_total_long_exposure_pct: float = Field(default=100.0, gt=0.0)
    confluence_boost_points: float = Field(default=6.0, ge=0.0)
    coiled_spring_tiebreak_points: float = Field(default=4.0, ge=0.0)
    coiled_spring_max_alpha_pct: float = Field(default=2.5)
    coiled_spring_min_dar_z: float = Field(default=1.5)
    stale_dataset_penalty_points: float = Field(default=15.0, ge=0.0)
    timing_sweet_spot_min_days: int = -15
    timing_sweet_spot_max_days: int = 45
    timing_sweet_spot_mult: float = Field(default=1.0, gt=0.0)
    timing_early_stealth_max_days: int = 90
    timing_early_stealth_mult: float = Field(default=0.90, gt=0.0)
    timing_distant_mult: float = Field(default=0.78, gt=0.0)
    timing_aging_post_mult: float = Field(default=0.85, gt=0.0)
    pullback_watch_alpha_pct: float = Field(default=3.5)
    diff_material_weight_delta_pct: float = Field(default=1.0, ge=0.0)
    post_forcing_time_stop_days: int = Field(default=15, ge=1)
    shadow_trap_eval_horizon_days: int = Field(default=30, ge=1)


class LockinThresholds(ContractBase):
    """Calibrated threshold configuration for Pillar 3 LockinContradictionEvaluator."""

    hft_netting_ratio_min: float = Field(default=0.20, gt=0.0, le=1.0)
    forcedness_trap_min: float = Field(default=70.0, ge=0.0, le=100.0)
    forcedness_phantom_max: float = Field(default=30.0, ge=0.0, le=100.0)
    supply_days_material_min: float = Field(default=1.5, gt=0.0)
    supply_days_trap_min: float = Field(default=5.0, gt=0.0)
    supply_days_snapback_min: float = Field(default=3.0, gt=0.0)
    absorption_clean_min: float = Field(default=0.60, gt=0.0, le=5.0)
    absorption_weak_max: float = Field(default=0.30, ge=0.0, le=5.0)
    block_discount_clean_max_pct: float = Field(default=4.0, ge=0.0)
    block_discount_distressed_min_pct: float = Field(default=7.5, ge=0.0)
    panic_exhaustion_alpha_max_pct: float = Field(default=-4.0)
    index_frontrun_dar_z_max: float = Field(default=0.5)
    priced_in_alpha_pct: float = Field(default=7.0, gt=0.0)
    coiled_spring_max_alpha_pct: float = Field(default=2.5)
    coiled_spring_min_dar_z: float = Field(default=1.5)
    coiled_spring_score_boost: float = Field(default=10.0, ge=0.0)


class EarningsThresholds(ContractBase):
    """Calibrated threshold configuration for Pillar 3 EarningsContradictionEvaluator."""

    pareto_bsr_alpha: float = Field(default=0.85, gt=0.0)
    demand_surge_z_threshold: float = Field(default=1.5, gt=0.0)
    ueef_erosion_pct_threshold: float = Field(default=0.03, gt=0.0)
    bom_trap_gms_pct: float = Field(default=-0.04)
    long_min_gms_pct: float = Field(default=-0.01)
    min_effective_pi: float = Field(default=1.2, gt=0.0)
    pi_clip_min: float = Field(default=0.25, gt=0.0)
    pi_clip_max: float = Field(default=2.0, gt=0.0)
    priced_in_alpha_pct: float = Field(default=7.0, gt=0.0)
    coiled_spring_min_alpha_pct: float = Field(default=-3.0)
    coiled_spring_max_alpha_pct: float = Field(default=2.5)
    coiled_spring_min_dar_z: float = Field(default=1.5)
    coiled_spring_score_boost: float = Field(default=10.0, ge=0.0)
    boe_publication_lag_days: int = Field(default=10, ge=0)
    dgcis_publication_lag_days: int = Field(default=45, ge=0)


def load_regulatory_thresholds(path: Path | None = None) -> RegulatoryThresholds:
    """Load and validate RegulatoryThresholds from JSON config."""
    target = path or DEFAULT_REGULATORY_THRESHOLDS_PATH
    return read_model(target, RegulatoryThresholds)


def load_capex_thresholds(path: Path | None = None) -> CapexThresholds:
    """Load and validate CapexThresholds from JSON config."""
    target = path or DEFAULT_CAPEX_THRESHOLDS_PATH
    return read_model(target, CapexThresholds)


def load_tender_thresholds(path: Path | None = None) -> TenderThresholds:
    """Load and validate TenderThresholds from JSON config."""
    target = path or DEFAULT_TENDER_THRESHOLDS_PATH
    return read_model(target, TenderThresholds)


def load_lockin_thresholds(path: Path | None = None) -> LockinThresholds:
    """Load and validate LockinThresholds from JSON config."""
    target = path or DEFAULT_LOCKIN_THRESHOLDS_PATH
    return read_model(target, LockinThresholds)


def load_earnings_thresholds(path: Path | None = None) -> EarningsThresholds:
    """Load and validate EarningsThresholds from JSON config."""
    target = path or DEFAULT_EARNINGS_THRESHOLDS_PATH
    return read_model(target, EarningsThresholds)


def load_desk_brief_rules(path: Path | None = None) -> DeskBriefRules:
    """Load and validate DeskBriefRules from JSON config."""
    target = path or DEFAULT_DESK_BRIEF_RULES_PATH
    return read_model(target, DeskBriefRules)
