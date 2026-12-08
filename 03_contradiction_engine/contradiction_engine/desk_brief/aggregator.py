"""Aggregation, conflict netting, composite priority scoring, and iterative cap scaling."""

from __future__ import annotations

import math
import re
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from contracts import (
    CapexPayload,
    CatalystEvent,
    CatalystType,
    ContradictionSignal,
    DataCatalog,
    MarketExpectation,
    RegulatoryPayload,
    TradeAction,
)
from contradiction_engine.desk_brief.models import (
    DatasetFreshnessStatus,
    DeskExecutionBrief,
    DeskTier,
    NettedTickerPlan,
    ThemeCapAdjustment,
)
from contradiction_engine.thresholds import DeskBriefRules, load_desk_brief_rules


def _extract_hs6_from_event(event: CatalystEvent | None) -> list[str]:
    if event is None:
        return []
    raw_codes: list[str] = []
    if isinstance(event.payload, RegulatoryPayload):
        raw_codes.extend(event.payload.hs_codes)
    elif isinstance(event.payload, CapexPayload):
        raw_codes.extend(event.payload.capex_hs_codes)
        raw_codes.extend(event.payload.feedstock_hs_codes)
    out: set[str] = set()
    for code in raw_codes:
        digits = re.sub(r"\D", "", str(code))
        if len(digits) >= 6:
            out.add(digits[:6])
    return sorted(out)


class DeskBriefAggregator:
    """Builds a netted, liquidity- and theme-capped DeskExecutionBrief from Pillar 3 signals."""

    def __init__(self, rules: DeskBriefRules | None = None) -> None:
        self.rules = rules or load_desk_brief_rules()

    def _audit_freshness(
        self,
        signals: list[ContradictionSignal],
        catalog: DataCatalog | None,
        now_utc: datetime,
    ) -> dict[str, DatasetFreshnessStatus]:
        dataset_ids: set[str] = {"equity_master", "nse_bhavcopy_delivery"}
        for sig in signals:
            for ev in sig.evidence:
                dataset_ids.add(ev.dataset_id)

        statuses: dict[str, DatasetFreshnessStatus] = {}
        for ds_id in sorted(dataset_ids):
            manifest = catalog.datasets.get(ds_id) if catalog is not None else None
            if manifest is None:
                statuses[ds_id] = DatasetFreshnessStatus(
                    dataset_id=ds_id,
                    last_updated_utc=None,
                    freshness_ttl_hours=None,
                    is_stale=False,
                    status_label="MISSING",
                )
            else:
                stale = manifest.is_stale(now_utc)
                statuses[ds_id] = DatasetFreshnessStatus(
                    dataset_id=ds_id,
                    last_updated_utc=manifest.last_updated_utc,
                    freshness_ttl_hours=manifest.freshness_ttl_hours,
                    is_stale=stale,
                    status_label="STALE" if stale else "FRESH",
                )
        return statuses

    def _load_sector_map(
        self,
        catalog: DataCatalog | None,
        store_dir: Path | None,
    ) -> dict[str, str]:
        if catalog is None or store_dir is None:
            return {}
        manifest = catalog.datasets.get("equity_master")
        if manifest is None:
            return {}
        path = store_dir / manifest.relative_path
        if not path.exists():
            return {}
        df = pl.read_parquet(path)
        if df.is_empty():
            return {}
        return {
            str(r["ticker"]).strip().upper(): (str(r.get("sector_index") or "NIFTY 50").strip().upper() or "NIFTY 50")
            for r in df.select(["ticker", "sector_index"]).iter_rows(named=True)
        }

    def _load_liquidity_and_vol(
        self,
        tickers: set[str],
        as_of_date: date,
        catalog: DataCatalog | None,
        store_dir: Path | None,
    ) -> dict[str, tuple[float | None, float | None]]:
        if catalog is None or store_dir is None or not tickers:
            return {}
        manifest = catalog.datasets.get("nse_bhavcopy_delivery")
        if manifest is None:
            return {}
        path = store_dir / manifest.relative_path
        if not path.exists():
            return {}
        df = pl.read_parquet(path).filter(
            (pl.col("ticker").is_in(list(tickers))) & (pl.col("trade_date") <= as_of_date)
        )
        if df.is_empty():
            return {}

        out: dict[str, tuple[float | None, float | None]] = {}
        for tk in tickers:
            tdf = df.filter(pl.col("ticker") == tk).sort("trade_date").tail(20)
            if tdf.is_empty():
                continue

            turn_series = tdf["turnover_lacs"].drop_nulls()
            med_turn_cr = round(float(turn_series.median()) / 100.0, 4) if not turn_series.is_empty() else None

            closes = tdf["close_price"].drop_nulls().to_numpy()
            realized_vol: float | None = None
            if closes.size >= 10 and np.all(closes > 0):
                log_rets = np.diff(np.log(closes))
                if log_rets.size >= 2:
                    realized_vol = round(float(np.std(log_rets, ddof=1) * math.sqrt(252.0) * 100.0), 2)

            out[tk] = (med_turn_cr, realized_vol)
        return out

    def _timing_multiplier(self, days_to_forcing: int | None) -> float:
        if days_to_forcing is None:
            return 1.0
        r = self.rules
        if r.timing_sweet_spot_min_days <= days_to_forcing <= r.timing_sweet_spot_max_days:
            return r.timing_sweet_spot_mult
        if days_to_forcing > r.timing_early_stealth_max_days:
            return r.timing_distant_mult
        if days_to_forcing > r.timing_sweet_spot_max_days:
            return r.timing_early_stealth_mult
        return r.timing_aging_post_mult

    def _pick_primary_signal(
        self,
        sigs: list[ContradictionSignal],
        catalysts: dict[str, CatalystEvent],
        as_of_date: date,
    ) -> ContradictionSignal:
        def _key(s: ContradictionSignal) -> tuple[float, int, str]:
            cat = catalysts.get(s.catalyst_id)
            days = abs((cat.forcing_date - as_of_date).days) if cat is not None else 999999
            return (-s.conviction_score, days, s.signal_id)

        return sorted(sigs, key=_key)[0]

    def _collect_signal_context(
        self,
        sigs: list[ContradictionSignal],
        catalysts: dict[str, CatalystEvent],
        expectations: dict[str, MarketExpectation],
    ) -> tuple[list[str], list[str], list[str]]:
        assumptions: list[str] = []
        evidences: list[str] = []
        invalidations: list[str] = []
        seen_a: set[str] = set()
        seen_e: set[str] = set()
        seen_i: set[str] = set()

        for sig in sigs:
            exp = expectations.get(sig.expectation_id)
            if exp is not None:
                for claim in exp.assumptions:
                    txt = f"[{claim.claim_id}] {claim.narrative_statement} ({claim.verification_status})"
                    if txt not in seen_a:
                        seen_a.add(txt)
                        assumptions.append(txt)
            for ev in sig.evidence:
                txt = f"[{ev.dataset_id} | Z={ev.robust_mad_zscore:.2f}] {ev.contradiction_summary}"
                if txt not in seen_e:
                    seen_e.add(txt)
                    evidences.append(txt)
            if sig.invalidation_condition not in seen_i:
                seen_i.add(sig.invalidation_condition)
                invalidations.append(sig.invalidation_condition)
        return assumptions, evidences, invalidations

    def _apply_iterative_caps(
        self,
        long_plans: list[NettedTickerPlan],
    ) -> tuple[list[NettedTickerPlan], list[ThemeCapAdjustment]]:
        if not long_plans:
            return long_plans, []

        r = self.rules
        weights: dict[str, float] = {p.ticker: p.pre_cap_weight_pct for p in long_plans}
        pre_weights = dict(weights)
        flags_map: dict[str, list[str]] = {p.ticker: list(p.portfolio_flags) for p in long_plans}

        # Precompute sector & HS6 groups sorted deterministically
        sector_groups: dict[str, list[str]] = {}
        hs6_groups: dict[str, list[str]] = {}
        for p in sorted(long_plans, key=lambda x: x.ticker):
            sector_groups.setdefault(p.sector_index, []).append(p.ticker)
            for hs6 in p.hs6_themes:
                hs6_groups.setdefault(hs6, []).append(p.ticker)

        constrained_sectors: set[str] = set()
        constrained_hs6: set[str] = set()
        gross_constrained = False

        for _ in range(10):
            changed = False
            for sec in sorted(sector_groups.keys()):
                tks = sector_groups[sec]
                sec_sum = sum(weights[t] for t in tks)
                if sec_sum > r.max_sector_weight_pct + 1e-6:
                    scale = r.max_sector_weight_pct / sec_sum
                    for t in tks:
                        weights[t] *= scale
                        if "SECTOR_CAP_SCALED" not in flags_map[t]:
                            flags_map[t].append("SECTOR_CAP_SCALED")
                    constrained_sectors.add(sec)
                    changed = True

            for hs6 in sorted(hs6_groups.keys()):
                tks = hs6_groups[hs6]
                hs_sum = sum(weights[t] for t in tks)
                if hs_sum > r.max_hs6_theme_weight_pct + 1e-6:
                    scale = r.max_hs6_theme_weight_pct / hs_sum
                    for t in tks:
                        weights[t] *= scale
                        if "HS6_THEME_CAP_SCALED" not in flags_map[t]:
                            flags_map[t].append("HS6_THEME_CAP_SCALED")
                    constrained_hs6.add(hs6)
                    changed = True

            total_long = sum(weights.values())
            if total_long > r.max_total_long_exposure_pct + 1e-6:
                scale = r.max_total_long_exposure_pct / total_long
                for t in weights:
                    weights[t] *= scale
                    if "GROSS_EXPOSURE_SCALED" not in flags_map[t]:
                        flags_map[t].append("GROSS_EXPOSURE_SCALED")
                gross_constrained = True
                changed = True

            if not changed:
                break

        adjustments: list[ThemeCapAdjustment] = []
        for sec in sorted(constrained_sectors):
            tks = sector_groups[sec]
            raw_sum = round(sum(pre_weights[t] for t in tks), 2)
            cap_sum = round(sum(weights[t] for t in tks), 2)
            adjustments.append(
                ThemeCapAdjustment(
                    cap_type="SECTOR",
                    group_key=sec,
                    tickers_affected=tks,
                    raw_weight_sum_pct=raw_sum,
                    capped_weight_sum_pct=cap_sum,
                    scale_factor=round(cap_sum / raw_sum, 4) if raw_sum > 0 else 1.0,
                )
            )
        for hs6 in sorted(constrained_hs6):
            tks = hs6_groups[hs6]
            raw_sum = round(sum(pre_weights[t] for t in tks), 2)
            cap_sum = round(sum(weights[t] for t in tks), 2)
            adjustments.append(
                ThemeCapAdjustment(
                    cap_type="HS6_THEME",
                    group_key=hs6,
                    tickers_affected=tks,
                    raw_weight_sum_pct=raw_sum,
                    capped_weight_sum_pct=cap_sum,
                    scale_factor=round(cap_sum / raw_sum, 4) if raw_sum > 0 else 1.0,
                )
            )
        if gross_constrained:
            tks = sorted(weights.keys())
            raw_sum = round(sum(pre_weights[t] for t in tks), 2)
            cap_sum = round(sum(weights[t] for t in tks), 2)
            adjustments.append(
                ThemeCapAdjustment(
                    cap_type="GROSS_EXPOSURE",
                    group_key="TOTAL_LONG_BOOK",
                    tickers_affected=tks,
                    raw_weight_sum_pct=raw_sum,
                    capped_weight_sum_pct=cap_sum,
                    scale_factor=round(cap_sum / raw_sum, 4) if raw_sum > 0 else 1.0,
                )
            )

        updated_plans = [
            p.model_copy(
                update={
                    "final_weight_pct": round(weights[p.ticker], 2),
                    "portfolio_flags": flags_map[p.ticker],
                }
            )
            for p in long_plans
        ]
        return updated_plans, adjustments

    def build_brief(
        self,
        signals: list[ContradictionSignal],
        catalysts: list[CatalystEvent],
        expectations: list[MarketExpectation],
        catalog: DataCatalog | None = None,
        store_dir: Path | None = None,
        as_of_date: date | None = None,
        now_utc: datetime | None = None,
    ) -> DeskExecutionBrief:
        ref_now = now_utc or datetime.now(timezone.utc)
        eff_as_of = as_of_date or ref_now.date()

        cat_by_id = {c.catalyst_id: c for c in catalysts}
        exp_by_id = {e.expectation_id: e for e in expectations}

        freshness_map = self._audit_freshness(signals, catalog, ref_now)
        sector_map = self._load_sector_map(catalog, store_dir)

        by_ticker: dict[str, list[ContradictionSignal]] = {}
        for sig in signals:
            by_ticker.setdefault(sig.ticker, []).append(sig)

        liq_vol_map = self._load_liquidity_and_vol(set(by_ticker.keys()), eff_as_of, catalog, store_dir)

        long_book: list[NettedTickerPlan] = []
        trap_book: list[NettedTickerPlan] = []
        crowded_watchlist: list[NettedTickerPlan] = []
        conflict_vetoes: list[NettedTickerPlan] = []
        blocked_verification: list[NettedTickerPlan] = []
        no_action: list[NettedTickerPlan] = []

        r = self.rules
        for ticker in sorted(by_ticker.keys()):
            t_sigs = by_ticker[ticker]
            longs = [
                s for s in t_sigs
                if s.recommended_action in (TradeAction.HIGH_CONVICTION_LONG, TradeAction.WATCHLIST_LONG)
            ]
            traps = [s for s in t_sigs if s.recommended_action == TradeAction.AVOID_OR_SHORT_TRAP]
            crowded = [s for s in t_sigs if s.recommended_action == TradeAction.AVOID_PRICED_IN]
            halted = [s for s in t_sigs if s.recommended_action == TradeAction.HALTED_NEEDS_VERIFICATION]
            neutral = [s for s in t_sigs if s.recommended_action == TradeAction.NO_TRADE_INSUFFICIENT_EDGE]

            flags: list[str] = []
            hs6_set: set[str] = set()
            ctype_list: list[CatalystType] = []
            for s in t_sigs:
                cat = cat_by_id.get(s.catalyst_id)
                if cat is not None:
                    hs6_set.update(_extract_hs6_from_event(cat))
                    if cat.catalyst_type not in ctype_list:
                        ctype_list.append(cat.catalyst_type)

            # Check dataset staleness across cited evidence
            has_stale = any(
                ev.dataset_id in freshness_map and freshness_map[ev.dataset_id].status_label == "STALE"
                for s in t_sigs
                for ev in s.evidence
            )
            stale_pen = r.stale_dataset_penalty_points if has_stale else 0.0
            if has_stale:
                flags.append("STALE_DATA")

            sector_idx = sector_map.get(ticker, "NIFTY 50")
            med_turn_cr, realized_vol = liq_vol_map.get(ticker, (None, None))
            if med_turn_cr is None:
                flags.append("LIQUIDITY_DATA_UNAVAILABLE")

            # Netting rules in strict precedence
            if longs and traps:
                relevant = longs + traps
                primary = self._pick_primary_signal(traps, cat_by_id, eff_as_of)
                flags.append("CONFLICTED_VETO")
                net_tier = DeskTier.CONFLICTED_VETO
                net_conviction = primary.conviction_score
            elif longs and crowded:
                relevant = longs + crowded
                primary = self._pick_primary_signal(crowded, cat_by_id, eff_as_of)
                flags.append("CROWDED_OVERRIDE")
                net_tier = DeskTier.CROWDED_WATCHLIST
                net_conviction = primary.conviction_score
            elif longs:
                relevant = list(longs)
                primary = self._pick_primary_signal(longs, cat_by_id, eff_as_of)
                net_conviction = primary.conviction_score
                long_ctypes = {
                    cat_by_id[s.catalyst_id].catalyst_type
                    for s in longs
                    if s.catalyst_id in cat_by_id
                }
                if len(long_ctypes) >= 2:
                    net_conviction = min(100.0, net_conviction + r.confluence_boost_points)
                    flags.append("CONFLUENCE_BOOST")
                if halted:
                    flags.append("PARTIAL_UNVERIFIED_OVERHANG")
                net_tier = DeskTier.TIER_1_CORE_LONG  # Provisional; finalized after desk_priority_score
            elif traps:
                relevant = list(traps)
                primary = self._pick_primary_signal(traps, cat_by_id, eff_as_of)
                net_conviction = primary.conviction_score
                if halted:
                    flags.append("PARTIAL_UNVERIFIED_OVERHANG")
                net_tier = DeskTier.TRAP_AVOID_OR_SHORT
            elif crowded:
                relevant = list(crowded)
                primary = self._pick_primary_signal(crowded, cat_by_id, eff_as_of)
                net_conviction = primary.conviction_score
                net_tier = DeskTier.CROWDED_WATCHLIST
            elif halted:
                relevant = list(halted)
                primary = self._pick_primary_signal(halted, cat_by_id, eff_as_of)
                net_conviction = primary.conviction_score
                net_tier = DeskTier.BLOCKED_VERIFICATION
            else:
                relevant = list(neutral) if neutral else list(t_sigs)
                primary = self._pick_primary_signal(relevant, cat_by_id, eff_as_of)
                net_conviction = primary.conviction_score
                net_tier = DeskTier.NO_ACTION

            prim_cat = cat_by_id.get(primary.catalyst_id)
            prim_exp = exp_by_id.get(primary.expectation_id)
            forcing_dt = prim_cat.forcing_date if prim_cat is not None else None
            days_to_forcing = (forcing_dt - eff_as_of).days if forcing_dt is not None else None
            alpha_15d = prim_exp.positioning.alpha_15d_pct if prim_exp is not None else None
            dar_z = prim_exp.positioning.dar_zscore if prim_exp is not None else None

            timing_mult = self._timing_multiplier(days_to_forcing)
            coiled_bonus = 0.0
            if (
                net_tier in (DeskTier.TIER_1_CORE_LONG, DeskTier.TIER_2_STARTER_LONG)
                and alpha_15d is not None
                and alpha_15d <= r.coiled_spring_max_alpha_pct
                and dar_z is not None
                and dar_z >= r.coiled_spring_min_dar_z
            ):
                coiled_bonus = r.coiled_spring_tiebreak_points

            desk_score = round(min(100.0, max(0.0, net_conviction * timing_mult + coiled_bonus - stale_pen)), 2)

            pre_cap_w = 0.0
            if net_tier in (DeskTier.TIER_1_CORE_LONG, DeskTier.TIER_2_STARTER_LONG):
                if (
                    primary.recommended_action == TradeAction.HIGH_CONVICTION_LONG
                    and desk_score >= r.tier1_min_desk_score
                    and "STALE_DATA" not in flags
                ):
                    net_tier = DeskTier.TIER_1_CORE_LONG
                    base_w = r.tier1_base_weight_pct
                else:
                    net_tier = DeskTier.TIER_2_STARTER_LONG
                    base_w = r.tier2_base_weight_pct

                pre_cap_w = min(base_w, r.max_single_name_weight_pct)
                if med_turn_cr is not None and med_turn_cr < r.min_median_turnover_cr:
                    pre_cap_w = min(pre_cap_w, r.low_liquidity_weight_cap_pct)
                    flags.append("LOW_LIQUIDITY_CAP")
                pre_cap_w = round(pre_cap_w, 2)

            supporting_ids = [s.signal_id for s in t_sigs if s.signal_id != primary.signal_id]
            assumptions, evidences, invalidations = self._collect_signal_context(
                relevant, cat_by_id, exp_by_id
            )

            plan = NettedTickerPlan(
                ticker=ticker,
                sector_index=sector_idx,
                hs6_themes=sorted(hs6_set),
                net_tier=net_tier,
                primary_signal_id=primary.signal_id,
                supporting_signal_ids=supporting_ids,
                catalyst_types=ctype_list,
                primary_forcing_date=forcing_dt,
                days_to_forcing=days_to_forcing,
                alpha_15d_pct=alpha_15d,
                dar_zscore=dar_z,
                raw_conviction_score=round(primary.conviction_score, 2),
                desk_priority_score=desk_score,
                pre_cap_weight_pct=pre_cap_w,
                final_weight_pct=pre_cap_w,
                median_20d_turnover_cr=med_turn_cr,
                realized_vol_20d_ann_pct=realized_vol,
                portfolio_flags=flags,
                market_assumptions_summary=assumptions,
                evidence_summaries=evidences,
                invalidation_conditions=invalidations,
            )

            if net_tier in (DeskTier.TIER_1_CORE_LONG, DeskTier.TIER_2_STARTER_LONG):
                long_book.append(plan)
            elif net_tier == DeskTier.TRAP_AVOID_OR_SHORT:
                trap_book.append(plan)
            elif net_tier == DeskTier.CROWDED_WATCHLIST:
                crowded_watchlist.append(plan)
            elif net_tier == DeskTier.CONFLICTED_VETO:
                conflict_vetoes.append(plan)
            elif net_tier == DeskTier.BLOCKED_VERIFICATION:
                blocked_verification.append(plan)
            else:
                no_action.append(plan)

        capped_longs, adjustments = self._apply_iterative_caps(long_book)
        capped_longs.sort(key=lambda p: (-p.desk_priority_score, p.ticker))
        trap_book.sort(
            key=lambda p: (
                -p.desk_priority_score,
                -(p.alpha_15d_pct if p.alpha_15d_pct is not None else -999.0),
                p.ticker,
            )
        )
        crowded_watchlist.sort(key=lambda p: (-p.desk_priority_score, p.ticker))
        conflict_vetoes.sort(key=lambda p: (-p.desk_priority_score, p.ticker))
        blocked_verification.sort(key=lambda p: p.ticker)
        no_action.sort(key=lambda p: p.ticker)

        total_long_w = round(sum(p.final_weight_pct for p in capped_longs), 2)

        return DeskExecutionBrief(
            generated_at_utc=ref_now,
            as_of_date=eff_as_of,
            total_signals_ingested=len(signals),
            unique_tickers=len(by_ticker),
            total_long_weight_pct=total_long_w,
            dataset_freshness=[freshness_map[k] for k in sorted(freshness_map.keys())],
            long_book=capped_longs,
            trap_book=trap_book,
            crowded_watchlist=crowded_watchlist,
            conflict_vetoes=conflict_vetoes,
            blocked_verification=blocked_verification,
            no_action=no_action,
            theme_cap_adjustments=adjustments,
        )
