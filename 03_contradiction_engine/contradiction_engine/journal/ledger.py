"""Atomic Trade Ledger management, brief auto-hydration, and Polars MTM evaluation."""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl

from contracts import (
    CATALOG_PATH,
    DESK_BRIEFS_DIR,
    TRADE_LEDGER_PATH,
    CatalystType,
    DataCatalog,
    read_model,
    read_model_list,
    write_model_list_atomic,
)
from contradiction_engine.desk_brief.models import DeskExecutionBrief, NettedTickerPlan
from contradiction_engine.journal.models import (
    ExitReason,
    JournalAttributionReport,
    JournalEntry,
    ShadowAttributionRow,
    SliceAttributionRow,
    TradeDirection,
    TradePerformanceSnapshot,
    TradeStatus,
)
from contradiction_engine.thresholds import DeskBriefRules, load_desk_brief_rules

logger = logging.getLogger(__name__)


def _find_plan_bucket(
    brief: DeskExecutionBrief,
    ticker: str,
) -> tuple[str | None, NettedTickerPlan | None]:
    norm = ticker.strip().upper()
    for bname, plans in (
        ("long_book", brief.long_book),
        ("trap_book", brief.trap_book),
        ("crowded_watchlist", brief.crowded_watchlist),
        ("conflict_vetoes", brief.conflict_vetoes),
        ("blocked_verification", brief.blocked_verification),
        ("no_action", brief.no_action),
    ):
        for plan in plans:
            if plan.ticker == norm:
                return bname, plan
    return None, None


class TradeLedgerManager:
    """Manages trade_ledger.json, brief hydration, Polars MTM evaluation, and attribution."""

    def __init__(
        self,
        ledger_path: Path | None = None,
        briefs_dir: Path | None = None,
        rules: DeskBriefRules | None = None,
    ) -> None:
        self.ledger_path = ledger_path or TRADE_LEDGER_PATH
        self.briefs_dir = briefs_dir or DESK_BRIEFS_DIR
        self.rules = rules or load_desk_brief_rules()

    def load_entries(self) -> list[JournalEntry]:
        """Load trade_ledger.json cleanly; returns [] if absent."""
        if not self.ledger_path.is_file():
            return []
        return read_model_list(self.ledger_path, JournalEntry)

    def save_entries(self, entries: list[JournalEntry]) -> None:
        """Persist journal entries atomically via sibling .tmp + os.replace."""
        write_model_list_atomic(self.ledger_path, entries, JournalEntry)

    def _load_brief(self, brief_path: Path | None = None) -> DeskExecutionBrief:
        target = brief_path or (self.briefs_dir / "latest_brief.json")
        if not target.is_file():
            raise FileNotFoundError(
                f"Desk Execution Brief JSON not found at {target}. Run 'python -m contradiction_engine brief' first."
            )
        return read_model(target, DeskExecutionBrief)

    def _load_market_frames(
        self,
        catalog_path: Path | None = None,
    ) -> tuple[pl.DataFrame | None, pl.DataFrame | None]:
        cat_path = catalog_path or CATALOG_PATH
        if not cat_path.is_file():
            return None, None
        catalog = read_model(cat_path, DataCatalog)
        store_dir = cat_path.parent

        bhav_df: pl.DataFrame | None = None
        idx_df: pl.DataFrame | None = None

        bhav_m = catalog.datasets.get("nse_bhavcopy_delivery")
        if bhav_m is not None:
            bp = store_dir / bhav_m.relative_path
            if bp.is_file():
                bhav_df = pl.read_parquet(bp)

        idx_m = catalog.datasets.get("nse_index_eod")
        if idx_m is not None:
            ip = store_dir / idx_m.relative_path
            if ip.is_file():
                idx_df = pl.read_parquet(ip)

        return bhav_df, idx_df

    def _latest_stock_close(
        self,
        bhav_df: pl.DataFrame | None,
        ticker: str,
        on_or_before: date,
    ) -> tuple[date | None, float | None]:
        if bhav_df is None or bhav_df.is_empty():
            return None, None
        sub = (
            bhav_df.filter(
                (pl.col("ticker").cast(pl.Utf8).str.to_uppercase() == ticker.strip().upper())
                & (pl.col("trade_date").cast(pl.Date) <= on_or_before)
                & pl.col("close_price").is_not_null()
            )
            .sort("trade_date")
            .tail(1)
        )
        if sub.is_empty():
            return None, None
        row = sub.row(0, named=True)
        return row["trade_date"], float(row["close_price"])

    def _latest_index_close(
        self,
        idx_df: pl.DataFrame | None,
        benchmark_index: str,
        on_or_before: date,
    ) -> float | None:
        if idx_df is None or idx_df.is_empty():
            return None
        norm_idx = benchmark_index.strip().upper()
        candidates = (norm_idx, "NIFTY 50") if norm_idx != "NIFTY 50" else ("NIFTY 50",)
        for idx_name in candidates:
            sub = (
                idx_df.filter(
                    (pl.col("index_name").cast(pl.Utf8).str.to_uppercase() == idx_name)
                    & (pl.col("trade_date").cast(pl.Date) <= on_or_before)
                    & pl.col("close_value").is_not_null()
                )
                .sort("trade_date")
                .tail(1)
            )
            if not sub.is_empty():
                return float(sub["close_value"][0])
        return None

    def _next_trade_id(
        self,
        existing: list[JournalEntry],
        ticker: str,
        entry_date: date,
        is_shadow: bool,
    ) -> str:
        prefix = "SHD" if is_shadow else "TRD"
        base = f"{prefix}_{ticker.strip().upper()}_{entry_date.strftime('%Y%m%d')}"
        used = {e.trade_id for e in existing}
        if base not in used:
            return base
        idx = 2
        while f"{base}_{idx:02d}" in used:
            idx += 1
        return f"{base}_{idx:02d}"

    def log_trade(
        self,
        ticker: str,
        actual_entry_price: float,
        actual_entry_date: date | None = None,
        actual_weight_pct: float | None = None,
        is_shadow: bool = False,
        notes: str | None = None,
        brief_path: Path | None = None,
        catalog_path: Path | None = None,
        force_manual: bool = False,
    ) -> JournalEntry:
        """Auto-hydrate signal context from latest_brief.json and append a human-executed entry."""
        norm_ticker = ticker.strip().upper()
        brief = self._load_brief(brief_path)
        bucket, plan = _find_plan_bucket(brief, norm_ticker)

        if not is_shadow:
            if bucket != "long_book":
                if not force_manual:
                    loc = f"in '{bucket}'" if bucket else "not present in any brief bucket"
                    raise ValueError(
                        f"Ticker '{norm_ticker}' is {loc} (must be in 'long_book' unless --force-manual is passed)."
                    )
            direction = TradeDirection.LONG
            weight_pct = (
                float(actual_weight_pct)
                if actual_weight_pct is not None
                else (plan.final_weight_pct if plan is not None else 0.0)
            )
        else:
            if bucket == "trap_book":
                direction = TradeDirection.SHADOW_AVOID_TRAP
            elif bucket == "crowded_watchlist":
                direction = TradeDirection.SHADOW_CROWDED_AVOID
            else:
                if not force_manual:
                    loc = f"in '{bucket}'" if bucket else "not present in brief"
                    raise ValueError(
                        f"Shadow entry requires '{norm_ticker}' in 'trap_book' or 'crowded_watchlist' (currently {loc})."
                    )
                direction = TradeDirection.SHADOW_AVOID_TRAP
            weight_pct = 0.0

        eff_date = actual_entry_date or brief.as_of_date
        bhav_df, _ = self._load_market_frames(catalog_path)
        _, ref_px = self._latest_stock_close(bhav_df, norm_ticker, brief.as_of_date)

        existing = self.load_entries()
        trade_id = self._next_trade_id(existing, norm_ticker, eff_date, is_shadow=is_shadow)

        entry = JournalEntry(
            trade_id=trade_id,
            ticker=norm_ticker,
            direction=direction,
            is_shadow=is_shadow,
            primary_signal_id=plan.primary_signal_id if plan is not None else f"MANUAL-{norm_ticker}",
            catalyst_types=plan.catalyst_types if plan is not None else [],
            entry_brief_date=brief.as_of_date,
            primary_forcing_date=plan.primary_forcing_date if plan is not None else None,
            entry_desk_score=plan.desk_priority_score if plan is not None else 0.0,
            entry_tier=plan.net_tier.value if plan is not None else "MANUAL_OVERRIDE",
            suggested_weight_pct=plan.final_weight_pct if plan is not None else 0.0,
            benchmark_index=plan.sector_index if plan is not None else "NIFTY 50",
            reference_price_on_brief=ref_px,
            invalidation_conditions=plan.invalidation_conditions if plan is not None else [],
            status=TradeStatus.OPEN,
            actual_entry_date=eff_date,
            actual_entry_price=float(actual_entry_price),
            actual_weight_pct=round(weight_pct, 4),
            execution_notes=notes,
        )
        existing.append(entry)
        self.save_entries(existing)
        return entry

    def snapshot_traps_from_brief(
        self,
        as_of_date: date | None = None,
        brief_path: Path | None = None,
        catalog_path: Path | None = None,
    ) -> list[JournalEntry]:
        """Idempotently create 0%-weight shadow entries for trap_book & crowded_watchlist items."""
        brief = self._load_brief(brief_path)
        bhav_df, _ = self._load_market_frames(catalog_path)
        existing = self.load_entries()
        existing_keys = {(e.ticker, e.primary_signal_id) for e in existing}
        eff_date = as_of_date or brief.as_of_date

        created: list[JournalEntry] = []
        targets: list[tuple[TradeDirection, NettedTickerPlan]] = [
            (TradeDirection.SHADOW_AVOID_TRAP, p) for p in brief.trap_book
        ] + [
            (TradeDirection.SHADOW_CROWDED_AVOID, p) for p in brief.crowded_watchlist
        ]

        for direction, plan in targets:
            key = (plan.ticker, plan.primary_signal_id)
            if key in existing_keys:
                continue
            _, ref_px = self._latest_stock_close(bhav_df, plan.ticker, brief.as_of_date)
            if ref_px is None or ref_px <= 0.0:
                logger.warning(
                    "Skipping shadow snapshot for %s (%s): no Bhavcopy close on <= %s.",
                    plan.ticker,
                    plan.primary_signal_id,
                    brief.as_of_date,
                )
                continue

            trade_id = self._next_trade_id(existing, plan.ticker, eff_date, is_shadow=True)
            entry = JournalEntry(
                trade_id=trade_id,
                ticker=plan.ticker,
                direction=direction,
                is_shadow=True,
                primary_signal_id=plan.primary_signal_id,
                catalyst_types=plan.catalyst_types,
                entry_brief_date=brief.as_of_date,
                primary_forcing_date=plan.primary_forcing_date,
                entry_desk_score=plan.desk_priority_score,
                entry_tier=plan.net_tier.value,
                suggested_weight_pct=0.0,
                benchmark_index=plan.sector_index,
                reference_price_on_brief=ref_px,
                invalidation_conditions=plan.invalidation_conditions,
                status=TradeStatus.OPEN,
                actual_entry_date=eff_date,
                actual_entry_price=ref_px,
                actual_weight_pct=0.0,
                execution_notes=f"Auto-shadowed from {brief.as_of_date.isoformat()} brief.",
            )
            existing.append(entry)
            existing_keys.add(key)
            created.append(entry)

        if created:
            self.save_entries(existing)
        return created

    def close_trade(
        self,
        identifier: str,
        actual_exit_price: float,
        exit_reason: ExitReason | str,
        actual_exit_date: date | None = None,
        notes: str | None = None,
    ) -> JournalEntry:
        """Close an OPEN journal entry matched by exact trade_id or unique OPEN ticker."""
        entries = self.load_entries()
        ident = identifier.strip().upper()
        reason_enum = exit_reason if isinstance(exit_reason, ExitReason) else ExitReason(exit_reason.strip().upper())

        target_idx: int | None = None
        for idx, e in enumerate(entries):
            if e.trade_id.upper() == ident:
                target_idx = idx
                break

        if target_idx is None:
            open_matches = [
                idx for idx, e in enumerate(entries) if e.ticker == ident and e.status == TradeStatus.OPEN
            ]
            if not open_matches:
                raise KeyError(f"No OPEN journal entry found matching '{identifier}'.")
            if len(open_matches) > 1:
                ids = ", ".join(entries[i].trade_id for i in open_matches)
                raise ValueError(
                    f"Multiple OPEN entries for ticker '{ident}' ({ids}); pass exact trade_id instead."
                )
            target_idx = open_matches[0]

        orig = entries[target_idx]
        if orig.status != TradeStatus.OPEN:
            raise ValueError(f"Trade '{orig.trade_id}' is already {orig.status.value}.")

        eff_exit_dt = actual_exit_date or date.today()
        merged_notes = orig.execution_notes
        if notes:
            merged_notes = f"{orig.execution_notes} | Exit: {notes}" if orig.execution_notes else notes

        closed = orig.model_copy(
            update={
                "status": TradeStatus.CLOSED,
                "actual_exit_date": eff_exit_dt,
                "actual_exit_price": float(actual_exit_price),
                "exit_reason": reason_enum,
                "execution_notes": merged_notes,
            }
        )
        entries[target_idx] = closed
        self.save_entries(entries)
        return closed

    def evaluate_entries(
        self,
        as_of_date: date | None = None,
        current_brief: DeskExecutionBrief | None = None,
        catalog_path: Path | None = None,
    ) -> list[TradePerformanceSnapshot]:
        """Compute Polars MTM slippage, excess alpha, MFE/MAE, and open-trade watchdog alerts."""
        entries = self.load_entries()
        if not entries:
            return []

        eff_as_of = as_of_date or date.today()
        bhav_df, idx_df = self._load_market_frames(catalog_path)

        trap_or_veto_tickers: set[str] = set()
        long_tickers: set[str] = set()
        if current_brief is not None:
            trap_or_veto_tickers = {p.ticker for p in current_brief.trap_book} | {
                p.ticker for p in current_brief.conflict_vetoes
            }
            long_tickers = {p.ticker for p in current_brief.long_book}

        snapshots: list[TradePerformanceSnapshot] = []
        for entry in entries:
            if entry.status == TradeStatus.CLOSED and entry.actual_exit_date is not None and entry.actual_exit_price is not None:
                mark_dt = entry.actual_exit_date
                mark_px: float | None = float(entry.actual_exit_price)
            else:
                eval_cap_dt = (
                    min(eff_as_of, entry.actual_entry_date + timedelta(days=self.rules.shadow_trap_eval_horizon_days))
                    if entry.is_shadow
                    else eff_as_of
                )
                bar_dt, bar_px = self._latest_stock_close(bhav_df, entry.ticker, eval_cap_dt)
                mark_dt = bar_dt or eval_cap_dt
                mark_px = bar_px

            holding_days = max(0, (mark_dt - entry.actual_entry_date).days)
            slippage_pct = (
                round(((entry.actual_entry_price / entry.reference_price_on_brief) - 1.0) * 100.0, 4)
                if entry.reference_price_on_brief is not None and entry.reference_price_on_brief > 0.0
                else None
            )

            raw_ret_pct: float | None = None
            bench_ret_pct: float | None = None
            excess_alpha_pct: float | None = None
            avoided_dd_pct: float | None = None
            mfe_pct: float | None = None
            mae_pct: float | None = None

            if mark_px is not None:
                raw_ret_pct = round(((mark_px / entry.actual_entry_price) - 1.0) * 100.0, 4)
                idx_start = self._latest_index_close(idx_df, entry.benchmark_index, entry.actual_entry_date)
                idx_end = self._latest_index_close(idx_df, entry.benchmark_index, mark_dt)
                if idx_start is not None and idx_start > 0.0 and idx_end is not None:
                    bench_ret_pct = round(((idx_end / idx_start) - 1.0) * 100.0, 4)
                    excess_alpha_pct = round(raw_ret_pct - bench_ret_pct, 4)
                    if entry.is_shadow:
                        avoided_dd_pct = round(-excess_alpha_pct, 4)

                if bhav_df is not None and not bhav_df.is_empty():
                    path_bars = bhav_df.filter(
                        (pl.col("ticker").cast(pl.Utf8).str.to_uppercase() == entry.ticker)
                        & (pl.col("trade_date").cast(pl.Date) > entry.actual_entry_date)
                        & (pl.col("trade_date").cast(pl.Date) <= mark_dt)
                        & pl.col("close_price").is_not_null()
                    )
                    closes = [float(c) for c in path_bars["close_price"].to_list()] if not path_bars.is_empty() else []
                    if entry.status == TradeStatus.CLOSED and entry.actual_exit_price is not None:
                        closes.append(float(entry.actual_exit_price))
                    if closes:
                        mfe_pct = round(((max(closes) / entry.actual_entry_price) - 1.0) * 100.0, 4)
                        mae_pct = round(((min(closes) / entry.actual_entry_price) - 1.0) * 100.0, 4)

            days_past_forcing = (
                (eff_as_of - entry.primary_forcing_date).days
                if entry.primary_forcing_date is not None
                else None
            )

            alerts: list[str] = []
            if entry.status == TradeStatus.OPEN and not entry.is_shadow:
                if (
                    days_past_forcing is not None
                    and days_past_forcing > self.rules.post_forcing_time_stop_days
                ):
                    alerts.append("TIME_STOP_BREACH")
                if current_brief is not None:
                    if entry.ticker in trap_or_veto_tickers:
                        alerts.append("TRAP_VETO_CONFLICT")
                    elif entry.ticker not in long_tickers:
                        alerts.append("DROPPED_FROM_LONG_BOOK")

            snapshots.append(
                TradePerformanceSnapshot(
                    trade_id=entry.trade_id,
                    ticker=entry.ticker,
                    direction=entry.direction,
                    is_shadow=entry.is_shadow,
                    status=entry.status,
                    catalyst_types=entry.catalyst_types,
                    as_of_date=eff_as_of,
                    holding_days=holding_days,
                    entry_price=entry.actual_entry_price,
                    mark_or_exit_price=mark_px,
                    entry_slippage_pct=slippage_pct,
                    raw_return_pct=raw_ret_pct,
                    benchmark_return_pct=bench_ret_pct,
                    excess_alpha_pct=excess_alpha_pct,
                    avoided_drawdown_alpha_pct=avoided_dd_pct,
                    mfe_pct=mfe_pct,
                    mae_pct=mae_pct,
                    days_past_forcing=days_past_forcing,
                    active_alerts=alerts,
                )
            )

        return snapshots

    def _agg_live_row(
        self,
        label: str,
        pairs: list[tuple[JournalEntry, TradePerformanceSnapshot]],
    ) -> SliceAttributionRow:
        closed_pairs = [(e, s) for e, s in pairs if e.status == TradeStatus.CLOSED]
        eval_alphas = [s.excess_alpha_pct for _, s in closed_pairs if s.excess_alpha_pct is not None]
        hit_rate = (
            round((sum(1 for a in eval_alphas if a > 0.0) / len(eval_alphas)) * 100.0, 2)
            if eval_alphas
            else None
        )
        avg_alpha = round(sum(eval_alphas) / len(eval_alphas), 4) if eval_alphas else None

        slips = [s.entry_slippage_pct for _, s in pairs if s.entry_slippage_pct is not None]
        avg_slip = round(sum(slips) / len(slips), 4) if slips else None

        maes = [s.mae_pct for _, s in pairs if s.mae_pct is not None]
        avg_mae = round(sum(maes) / len(maes), 4) if maes else None

        kill_exits = sum(1 for e, _ in closed_pairs if e.exit_reason == ExitReason.INVALIDATION_TRIGGERED)
        time_exits = sum(1 for e, _ in closed_pairs if e.exit_reason == ExitReason.TIME_STOP)

        return SliceAttributionRow(
            catalyst_type=label,
            total_trades=len(pairs),
            closed_trades=len(closed_pairs),
            hit_rate_pct=hit_rate,
            avg_excess_alpha_pct=avg_alpha,
            avg_entry_slippage_pct=avg_slip,
            avg_mae_pct=avg_mae,
            kill_switch_exits=kill_exits,
            time_stop_exits=time_exits,
        )

    def _agg_shadow_row(
        self,
        label: str,
        pairs: list[tuple[JournalEntry, TradePerformanceSnapshot]],
        as_of_date: date,
    ) -> ShadowAttributionRow:
        matured = [
            s.avoided_drawdown_alpha_pct
            for e, s in pairs
            if s.avoided_drawdown_alpha_pct is not None
            and (
                e.status == TradeStatus.CLOSED
                or (as_of_date - e.actual_entry_date).days >= self.rules.shadow_trap_eval_horizon_days
                or s.holding_days >= 1
            )
        ]
        acc = (
            round((sum(1 for a in matured if a > 0.0) / len(matured)) * 100.0, 2)
            if matured
            else None
        )
        avg_avoid = round(sum(matured) / len(matured), 4) if matured else None
        return ShadowAttributionRow(
            catalyst_type=label,
            shadow_calls=len(pairs),
            evaluated_calls=len(matured),
            trap_accuracy_pct=acc,
            avg_avoided_drawdown_alpha_pct=avg_avoid,
        )

    def build_attribution_report(
        self,
        as_of_date: date | None = None,
        current_brief: DeskExecutionBrief | None = None,
        catalog_path: Path | None = None,
        now_utc: datetime | None = None,
    ) -> JournalAttributionReport:
        """Build 5-slice attribution strictly separating live longs from shadow trap/crowded calls."""
        eff_as_of = as_of_date or date.today()
        entries = self.load_entries()
        snapshots = self.evaluate_entries(
            as_of_date=eff_as_of,
            current_brief=current_brief,
            catalog_path=catalog_path,
        )
        snap_by_id = {s.trade_id: s for s in snapshots}

        live_pairs = [
            (e, snap_by_id[e.trade_id])
            for e in entries
            if (not e.is_shadow) and e.status != TradeStatus.CANCELLED
        ]
        shadow_pairs = [
            (e, snap_by_id[e.trade_id])
            for e in entries
            if e.is_shadow and e.status != TradeStatus.CANCELLED
        ]

        live_rows: list[SliceAttributionRow] = []
        shadow_rows: list[ShadowAttributionRow] = []
        for ct in CatalystType:
            ct_live = [(e, s) for e, s in live_pairs if ct in e.catalyst_types]
            if ct_live:
                live_rows.append(self._agg_live_row(ct.value, ct_live))
            ct_shad = [(e, s) for e, s in shadow_pairs if ct in e.catalyst_types]
            if ct_shad:
                shadow_rows.append(self._agg_shadow_row(ct.value, ct_shad, eff_as_of))

        live_rows.append(self._agg_live_row("ALL_SLICES", live_pairs))
        shadow_rows.append(self._agg_shadow_row("ALL_SLICES", shadow_pairs, eff_as_of))

        open_snaps = [s for e, s in live_pairs if e.status == TradeStatus.OPEN]
        open_cnt = len(open_snaps)
        closed_cnt = sum(1 for e, _ in live_pairs if e.status == TradeStatus.CLOSED)

        return JournalAttributionReport(
            generated_at_utc=now_utc or datetime.now(timezone.utc),
            as_of_date=eff_as_of,
            open_live_count=open_cnt,
            closed_live_count=closed_cnt,
            shadow_count=len(shadow_pairs),
            live_by_slice=live_rows,
            shadow_by_slice=shadow_rows,
            open_snapshots=open_snaps,
        )
