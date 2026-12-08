"""Markdown and JSON exporter for the Unified Pillar 3 Desk Execution Brief."""

from __future__ import annotations

import os
from pathlib import Path

from rich.console import Console
from rich.table import Table

from contracts import CATALOG_PATH, DESK_BRIEFS_DIR, TRADE_LEDGER_PATH, read_model, write_model_atomic
from contradiction_engine.desk_brief.diff import (
    BriefDiffReport,
    compute_brief_diff,
    find_prior_brief_json,
)
from contradiction_engine.desk_brief.models import (
    DeskExecutionBrief,
    DeskTier,
    NettedTickerPlan,
)
from contradiction_engine.journal.ledger import TradeLedgerManager
from contradiction_engine.journal.models import TradePerformanceSnapshot
from contradiction_engine.thresholds import DeskBriefRules, load_desk_brief_rules


def _write_text_atomic(path: Path, content: str) -> None:
    """Write text atomically via a sibling .tmp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


def _escape_md(text: str) -> str:
    """Escape pipe characters and collapse newlines for Markdown table cells."""
    return text.replace("|", "\\|").replace("\r\n", " ").replace("\n", " ").strip()


def _format_forcing_date(plan: NettedTickerPlan) -> str:
    if plan.primary_forcing_date is None:
        return "N/A"
    if plan.days_to_forcing is None:
        return plan.primary_forcing_date.isoformat()
    sign = "+" if plan.days_to_forcing >= 0 else ""
    return f"{plan.primary_forcing_date.isoformat()} (T{sign}{plan.days_to_forcing}d)"


def _format_opt_pct(val: float | None, signed: bool = True) -> str:
    if val is None:
        return "N/A"
    return f"{val:+.2f}%" if signed else f"{val:.2f}%"


def _format_opt_float(val: float | None, signed: bool = False) -> str:
    if val is None:
        return "N/A"
    return f"{val:+.2f}" if signed else f"{val:.2f}"


def _format_turnover(val: float | None) -> str:
    if val is None:
        return "UNAVAILABLE"
    return f"{val:.2f}"


def _format_catalysts(plan: NettedTickerPlan) -> str:
    if not plan.catalyst_types:
        return "-"
    return ", ".join(c.value for c in plan.catalyst_types)


def _format_flags(flags: list[str]) -> str:
    return ", ".join(flags) if flags else "-"


def _render_trade_card_lines(plan: NettedTickerPlan) -> list[str]:
    lines: list[str] = []
    tier_label = plan.net_tier.value
    lines.append(
        f"### [{tier_label}] {plan.ticker} — S_desk {plan.desk_priority_score:.1f} "
        f"| Weight {plan.final_weight_pct:.2f}%"
    )
    lines.append("")
    hs6_display = ", ".join(plan.hs6_themes) if plan.hs6_themes else "None"
    lines.append(f"- **Sector Index:** {plan.sector_index} | **HS6 Themes:** {hs6_display}")
    lines.append(f"- **Catalysts:** {_format_catalysts(plan)} | **Forcing Date:** {_format_forcing_date(plan)}")
    lines.append(
        f"- **Positioning & Liquidity:** Alpha 15d: `{_format_opt_pct(plan.alpha_15d_pct)}` | "
        f"DAR_Z: `{_format_opt_float(plan.dar_zscore, signed=True)}` | "
        f"20d Median Turnover: `{_format_turnover(plan.median_20d_turnover_cr)} Cr` | "
        f"20d Realized Vol (Ann.): `{_format_opt_pct(plan.realized_vol_20d_ann_pct, signed=False)}`"
    )
    lines.append(f"- **Portfolio Flags:** {_format_flags(plan.portfolio_flags)}")
    lines.append(f"- **Primary Signal:** `{plan.primary_signal_id}`")
    if plan.supporting_signal_ids:
        lines.append(f"- **Supporting Signals:** {', '.join(f'`{s}`' for s in plan.supporting_signal_ids)}")
    lines.append("- **Market Assumption:**")
    for item in (plan.market_assumptions_summary or ["No verified market assumptions recorded."]):
        lines.append(f"  - {item}")
    lines.append("- **Physical Contradiction Evidence:**")
    for item in (plan.evidence_summaries or ["No empirical evidence summary attached."]):
        lines.append(f"  - {item}")
    lines.append("- **Kill Switch / Invalidation:**")
    for item in (plan.invalidation_conditions or ["Review primary signal invalidation rules."]):
        lines.append(f"  - {item}")
    lines.append("")
    return lines


def _format_alert_badge(flags: list[str]) -> str:
    if "TRAP_VETO_CONFLICT" in flags:
        return "[OPEN POSITION VETO ALERT]"
    if "TIME_STOP_BREACH" in flags:
        return "[OPEN POSITION TIME-STOP]"
    return "[OPEN POSITION DROPPED]"


def _render_open_journal_alerts_md(open_alerts: list[TradePerformanceSnapshot]) -> list[str]:
    if not open_alerts:
        return []
    lines: list[str] = ["> [!WARNING] Open Journal Position Alerts"]
    for snap in open_alerts:
        badge = _format_alert_badge(snap.active_alerts)
        flags_str = ", ".join(snap.active_alerts)
        forcing_str = (
            f", +{snap.days_past_forcing}d past forcing"
            if snap.days_past_forcing is not None
            else ""
        )
        ret_str = (
            f", ret {snap.raw_return_pct:+.2f}%"
            if snap.raw_return_pct is not None
            else ""
        )
        lines.append(
            f"> - `{badge}` **{snap.ticker}** (`{snap.trade_id}`, {flags_str}{forcing_str}{ret_str}) — "
            f"close via `python -m contradiction_engine journal close {snap.trade_id} --price <PX> --reason <REASON>`"
        )
    lines.append("")
    return lines


def _render_brief_diff_md(
    diff_report: BriefDiffReport | None,
    weight_delta_threshold: float,
) -> list[str]:
    if diff_report is None or diff_report.prior_brief_date is None:
        return [
            "## Brief-over-Brief Changes",
            "",
            "_Baseline brief — no prior dated brief found for comparison._",
            "",
        ]

    lines: list[str] = [
        f"## Brief-over-Brief Changes — Changes Since {diff_report.prior_brief_date.isoformat()}",
        "",
    ]
    if not diff_report.items:
        lines.append(
            f"_No material brief-over-brief ticker transitions (>= {weight_delta_threshold:.1f}% weight delta or tier/bucket shift)._"
        )
        lines.append("")
        return lines

    lines.extend(
        [
            "| Category | Ticker | Tier / Weight Transition | Score Delta | Summary |",
            "| --- | --- | --- | ---: | --- |",
        ]
    )
    for item in diff_report.items:
        prior_w = f"{item.prior_weight_pct:.2f}%" if item.prior_weight_pct is not None else "—"
        curr_w = f"{item.current_weight_pct:.2f}%" if item.current_weight_pct is not None else "—"
        transition = f"{item.prior_tier or '—'} ({prior_w}) -> {item.current_tier or '—'} ({curr_w})"
        score_str = f"{item.desk_score_delta:+.1f}" if item.desk_score_delta is not None else "—"
        lines.append(
            f"| `{item.category.value}` | **{item.ticker}** | {_escape_md(transition)} | "
            f"{score_str} | {_escape_md(item.summary)} |"
        )
    lines.append("")
    return lines


def render_desk_brief_markdown(
    brief: DeskExecutionBrief,
    rules: DeskBriefRules | None = None,
    diff_report: BriefDiffReport | None = None,
    open_alerts: list[TradePerformanceSnapshot] | None = None,
) -> str:
    """Render the full Desk Execution Brief Markdown (including alerts & brief-over-brief diff)."""
    active_rules = rules or load_desk_brief_rules()
    lines: list[str] = []

    lines.append(f"# Unified Desk Execution Brief — {brief.as_of_date.isoformat()}")
    lines.append("")

    # Section 1: Executive Desk Header & Data Freshness Audit
    lines.append("## 1. Executive Desk Header & Data Freshness Audit")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| As-of Date | `{brief.as_of_date.isoformat()}` |")
    lines.append(f"| Generated At (UTC) | `{brief.generated_at_utc.isoformat()}` |")
    lines.append(f"| Signals Ingested | {brief.total_signals_ingested} |")
    lines.append(f"| Unique Tickers | {brief.unique_tickers} |")
    lines.append(f"| Actionable Long Book Names | {len(brief.long_book)} |")
    lines.append(f"| Total Long Exposure | **{brief.total_long_weight_pct:.2f}%** (Cap {active_rules.max_total_long_exposure_pct:.0f}%) |")
    lines.append(f"| High-Conviction Traps | {len(brief.trap_book)} |")
    lines.append(f"| Crowded Watchlist | {len(brief.crowded_watchlist)} |")
    lines.append(f"| Conflict Vetoes | {len(brief.conflict_vetoes)} |")
    lines.append(f"| Blocked Verification | {len(brief.blocked_verification)} |")
    lines.append(f"| No Action | {len(brief.no_action)} |")
    lines.append("")

    lines.append("### Pillar 4 Dataset Freshness Audit")
    lines.append("")
    if brief.dataset_freshness:
        lines.append("| Dataset ID | Status | Last Updated (UTC) | TTL (Hours) |")
        lines.append("| --- | --- | --- | --- |")
        for ds in brief.dataset_freshness:
            updated_str = ds.last_updated_utc.isoformat() if ds.last_updated_utc else "N/A"
            ttl_str = str(ds.freshness_ttl_hours) if ds.freshness_ttl_hours is not None else "N/A"
            lines.append(f"| `{ds.dataset_id}` | `{ds.status_label}` | `{updated_str}` | {ttl_str} |")
    else:
        lines.append("_No Pillar 4 datasets audited._")
    lines.append("")

    if open_alerts:
        lines.extend(_render_open_journal_alerts_md(open_alerts))

    lines.extend(_render_brief_diff_md(diff_report, active_rules.diff_material_weight_delta_pct))

    # Section 2: Actionable Long Book
    lines.append("## 2. Actionable Long Book")
    lines.append("")
    if brief.long_book:
        lines.append(
            "| Rank | Ticker | Catalysts | Forcing Date (T-Days) | Alpha 15d | DAR_Z | S_desk | Tier | Weight % | 20d Turnover (Cr) | Flags |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for idx, plan in enumerate(brief.long_book, start=1):
            lines.append(
                "| {rank} | {ticker} | {cats} | {forcing} | {alpha} | {dar} | {s_desk:.1f} | {tier} | {weight:.2f}% | {turn} | {flags} |".format(
                    rank=idx,
                    ticker=plan.ticker,
                    cats=_escape_md(_format_catalysts(plan)),
                    forcing=_escape_md(_format_forcing_date(plan)),
                    alpha=_format_opt_pct(plan.alpha_15d_pct),
                    dar=_format_opt_float(plan.dar_zscore, signed=True),
                    s_desk=plan.desk_priority_score,
                    tier=plan.net_tier.value,
                    weight=plan.final_weight_pct,
                    turn=_format_turnover(plan.median_20d_turnover_cr),
                    flags=_escape_md(_format_flags(plan.portfolio_flags)),
                )
            )
    else:
        lines.append("_No actionable long positions cleared portfolio gates._")
    lines.append("")

    # Section 3: High-Conviction Traps & Crowded Watchlist
    lines.append("## 3. High-Conviction Traps & Crowded Watchlist")
    lines.append("")
    lines.append("### Sub-table A: Fundamental Traps (TRAP_AVOID_OR_SHORT)")
    lines.append("")
    if brief.trap_book:
        lines.append(
            "| Rank | Ticker | Catalysts | Forcing Date (T-Days) | Alpha 15d | DAR_Z | S_desk | Primary Signal | Flags |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for idx, plan in enumerate(brief.trap_book, start=1):
            lines.append(
                "| {rank} | {ticker} | {cats} | {forcing} | {alpha} | {dar} | {s_desk:.1f} | `{sig}` | {flags} |".format(
                    rank=idx,
                    ticker=plan.ticker,
                    cats=_escape_md(_format_catalysts(plan)),
                    forcing=_escape_md(_format_forcing_date(plan)),
                    alpha=_format_opt_pct(plan.alpha_15d_pct),
                    dar=_format_opt_float(plan.dar_zscore, signed=True),
                    s_desk=plan.desk_priority_score,
                    sig=plan.primary_signal_id,
                    flags=_escape_md(_format_flags(plan.portfolio_flags)),
                )
            )
    else:
        lines.append("_No active fundamental traps detected._")
    lines.append("")

    lines.append("### Sub-table B: Crowded Chases (CROWDED_WATCHLIST)")
    lines.append("")
    lines.append(
        f"Pullback watch rule: re-evaluate for long entry if 15d relative alpha cools below `+{active_rules.pullback_watch_alpha_pct:.1f}%`."
    )
    lines.append("")
    if brief.crowded_watchlist:
        lines.append(
            "| Rank | Ticker | Catalysts | Alpha 15d | Pullback Watch | S_desk | 20d Turnover (Cr) | Flags |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for idx, plan in enumerate(brief.crowded_watchlist, start=1):
            watch_target = f"Alpha <= +{active_rules.pullback_watch_alpha_pct:.1f}%"
            lines.append(
                "| {rank} | {ticker} | {cats} | {alpha} | {watch} | {s_desk:.1f} | {turn} | {flags} |".format(
                    rank=idx,
                    ticker=plan.ticker,
                    cats=_escape_md(_format_catalysts(plan)),
                    alpha=_format_opt_pct(plan.alpha_15d_pct),
                    watch=watch_target,
                    s_desk=plan.desk_priority_score,
                    turn=_format_turnover(plan.median_20d_turnover_cr),
                    flags=_escape_md(_format_flags(plan.portfolio_flags)),
                )
            )
    else:
        lines.append("_No crowded chases currently on watchlist._")
    lines.append("")

    # Section 4: Conflict Vetoes & Theme Concentration Alerts
    lines.append("## 4. Conflict Vetoes & Theme Concentration Alerts")
    lines.append("")
    lines.append("### Conflict Vetoes (CONFLICTED_VETO)")
    lines.append("")
    if brief.conflict_vetoes:
        lines.append("| Ticker | Catalysts | S_desk | Primary Signal | Flags | Evidence Summary |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for plan in brief.conflict_vetoes:
            ev_summary = "; ".join(plan.evidence_summaries[:2]) if plan.evidence_summaries else "-"
            lines.append(
                "| {ticker} | {cats} | {s_desk:.1f} | `{sig}` | {flags} | {ev} |".format(
                    ticker=plan.ticker,
                    cats=_escape_md(_format_catalysts(plan)),
                    s_desk=plan.desk_priority_score,
                    sig=plan.primary_signal_id,
                    flags=_escape_md(_format_flags(plan.portfolio_flags)),
                    ev=_escape_md(ev_summary),
                )
            )
    else:
        lines.append("_No conflicting multi-catalyst vetoes._")
    lines.append("")

    lines.append("### Theme & Exposure Concentration Alerts")
    lines.append("")
    if brief.theme_cap_adjustments:
        lines.append("| Cap Type | Group Key | Tickers Affected | Raw Weight % | Capped Weight % | Scale Factor |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for adj in brief.theme_cap_adjustments:
            lines.append(
                "| {cap_type} | {group} | {tickers} | {raw:.2f}% | {capped:.2f}% | {scale:.4f} |".format(
                    cap_type=adj.cap_type,
                    group=_escape_md(adj.group_key),
                    tickers=", ".join(adj.tickers_affected),
                    raw=adj.raw_weight_sum_pct,
                    capped=adj.capped_weight_sum_pct,
                    scale=adj.scale_factor,
                )
            )
    else:
        lines.append("_All sector, HS6 theme, and gross exposure caps satisfied without scaling._")
    lines.append("")

    # Section 5: Structured Trade Cards
    lines.append("## 5. Structured Trade Cards")
    lines.append("")
    card_targets = list(brief.long_book) + list(brief.trap_book[:10])
    if card_targets:
        for plan in card_targets:
            lines.extend(_render_trade_card_lines(plan))
    else:
        lines.append("_No Tier 1/2 Longs or Fundamental Traps to display._")
        lines.append("")

    # Section 6: Blocked Queue — Pillar 2 Verification Actions
    lines.append("## 6. Blocked Queue — Pillar 2 Verification Actions")
    lines.append("")
    overhang_plans = [
        p
        for p in (
            list(brief.long_book)
            + list(brief.trap_book)
            + list(brief.crowded_watchlist)
            + list(brief.conflict_vetoes)
            + list(brief.no_action)
        )
        if "PARTIAL_UNVERIFIED_OVERHANG" in p.portfolio_flags
    ]
    blocked_and_overhang = list(brief.blocked_verification) + overhang_plans

    if blocked_and_overhang:
        lines.append("| Ticker | Queue Status | Catalysts | Flags | Pillar 2 Review Command |")
        lines.append("| --- | --- | --- | --- | --- |")
        seen_tickers: set[str] = set()
        for plan in blocked_and_overhang:
            symbol = plan.ticker
            if symbol in seen_tickers:
                continue
            seen_tickers.add(symbol)
            status_str = (
                DeskTier.BLOCKED_VERIFICATION.value
                if plan.net_tier == DeskTier.BLOCKED_VERIFICATION
                else f"{plan.net_tier.value} (Unverified Overhang)"
            )
            cmd = f"python -m market_expectations review --ticker {symbol}"
            lines.append(
                f"| {symbol} | {status_str} | {_escape_md(_format_catalysts(plan))} | "
                f"{_escape_md(_format_flags(plan.portfolio_flags))} | `{cmd}` |"
            )
    else:
        lines.append("_No blocked or unverified Pillar 2 expectation items._")
    lines.append("")

    return "\n".join(lines)


def render_desk_brief_console(
    brief: DeskExecutionBrief,
    console: Console | None = None,
) -> None:
    """Print a compact Rich summary of the Desk Execution Brief to stdout."""
    out = console or Console(highlight=False)
    out.print(
        f"[bold]Desk Execution Brief ({brief.as_of_date.isoformat()})[/bold] — "
        f"Signals: {brief.total_signals_ingested}, Tickers: {brief.unique_tickers}, "
        f"Longs: {len(brief.long_book)} ({brief.total_long_weight_pct:.2f}%), "
        f"Traps: {len(brief.trap_book)}, Crowded: {len(brief.crowded_watchlist)}, "
        f"Vetoes: {len(brief.conflict_vetoes)}, Blocked: {len(brief.blocked_verification)}"
    )

    if brief.long_book:
        table = Table(title="Actionable Long Book")
        table.add_column("Rank", justify="right")
        table.add_column("Ticker")
        table.add_column("Tier")
        table.add_column("S_desk", justify="right")
        table.add_column("Weight %", justify="right")
        table.add_column("Flags")
        for idx, plan in enumerate(brief.long_book, start=1):
            table.add_row(
                str(idx),
                plan.ticker,
                plan.net_tier.value,
                f"{plan.desk_priority_score:.1f}",
                f"{plan.final_weight_pct:.2f}%",
                _format_flags(plan.portfolio_flags),
            )
        out.print(table)


def export_desk_brief(
    brief: DeskExecutionBrief,
    output_dir: Path | None = None,
    console: Console | None = None,
    rules: DeskBriefRules | None = None,
    prior_brief: DeskExecutionBrief | None = None,
    ledger_path: Path | None = None,
    catalog_path: Path | None = None,
) -> tuple[Path, Path, Path]:
    """Write dated Markdown/JSON, latest_brief.md, and latest_brief.json atomically and print summary."""
    active_rules = rules or load_desk_brief_rules()
    target_dir = output_dir or DESK_BRIEFS_DIR
    date_slug = brief.as_of_date.strftime("%Y_%m_%d")
    dated_md_path = target_dir / f"DESK_EXECUTION_BRIEF_{date_slug}.md"
    dated_json_path = target_dir / f"DESK_EXECUTION_BRIEF_{date_slug}.json"
    latest_md_path = target_dir / "latest_brief.md"
    latest_json_path = target_dir / "latest_brief.json"

    resolved_prior = prior_brief
    if resolved_prior is None:
        prior_path = find_prior_brief_json(target_dir, brief.as_of_date)
        if prior_path is not None:
            resolved_prior = read_model(prior_path, DeskExecutionBrief)

    diff_report = compute_brief_diff(
        brief,
        resolved_prior,
        weight_delta_threshold=active_rules.diff_material_weight_delta_pct,
    )

    resolved_ledger = (
        ledger_path
        if ledger_path is not None
        else ((target_dir.parent / "journal" / "trade_ledger.json") if output_dir is not None else TRADE_LEDGER_PATH)
    )
    open_alerts: list[TradePerformanceSnapshot] = []
    if resolved_ledger.is_file():
        mgr = TradeLedgerManager(
            ledger_path=resolved_ledger,
            briefs_dir=target_dir,
            rules=active_rules,
        )
        snaps = mgr.evaluate_entries(
            as_of_date=brief.as_of_date,
            current_brief=brief,
            catalog_path=catalog_path or CATALOG_PATH,
        )
        open_alerts = [s for s in snaps if s.active_alerts]

    markdown_text = render_desk_brief_markdown(
        brief,
        rules=active_rules,
        diff_report=diff_report,
        open_alerts=open_alerts,
    )
    _write_text_atomic(dated_md_path, markdown_text)
    _write_text_atomic(latest_md_path, markdown_text)
    write_model_atomic(dated_json_path, brief)
    write_model_atomic(latest_json_path, brief)

    render_desk_brief_console(brief, console=console)
    return dated_md_path, latest_md_path, latest_json_path


__all__ = [
    "export_desk_brief",
    "render_desk_brief_console",
    "render_desk_brief_markdown",
]
