"""Rich CLI views and atomic Markdown attribution report exporter for Trade Journal."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

from rich.console import Console
from rich.table import Table

from contracts import DESK_BRIEFS_DIR, TRADE_JOURNAL_DIR, read_model
from contradiction_engine.desk_brief.models import DeskExecutionBrief
from contradiction_engine.journal.ledger import TradeLedgerManager
from contradiction_engine.journal.models import (
    JournalAttributionReport,
    TradePerformanceSnapshot,
)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _fmt_opt_pct(val: float | None, signed: bool = True) -> str:
    if val is None:
        return "N/A"
    return f"{val:+.2f}%" if signed else f"{val:.2f}%"


def render_journal_status(
    snapshots: list[TradePerformanceSnapshot],
    *,
    include_shadow: bool = False,
    console: Console | None = None,
) -> None:
    """Render Rich status table highlighting TRAP_VETO_CONFLICT and TIME_STOP_BREACH."""
    out = console or Console(highlight=False)
    filtered = snapshots if include_shadow else [s for s in snapshots if not s.is_shadow]

    if not filtered:
        out.print("[yellow]No journal entries found.[/yellow]")
        return

    table = Table(title="Trade Journal Live Status")
    table.add_column("Trade ID")
    table.add_column("Ticker")
    table.add_column("Dir / Status")
    table.add_column("Entry", justify="right")
    table.add_column("Mark/Exit", justify="right")
    table.add_column("Slippage", justify="right")
    table.add_column("Excess Alpha", justify="right")
    table.add_column("MFE / MAE", justify="center")
    table.add_column("T+Forcing", justify="right")
    table.add_column("Alerts")

    for s in filtered:
        alert_parts: list[str] = []
        for a in s.active_alerts:
            if a in ("TRAP_VETO_CONFLICT", "TIME_STOP_BREACH"):
                alert_parts.append(f"[bold red]{a}[/bold red]")
            else:
                alert_parts.append(f"[yellow]{a}[/yellow]")
        alerts_str = ", ".join(alert_parts) if alert_parts else "-"
        t_forc = (
            f"{s.days_past_forcing:+d}d"
            if s.days_past_forcing is not None
            else "N/A"
        )
        mfe_mae = f"{_fmt_opt_pct(s.mfe_pct)} / {_fmt_opt_pct(s.mae_pct)}"
        mark_str = f"{s.mark_or_exit_price:.2f}" if s.mark_or_exit_price is not None else "N/A"
        table.add_row(
            s.trade_id,
            s.ticker,
            f"{s.direction.value} ({s.status.value})",
            f"{s.entry_price:.2f}",
            mark_str,
            _fmt_opt_pct(s.entry_slippage_pct),
            _fmt_opt_pct(s.excess_alpha_pct),
            mfe_mae,
            t_forc,
            alerts_str,
        )
    out.print(table)


def render_attribution_report_console(
    report: JournalAttributionReport,
    console: Console | None = None,
) -> None:
    """Render Live Execution and Shadow Trap Accuracy tables separately."""
    out = console or Console(highlight=False)
    out.print(
        f"[bold]Journal Attribution Report ({report.as_of_date.isoformat()})[/bold] — "
        f"Open Live: {report.open_live_count}, Closed Live: {report.closed_live_count}, "
        f"Shadow Calls: {report.shadow_count}"
    )

    live_tbl = Table(title="Live Execution Attribution by Catalyst Slice")
    live_tbl.add_column("Slice")
    live_tbl.add_column("Total", justify="right")
    live_tbl.add_column("Closed", justify="right")
    live_tbl.add_column("Hit Rate", justify="right")
    live_tbl.add_column("Avg Alpha", justify="right")
    live_tbl.add_column("Avg Slippage", justify="right")
    live_tbl.add_column("Avg MAE", justify="right")
    live_tbl.add_column("Kill/Time Exits", justify="center")
    for r in report.live_by_slice:
        live_tbl.add_row(
            r.catalyst_type,
            str(r.total_trades),
            str(r.closed_trades),
            _fmt_opt_pct(r.hit_rate_pct, signed=False),
            _fmt_opt_pct(r.avg_excess_alpha_pct),
            _fmt_opt_pct(r.avg_entry_slippage_pct),
            _fmt_opt_pct(r.avg_mae_pct),
            f"{r.kill_switch_exits}/{r.time_stop_exits}",
        )
    out.print(live_tbl)

    shad_tbl = Table(title="Shadow Trap & Crowded Filter Accuracy by Catalyst Slice")
    shad_tbl.add_column("Slice")
    shad_tbl.add_column("Shadow Calls", justify="right")
    shad_tbl.add_column("Evaluated", justify="right")
    shad_tbl.add_column("Trap Accuracy", justify="right")
    shad_tbl.add_column("Avg Avoided DD Alpha", justify="right")
    for r in report.shadow_by_slice:
        shad_tbl.add_row(
            r.catalyst_type,
            str(r.shadow_calls),
            str(r.evaluated_calls),
            _fmt_opt_pct(r.trap_accuracy_pct, signed=False),
            _fmt_opt_pct(r.avg_avoided_drawdown_alpha_pct),
        )
    out.print(shad_tbl)


def export_attribution_markdown(
    report: JournalAttributionReport,
    output_dir: Path | None = None,
) -> Path:
    """Export JournalAttributionReport atomically to JOURNAL_ATTRIBUTION_<YYYY_MM_DD>.md."""
    target_dir = output_dir or TRADE_JOURNAL_DIR
    date_slug = report.as_of_date.strftime("%Y_%m_%d")
    out_path = target_dir / f"JOURNAL_ATTRIBUTION_{date_slug}.md"

    lines: list[str] = [
        f"# Trade Journal & Attribution Report — {report.as_of_date.isoformat()}",
        "",
        f"- **Generated At (UTC):** `{report.generated_at_utc.isoformat()}`",
        f"- **Open Live Trades:** {report.open_live_count} | **Closed Live Trades:** {report.closed_live_count} | **Shadow Calls:** {report.shadow_count}",
        "",
        "## 1. Live Execution Attribution by Catalyst Slice",
        "",
        "| Catalyst Slice | Total | Closed | Hit Rate | Avg Excess Alpha | Avg Slippage | Avg MAE | Kill / Time Exits |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report.live_by_slice:
        lines.append(
            f"| {r.catalyst_type} | {r.total_trades} | {r.closed_trades} | {_fmt_opt_pct(r.hit_rate_pct, signed=False)} | "
            f"{_fmt_opt_pct(r.avg_excess_alpha_pct)} | {_fmt_opt_pct(r.avg_entry_slippage_pct)} | {_fmt_opt_pct(r.avg_mae_pct)} | "
            f"{r.kill_switch_exits} / {r.time_stop_exits} |"
        )

    lines.extend(
        [
            "",
            "## 2. Shadow Trap & Crowded Filter Accuracy",
            "",
            "| Catalyst Slice | Shadow Calls | Evaluated | Trap Accuracy | Avg Avoided Drawdown Alpha |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in report.shadow_by_slice:
        lines.append(
            f"| {r.catalyst_type} | {r.shadow_calls} | {r.evaluated_calls} | "
            f"{_fmt_opt_pct(r.trap_accuracy_pct, signed=False)} | {_fmt_opt_pct(r.avg_avoided_drawdown_alpha_pct)} |"
        )
    lines.append("")

    _write_text_atomic(out_path, "\n".join(lines))
    return out_path


def run_journal_cli(args: object, store_dir: Path | None = None, state_dir: Path | None = None) -> int:
    """Dispatch `python -m contradiction_engine journal <subcommand>` actions."""
    ledger_path = (
        state_dir / "contradictions" / "journal" / "trade_ledger.json"
        if state_dir is not None
        else None
    )
    briefs_dir = (
        state_dir / "contradictions" / "briefs"
        if state_dir is not None
        else DESK_BRIEFS_DIR
    )
    journal_dir = (
        state_dir / "contradictions" / "journal"
        if state_dir is not None
        else TRADE_JOURNAL_DIR
    )
    catalog_path = store_dir / "catalog.json" if store_dir is not None else None

    mgr = TradeLedgerManager(ledger_path=ledger_path, briefs_dir=briefs_dir)
    latest_brief_path = briefs_dir / "latest_brief.json"
    current_brief = (
        read_model(latest_brief_path, DeskExecutionBrief)
        if latest_brief_path.is_file()
        else None
    )

    action = getattr(args, "journal_action", None)
    if action == "log":
        entry_dt = date.fromisoformat(args.date) if args.date else None
        entry = mgr.log_trade(
            ticker=args.ticker,
            actual_entry_price=args.price,
            actual_entry_date=entry_dt,
            actual_weight_pct=args.weight,
            is_shadow=args.shadow,
            notes=args.notes,
            catalog_path=catalog_path,
            force_manual=getattr(args, "force_manual", False),
        )
        print(
            f"[journal] Logged {entry.direction.value} {entry.trade_id} ({entry.ticker}) "
            f"@ {entry.actual_entry_price:.2f} (weight {entry.actual_weight_pct:.2f}%)."
        )
        return 0

    if action == "snapshot-traps":
        snap_dt = date.fromisoformat(args.date) if args.date else None
        created = mgr.snapshot_traps_from_brief(as_of_date=snap_dt, catalog_path=catalog_path)
        print(f"[journal] Created {len(created)} new shadow trap/crowded entry(ies).")
        return 0

    if action == "close":
        exit_dt = date.fromisoformat(args.date) if args.date else None
        closed = mgr.close_trade(
            identifier=args.identifier,
            actual_exit_price=args.price,
            exit_reason=args.reason,
            actual_exit_date=exit_dt,
            notes=args.notes,
        )
        print(
            f"[journal] Closed {closed.trade_id} ({closed.ticker}) @ {closed.actual_exit_price:.2f} "
            f"({closed.exit_reason.value})."
        )
        return 0

    if action == "status":
        as_of_dt = date.fromisoformat(args.as_of) if args.as_of else None
        snaps = mgr.evaluate_entries(
            as_of_date=as_of_dt,
            current_brief=current_brief,
            catalog_path=catalog_path,
        )
        render_journal_status(snaps, include_shadow=args.include_shadow)
        return 0

    if action == "report":
        as_of_dt = date.fromisoformat(args.as_of) if args.as_of else None
        rep = mgr.build_attribution_report(
            as_of_date=as_of_dt,
            current_brief=current_brief,
            catalog_path=catalog_path,
        )
        render_attribution_report_console(rep)
        if args.export:
            md_path = export_attribution_markdown(rep, output_dir=journal_dir)
            print(f"[journal] Exported attribution report to {md_path}.")
        return 0

    print("Specify a journal action: log | snapshot-traps | close | status | report")
    return 1
