"""Rich terminal tables and atomic Markdown calibration report exporter."""

from __future__ import annotations

import os
from pathlib import Path

from rich.console import Console
from rich.table import Table

from contradiction_engine.replay.models import CalibrationReport


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "N/A"
    return f"{val:+.2f}%"


def _fmt_aligned(val: bool | None) -> str:
    if val is None:
        return "N/A"
    return "YES" if val else "NO"


def render_calibration_tables(report: CalibrationReport, console: Console | None = None) -> None:
    """Print replay evaluation trace and OAT sensitivity sweep tables via Rich."""
    out = console or Console()

    replay_table = Table(
        title="Point-in-Time Historical Replay Trace",
        show_header=True,
        header_style="bold cyan",
    )
    replay_table.add_column("case_slug")
    replay_table.add_column("eval_date")
    replay_table.add_column("ticker")
    replay_table.add_column("recommended_action")
    replay_table.add_column("score", justify="right")
    replay_table.add_column("alpha_fwd_30d", justify="right")
    replay_table.add_column("alpha_fwd_60d", justify="right")
    replay_table.add_column("mae_30d", justify="right")
    replay_table.add_column("aligned")
    replay_table.add_column("failure_mode")

    for pt in report.eval_points:
        aligned_str = _fmt_aligned(pt.verdict_aligned)
        if pt.verdict_aligned is True:
            aligned_disp = "[green]YES[/green]"
        elif pt.verdict_aligned is False:
            aligned_disp = "[bold red]NO[/bold red]"
        else:
            aligned_disp = "[dim]N/A[/dim]"

        replay_table.add_row(
            pt.case_slug,
            pt.eval_date.isoformat(),
            pt.ticker,
            str(pt.signal.recommended_action),
            f"{pt.signal.conviction_score:.1f}",
            _fmt_pct(pt.outcome.alpha_fwd_30d_pct),
            _fmt_pct(pt.outcome.alpha_fwd_60d_pct),
            _fmt_pct(pt.outcome.mae_30d_pct),
            aligned_disp if pt.verdict_aligned is not None else aligned_str,
            pt.failure_mode or "-",
        )
    out.print(replay_table)

    if report.sensitivity_rows:
        sweep_table = Table(
            title="OAT Threshold Sensitivity Sweep (+/-20%)",
            show_header=True,
            header_style="bold cyan",
        )
        sweep_table.add_column("parameter")
        sweep_table.add_column("perturbation")
        sweep_table.add_column("baseline", justify="right")
        sweep_table.add_column("perturbed", justify="right")
        sweep_table.add_column("flips", justify="right")
        sweep_table.add_column("flip_rate_pct", justify="right")
        sweep_table.add_column("status")

        for row in report.sensitivity_rows:
            status_disp = "[bold red]FRAGILE[/bold red]" if row.is_fragile else "[green]ROBUST[/green]"
            sweep_table.add_row(
                row.parameter_name,
                row.perturbation_label,
                f"{row.baseline_value:.4g}",
                f"{row.perturbed_value:.4g}",
                f"{row.action_flips}/{row.total_points}",
                f"{row.flip_rate_pct:.2f}%",
                status_disp,
            )
        out.print(sweep_table)


def export_markdown_report(report: CalibrationReport, reports_dir: Path) -> Path:
    """Write CALIBRATION_REPORT_<YYYY_MM_DD>.md atomically via .tmp + os.replace."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    date_tag = report.generated_at_utc.date().strftime("%Y_%m_%d")
    out_path = reports_dir / f"CALIBRATION_REPORT_{date_tag}.md"

    lines: list[str] = [
        f"# Regulatory Calibration & PIT Replay Report ({report.generated_at_utc.date().isoformat()})",
        "",
        f"- **Generated At (UTC)**: `{report.generated_at_utc.isoformat()}`",
        f"- **Cases Evaluated**: {', '.join(f'`{c}`' for c in report.cases_evaluated)}",
        f"- **Total Eval Points**: `{len(report.eval_points)}`",
        f"- **Fragile Parameters (>25% Flip Rate)**: {', '.join(f'`{p}`' for p in report.fragile_parameters) if report.fragile_parameters else 'None'}",
        "",
        "## Replay Evaluation Trace",
        "",
        "| Case Slug | Eval Date | Ticker | Action | Score | Fwd 30d Alpha | Fwd 60d Alpha | MAE 30d | Aligned | Failure Mode |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for pt in report.eval_points:
        lines.append(
            f"| `{pt.case_slug}` | {pt.eval_date.isoformat()} | `{pt.ticker}` | "
            f"`{pt.signal.recommended_action}` | {pt.signal.conviction_score:.1f} | "
            f"{_fmt_pct(pt.outcome.alpha_fwd_30d_pct)} | {_fmt_pct(pt.outcome.alpha_fwd_60d_pct)} | "
            f"{_fmt_pct(pt.outcome.mae_30d_pct)} | {_fmt_aligned(pt.verdict_aligned)} | "
            f"{pt.failure_mode or '-'} |"
        )

    if report.sensitivity_rows:
        lines.extend(
            [
                "",
                "## OAT Threshold Sensitivity Sweep (+/-20%)",
                "",
                "| Parameter | Perturbation | Baseline | Perturbed | Flips | Flip Rate | Status |",
                "| --- | --- | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for row in report.sensitivity_rows:
            status = "**FRAGILE**" if row.is_fragile else "ROBUST"
            lines.append(
                f"| `{row.parameter_name}` | `{row.perturbation_label}` | "
                f"{row.baseline_value:.4g} | {row.perturbed_value:.4g} | "
                f"{row.action_flips}/{row.total_points} | {row.flip_rate_pct:.2f}% | {status} |"
            )

    content = "\n".join(lines) + "\n"
    tmp_path = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return out_path
