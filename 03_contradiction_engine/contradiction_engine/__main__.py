"""CLI entrypoint for Pillar 3 (Contradiction Engine + Point-in-Time Replay)."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from contracts import REPO_ROOT
from contradiction_engine.engine import ContradictionEngine
from contradiction_engine.journal.cli import run_journal_cli
from contradiction_engine.replay import (
    ReplayRunner,
    compile_case_from_raw_csvs,
    export_markdown_report,
    render_calibration_tables,
    seed_calibrated_replay_cases,
)

DEFAULT_REPLAY_CASES_DIR = REPO_ROOT / "03_contradiction_engine" / "replay_cases"
DEFAULT_REPLAY_REPORTS_DIR = REPO_ROOT / "03_contradiction_engine" / "replay_reports"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pillar 3: Contradiction Engine & PIT Replay.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run Contradiction Engine in deterministic smoke-test mode.",
    )
    parser.add_argument(
        "--store-dir",
        type=Path,
        default=None,
        help="Override 04_open_data_lake/store directory.",
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help="Override workspace_state directory.",
    )
    parser.add_argument(
        "--allow-stale",
        action="store_true",
        help="Allow evaluation even if Pillar 4 datasets exceed freshness TTL.",
    )
    parser.add_argument(
        "--no-brief",
        action="store_true",
        help="Skip auto-generating the Unified Desk Execution Brief after signal evaluation.",
    )

    subparsers = parser.add_subparsers(dest="command", required=False)
    brief_parser = subparsers.add_parser(
        "brief",
        help="Generate the Unified Desk Execution Brief from existing signals without re-evaluating.",
    )
    brief_parser.add_argument(
        "--as-of",
        type=str,
        default=None,
        help="Reference as-of date (YYYY-MM-DD) for timing decay calculation (default: today UTC).",
    )
    brief_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override desk brief output directory (default: workspace_state/contradictions/briefs).",
    )
    brief_parser.add_argument(
        "--store-dir",
        type=Path,
        default=argparse.SUPPRESS,
        help="Override 04_open_data_lake/store directory.",
    )
    brief_parser.add_argument(
        "--state-dir",
        type=Path,
        default=argparse.SUPPRESS,
        help="Override workspace_state directory.",
    )
    brief_parser.add_argument(
        "--allow-stale",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Allow brief generation without failing on stale dataset checks.",
    )

    replay_parser = subparsers.add_parser(
        "replay",
        help="Run isolated Point-in-Time historical replay, case compilation, and OAT sensitivity sweeps.",
    )
    replay_parser.add_argument(
        "--seed-fixtures",
        action="store_true",
        help="Seed/refresh the 4 calibrated offline replay cases.",
    )
    replay_parser.add_argument(
        "--build-case",
        type=str,
        default=None,
        help="Compile raw_inputs/*.csv for a specific case slug into store/*.parquet + catalog.json.",
    )
    replay_parser.add_argument(
        "--case",
        type=str,
        default=None,
        help="Run PIT replay for a single case slug.",
    )
    replay_parser.add_argument(
        "--all",
        action="store_true",
        dest="run_all",
        help="Run PIT replay across all cases in replay_cases/.",
    )
    replay_parser.add_argument(
        "--sweep",
        action="store_true",
        help="Run +/-20%% One-at-a-Time (OAT) threshold sensitivity sweep.",
    )
    replay_parser.add_argument(
        "--export-report",
        action="store_true",
        help="Write Markdown calibration report to 03_contradiction_engine/replay_reports/.",
    )
    replay_parser.add_argument(
        "--cases-dir",
        type=Path,
        default=DEFAULT_REPLAY_CASES_DIR,
        help="Override replay_cases directory.",
    )
    replay_parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPLAY_REPORTS_DIR,
        help="Override replay_reports directory.",
    )

    journal_parser = subparsers.add_parser(
        "journal",
        help="Log executed trades, track shadow trap outcomes, inspect status, and run 5-slice attribution.",
    )
    journal_sub = journal_parser.add_subparsers(dest="journal_action", required=False)

    def _add_path_overrides(subp: argparse.ArgumentParser) -> None:
        subp.add_argument("--store-dir", type=Path, default=argparse.SUPPRESS)
        subp.add_argument("--state-dir", type=Path, default=argparse.SUPPRESS)

    _add_path_overrides(journal_parser)

    j_log = journal_sub.add_parser("log", help="Log an executed trade (auto-hydrated from latest_brief.json).")
    j_log.add_argument("--ticker", type=str, required=True, help="NSE/BSE ticker symbol.")
    j_log.add_argument("--price", type=float, required=True, help="Actual entry fill price (INR).")
    j_log.add_argument("--date", type=str, default=None, help="Entry fill date YYYY-MM-DD (default: today).")
    j_log.add_argument("--weight", type=float, default=None, help="Actual portfolio weight pct.")
    j_log.add_argument("--shadow", action="store_true", help="Log as zero-weight shadow avoid entry.")
    j_log.add_argument("--notes", type=str, default=None, help="Optional execution notes.")
    j_log.add_argument("--force-manual", action="store_true", help="Allow logging even if ticker is absent from latest_brief.json.")
    _add_path_overrides(j_log)

    j_snap = journal_sub.add_parser("snapshot-traps", help="Opt-in zero-weight shadow snapshot of trap_book and crowded_watchlist.")
    j_snap.add_argument("--date", type=str, default=None, help="Snapshot reference date YYYY-MM-DD.")
    _add_path_overrides(j_snap)

    j_close = journal_sub.add_parser("close", help="Close an OPEN journal trade.")
    j_close.add_argument("identifier", type=str, help="Exact trade_id or unique OPEN ticker symbol.")
    j_close.add_argument("--price", type=float, required=True, help="Actual exit fill price (INR).")
    j_close.add_argument("--reason", type=str, required=True, help="ExitReason enum value.")
    j_close.add_argument("--date", type=str, default=None, help="Exit date YYYY-MM-DD (default: today).")
    j_close.add_argument("--notes", type=str, default=None, help="Optional close notes.")
    _add_path_overrides(j_close)

    j_status = journal_sub.add_parser("status", help="Show OPEN trades, MTM alpha, and watchdog alerts.")
    j_status.add_argument("--as-of", type=str, default=None, help="Evaluation as-of date YYYY-MM-DD.")
    j_status.add_argument("--include-shadow", action="store_true", help="Include zero-weight shadow entries in table.")
    _add_path_overrides(j_status)

    j_report = journal_sub.add_parser("report", help="Print 5-slice live & shadow attribution report.")
    j_report.add_argument("--as-of", type=str, default=None, help="Evaluation as-of date YYYY-MM-DD.")
    j_report.add_argument("--export", action="store_true", help="Export dated Markdown report to journal directory.")
    _add_path_overrides(j_report)

    args = parser.parse_args(argv)

    if args.command == "replay":
        cases_dir: Path = args.cases_dir
        if args.seed_fixtures:
            seeded = seed_calibrated_replay_cases(cases_dir)
            print(f"[contradiction_engine.replay] Seeded {len(seeded)} calibrated replay cases in {cases_dir}.")
            if not (args.case or args.run_all or args.build_case):
                return 0

        if args.build_case:
            case_path = cases_dir / args.build_case
            catalog = compile_case_from_raw_csvs(case_path)
            print(
                f"[contradiction_engine.replay] Compiled '{args.build_case}' with {len(catalog.datasets)} datasets."
            )
            if not (args.case or args.run_all):
                return 0

        if args.case:
            target_dirs = [cases_dir / args.case]
        elif args.run_all:
            target_dirs = [
                p for p in sorted(cases_dir.iterdir())
                if p.is_dir() and (p / "case_spec.yaml").exists()
            ]
        else:
            replay_parser.print_help()
            return 1

        if not target_dirs:
            raise FileNotFoundError(f"No replay cases found in {cases_dir}")

        runner = ReplayRunner()
        report = runner.build_calibration_report(target_dirs, sweep=args.sweep)
        render_calibration_tables(report)

        if args.export_report:
            report_path = export_markdown_report(report, args.reports_dir)
            print(f"[contradiction_engine.replay] Exported report to {report_path}.")
        return 0

    if args.command == "journal":
        return run_journal_cli(args, store_dir=args.store_dir, state_dir=args.state_dir)

    if args.command == "brief":
        as_of_date = date.fromisoformat(args.as_of) if args.as_of else None
        engine = ContradictionEngine(
            store_dir=args.store_dir,
            state_dir=args.state_dir,
            allow_stale=args.allow_stale,
        )
        brief, (dated_md, latest_md, latest_json) = engine.generate_desk_brief(
            as_of_date=as_of_date,
            output_dir=args.output_dir,
        )
        print(
            f"[contradiction_engine.brief] Exported desk brief for {brief.as_of_date.isoformat()} "
            f"to {dated_md}, {latest_md}, and {latest_json}."
        )
        return 0

    engine = ContradictionEngine(
        store_dir=args.store_dir,
        state_dir=args.state_dir,
        smoke_test=args.smoke_test,
        allow_stale=args.allow_stale,
        generate_brief=not args.no_brief,
    )
    signals = engine.run()
    print(f"[contradiction_engine] Wrote {len(signals)} signals to {engine.output_path}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
