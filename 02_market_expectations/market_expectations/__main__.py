"""CLI entrypoint for Pillar 2 (Market Expectations: draft | review | compile)."""

from __future__ import annotations

import argparse
from pathlib import Path

from market_expectations.engine import MarketExpectationsEngine


def _add_shared_args(parser: argparse.ArgumentParser, use_suppress: bool = False) -> None:
    default_val = argparse.SUPPRESS if use_suppress else None
    parser.add_argument(
        "--store-dir",
        type=Path,
        default=default_val,
        help="Override 04_open_data_lake/store directory.",
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=default_val,
        help="Override workspace_state directory.",
    )
    if use_suppress:
        parser.add_argument(
            "--allow-stale",
            action="store_true",
            default=argparse.SUPPRESS,
            help="Allow positioning computation even if Pillar 4 datasets exceed freshness TTL.",
        )
    else:
        parser.add_argument(
            "--allow-stale",
            action="store_true",
            help="Allow positioning computation even if Pillar 4 datasets exceed freshness TTL.",
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pillar 2: Market Expectations engine.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run with deterministic SmokeExpectationExtractor and SmokePositioningCalculator.",
    )
    _add_shared_args(parser, use_suppress=False)

    subparsers = parser.add_subparsers(dest="command", required=False)

    draft_parser = subparsers.add_parser("draft", help="Sync YAML review cards and optionally export IDE prompts.")
    _add_shared_args(draft_parser, use_suppress=True)
    draft_parser.add_argument("--ticker", type=str, default=None, help="Filter to a single ticker.")
    draft_parser.add_argument("--export-prompt", type=str, default=None, help="Export IDE prompt for CATALYST_ID.")
    draft_parser.add_argument("--export-all-prompts", action="store_true", help="Export IDE prompts for all active catalysts.")

    review_parser = subparsers.add_parser("review", help="Launch interactive Rich terminal triage queue.")
    _add_shared_args(review_parser, use_suppress=True)
    review_parser.add_argument("--all", action="store_true", dest="show_all", help="Include already-verified cards.")
    review_parser.add_argument("--ticker", type=str, default=None, help="Filter triage queue to a single ticker.")
    review_parser.add_argument("--no-compile", action="store_true", help="Skip compile step on exit.")

    compile_parser = subparsers.add_parser("compile", help="Compile review cards + positioning into expectations/active.json.")
    _add_shared_args(compile_parser, use_suppress=True)

    args = parser.parse_args(argv)

    engine = MarketExpectationsEngine(
        store_dir=args.store_dir,
        state_dir=args.state_dir,
        smoke_test=args.smoke_test,
        allow_stale=args.allow_stale,
    )

    if args.command == "draft":
        items = engine.draft(
            ticker=args.ticker,
            export_prompt_id=args.export_prompt,
            export_all_prompts=args.export_all_prompts,
        )
        print(f"[market_expectations] Synced {len(items)} review card(s) in {engine.review_cards_dir}.")
        return 0

    if args.command == "review":
        expectations = engine.review(
            show_all=args.show_all,
            ticker=args.ticker,
            no_compile=args.no_compile,
        )
        if expectations is not None:
            print(f"[market_expectations] Compiled {len(expectations)} expectations to {engine.output_path}.")
        return 0

    if args.command == "compile":
        expectations = engine.compile()
        print(f"[market_expectations] Compiled {len(expectations)} expectations to {engine.output_path}.")
        return 0

    # Default unattended DAG entrypoint (no subcommand)
    expectations = engine.run()
    print(f"[market_expectations] Wrote {len(expectations)} expectations to {engine.output_path}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
