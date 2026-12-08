"""CLI entrypoint for Pillar 1 (Catalyst Registry)."""

from __future__ import annotations

import argparse
from pathlib import Path

from catalyst_registry.engine import CatalystRegistryEngine


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pillar 1: Catalyst Registry engine.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run with deterministic Smoke* catalyst ingestors.",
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
    args = parser.parse_args(argv)

    engine = CatalystRegistryEngine(
        store_dir=args.store_dir,
        state_dir=args.state_dir,
        smoke_test=args.smoke_test,
    )
    events = engine.run()
    print(f"[catalyst_registry] Wrote {len(events)} active catalysts to {engine.output_path}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
