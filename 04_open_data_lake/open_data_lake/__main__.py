"""CLI entrypoint for Pillar 4 (Open Data Lake)."""

from __future__ import annotations

import argparse
from pathlib import Path

from open_data_lake.registry import OpenDataLakeRegistry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pillar 4: Open Data Lake updater & catalog generator.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run deterministic Smoke* seed updaters.",
    )
    parser.add_argument(
        "--store-dir",
        type=Path,
        default=None,
        help="Override 04_open_data_lake/store directory.",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default=None,
        help="Comma-separated subset of dataset_ids to run (e.g. equity_master,nse_bhavcopy_delivery).",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=130,
        help="Calendar lookback days for Bhavcopy and Index EOD backfill (default: 130).",
    )
    parser.add_argument(
        "--ann-days",
        type=int,
        default=30,
        help="Calendar lookback days for BSE corporate announcements (default: 30).",
    )
    parser.add_argument(
        "--full-backfill",
        action="store_true",
        help="Force full lookback-window scan for Bhavcopy and Index EOD updaters.",
    )
    args = parser.parse_args(argv)

    dataset_subset = (
        [item.strip() for item in args.datasets.split(",") if item.strip()]
        if args.datasets
        else None
    )

    registry = OpenDataLakeRegistry(
        store_dir=args.store_dir,
        smoke_test=args.smoke_test,
        datasets=dataset_subset,
        lookback_days=args.lookback_days,
        ann_days=args.ann_days,
        full_backfill=args.full_backfill,
    )
    catalog = registry.run()
    print(f"[open_data_lake] Catalog written with {len(catalog.datasets)} datasets.")
    for ds_id, manifest in sorted(catalog.datasets.items()):
        print(f"  - {ds_id}: {manifest.row_count} rows ({manifest.relative_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
