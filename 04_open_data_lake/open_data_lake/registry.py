"""Open Data Lake registry: executes updaters, hashes files, and writes catalog.json."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from contracts import (
    CATALOG_PATH,
    DATA_LAKE_STORE_DIR,
    DataCatalog,
    DatasetManifest,
    read_model,
    write_model_atomic,
)
from open_data_lake.updaters import BaseDatasetUpdater, get_live_updaters, get_smoke_updaters


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class OpenDataLakeRegistry:
    """Runs registered dataset updaters and maintains store/catalog.json."""

    def __init__(
        self,
        store_dir: Path | None = None,
        updaters: list[BaseDatasetUpdater] | None = None,
        smoke_test: bool = False,
        datasets: Iterable[str] | None = None,
        lookback_days: int = 130,
        ann_days: int = 30,
        inbox_dir: Path | None = None,
        config_dir: Path | None = None,
        full_backfill: bool = False,
    ) -> None:
        self.store_dir = store_dir or DATA_LAKE_STORE_DIR
        self.smoke_test = smoke_test
        self.full_backfill = full_backfill
        self.dataset_filter = {d.strip() for d in datasets if d.strip()} if datasets is not None else None

        if updaters is not None:
            selected = updaters
        elif smoke_test:
            selected = get_smoke_updaters()
        else:
            selected = get_live_updaters(
                lookback_days=lookback_days,
                ann_days=ann_days,
                inbox_dir=inbox_dir,
                config_dir=config_dir,
                full_backfill=full_backfill,
            )

        if self.dataset_filter is not None:
            available_ids = {u.dataset_id for u in selected}
            unknown = self.dataset_filter - available_ids
            if unknown:
                raise ValueError(
                    f"Unknown dataset_id(s): {sorted(unknown)}. Available: {sorted(available_ids)}"
                )
            selected = [u for u in selected if u.dataset_id in self.dataset_filter]

        self.updaters = selected

    def run(self, now_utc: datetime | None = None) -> DataCatalog:
        """Execute configured updaters, compute SHA-256 digests, and persist catalog.json."""
        timestamp = now_utc or datetime.now(timezone.utc)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        catalog_path = self.store_dir / CATALOG_PATH.name

        smoke_updaters = get_smoke_updaters()
        smoke_dataset_ids = {u.dataset_id for u in smoke_updaters}
        manifests: dict[str, DatasetManifest] = {}
        # Preserve unrelated live dataset manifests when running a partial subset via --datasets,
        # while always pruning any dummy --smoke-test dataset manifests and files during live runs.
        if not self.smoke_test:
            for smoke_u in smoke_updaters:
                smoke_file = self.store_dir / smoke_u.relative_path
                if smoke_file.exists():
                    smoke_file.unlink(missing_ok=True)

        if self.dataset_filter is not None and not self.smoke_test and catalog_path.exists():
            existing_catalog = read_model(catalog_path, DataCatalog)
            for ds_id, manifest in existing_catalog.datasets.items():
                if ds_id not in smoke_dataset_ids:
                    manifests[ds_id] = manifest

        for updater in self.updaters:
            written_path, row_count = updater.update(self.store_dir, timestamp)
            checksum = _sha256_file(written_path)
            manifests[updater.dataset_id] = DatasetManifest(
                dataset_id=updater.dataset_id,
                source_name=updater.source_name,
                file_format=updater.file_format,
                relative_path=updater.relative_path,
                last_updated_utc=timestamp,
                freshness_ttl_hours=updater.freshness_ttl_hours,
                row_count=row_count,
                sha256_checksum=checksum,
            )

        catalog = DataCatalog(generated_at_utc=timestamp, datasets=manifests)
        write_model_atomic(catalog_path, catalog, DataCatalog)
        return catalog
