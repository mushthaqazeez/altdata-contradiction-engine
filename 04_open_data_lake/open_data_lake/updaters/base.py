"""Abstract base class for Open Data Lake dataset updaters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Literal


def iter_inbox_files(
    directory: Path,
    suffixes: tuple[str, ...] = (".csv", ".json"),
) -> list[Path]:
    """Return sorted non-template, non-hidden inbox files matching suffixes."""
    if not directory.exists():
        return []
    allowed = {s.lower() for s in suffixes}
    return [
        path
        for path in sorted(directory.iterdir())
        if path.is_file()
        and not path.name.startswith(("_", "."))
        and path.suffix.lower() in allowed
    ]


class BaseDatasetUpdater(ABC):
    """Base contract for all Pillar 4 dataset updaters."""

    dataset_id: str
    source_name: str
    file_format: Literal["parquet", "json", "jsonl", "sqlite"]
    relative_path: str
    freshness_ttl_hours: int

    @abstractmethod
    def update(self, store_dir: Path, as_of_utc: datetime) -> tuple[Path, int]:
        """Materialize dataset into store_dir and return (written_path, row_count)."""
