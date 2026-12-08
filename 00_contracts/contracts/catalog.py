"""Data lake catalog and dataset manifest contracts."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import Field

from contracts.base import ContractBase


def _ensure_utc(dt: datetime) -> datetime:
    """Normalize naive datetimes to UTC and convert aware datetimes to UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class DatasetManifest(ContractBase):
    """Metadata, provenance, integrity checksum, and TTL contract for a lake dataset."""

    dataset_id: str = Field(min_length=1)
    source_name: str = Field(min_length=1)
    file_format: Literal["parquet", "json", "jsonl", "sqlite"]
    relative_path: str = Field(min_length=1)
    last_updated_utc: datetime
    freshness_ttl_hours: int = Field(ge=1)
    row_count: int = Field(ge=0)
    sha256_checksum: str = Field(pattern=r"^[a-fA-F0-9]{64}$")

    def is_stale(self, now_utc: datetime | None = None) -> bool:
        """Return True if the dataset age exceeds its freshness TTL."""
        reference_now = _ensure_utc(now_utc) if now_utc is not None else datetime.now(timezone.utc)
        updated = _ensure_utc(self.last_updated_utc)
        return (reference_now - updated) > timedelta(hours=self.freshness_ttl_hours)


class DataCatalog(ContractBase):
    """Master catalog of datasets materialized in 04_open_data_lake/store/."""

    generated_at_utc: datetime
    datasets: dict[str, DatasetManifest] = Field(default_factory=dict)
