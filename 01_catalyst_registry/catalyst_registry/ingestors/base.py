"""Abstract base class for Pillar 1 catalyst ingestors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from contracts import CatalystEvent


class BaseCatalystIngestor(ABC):
    """Base interface for all price-forcing corporate and regulatory catalyst ingestors."""

    ingestor_id: str

    @abstractmethod
    def ingest(self, store_dir: Path) -> list[CatalystEvent]:
        """Read raw catalyst feeds from store_dir (or upstream) and emit CatalystEvent records."""
