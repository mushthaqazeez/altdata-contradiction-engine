"""Pillar 1 engine: orchestrates ingestors, deduplicates by catalyst_id, writes active.json."""

from __future__ import annotations

from pathlib import Path

from contracts import CATALYSTS_ACTIVE_PATH, DATA_LAKE_STORE_DIR, CatalystEvent, write_model_list_atomic
from catalyst_registry.ingestors import (
    BaseCatalystIngestor,
    CapexCommissioningIngestor,
    EarningsPrintIngestor,
    GovtTenderIngestor,
    RegulatoryQcoAddIngestor,
    SmokeCapexIngestor,
    SmokeEarningsIngestor,
    SmokeRegulatoryIngestor,
    SupplyLockinIngestor,
)


class CatalystRegistryEngine:
    """Orchestrates catalyst ingestors and persists deduplicated active catalysts."""

    def __init__(
        self,
        store_dir: Path | None = None,
        state_dir: Path | None = None,
        ingestors: list[BaseCatalystIngestor] | None = None,
        smoke_test: bool = False,
    ) -> None:
        self.store_dir = store_dir or DATA_LAKE_STORE_DIR
        self.output_path = (
            state_dir / "catalysts" / "active.json"
            if state_dir is not None
            else CATALYSTS_ACTIVE_PATH
        )
        self.smoke_test = smoke_test
        if ingestors is not None:
            self.ingestors = ingestors
        elif smoke_test:
            self.ingestors = [
                SmokeRegulatoryIngestor(),
                SmokeCapexIngestor(),
                SmokeEarningsIngestor(),
            ]
        else:
            self.ingestors = [
                EarningsPrintIngestor(),
                RegulatoryQcoAddIngestor(),
                CapexCommissioningIngestor(),
                GovtTenderIngestor(),
                SupplyLockinIngestor(),
            ]

    def run(self) -> list[CatalystEvent]:
        """Run all ingestors, deduplicate by catalyst_id, and write active.json atomically."""
        deduped: dict[str, CatalystEvent] = {}
        for ingestor in self.ingestors:
            for event in ingestor.ingest(self.store_dir):
                deduped.setdefault(event.catalyst_id, event)

        events = sorted(deduped.values(), key=lambda e: (e.forcing_date, e.catalyst_id))
        write_model_list_atomic(self.output_path, events, CatalystEvent)
        return events
