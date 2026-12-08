"""Abstract base class for expectation extractors and manual verification store loader."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

from contracts import AssumptionClaim, CatalystEvent, CatalystType, VerificationStatus


def load_manual_verifications(store_path: Path | None) -> dict[str, list[AssumptionClaim]]:
    """Load manually verified AssumptionClaim overrides keyed by catalyst_id."""
    if store_path is None or not store_path.exists():
        return {}
    raw = json.loads(store_path.read_text(encoding="utf-8"))
    return {
        catalyst_id: [AssumptionClaim.model_validate(item) for item in claims]
        for catalyst_id, claims in raw.items()
    }


class BaseExpectationExtractor(ABC):
    """Base interface for extracting market expectation claims for a CatalystEvent."""

    extractor_id: str

    @abstractmethod
    def extract(self, catalyst: CatalystEvent) -> list[AssumptionClaim]:
        """Extract verifiable market expectation claims for the given catalyst."""


class FilingExpectationExtractor(BaseExpectationExtractor):
    """Production skeleton extractor; defaults to UNVERIFIED_DRAFT until filing parser is wired."""

    extractor_id = "filing_expectation_extractor"

    def __init__(self, manual_store_path: Path | None = None) -> None:
        self._manual_overrides = load_manual_verifications(manual_store_path)

    def extract(self, catalyst: CatalystEvent) -> list[AssumptionClaim]:
        if catalyst.catalyst_id in self._manual_overrides:
            return self._manual_overrides[catalyst.catalyst_id]
        return [
            AssumptionClaim(
                claim_id=f"CLM-DRAFT-{catalyst.catalyst_id}",
                metric_name="unverified_consensus_proxy",
                market_expected_value=0.0,
                unit="unit",
                narrative_statement=f"Draft placeholder awaiting filing/human verification for {catalyst.title}.",
                direction_assumed="NEUTRAL",
                verification_status=VerificationStatus.UNVERIFIED_DRAFT,
                sources=[catalyst.source_url],
            )
        ]


class SmokeExpectationExtractor(BaseExpectationExtractor):
    """Deterministic smoke-test extractor producing Cases A, B, and C."""

    extractor_id = "smoke_expectation_extractor"

    def extract(self, catalyst: CatalystEvent) -> list[AssumptionClaim]:
        if catalyst.catalyst_type == CatalystType.REGULATORY_QCO_ADD:
            return [
                AssumptionClaim(
                    claim_id=f"CLM-{catalyst.ticker}-IMPORT-VOL",
                    metric_name="monthly_import_volume_kt",
                    market_expected_value=25.0,
                    unit="kt",
                    narrative_statement=(
                        "Market assumes post-DGTR ADD/QCO PVC imports remain near 25 kt/month, "
                        "driving immediate domestic EBITDA margin expansion."
                    ),
                    direction_assumed="BULLISH",
                    verification_status=VerificationStatus.VERIFIED_FILING,
                    sources=[catalyst.source_url, "DGTR Gazette Note & Verified Consensus Summary"],
                )
            ]

        if catalyst.catalyst_type == CatalystType.CAPEX_COMMISSIONING:
            return [
                AssumptionClaim(
                    claim_id=f"CLM-{catalyst.ticker}-PLANT-UTIL",
                    metric_name="plant_utilization_pct",
                    market_expected_value=45.0,
                    unit="pct",
                    narrative_statement=(
                        "Consensus models a cautious 45% initial utilization ramp for Angul Phase-2 HSM."
                    ),
                    direction_assumed="NEUTRAL",
                    verification_status=VerificationStatus.VERIFIED_HUMAN,
                    sources=[catalyst.source_url, "Verified Management Commentary"],
                )
            ]

        # Case C: Earnings print remains UNVERIFIED_DRAFT (triggers Zero-Hallucination Gate)
        return [
            AssumptionClaim(
                claim_id=f"CLM-{catalyst.ticker}-SSSG-DRAFT",
                metric_name="same_store_sales_growth_pct",
                market_expected_value=22.0,
                unit="pct",
                narrative_statement="Unverified draft SSSG estimate pending sell-side/filing verification.",
                direction_assumed="BULLISH",
                verification_status=VerificationStatus.UNVERIFIED_DRAFT,
                sources=[],
            )
        ]
