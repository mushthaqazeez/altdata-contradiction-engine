"""Base contract model, shared types, and core domain enums."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints

Ticker = Annotated[
    str,
    StringConstraints(strip_whitespace=True, to_upper=True, min_length=1, max_length=20),
]


class ContractBase(BaseModel):
    """Immutable strict Pydantic V2 base class for all inter-pillar data contracts."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        str_strip_whitespace=True,
        validate_default=True,
    )

    schema_version: str = "1.0.0"


class DateConfidence(StrEnum):
    """Confidence level of a catalyst's forcing date."""

    CONFIRMED_EXCHANGE = "CONFIRMED_EXCHANGE"
    REGULATORY_GAZETTE = "REGULATORY_GAZETTE"
    HISTORICAL_ANCHOR = "HISTORICAL_ANCHOR"
    ESTIMATED_WINDOW = "ESTIMATED_WINDOW"


class VerificationStatus(StrEnum):
    """Human/filing verification state of a market expectation assumption claim."""

    VERIFIED_HUMAN = "VERIFIED_HUMAN"
    VERIFIED_FILING = "VERIFIED_FILING"
    UNVERIFIED_DRAFT = "UNVERIFIED_DRAFT"
