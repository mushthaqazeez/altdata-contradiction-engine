"""Catalyst event contracts and discriminated payload schemas."""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Annotated, Literal, Union

from pydantic import Field, model_validator

from contracts.base import ContractBase, DateConfidence, Ticker


class CatalystType(StrEnum):
    """Supported price-forcing corporate and regulatory event categories."""

    EARNINGS_PRINT = "EARNINGS_PRINT"
    REGULATORY_QCO_ADD = "REGULATORY_QCO_ADD"
    CAPEX_COMMISSIONING = "CAPEX_COMMISSIONING"
    GOVT_TENDER_AWARD = "GOVT_TENDER_AWARD"
    SUPPLY_LOCKIN_EXPIRY = "SUPPLY_LOCKIN_EXPIRY"


class EarningsPayload(ContractBase):
    """Payload for quarterly/annual earnings print catalysts."""

    catalyst_type: Literal[CatalystType.EARNINGS_PRINT] = CatalystType.EARNINGS_PRINT
    fiscal_quarter: str = Field(min_length=1)
    is_annual_audit: bool = False
    earnings_window: Literal["STEALTH_ACCUMULATION", "INTIMATION_DRIFT", "BINARY_EVENT_HOLD"] | None = None
    base_dol: float | None = Field(default=None, gt=0.0, description="Degree of Operating Leverage")
    revenue_weight: float | None = Field(
        default=None,
        gt=0.0,
        le=1.0,
        description="Share of consolidated revenue observable via alt-data",
    )
    base_pi: float | None = Field(
        default=None,
        gt=0.0,
        description="Structural transmission multiplier DOL * revenue_weight",
    )
    fifo_lag_days: int = Field(
        default=45,
        ge=0,
        le=120,
        description="FIFO inventory-to-COGS lag in calendar days",
    )
    tier1_weight: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
        description="Tier-1 Metro vs Tier-2 Bharat demand stratification weight",
    )
    iec_codes: list[str] = Field(
        default_factory=list,
        description="Consignee IEC codes isolating company-specific BOM imports",
    )
    bom_weights: dict[str, float] = Field(
        default_factory=dict,
        description="Canonical HS code -> COGS weight mapping",
    )


class RegulatoryPayload(ContractBase):
    """Payload for QCO, anti-dumping duty, or safeguard duty actions."""

    catalyst_type: Literal[CatalystType.REGULATORY_QCO_ADD] = CatalystType.REGULATORY_QCO_ADD
    authority: Literal["DGTR", "BIS", "DGFT", "MOEF"]
    measure_type: Literal["QCO", "ANTI_DUMPING", "SAFEGUARD_DUTY"]
    hs_codes: list[str] = Field(min_length=1)
    enforcement_date: date | None = None
    regulatory_stage: Literal[
        "INITIATION",
        "PRELIM_FINDINGS",
        "FINAL_FINDINGS",
        "CBIC_IMPOSED",
        "QCO_NOTIFIED",
        "QCO_ENFORCED",
        "QCO_DEFERRED",
        "SUNSET_REVIEW",
    ] | None = None
    measure_status: Literal["ACTIVE", "PENDING", "DEFERRED", "RESCINDED", "SUPERSEDED"] = "ACTIVE"
    revenue_exposure_pct: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Estimated share of company revenue tied to Product Under Consideration",
    )
    target_countries: list[str] = Field(
        default_factory=list,
        description="Countries targeted by ADD/QCO investigation",
    )
    company_role: Literal["DOMESTIC_PRODUCER", "DOWNSTREAM_USER"] = "DOMESTIC_PRODUCER"


class CapexPayload(ContractBase):
    """Payload for industrial capex or plant commissioning milestones."""

    catalyst_type: Literal[CatalystType.CAPEX_COMMISSIONING] = CatalystType.CAPEX_COMMISSIONING
    project_name: str = Field(min_length=1)
    capex_inr_cr: float = Field(gt=0.0)
    capacity_addition_pct: float = Field(gt=0.0)
    plant_location: str = Field(min_length=1)
    project_id: str | None = None
    capex_stage: Literal[
        "ANNOUNCED",
        "EC_APPLIED",
        "EC_GRANTED",
        "CTE_GRANTED",
        "MACHINERY_IMPORTED",
        "CTO_GRANTED",
        "COMMISSIONED",
        "DELAYED",
    ] | None = None
    plant_state: str | None = None
    guided_cod: date | None = None
    cto_issue_date: date | None = None
    expected_asset_turn: float | None = Field(default=None, gt=0.0)
    trailing_annual_rev_cr: float | None = Field(default=None, gt=0.0)
    cwip_to_gross_block_pct: float | None = Field(default=None, ge=0.0)
    requires_ec_clearance: bool = True
    requires_imported_machinery: bool = True
    iec_codes: list[str] = Field(default_factory=list)
    capex_hs_codes: list[str] = Field(
        default_factory=list,
        description="HS Ch. 84/85/90 capital goods codes",
    )
    feedstock_hs_codes: list[str] = Field(
        default_factory=list,
        description="Primary imported raw material/feedstock HS codes",
    )


class TenderPayload(ContractBase):
    """Payload for government/PSU tender awards."""

    catalyst_type: Literal[CatalystType.GOVT_TENDER_AWARD] = CatalystType.GOVT_TENDER_AWARD
    tender_id: str = Field(min_length=1)
    issuing_authority: str = Field(min_length=1)
    order_value_inr_cr: float = Field(gt=0.0)
    execution_months: int = Field(gt=0)
    tender_stage: Literal[
        "BID_OPENED_L1",
        "LOA_AWARDED",
        "EXECUTION_DISPUTE",
        "CANCELLED_RETENDER",
    ] | None = None
    counterparty_tier: Literal[
        "CENTRAL_PSU_DEFENSE",
        "MULTILATERAL_FUNDED",
        "STATE_DEPT_HIGH_STRESS",
        "MUNICIPAL_ULB",
    ] | None = None
    contract_pricing_type: Literal[
        "FIXED_PRICE",
        "WITH_PVC_ESCALATION",
        "ITEM_RATE",
        "HAM_BOT",
    ] | None = None
    authority_key: str | None = None
    department_estimate_inr_cr: float | None = Field(default=None, gt=0.0)
    qualified_bidder_count: int | None = Field(default=None, ge=1)
    trailing_annual_rev_cr: float | None = Field(default=None, gt=0.0)
    company_jv_share_pct: float = Field(default=100.0, gt=0.0, le=100.0)
    is_jv_consortium: bool = False


class SupplyLockinPayload(ContractBase):
    """Payload for anchor, PE, or index-rebalance supply lock-in expiries."""

    catalyst_type: Literal[CatalystType.SUPPLY_LOCKIN_EXPIRY] = CatalystType.SUPPLY_LOCKIN_EXPIRY
    subtype: Literal["ANCHOR_LOCKIN", "PE_LOCKIN", "INDEX_REBALANCE"]
    shares_unlocked_pct_float: float = Field(gt=0.0, le=100.0)
    lockin_stage: Literal[
        "PRE_EXPIRY_OVERHANG",
        "BLOCK_ABSORPTION_ACTIVE",
        "POST_EXPIRY_CLEARED",
        "INDEX_ANNOUNCED",
        "INDEX_EFFECTIVE",
    ] | None = None
    seller_archetype: Literal[
        "PE_VC_END_OF_LIFE",
        "PE_VC_EARLY_VINTAGE",
        "DII_ANCHOR_MF",
        "PROMOTER_HOLDCO",
        "PASSIVE_INDEX_FLOW",
    ] | None = None
    flow_direction: Literal["SUPPLY_OVERHANG", "PASSIVE_INFLOW", "PASSIVE_OUTFLOW"] = "SUPPLY_OVERHANG"
    holder_name: str | None = None
    fund_vintage_years: float | None = Field(default=None, ge=0.0)
    estimated_moic: float | None = Field(default=None, gt=0.0)
    estimated_flow_inr_cr: float | None = Field(default=None, gt=0.0)
    pct_total_equity: float | None = Field(default=None, gt=0.0, le=100.0)
    index_family: Literal[
        "MSCI_INDIA",
        "FTSE_ALL_WORLD",
        "NIFTY_50",
        "NIFTY_NEXT_50",
        "NIFTY_MIDCAP_150",
    ] | None = None


CatalystPayload = Annotated[
    Union[
        EarningsPayload,
        RegulatoryPayload,
        CapexPayload,
        TenderPayload,
        SupplyLockinPayload,
    ],
    Field(discriminator="catalyst_type"),
]


class CatalystEvent(ContractBase):
    """Canonical event contract emitted by Pillar 1 (Catalyst Registry)."""

    catalyst_id: str = Field(min_length=1)
    ticker: Ticker
    exchange: Literal["NSE", "BSE"]
    isin: str = Field(min_length=12, max_length=12)
    catalyst_type: CatalystType
    forcing_date: date
    date_confidence: DateConfidence
    title: str = Field(min_length=1)
    source_dataset_id: str = Field(min_length=1)
    source_url: str = Field(min_length=1)
    payload: CatalystPayload

    @model_validator(mode="after")
    def _validate_payload_matches_type(self) -> "CatalystEvent":
        if self.catalyst_type != self.payload.catalyst_type:
            raise ValueError(
                f"catalyst_type '{self.catalyst_type}' does not match payload.catalyst_type '{self.payload.catalyst_type}'"
            )
        return self
