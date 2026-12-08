"""Dataset updater exports for live market spine, Option A regulatory, and smoke-test modes."""

from __future__ import annotations

from pathlib import Path

from open_data_lake.updaters.base import BaseDatasetUpdater, iter_inbox_files
from open_data_lake.updaters.bis_qco_registry import BisQcoRegistryUpdater
from open_data_lake.updaters.capex_project_mapping import CapexProjectMappingUpdater
from open_data_lake.updaters.counterparty_payment_health import CounterpartyPaymentHealthUpdater
from open_data_lake.updaters.cppp_gem_bid_sheets import CpppGemBidSheetsUpdater
from open_data_lake.updaters.customs_import_flows import CustomsImportFlowsUpdater
from open_data_lake.updaters.demand_pricing_telemetry import DemandPricingTelemetryUpdater
from open_data_lake.updaters.dgtr_trade_remedies import DgtrTradeRemediesUpdater
from open_data_lake.updaters.earnings_universe_specs import EarningsUniverseSpecsUpdater
from open_data_lake.updaters.equity_master import EquityMasterUpdater
from open_data_lake.updaters.exchange_announcements import ExchangeAnnouncementsUpdater
from open_data_lake.updaters.hs_equity_mapping import HsEquityMappingUpdater
from open_data_lake.updaters.index_rebalance_events import IndexRebalanceEventsUpdater
from open_data_lake.updaters.nse_bhavcopy_delivery import NseBhavcopyDeliveryUpdater
from open_data_lake.updaters.nse_board_meetings import NseBoardMeetingsUpdater
from open_data_lake.updaters.nse_bulk_block_deals import NseBulkBlockDealsUpdater
from open_data_lake.updaters.nse_index_eod import NseIndexEodUpdater
from open_data_lake.updaters.parivesh_ec_clearances import PariveshEcClearancesUpdater
from open_data_lake.updaters.smoke_seed import (
    SmokeCatalystAnnouncementsUpdater,
    SmokeCustomsBoeUpdater,
    SmokeDgtrNotificationsUpdater,
    SmokeMarketPositioningUpdater,
    SmokePowerTelemetryUpdater,
    get_smoke_updaters,
)
from open_data_lake.updaters.spcb_cto_clearances import SpcbCtoClearancesUpdater
from open_data_lake.updaters.supply_lockin_calendar import SupplyLockinCalendarUpdater
from open_data_lake.updaters.tender_entity_mapping import TenderEntityMappingUpdater


def get_live_updaters(
    lookback_days: int = 130,
    ann_days: int = 30,
    inbox_dir: Path | None = None,
    config_dir: Path | None = None,
    full_backfill: bool = False,
) -> list[BaseDatasetUpdater]:
    """Return all live Pillar 4 dataset updaters in dependency order."""
    return [
        EquityMasterUpdater(inbox_dir=inbox_dir, config_dir=config_dir),
        NseBhavcopyDeliveryUpdater(
            lookback_days=lookback_days,
            inbox_dir=inbox_dir,
            full_backfill=full_backfill,
        ),
        NseIndexEodUpdater(
            lookback_days=lookback_days,
            inbox_dir=inbox_dir,
            full_backfill=full_backfill,
        ),
        ExchangeAnnouncementsUpdater(ann_days=ann_days, inbox_dir=inbox_dir),
        HsEquityMappingUpdater(config_dir=config_dir),
        DgtrTradeRemediesUpdater(inbox_dir=inbox_dir),
        BisQcoRegistryUpdater(inbox_dir=inbox_dir),
        CustomsImportFlowsUpdater(inbox_dir=inbox_dir, config_dir=config_dir),
        CapexProjectMappingUpdater(config_dir=config_dir),
        PariveshEcClearancesUpdater(inbox_dir=inbox_dir),
        SpcbCtoClearancesUpdater(inbox_dir=inbox_dir),
        TenderEntityMappingUpdater(config_dir=config_dir),
        CounterpartyPaymentHealthUpdater(config_dir=config_dir, inbox_dir=inbox_dir),
        CpppGemBidSheetsUpdater(inbox_dir=inbox_dir),
        SupplyLockinCalendarUpdater(inbox_dir=inbox_dir, config_dir=config_dir),
        IndexRebalanceEventsUpdater(inbox_dir=inbox_dir, config_dir=config_dir),
        NseBulkBlockDealsUpdater(inbox_dir=inbox_dir, config_dir=config_dir),
        EarningsUniverseSpecsUpdater(config_dir=config_dir),
        NseBoardMeetingsUpdater(inbox_dir=inbox_dir),
        DemandPricingTelemetryUpdater(inbox_dir=inbox_dir),
    ]


__all__ = [
    "BaseDatasetUpdater",
    "BisQcoRegistryUpdater",
    "CapexProjectMappingUpdater",
    "CounterpartyPaymentHealthUpdater",
    "CpppGemBidSheetsUpdater",
    "CustomsImportFlowsUpdater",
    "DemandPricingTelemetryUpdater",
    "DgtrTradeRemediesUpdater",
    "EarningsUniverseSpecsUpdater",
    "EquityMasterUpdater",
    "ExchangeAnnouncementsUpdater",
    "HsEquityMappingUpdater",
    "IndexRebalanceEventsUpdater",
    "NseBhavcopyDeliveryUpdater",
    "NseBoardMeetingsUpdater",
    "NseBulkBlockDealsUpdater",
    "NseIndexEodUpdater",
    "PariveshEcClearancesUpdater",
    "SmokeCatalystAnnouncementsUpdater",
    "SmokeCustomsBoeUpdater",
    "SmokeDgtrNotificationsUpdater",
    "SmokeMarketPositioningUpdater",
    "SmokePowerTelemetryUpdater",
    "SpcbCtoClearancesUpdater",
    "SupplyLockinCalendarUpdater",
    "TenderEntityMappingUpdater",
    "get_live_updaters",
    "get_smoke_updaters",
    "iter_inbox_files",
]
