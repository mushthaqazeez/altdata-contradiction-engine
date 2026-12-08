"""Deterministic seed updaters used ONLY when --smoke-test is enabled."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import polars as pl

from open_data_lake.updaters.base import BaseDatasetUpdater


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_parquet(path: Path, df: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        df.write_parquet(tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class SmokeCustomsBoeUpdater(BaseDatasetUpdater):
    """Seeds deterministic Customs BoE monthly import volumes (HS 39041090 PVC Resin)."""

    dataset_id = "customs_boe_imports"
    source_name = "SMOKE_CBIC_CUSTOMS_BOE"
    file_format = "parquet"
    relative_path = "customs_boe_imports.parquet"
    freshness_ttl_hours = 24

    def update(self, store_dir: Path, as_of_utc: datetime) -> tuple[Path, int]:
        rows = [
            {"ticker": "FINPIPE", "hs_code": "39041090", "period": "2026-04", "import_volume_kt": 24.0, "is_latest": False},
            {"ticker": "FINPIPE", "hs_code": "39041090", "period": "2026-05", "import_volume_kt": 25.5, "is_latest": False},
            {"ticker": "FINPIPE", "hs_code": "39041090", "period": "2026-06", "import_volume_kt": 23.8, "is_latest": False},
            {"ticker": "FINPIPE", "hs_code": "39041090", "period": "2026-07", "import_volume_kt": 26.1, "is_latest": False},
            {"ticker": "FINPIPE", "hs_code": "39041090", "period": "2026-08", "import_volume_kt": 24.9, "is_latest": False},
            {"ticker": "FINPIPE", "hs_code": "39041090", "period": "2026-09", "import_volume_kt": 25.2, "is_latest": False},
            {"ticker": "FINPIPE", "hs_code": "39041090", "period": "2026-10", "import_volume_kt": 24.5, "is_latest": False},
            # Massive front-loading surge prior to QCO/ADD enforcement
            {"ticker": "FINPIPE", "hs_code": "39041090", "period": "2026-11", "import_volume_kt": 68.4, "is_latest": True},
        ]
        df = pl.DataFrame(rows)
        out_path = store_dir / self.relative_path
        _atomic_write_parquet(out_path, df)
        return out_path, df.height


class SmokePowerTelemetryUpdater(BaseDatasetUpdater):
    """Seeds deterministic plant power/utilization telemetry for commissioned capex."""

    dataset_id = "industrial_power_telemetry"
    source_name = "SMOKE_CEA_GRID_TELEMETRY"
    file_format = "parquet"
    relative_path = "industrial_power_telemetry.parquet"
    freshness_ttl_hours = 24

    def update(self, store_dir: Path, as_of_utc: datetime) -> tuple[Path, int]:
        rows = [
            {"ticker": "JINDALSTEL", "plant": "Angul_Phase2_HSM", "period": "2026-04", "utilization_pct": 42.0, "is_latest": False},
            {"ticker": "JINDALSTEL", "plant": "Angul_Phase2_HSM", "period": "2026-05", "utilization_pct": 44.5, "is_latest": False},
            {"ticker": "JINDALSTEL", "plant": "Angul_Phase2_HSM", "period": "2026-06", "utilization_pct": 46.0, "is_latest": False},
            {"ticker": "JINDALSTEL", "plant": "Angul_Phase2_HSM", "period": "2026-07", "utilization_pct": 43.8, "is_latest": False},
            {"ticker": "JINDALSTEL", "plant": "Angul_Phase2_HSM", "period": "2026-08", "utilization_pct": 45.2, "is_latest": False},
            {"ticker": "JINDALSTEL", "plant": "Angul_Phase2_HSM", "period": "2026-09", "utilization_pct": 44.1, "is_latest": False},
            {"ticker": "JINDALSTEL", "plant": "Angul_Phase2_HSM", "period": "2026-10", "utilization_pct": 45.5, "is_latest": False},
            # Rapid grid power ramp indicating ahead-of-consensus commissioning utilization
            {"ticker": "JINDALSTEL", "plant": "Angul_Phase2_HSM", "period": "2026-11", "utilization_pct": 84.6, "is_latest": True},
        ]
        df = pl.DataFrame(rows)
        out_path = store_dir / self.relative_path
        _atomic_write_parquet(out_path, df)
        return out_path, df.height


class SmokeMarketPositioningUpdater(BaseDatasetUpdater):
    """Seeds deterministic pre-catalyst alpha_15d and DAR_Z positioning metrics."""

    dataset_id = "market_positioning_snapshots"
    source_name = "SMOKE_NSE_BHAVCOPY_DERIVED"
    file_format = "parquet"
    relative_path = "market_positioning_snapshots.parquet"
    freshness_ttl_hours = 24

    def update(self, store_dir: Path, as_of_utc: datetime) -> tuple[Path, int]:
        as_of_str = as_of_utc.date().isoformat()
        rows = [
            {"ticker": "FINPIPE", "as_of_date": as_of_str, "alpha_15d_pct": 3.8, "dar_zscore": 1.40},
            {"ticker": "JINDALSTEL", "as_of_date": as_of_str, "alpha_15d_pct": 1.8, "dar_zscore": 2.45},
            {"ticker": "TRENT", "as_of_date": as_of_str, "alpha_15d_pct": 4.1, "dar_zscore": 0.60},
        ]
        df = pl.DataFrame(rows)
        out_path = store_dir / self.relative_path
        _atomic_write_parquet(out_path, df)
        return out_path, df.height


class SmokeCatalystAnnouncementsUpdater(BaseDatasetUpdater):
    """Seeds deterministic NSE corporate announcement records for smoke testing."""

    dataset_id = "nse_corporate_announcements"
    source_name = "SMOKE_NSE_CORP_FILINGS"
    file_format = "json"
    relative_path = "nse_corporate_announcements.json"
    freshness_ttl_hours = 24

    def update(self, store_dir: Path, as_of_utc: datetime) -> tuple[Path, int]:
        records = [
            {
                "announcement_id": "NSE-2026-CAPEX-001",
                "ticker": "JINDALSTEL",
                "exchange": "NSE",
                "isin": "INE749A01030",
                "category": "CAPEX_COMMISSIONING",
                "forcing_date": "2026-12-10",
                "title": "Commercial Commissioning of Angul Phase-2 Hot Strip Mill",
                "project_name": "Angul Phase-2 Hot Strip Mill",
                "capex_inr_cr": 7500.0,
                "capacity_addition_pct": 35.0,
                "plant_location": "Angul, Odisha",
                "source_url": "https://www.nseindia.com/announcements/smoke-jindalstel-capex",
            },
            {
                "announcement_id": "NSE-2026-EARN-001",
                "ticker": "TRENT",
                "exchange": "NSE",
                "isin": "INE849A01020",
                "category": "EARNINGS_PRINT",
                "forcing_date": "2026-12-18",
                "title": "Q3FY27 Unaudited Financial Results Board Meeting",
                "fiscal_quarter": "Q3FY27",
                "is_annual_audit": False,
                "source_url": "https://www.nseindia.com/announcements/smoke-trent-q3",
            },
        ]
        out_path = store_dir / self.relative_path
        _atomic_write_json(out_path, records)
        return out_path, len(records)


class SmokeDgtrNotificationsUpdater(BaseDatasetUpdater):
    """Seeds deterministic DGTR/BIS regulatory gazette notifications for smoke testing."""

    dataset_id = "dgtr_notifications_feed"
    source_name = "SMOKE_DGTR_GAZETTE"
    file_format = "json"
    relative_path = "dgtr_notifications_feed.json"
    freshness_ttl_hours = 48

    def update(self, store_dir: Path, as_of_utc: datetime) -> tuple[Path, int]:
        records = [
            {
                "notification_id": "DGTR-2026-PVC-01",
                "ticker": "FINPIPE",
                "exchange": "NSE",
                "isin": "INE183A01024",
                "forcing_date": "2026-12-05",
                "title": "Anti-Dumping Duty & QCO Enforcement on Suspension PVC Resin",
                "authority": "DGTR",
                "measure_type": "ANTI_DUMPING",
                "hs_codes": ["39041090"],
                "enforcement_date": "2026-12-05",
                "source_url": "https://www.dgtr.gov.in/smoke-pvc-resin-add",
            }
        ]
        out_path = store_dir / self.relative_path
        _atomic_write_json(out_path, records)
        return out_path, len(records)


def get_smoke_updaters() -> list[BaseDatasetUpdater]:
    """Return all deterministic smoke-test seed updaters."""
    return [
        SmokeCustomsBoeUpdater(),
        SmokePowerTelemetryUpdater(),
        SmokeMarketPositioningUpdater(),
        SmokeCatalystAnnouncementsUpdater(),
        SmokeDgtrNotificationsUpdater(),
    ]
