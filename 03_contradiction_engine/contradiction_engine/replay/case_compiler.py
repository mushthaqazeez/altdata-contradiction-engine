"""Isolated real-CSV case compiler and 4 calibrated Indian regulatory replay fixtures."""

from __future__ import annotations

import csv
import hashlib
import io
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from contracts import (
    AssumptionClaim,
    CapexPayload,
    CatalystEvent,
    CatalystType,
    DataCatalog,
    DatasetManifest,
    DateConfidence,
    EarningsPayload,
    MarketExpectation,
    MarketPositioningSnapshot,
    RegulatoryPayload,
    SupplyLockinPayload,
    TenderPayload,
    VerificationStatus,
    write_model_atomic,
    write_model_list_atomic,
)
from contradiction_engine.replay.models import (
    DatedCatalystSnapshot,
    DatedExpectationSnapshot,
    ReplayCaseSpec,
)

UNIT_MULTIPLIERS: dict[str, tuple[str, float]] = {
    "KGS": ("MTS", 0.001),
    "KG": ("MTS", 0.001),
    "MTS": ("MTS", 1.0),
    "MT": ("MTS", 1.0),
    "TON": ("MTS", 1.0),
    "TONS": ("MTS", 1.0),
    "NOS": ("NOS", 1.0),
}

NULL_TOKENS = frozenset({"", "-", "--", "NA", "N/A", "NULL", "NONE"})


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def _atomic_write_yaml(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _parse_csv_rows(csv_text: str) -> list[dict[str, str]]:
    cleaned = csv_text.lstrip("\ufeff").strip()
    if not cleaned:
        return []
    reader = csv.DictReader(io.StringIO(cleaned))
    if reader.fieldnames is None:
        return []
    fields = [f.strip() if f is not None else "" for f in reader.fieldnames]
    rows: list[dict[str, str]] = []
    for raw in reader:
        row = {
            norm: (raw.get(orig) or "").strip()
            for orig, norm in zip(reader.fieldnames, fields)
            if norm
        }
        if any(row.values()):
            rows.append(row)
    return rows


def _clean_float(val: str | None) -> float | None:
    if val is None:
        return None
    s = val.strip().replace(",", "")
    if s.upper() in NULL_TOKENS:
        return None
    return float(s)


def _clean_int(val: str | None) -> int | None:
    f = _clean_float(val)
    return int(f) if f is not None else None


def _parse_date_flex(val: str) -> date:
    s = val.strip()
    for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d-%m-%Y", "%d/%m/%Y", "%Y-%m"):
        try:
            d = datetime.strptime(s, fmt).date()
            return d.replace(day=1) if fmt == "%Y-%m" else d
        except ValueError:
            continue
    raise ValueError(f"Unrecognized date format in raw CSV: {val!r}")


def compile_case_from_raw_csvs(case_dir: Path, now_utc: datetime | None = None) -> DataCatalog:
    """Compile raw_inputs/{bhavcopy,index,customs}/*.csv into isolated store/ Parquets + catalog.json."""
    spec_path = case_dir / "case_spec.yaml"
    if not spec_path.exists():
        raise FileNotFoundError(f"Missing case_spec.yaml at {spec_path}")
    ReplayCaseSpec.model_validate(yaml.safe_load(spec_path.read_text(encoding="utf-8")))

    raw_dir = case_dir / "raw_inputs"
    store_dir = case_dir / "store"
    store_dir.mkdir(parents=True, exist_ok=True)
    ts = now_utc or datetime.now(timezone.utc)

    # 1. Bhavcopy CSVs
    bhav_rows: list[dict[str, Any]] = []
    for csv_path in sorted((raw_dir / "bhavcopy").glob("*.csv")) if (raw_dir / "bhavcopy").exists() else []:
        for row in _parse_csv_rows(csv_path.read_text(encoding="utf-8", errors="replace")):
            series = (row.get("SERIES") or "EQ").upper()
            if series != "EQ":
                continue
            ticker = (row.get("SYMBOL") or "").upper()
            if not ticker:
                continue
            bhav_rows.append(
                {
                    "trade_date": _parse_date_flex(row["DATE1"]),
                    "ticker": ticker,
                    "series": "EQ",
                    "open_price": _clean_float(row.get("OPEN_PRICE")),
                    "high_price": _clean_float(row.get("HIGH_PRICE")),
                    "low_price": _clean_float(row.get("LOW_PRICE")),
                    "close_price": _clean_float(row.get("CLOSE_PRICE")),
                    "prev_close": _clean_float(row.get("PREV_CLOSE")),
                    "total_traded_qty": _clean_int(row.get("TTL_TRD_QNTY")),
                    "turnover_lacs": _clean_float(row.get("TURNOVER_LACS")),
                    "delivery_qty": _clean_int(row.get("DELIV_QTY")),
                    "delivery_pct": _clean_float(row.get("DELIV_PER")),
                }
            )
    bhav_schema = {
        "trade_date": pl.Date,
        "ticker": pl.Utf8,
        "series": pl.Utf8,
        "open_price": pl.Float64,
        "high_price": pl.Float64,
        "low_price": pl.Float64,
        "close_price": pl.Float64,
        "prev_close": pl.Float64,
        "total_traded_qty": pl.Int64,
        "turnover_lacs": pl.Float64,
        "delivery_qty": pl.Int64,
        "delivery_pct": pl.Float64,
    }
    bhav_df = (
        pl.DataFrame(bhav_rows, schema=bhav_schema).unique(subset=["trade_date", "ticker"], keep="last").sort(["ticker", "trade_date"])
        if bhav_rows
        else pl.DataFrame(schema=bhav_schema)
    )
    bhav_path = store_dir / "nse_bhavcopy_delivery.parquet"
    _atomic_write_parquet(bhav_path, bhav_df)

    # 2. Index CSVs
    idx_rows: list[dict[str, Any]] = []
    for csv_path in sorted((raw_dir / "index").glob("*.csv")) if (raw_dir / "index").exists() else []:
        for row in _parse_csv_rows(csv_path.read_text(encoding="utf-8", errors="replace")):
            name = (row.get("Index Name") or row.get("INDEX NAME") or "").upper()
            close_v = _clean_float(row.get("Closing Index Value") or row.get("CLOSING INDEX VALUE"))
            if not name or close_v is None:
                continue
            idx_rows.append(
                {
                    "trade_date": _parse_date_flex(row.get("Index Date") or row.get("INDEX DATE") or ""),
                    "index_name": name,
                    "close_value": close_v,
                    "pct_change": _clean_float(row.get("Change(%)") or row.get("CHANGE(%)")),
                }
            )
    idx_schema = {
        "trade_date": pl.Date,
        "index_name": pl.Utf8,
        "close_value": pl.Float64,
        "pct_change": pl.Float64,
    }
    idx_df = (
        pl.DataFrame(idx_rows, schema=idx_schema).unique(subset=["trade_date", "index_name"], keep="last").sort(["index_name", "trade_date"])
        if idx_rows
        else pl.DataFrame(schema=idx_schema)
    )
    idx_path = store_dir / "nse_index_eod.parquet"
    _atomic_write_parquet(idx_path, idx_df)

    # 3. Customs CSVs
    cust_rows: list[dict[str, Any]] = []
    for csv_path in sorted((raw_dir / "customs").glob("*.csv")) if (raw_dir / "customs").exists() else []:
        for row in _parse_csv_rows(csv_path.read_text(encoding="utf-8", errors="replace")):
            hs = (row.get("hs_code") or row.get("HS_CODE") or "").strip()
            if not hs:
                continue
            gran = (row.get("granularity") or "MONTHLY_DGCIS").upper()
            raw_unit = (row.get("unit") or "MTS").upper()
            target_unit, mult = UNIT_MULTIPLIERS.get(raw_unit, (raw_unit, 1.0))
            qty = (_clean_float(row.get("quantity")) or 0.0) * mult
            val_usd = _clean_float(row.get("assessable_value_usd")) or 0.0
            cust_rows.append(
                {
                    "granularity": gran,
                    "period_date": _parse_date_flex(row["period_date"]),
                    "hs_code": hs,
                    "raw_hs_code": hs,
                    "country_of_origin": (row.get("country_of_origin") or "UNKNOWN").upper(),
                    "port_of_destination": row.get("port_of_destination") or None,
                    "importer_iec": row.get("importer_iec") or None,
                    "quantity": round(qty, 6),
                    "unit": target_unit,
                    "assessable_value_usd": round(val_usd, 4),
                    "unit_cif_usd": round(val_usd / qty, 4) if qty > 0 else 0.0,
                    "source_tier": "REAL_HISTORICAL_CSV",
                }
            )
    cust_schema = {
        "granularity": pl.Utf8,
        "period_date": pl.Date,
        "hs_code": pl.Utf8,
        "raw_hs_code": pl.Utf8,
        "country_of_origin": pl.Utf8,
        "port_of_destination": pl.Utf8,
        "importer_iec": pl.Utf8,
        "quantity": pl.Float64,
        "unit": pl.Utf8,
        "assessable_value_usd": pl.Float64,
        "unit_cif_usd": pl.Float64,
        "source_tier": pl.Utf8,
    }
    cust_df = (
        pl.DataFrame(cust_rows, schema=cust_schema).sort(["hs_code", "period_date", "country_of_origin"])
        if cust_rows
        else pl.DataFrame(schema=cust_schema)
    )
    cust_path = store_dir / "customs_import_flows.parquet"
    _atomic_write_parquet(cust_path, cust_df)

    manifests = {
        "nse_bhavcopy_delivery": DatasetManifest(
            dataset_id="nse_bhavcopy_delivery",
            source_name="CASE_RAW_CSV",
            file_format="parquet",
            relative_path="nse_bhavcopy_delivery.parquet",
            last_updated_utc=ts,
            freshness_ttl_hours=36,
            row_count=bhav_df.height,
            sha256_checksum=_sha256_file(bhav_path),
        ),
        "nse_index_eod": DatasetManifest(
            dataset_id="nse_index_eod",
            source_name="CASE_RAW_CSV",
            file_format="parquet",
            relative_path="nse_index_eod.parquet",
            last_updated_utc=ts,
            freshness_ttl_hours=36,
            row_count=idx_df.height,
            sha256_checksum=_sha256_file(idx_path),
        ),
        "customs_import_flows": DatasetManifest(
            dataset_id="customs_import_flows",
            source_name="CASE_RAW_CSV",
            file_format="parquet",
            relative_path="customs_import_flows.parquet",
            last_updated_utc=ts,
            freshness_ttl_hours=72,
            row_count=cust_df.height,
            sha256_checksum=_sha256_file(cust_path),
        ),
    }

    # 4. Optional Parivesh EC CSVs
    parivesh_dir = raw_dir / "parivesh"
    if parivesh_dir.exists() and list(parivesh_dir.glob("*.csv")):
        ec_rows: list[dict[str, Any]] = []
        for csv_path in sorted(parivesh_dir.glob("*.csv")):
            for row in _parse_csv_rows(csv_path.read_text(encoding="utf-8", errors="replace")):
                ec_rows.append(
                    {
                        "proposal_no": row["proposal_no"],
                        "project_id": row.get("project_id") or None,
                        "company_name": row["company_name"].upper(),
                        "project_name": row["project_name"],
                        "plant_state": (row.get("plant_state") or "UNKNOWN").upper(),
                        "sector_category": row.get("sector_category") or "IND-2",
                        "stage": row["stage"].upper(),
                        "stage_date": _parse_date_flex(row["stage_date"]),
                        "approved_capacity_text": row.get("approved_capacity_text") or None,
                        "source_url": row.get("source_url") or None,
                    }
                )
        ec_schema = {
            "proposal_no": pl.Utf8,
            "project_id": pl.Utf8,
            "company_name": pl.Utf8,
            "project_name": pl.Utf8,
            "plant_state": pl.Utf8,
            "sector_category": pl.Utf8,
            "stage": pl.Utf8,
            "stage_date": pl.Date,
            "approved_capacity_text": pl.Utf8,
            "source_url": pl.Utf8,
        }
        ec_df = pl.DataFrame(ec_rows, schema=ec_schema) if ec_rows else pl.DataFrame(schema=ec_schema)
        ec_path = store_dir / "parivesh_ec_clearances.parquet"
        _atomic_write_parquet(ec_path, ec_df)
        manifests["parivesh_ec_clearances"] = DatasetManifest(
            dataset_id="parivesh_ec_clearances",
            source_name="CASE_RAW_CSV",
            file_format="parquet",
            relative_path="parivesh_ec_clearances.parquet",
            last_updated_utc=ts,
            freshness_ttl_hours=72,
            row_count=ec_df.height,
            sha256_checksum=_sha256_file(ec_path),
        )

    # 5. Optional SPCB CTO/CTE CSVs
    spcb_dir = raw_dir / "spcb"
    if spcb_dir.exists() and list(spcb_dir.glob("*.csv")):
        spcb_rows: list[dict[str, Any]] = []
        for csv_path in sorted(spcb_dir.glob("*.csv")):
            for row in _parse_csv_rows(csv_path.read_text(encoding="utf-8", errors="replace")):
                spcb_rows.append(
                    {
                        "consent_id": row["consent_id"],
                        "project_id": row.get("project_id") or None,
                        "state_pcb": (row.get("state_pcb") or "OCMMS").upper(),
                        "consent_type": row["consent_type"].upper(),
                        "company_name": row["company_name"].upper(),
                        "plant_location": row.get("plant_location") or "",
                        "plant_state": (row.get("plant_state") or "UNKNOWN").upper(),
                        "status": row["status"].upper(),
                        "issue_date": _parse_date_flex(row["issue_date"]),
                        "valid_until": _parse_date_flex(row["valid_until"]) if row.get("valid_until") else None,
                        "approved_capacity_text": row.get("approved_capacity_text") or None,
                        "source_url": row.get("source_url") or None,
                    }
                )
        spcb_schema = {
            "consent_id": pl.Utf8,
            "project_id": pl.Utf8,
            "state_pcb": pl.Utf8,
            "consent_type": pl.Utf8,
            "company_name": pl.Utf8,
            "plant_location": pl.Utf8,
            "plant_state": pl.Utf8,
            "status": pl.Utf8,
            "issue_date": pl.Date,
            "valid_until": pl.Date,
            "approved_capacity_text": pl.Utf8,
            "source_url": pl.Utf8,
        }
        spcb_df = pl.DataFrame(spcb_rows, schema=spcb_schema) if spcb_rows else pl.DataFrame(schema=spcb_schema)
        spcb_path = store_dir / "spcb_cto_clearances.parquet"
        _atomic_write_parquet(spcb_path, spcb_df)
        manifests["spcb_cto_clearances"] = DatasetManifest(
            dataset_id="spcb_cto_clearances",
            source_name="CASE_RAW_CSV",
            file_format="parquet",
            relative_path="spcb_cto_clearances.parquet",
            last_updated_utc=ts,
            freshness_ttl_hours=48,
            row_count=spcb_df.height,
            sha256_checksum=_sha256_file(spcb_path),
        )

    # 6. Optional Tenders CSVs
    tenders_dir = raw_dir / "tenders"
    if tenders_dir.exists() and list(tenders_dir.glob("*.csv")):
        t_rows: list[dict[str, Any]] = []
        for csv_path in sorted(tenders_dir.glob("*.csv")):
            for row in _parse_csv_rows(csv_path.read_text(encoding="utf-8", errors="replace")):
                l1_v = _clean_float(row.get("l1_bid_inr_cr")) or 0.0
                l2_v = _clean_float(row.get("l2_bid_inr_cr"))
                l3_v = _clean_float(row.get("l3_bid_inr_cr"))
                bid_dt = _parse_date_flex(row["bid_open_date"])
                loa_dt = _parse_date_flex(row["loa_date"]) if row.get("loa_date") else None
                stat_dt = _parse_date_flex(row["status_date"]) if row.get("status_date") else (loa_dt or bid_dt)
                t_rows.append(
                    {
                        "tender_id": row["tender_id"],
                        "portal": (row.get("portal") or "CPPP_GEPNIC").upper(),
                        "issuing_authority": row.get("issuing_authority") or "UNKNOWN",
                        "authority_key": row.get("authority_key") or None,
                        "counterparty_tier": row.get("counterparty_tier") or None,
                        "bid_open_date": bid_dt,
                        "loa_date": loa_dt,
                        "status_date": stat_dt,
                        "department_estimate_inr_cr": _clean_float(row.get("department_estimate_inr_cr")),
                        "qualified_bidder_count": _clean_int(row.get("qualified_bidder_count")),
                        "l1_bidder_name": row["l1_bidder_name"],
                        "l1_bid_inr_cr": l1_v,
                        "l2_bidder_name": row.get("l2_bidder_name") or None,
                        "l2_bid_inr_cr": l2_v,
                        "l3_bid_inr_cr": l3_v,
                        "median_bid_inr_cr": _clean_float(row.get("median_bid_inr_cr")),
                        "contract_pricing_type": row.get("contract_pricing_type") or None,
                        "is_jv_consortium": str(row.get("is_jv_consortium") or "").lower() in ("1", "true", "yes"),
                        "jv_share_pct": _clean_float(row.get("jv_share_pct")) or 100.0,
                        "execution_months": _clean_int(row.get("execution_months")),
                        "status": (row.get("status") or "L1_DECLARED").upper(),
                        "source_url": row.get("source_url") or None,
                    }
                )
        t_schema = {
            "tender_id": pl.Utf8,
            "portal": pl.Utf8,
            "issuing_authority": pl.Utf8,
            "authority_key": pl.Utf8,
            "counterparty_tier": pl.Utf8,
            "bid_open_date": pl.Date,
            "loa_date": pl.Date,
            "status_date": pl.Date,
            "department_estimate_inr_cr": pl.Float64,
            "qualified_bidder_count": pl.Int64,
            "l1_bidder_name": pl.Utf8,
            "l1_bid_inr_cr": pl.Float64,
            "l2_bidder_name": pl.Utf8,
            "l2_bid_inr_cr": pl.Float64,
            "l3_bid_inr_cr": pl.Float64,
            "median_bid_inr_cr": pl.Float64,
            "contract_pricing_type": pl.Utf8,
            "is_jv_consortium": pl.Boolean,
            "jv_share_pct": pl.Float64,
            "execution_months": pl.Int64,
            "status": pl.Utf8,
            "source_url": pl.Utf8,
        }
        t_df = pl.DataFrame(t_rows, schema=t_schema) if t_rows else pl.DataFrame(schema=t_schema)
        t_path = store_dir / "cppp_gem_bid_sheets.parquet"
        _atomic_write_parquet(t_path, t_df)
        manifests["cppp_gem_bid_sheets"] = DatasetManifest(
            dataset_id="cppp_gem_bid_sheets",
            source_name="CASE_RAW_CSV",
            file_format="parquet",
            relative_path="cppp_gem_bid_sheets.parquet",
            last_updated_utc=ts,
            freshness_ttl_hours=24,
            row_count=t_df.height,
            sha256_checksum=_sha256_file(t_path),
        )

    # 7. Optional Counterparty Health CSVs
    cp_dir = raw_dir / "counterparty"
    if cp_dir.exists() and list(cp_dir.glob("*.csv")):
        cp_rows: list[dict[str, Any]] = []
        for csv_path in sorted(cp_dir.glob("*.csv")):
            for row in _parse_csv_rows(csv_path.read_text(encoding="utf-8", errors="replace")):
                aliases = [a.strip().upper() for a in (row.get("authority_aliases") or "").split("|") if a.strip()]
                cp_rows.append(
                    {
                        "authority_key": row["authority_key"].upper(),
                        "authority_aliases": aliases,
                        "counterparty_tier": row["counterparty_tier"].upper(),
                        "avg_receivable_days": _clean_float(row.get("avg_receivable_days")) or 90.0,
                        "budget_payment_stress_score": _clean_float(row.get("budget_payment_stress_score")) or 50.0,
                        "alb_apsd_trigger_discount_pct": _clean_float(row.get("alb_apsd_trigger_discount_pct")) or 12.0,
                        "active_dispute_flag": str(row.get("active_dispute_flag") or "").lower() in ("1", "true", "yes"),
                    }
                )
        cp_schema = {
            "authority_key": pl.Utf8,
            "authority_aliases": pl.List(pl.Utf8),
            "counterparty_tier": pl.Utf8,
            "avg_receivable_days": pl.Float64,
            "budget_payment_stress_score": pl.Float64,
            "alb_apsd_trigger_discount_pct": pl.Float64,
            "active_dispute_flag": pl.Boolean,
        }
        cp_df = pl.DataFrame(cp_rows, schema=cp_schema) if cp_rows else pl.DataFrame(schema=cp_schema)
        cp_path = store_dir / "counterparty_payment_health.parquet"
        _atomic_write_parquet(cp_path, cp_df)
        manifests["counterparty_payment_health"] = DatasetManifest(
            dataset_id="counterparty_payment_health",
            source_name="CASE_RAW_CSV",
            file_format="parquet",
            relative_path="counterparty_payment_health.parquet",
            last_updated_utc=ts,
            freshness_ttl_hours=168,
            row_count=cp_df.height,
            sha256_checksum=_sha256_file(cp_path),
        )

    # 8. Optional Bulk/Block Deals CSVs
    deals_dir = raw_dir / "bulk_block"
    if deals_dir.exists() and list(deals_dir.glob("*.csv")):
        d_rows: list[dict[str, Any]] = []
        for csv_path in sorted(deals_dir.glob("*.csv")):
            for row in _parse_csv_rows(csv_path.read_text(encoding="utf-8", errors="replace")):
                qty = _clean_int(row.get("quantity"))
                px = _clean_float(row.get("trade_price"))
                if qty is None or px is None:
                    continue
                val_cr = _clean_float(row.get("deal_value_inr_cr"))
                if val_cr is None:
                    val_cr = round((float(qty) * float(px)) / 1e7, 6)
                prev_c = _clean_float(row.get("prev_close"))
                disc = _clean_float(row.get("discount_to_prev_close_pct"))
                if disc is None and prev_c is not None and prev_c > 0.0:
                    disc = round(((prev_c - float(px)) / prev_c) * 100.0, 4)
                d_rows.append(
                    {
                        "trade_date": _parse_date_flex(row["trade_date"]),
                        "ticker": row["ticker"].strip().upper(),
                        "deal_type": (row.get("deal_type") or "BLOCK").strip().upper(),
                        "client_name": row["client_name"].strip().upper(),
                        "client_archetype": (row.get("client_archetype") or "UNKNOWN").strip().upper(),
                        "side": row["side"].strip().upper(),
                        "quantity": qty,
                        "trade_price": px,
                        "deal_value_inr_cr": val_cr,
                        "prev_close": prev_c,
                        "discount_to_prev_close_pct": disc,
                    }
                )
        d_schema = {
            "trade_date": pl.Date,
            "ticker": pl.Utf8,
            "deal_type": pl.Utf8,
            "client_name": pl.Utf8,
            "client_archetype": pl.Utf8,
            "side": pl.Utf8,
            "quantity": pl.Int64,
            "trade_price": pl.Float64,
            "deal_value_inr_cr": pl.Float64,
            "prev_close": pl.Float64,
            "discount_to_prev_close_pct": pl.Float64,
        }
        d_df = pl.DataFrame(d_rows, schema=d_schema) if d_rows else pl.DataFrame(schema=d_schema)
        d_path = store_dir / "nse_bulk_block_deals.parquet"
        _atomic_write_parquet(d_path, d_df)
        manifests["nse_bulk_block_deals"] = DatasetManifest(
            dataset_id="nse_bulk_block_deals",
            source_name="CASE_RAW_CSV",
            file_format="parquet",
            relative_path="nse_bulk_block_deals.parquet",
            last_updated_utc=ts,
            freshness_ttl_hours=24,
            row_count=d_df.height,
            sha256_checksum=_sha256_file(d_path),
        )

    # 9. Optional Demand Pricing Telemetry CSVs
    dem_dir = raw_dir / "demand_telemetry"
    if dem_dir.exists() and list(dem_dir.glob("*.csv")):
        dem_rows: list[dict[str, Any]] = []
        for csv_path in sorted(dem_dir.glob("*.csv")):
            for row in _parse_csv_rows(csv_path.read_text(encoding="utf-8", errors="replace")):
                obs_raw = row.get("obs_date")
                tk_raw = row.get("ticker")
                ch_raw = row.get("channel")
                if not obs_raw or not tk_raw or not ch_raw:
                    continue
                dem_rows.append(
                    {
                        "obs_date": _parse_date_flex(obs_raw),
                        "ticker": tk_raw.strip().upper(),
                        "channel": ch_raw.strip().upper(),
                        "region_tier": (row.get("region_tier") or "ALL_INDIA").strip().upper(),
                        "sku_or_asin": (row.get("sku_or_asin") or "DEFAULT").strip(),
                        "raw_bsr": _clean_float(row.get("raw_bsr")),
                        "stockout_pct": _clean_float(row.get("stockout_pct")),
                        "dispatch_volume": _clean_float(row.get("dispatch_volume")),
                        "mrp_inr": _clean_float(row.get("mrp_inr")),
                        "realized_price_inr": _clean_float(row.get("realized_price_inr")),
                        "proxy_weight": _clean_float(row.get("proxy_weight")) or 1.0,
                    }
                )
        dem_schema = {
            "obs_date": pl.Date,
            "ticker": pl.Utf8,
            "channel": pl.Utf8,
            "region_tier": pl.Utf8,
            "sku_or_asin": pl.Utf8,
            "raw_bsr": pl.Float64,
            "stockout_pct": pl.Float64,
            "dispatch_volume": pl.Float64,
            "mrp_inr": pl.Float64,
            "realized_price_inr": pl.Float64,
            "proxy_weight": pl.Float64,
        }
        dem_df = pl.DataFrame(dem_rows, schema=dem_schema) if dem_rows else pl.DataFrame(schema=dem_schema)
        dem_path = store_dir / "demand_pricing_telemetry.parquet"
        _atomic_write_parquet(dem_path, dem_df)
        manifests["demand_pricing_telemetry"] = DatasetManifest(
            dataset_id="demand_pricing_telemetry",
            source_name="CASE_RAW_CSV",
            file_format="parquet",
            relative_path="demand_pricing_telemetry.parquet",
            last_updated_utc=ts,
            freshness_ttl_hours=48,
            row_count=dem_df.height,
            sha256_checksum=_sha256_file(dem_path),
        )

    catalog = DataCatalog(generated_at_utc=ts, datasets=manifests)
    write_model_atomic(store_dir / "catalog.json", catalog, DataCatalog)
    return catalog


def _iter_trading_days(start_dt: date, end_dt: date) -> list[date]:
    days: list[date] = []
    cur = start_dt
    while cur <= end_dt:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    return days


def _build_price_series(
    trading_days: list[date],
    ticker: str,
    benchmark_index: str,
    regime_shifts: list[tuple[date, float, float]],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Generate deterministic daily Bhavcopy & Index EOD bars with controlled post-eval drift."""
    # regime_shifts: sorted list of (start_date, daily_stock_ret, daily_bench_ret)
    bhav_rows: list[dict[str, Any]] = []
    idx_rows: list[dict[str, Any]] = []
    px = 500.0
    bench = 22000.0
    for td in trading_days:
        s_ret, b_ret = 0.0005, 0.0005
        for shift_dt, sr, br in regime_shifts:
            if td >= shift_dt:
                s_ret, b_ret = sr, br
        px = round(px * (1.0 + s_ret), 4)
        bench = round(bench * (1.0 + b_ret), 4)
        bhav_rows.append(
            {
                "trade_date": td,
                "ticker": ticker,
                "series": "EQ",
                "open_price": px,
                "high_price": px,
                "low_price": px,
                "close_price": px,
                "prev_close": px,
                "total_traded_qty": 150000,
                "turnover_lacs": 750.0,
                "delivery_qty": 75000,
                "delivery_pct": 50.0,
            }
        )
        idx_rows.append(
            {
                "trade_date": td,
                "index_name": benchmark_index,
                "close_value": bench,
                "pct_change": round(b_ret * 100.0, 3),
            }
        )
        if benchmark_index != "NIFTY 50":
            idx_rows.append(
                {
                    "trade_date": td,
                    "index_name": "NIFTY 50",
                    "close_value": bench,
                    "pct_change": round(b_ret * 100.0, 3),
                }
            )
    return pl.DataFrame(bhav_rows), pl.DataFrame(idx_rows)


def _write_isolated_case(
    case_dir: Path,
    spec: ReplayCaseSpec,
    catalysts: list[DatedCatalystSnapshot],
    expectations: list[DatedExpectationSnapshot],
    customs_rows: list[dict[str, Any]],
    bhav_df: pl.DataFrame,
    idx_df: pl.DataFrame,
    parivesh_df: pl.DataFrame | None = None,
    spcb_df: pl.DataFrame | None = None,
    tenders_df: pl.DataFrame | None = None,
    counterparty_df: pl.DataFrame | None = None,
    deals_df: pl.DataFrame | None = None,
    demand_df: pl.DataFrame | None = None,
) -> Path:
    store_dir = case_dir / "store"
    store_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc)

    _atomic_write_yaml(case_dir / "case_spec.yaml", spec.model_dump(mode="json"))
    write_model_list_atomic(case_dir / "catalysts_timeline.json", catalysts, DatedCatalystSnapshot)
    write_model_list_atomic(case_dir / "expectations_timeline.json", expectations, DatedExpectationSnapshot)

    cust_schema = {
        "granularity": pl.Utf8,
        "period_date": pl.Date,
        "hs_code": pl.Utf8,
        "raw_hs_code": pl.Utf8,
        "country_of_origin": pl.Utf8,
        "port_of_destination": pl.Utf8,
        "importer_iec": pl.Utf8,
        "quantity": pl.Float64,
        "unit": pl.Utf8,
        "assessable_value_usd": pl.Float64,
        "unit_cif_usd": pl.Float64,
        "source_tier": pl.Utf8,
    }
    cust_df = (
        pl.DataFrame(customs_rows).with_columns(
            pl.col("period_date").cast(pl.Date),
            pl.col("quantity").cast(pl.Float64),
            pl.col("assessable_value_usd").cast(pl.Float64),
            pl.col("unit_cif_usd").cast(pl.Float64),
        )
        if customs_rows
        else pl.DataFrame(schema=cust_schema)
    )

    bhav_path = store_dir / "nse_bhavcopy_delivery.parquet"
    idx_path = store_dir / "nse_index_eod.parquet"
    cust_path = store_dir / "customs_import_flows.parquet"

    _atomic_write_parquet(bhav_path, bhav_df)
    _atomic_write_parquet(idx_path, idx_df)
    _atomic_write_parquet(cust_path, cust_df)

    manifests = {
        "nse_bhavcopy_delivery": DatasetManifest(
            dataset_id="nse_bhavcopy_delivery",
            source_name="CALIBRATED_FIXTURE",
            file_format="parquet",
            relative_path="nse_bhavcopy_delivery.parquet",
            last_updated_utc=ts,
            freshness_ttl_hours=36,
            row_count=bhav_df.height,
            sha256_checksum=_sha256_file(bhav_path),
        ),
        "nse_index_eod": DatasetManifest(
            dataset_id="nse_index_eod",
            source_name="CALIBRATED_FIXTURE",
            file_format="parquet",
            relative_path="nse_index_eod.parquet",
            last_updated_utc=ts,
            freshness_ttl_hours=36,
            row_count=idx_df.height,
            sha256_checksum=_sha256_file(idx_path),
        ),
        "customs_import_flows": DatasetManifest(
            dataset_id="customs_import_flows",
            source_name="CALIBRATED_FIXTURE",
            file_format="parquet",
            relative_path="customs_import_flows.parquet",
            last_updated_utc=ts,
            freshness_ttl_hours=72,
            row_count=cust_df.height,
            sha256_checksum=_sha256_file(cust_path),
        ),
    }
    if parivesh_df is not None:
        ec_path = store_dir / "parivesh_ec_clearances.parquet"
        _atomic_write_parquet(ec_path, parivesh_df)
        manifests["parivesh_ec_clearances"] = DatasetManifest(
            dataset_id="parivesh_ec_clearances",
            source_name="CALIBRATED_FIXTURE",
            file_format="parquet",
            relative_path="parivesh_ec_clearances.parquet",
            last_updated_utc=ts,
            freshness_ttl_hours=72,
            row_count=parivesh_df.height,
            sha256_checksum=_sha256_file(ec_path),
        )
    if spcb_df is not None:
        spcb_path = store_dir / "spcb_cto_clearances.parquet"
        _atomic_write_parquet(spcb_path, spcb_df)
        manifests["spcb_cto_clearances"] = DatasetManifest(
            dataset_id="spcb_cto_clearances",
            source_name="CALIBRATED_FIXTURE",
            file_format="parquet",
            relative_path="spcb_cto_clearances.parquet",
            last_updated_utc=ts,
            freshness_ttl_hours=48,
            row_count=spcb_df.height,
            sha256_checksum=_sha256_file(spcb_path),
        )
    if tenders_df is not None:
        t_path = store_dir / "cppp_gem_bid_sheets.parquet"
        _atomic_write_parquet(t_path, tenders_df)
        manifests["cppp_gem_bid_sheets"] = DatasetManifest(
            dataset_id="cppp_gem_bid_sheets",
            source_name="CALIBRATED_FIXTURE",
            file_format="parquet",
            relative_path="cppp_gem_bid_sheets.parquet",
            last_updated_utc=ts,
            freshness_ttl_hours=24,
            row_count=tenders_df.height,
            sha256_checksum=_sha256_file(t_path),
        )
    if counterparty_df is not None:
        cp_path = store_dir / "counterparty_payment_health.parquet"
        _atomic_write_parquet(cp_path, counterparty_df)
        manifests["counterparty_payment_health"] = DatasetManifest(
            dataset_id="counterparty_payment_health",
            source_name="CALIBRATED_FIXTURE",
            file_format="parquet",
            relative_path="counterparty_payment_health.parquet",
            last_updated_utc=ts,
            freshness_ttl_hours=168,
            row_count=counterparty_df.height,
            sha256_checksum=_sha256_file(cp_path),
        )
    if deals_df is not None:
        deals_path = store_dir / "nse_bulk_block_deals.parquet"
        _atomic_write_parquet(deals_path, deals_df)
        manifests["nse_bulk_block_deals"] = DatasetManifest(
            dataset_id="nse_bulk_block_deals",
            source_name="CALIBRATED_FIXTURE",
            file_format="parquet",
            relative_path="nse_bulk_block_deals.parquet",
            last_updated_utc=ts,
            freshness_ttl_hours=24,
            row_count=deals_df.height,
            sha256_checksum=_sha256_file(deals_path),
        )
    if demand_df is not None:
        dem_path = store_dir / "demand_pricing_telemetry.parquet"
        _atomic_write_parquet(dem_path, demand_df)
        manifests["demand_pricing_telemetry"] = DatasetManifest(
            dataset_id="demand_pricing_telemetry",
            source_name="CALIBRATED_FIXTURE",
            file_format="parquet",
            relative_path="demand_pricing_telemetry.parquet",
            last_updated_utc=ts,
            freshness_ttl_hours=48,
            row_count=demand_df.height,
            sha256_checksum=_sha256_file(dem_path),
        )
    write_model_atomic(
        store_dir / "catalog.json",
        DataCatalog(generated_at_utc=ts, datasets=manifests),
        DataCatalog,
    )
    return case_dir


def _customs_row(
    granularity: str,
    period_date: date,
    hs_code: str,
    country: str,
    qty: float,
    cif: float,
) -> dict[str, Any]:
    return {
        "granularity": granularity,
        "period_date": period_date,
        "hs_code": hs_code,
        "raw_hs_code": hs_code,
        "country_of_origin": country,
        "port_of_destination": None,
        "importer_iec": None,
        "quantity": float(qty),
        "unit": "MTS",
        "assessable_value_usd": round(qty * cif, 4),
        "unit_cif_usd": float(cif),
        "source_tier": "CALIBRATED_OFFLINE_FIXTURE",
    }


def _month_seq(start_y: int, start_m: int, count: int) -> list[date]:
    out: list[date] = []
    y, m = start_y, start_m
    for _ in range(count):
        out.append(date(y, m, 1))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def _reg_exp(
    exp_id: str,
    cat_id: str,
    ticker: str,
    as_of: date,
    direction_assumed: str,
    alpha_15d: float,
    dar_z: float,
) -> DatedExpectationSnapshot:
    return DatedExpectationSnapshot(
        as_of_date=as_of,
        expectation=MarketExpectation(
            expectation_id=exp_id,
            catalyst_id=cat_id,
            ticker=ticker,
            captured_at_utc=datetime(as_of.year, as_of.month, as_of.day, 12, 0, tzinfo=timezone.utc),
            assumptions=[
                AssumptionClaim(
                    claim_id=f"CLM-{ticker}-{as_of.strftime('%Y%m%d')}",
                    metric_name="realization_lift_pct",
                    market_expected_value=12.0,
                    unit="pct",
                    narrative_statement="Calibrated historical consensus expectation.",
                    direction_assumed=direction_assumed,  # type: ignore[arg-type]
                    verification_status=VerificationStatus.VERIFIED_FILING,
                    sources=["https://www.dgtr.gov.in/"],
                )
            ],
            positioning=MarketPositioningSnapshot(
                as_of_date=as_of,
                alpha_15d_pct=alpha_15d,
                dar_zscore=dar_z,
                already_priced_in=alpha_15d > 7.0,
            ),
            ready_for_contradiction_test=True,
        ),
    )


def _boe_row(
    period_date: date,
    hs_code: str,
    iec: str,
    qty: float,
    val_usd: float,
    country: str = "GERMANY",
) -> dict[str, Any]:
    return {
        "granularity": "DAILY_BOE",
        "period_date": period_date,
        "hs_code": hs_code,
        "raw_hs_code": hs_code,
        "country_of_origin": country,
        "port_of_destination": "INNSA1",
        "importer_iec": iec,
        "quantity": float(qty),
        "unit": "MTS",
        "assessable_value_usd": float(val_usd),
        "unit_cif_usd": round(val_usd / qty, 4) if qty > 0 else 0.0,
        "source_tier": "CALIBRATED_OFFLINE_FIXTURE",
    }


def seed_calibrated_replay_cases(base_dir: Path) -> list[Path]:
    """Generate 8 calibrated multi-date Indian replay cases (4 Reg + 2 Capex + 2 Tender) in base_dir."""
    base_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    # 1. bororenew_solar_glass_2024_2026 (BORORENEW, HS 70071900)
    boro_spec = ReplayCaseSpec(
        slug="bororenew_solar_glass_2024_2026",
        title="Borosil Renewables Solar Glass ADD & Malaysia CVD Cycle (2024-2026)",
        ticker="BORORENEW",
        benchmark_index="NIFTY 50",
        hs_codes=["70071900"],
        eval_dates=[
            date(2025, 1, 10),  # Regime 2: pre-Dec 4, 2024 stockpile digestion trap
            date(2025, 8, 20),  # Regime 3: Malaysia third-country rerouting surge
            date(2026, 7, 20),  # Regime 4: Post-June 2, 2026 Malaysia CVD dry-up + Coiled Spring
            date(2026, 8, 18),  # Regime 5: Same dry-up but alpha > 7% -> AVOID_PRICED_IN
        ],
        data_provenance="CALIBRATED_OFFLINE_FIXTURE",
        notes="Models Dec 2024 China/Vietnam ADD, 2025 Malaysia rerouting, and June 2026 Malaysia CVD.",
    )
    boro_cats = [
        DatedCatalystSnapshot(
            as_of_date=date(2024, 12, 4),
            event=CatalystEvent(
                catalyst_id="CAT-BORO-ADD-2024",
                ticker="BORORENEW",
                exchange="NSE",
                isin="INE666D01022",
                catalyst_type=CatalystType.REGULATORY_QCO_ADD,
                forcing_date=date(2024, 12, 4),
                date_confidence=DateConfidence.REGULATORY_GAZETTE,
                title="China & Vietnam Solar Glass ADD Imposed",
                source_dataset_id="dgtr_trade_remedies",
                source_url="https://www.dgtr.gov.in/boro-2024",
                payload=RegulatoryPayload(
                    authority="DGTR",
                    measure_type="ANTI_DUMPING",
                    hs_codes=["70071900"],
                    enforcement_date=date(2024, 12, 4),
                    regulatory_stage="CBIC_IMPOSED",
                    measure_status="ACTIVE",
                    revenue_exposure_pct=85.0,
                    target_countries=["CHINA PR", "VIETNAM"],
                ),
            ),
        ),
        DatedCatalystSnapshot(
            as_of_date=date(2026, 6, 2),
            event=CatalystEvent(
                catalyst_id="CAT-BORO-CVD-2026",
                ticker="BORORENEW",
                exchange="NSE",
                isin="INE666D01022",
                catalyst_type=CatalystType.REGULATORY_QCO_ADD,
                forcing_date=date(2026, 6, 2),
                date_confidence=DateConfidence.REGULATORY_GAZETTE,
                title="Malaysia 9.71% Solar Glass CVD Imposed",
                source_dataset_id="dgtr_trade_remedies",
                source_url="https://www.dgtr.gov.in/boro-cvd-2026",
                payload=RegulatoryPayload(
                    authority="DGTR",
                    measure_type="ANTI_DUMPING",
                    hs_codes=["70071900"],
                    enforcement_date=date(2026, 6, 2),
                    regulatory_stage="CBIC_IMPOSED",
                    measure_status="ACTIVE",
                    revenue_exposure_pct=85.0,
                    target_countries=["CHINA PR", "VIETNAM", "MALAYSIA"],
                ),
            ),
        ),
    ]
    boro_exps = [
        _reg_exp("EXP-BORO-1", "CAT-BORO-ADD-2024", "BORORENEW", date(2025, 1, 10), "BULLISH", 3.2, 1.1),
        _reg_exp("EXP-BORO-2", "CAT-BORO-ADD-2024", "BORORENEW", date(2025, 8, 20), "BULLISH", 2.8, 0.9),
        _reg_exp("EXP-BORO-3", "CAT-BORO-CVD-2026", "BORORENEW", date(2026, 7, 20), "NEUTRAL", 1.4, 2.2),
        _reg_exp("EXP-BORO-4", "CAT-BORO-CVD-2026", "BORORENEW", date(2026, 8, 18), "NEUTRAL", 9.2, 2.0),
    ]
    boro_cust: list[dict[str, Any]] = []
    # Baseline 2023-09..2024-08 (12 mos): China=1000 (+/-20), Malaysia=150
    for i, mdt in enumerate(_month_seq(2023, 9, 12)):
        jit = [-20.0, 0.0, 20.0][i % 3]
        boro_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "70071900", "CHINA PR", 1000.0 + jit, 900.0))
        boro_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "70071900", "MALAYSIA", 150.0, 950.0))
    # Pre-Dec 2024 surge (Sep, Oct, Nov 2024): total ~ 2250/mo -> M_stockpile = 3*(2250-1150)/1150 = 2.87 mos
    for mdt in (date(2024, 9, 1), date(2024, 10, 1), date(2024, 11, 1)):
        boro_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "70071900", "CHINA PR", 2100.0, 880.0))
        boro_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "70071900", "MALAYSIA", 150.0, 950.0))
    # 2024-12..2025-06 DGCIS + Jul 2025 BoE: China drops 1000->200 (-800), Malaysia surges 150->700 (+550 -> R_reroute=0.69)
    for mdt in _month_seq(2024, 12, 7):
        boro_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "70071900", "CHINA PR", 200.0, 910.0))
        boro_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "70071900", "MALAYSIA", 700.0, 940.0))
    # Baseline ahead of Jun 2026 CVD (2025-07..2026-02): China=200, Malaysia=700, Germany=80
    for i, mdt in enumerate(_month_seq(2025, 7, 8)):
        jit = [-25.0, 0.0, 25.0][i % 3]
        boro_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "70071900", "CHINA PR", 200.0 + jit, 910.0))
        boro_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "70071900", "MALAYSIA", 700.0, 940.0))
        boro_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "70071900", "GERMANY", 80.0, 1100.0))
    # Mar-May 2026 pre-CVD normal-to-modest volumes (M_stockpile < 0.5)
    for mdt in (date(2026, 3, 1), date(2026, 4, 1), date(2026, 5, 1)):
        boro_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "70071900", "CHINA PR", 180.0, 920.0))
        boro_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "70071900", "MALAYSIA", 720.0, 950.0))
    # Jun-Aug 2026 post-CVD dry-up via DAILY_BOE (China=60, Malaysia=80, Germany=90 -> Z_dryup < -5.0, R_reroute < 0.05)
    for bdt in (date(2026, 6, 15), date(2026, 7, 5), date(2026, 7, 25)):
        boro_cust.append(_customs_row("DAILY_BOE", bdt, "70071900", "CHINA PR", 60.0, 940.0))
        boro_cust.append(_customs_row("DAILY_BOE", bdt, "70071900", "MALAYSIA", 80.0, 980.0))
        boro_cust.append(_customs_row("DAILY_BOE", bdt, "70071900", "GERMANY", 90.0, 1120.0))

    boro_bhav, boro_idx = _build_price_series(
        _iter_trading_days(date(2024, 11, 1), date(2026, 11, 26)),
        "BORORENEW",
        "NIFTY 50",
        [
            (date(2025, 1, 11), -0.0025, 0.0005),  # Trap 1 loses alpha
            (date(2025, 8, 21), -0.0020, 0.0005),  # Trap 2 loses alpha
            (date(2026, 7, 21), 0.0065, 0.0005),   # Post-CVD inflection rallies strongly
            (date(2026, 8, 19), -0.0010, 0.0005),  # Crowded chase stalls/fades
        ],
    )
    created.append(
        _write_isolated_case(
            base_dir / boro_spec.slug, boro_spec, boro_cats, boro_exps, boro_cust, boro_bhav, boro_idx
        )
    )

    # 2. pvc_qco_add_2024_2026 (FINPIPE, HS 39041020)
    pvc_spec = ReplayCaseSpec(
        slug="pvc_qco_add_2024_2026",
        title="Suspension PVC QCO & ADD Front-Loading / Deferment Cycle (2024-2026)",
        ticker="FINPIPE",
        benchmark_index="NIFTY 50",
        hs_codes=["39041020"],
        eval_dates=[date(2024, 12, 10), date(2025, 7, 10)],
        data_provenance="CALIBRATED_OFFLINE_FIXTURE",
    )
    pvc_cats = [
        DatedCatalystSnapshot(
            as_of_date=date(2024, 10, 1),
            event=CatalystEvent(
                catalyst_id="CAT-PVC-QCO-2024",
                ticker="FINPIPE",
                exchange="NSE",
                isin="INE183A01024",
                catalyst_type=CatalystType.REGULATORY_QCO_ADD,
                forcing_date=date(2024, 12, 24),
                date_confidence=DateConfidence.REGULATORY_GAZETTE,
                title="BIS PVC Resin QCO Deadline",
                source_dataset_id="bis_qco_registry",
                source_url="https://www.bis.gov.in/pvc-qco",
                payload=RegulatoryPayload(
                    authority="BIS",
                    measure_type="QCO",
                    hs_codes=["39041020"],
                    enforcement_date=date(2024, 12, 24),
                    regulatory_stage="QCO_NOTIFIED",
                    measure_status="PENDING",
                    revenue_exposure_pct=62.0,
                    target_countries=["CHINA PR", "ASEAN"],
                ),
            ),
        ),
        DatedCatalystSnapshot(
            as_of_date=date(2025, 6, 24),
            event=CatalystEvent(
                catalyst_id="CAT-PVC-QCO-2024",
                ticker="FINPIPE",
                exchange="NSE",
                isin="INE183A01024",
                catalyst_type=CatalystType.REGULATORY_QCO_ADD,
                forcing_date=date(2025, 12, 24),
                date_confidence=DateConfidence.REGULATORY_GAZETTE,
                title="BIS PVC Resin QCO Deferred",
                source_dataset_id="bis_qco_registry",
                source_url="https://www.bis.gov.in/pvc-qco-defer",
                payload=RegulatoryPayload(
                    authority="BIS",
                    measure_type="QCO",
                    hs_codes=["39041020"],
                    enforcement_date=date(2025, 12, 24),
                    regulatory_stage="QCO_DEFERRED",
                    measure_status="DEFERRED",
                    revenue_exposure_pct=62.0,
                    target_countries=["CHINA PR", "ASEAN"],
                ),
            ),
        ),
    ]
    pvc_exps = [
        _reg_exp("EXP-PVC-1", "CAT-PVC-QCO-2024", "FINPIPE", date(2024, 12, 10), "BULLISH", 3.5, 1.0),
        _reg_exp("EXP-PVC-2", "CAT-PVC-QCO-2024", "FINPIPE", date(2025, 7, 10), "BULLISH", 2.0, 0.8),
    ]
    pvc_cust: list[dict[str, Any]] = []
    for i, mdt in enumerate(_month_seq(2023, 9, 12)):
        jit = [-15.0, 0.0, 15.0][i % 3]
        pvc_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "39041020", "CHINA PR", 500.0 + jit, 800.0))
    # Pre-Dec 2024 surge (~2.9 months excess stockpile)
    for mdt in (date(2024, 9, 1), date(2024, 10, 1)):
        pvc_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "39041020", "CHINA PR", 1250.0, 770.0))
    pvc_cust.append(_customs_row("DAILY_BOE", date(2024, 11, 20), "39041020", "CHINA PR", 1100.0, 765.0))
    pvc_bhav, pvc_idx = _build_price_series(
        _iter_trading_days(date(2024, 10, 1), date(2025, 11, 15)),
        "FINPIPE",
        "NIFTY 50",
        [(date(2024, 12, 11), -0.0020, 0.0005), (date(2025, 7, 11), -0.0025, 0.0005)],
    )
    created.append(
        _write_isolated_case(
            base_dir / pvc_spec.slug, pvc_spec, pvc_cats, pvc_exps, pvc_cust, pvc_bhav, pvc_idx
        )
    )

    # 3. steel_qco_deferment_2025_2026 (JINDALSTEL, HS 72193390)
    steel_spec = ReplayCaseSpec(
        slug="steel_qco_deferment_2025_2026",
        title="Steel QCO 2024 -> S.O. 3300(E) Deferment Shock (2025-2026)",
        ticker="JINDALSTEL",
        benchmark_index="NIFTY METAL",
        hs_codes=["72193390"],
        eval_dates=[date(2026, 6, 10), date(2026, 6, 24)],
        data_provenance="CALIBRATED_OFFLINE_FIXTURE",
        notes="Demonstrates bi-temporal flip: ACTIVE prior to June 20, 2026 vs DEFERRED on June 24, 2026.",
    )
    steel_cats = [
        DatedCatalystSnapshot(
            as_of_date=date(2026, 1, 15),
            event=CatalystEvent(
                catalyst_id="CAT-STEEL-QCO-2025",
                ticker="JINDALSTEL",
                exchange="NSE",
                isin="INE749A01030",
                catalyst_type=CatalystType.REGULATORY_QCO_ADD,
                forcing_date=date(2026, 1, 15),
                date_confidence=DateConfidence.REGULATORY_GAZETTE,
                title="Stainless & Alloy Steel QCO Enforced",
                source_dataset_id="bis_qco_registry",
                source_url="https://www.bis.gov.in/steel-qco",
                payload=RegulatoryPayload(
                    authority="BIS",
                    measure_type="QCO",
                    hs_codes=["72193390"],
                    enforcement_date=date(2026, 1, 15),
                    regulatory_stage="QCO_ENFORCED",
                    measure_status="ACTIVE",
                    revenue_exposure_pct=65.0,
                    target_countries=["CHINA PR", "VIETNAM"],
                ),
            ),
        ),
        DatedCatalystSnapshot(
            as_of_date=date(2026, 6, 20),
            event=CatalystEvent(
                catalyst_id="CAT-STEEL-QCO-2025",
                ticker="JINDALSTEL",
                exchange="NSE",
                isin="INE749A01030",
                catalyst_type=CatalystType.REGULATORY_QCO_ADD,
                forcing_date=date(2027, 3, 31),
                date_confidence=DateConfidence.REGULATORY_GAZETTE,
                title="Steel QCO Amendment S.O. 3300(E) Deferred to Mar 2027",
                source_dataset_id="bis_qco_registry",
                source_url="https://www.bis.gov.in/so-3300e",
                payload=RegulatoryPayload(
                    authority="BIS",
                    measure_type="QCO",
                    hs_codes=["72193390"],
                    enforcement_date=date(2027, 3, 31),
                    regulatory_stage="QCO_DEFERRED",
                    measure_status="DEFERRED",
                    revenue_exposure_pct=65.0,
                    target_countries=["CHINA PR", "VIETNAM"],
                ),
            ),
        ),
    ]
    steel_exps = [
        _reg_exp("EXP-STEEL-1", "CAT-STEEL-QCO-2025", "JINDALSTEL", date(2026, 6, 10), "NEUTRAL", 1.8, 1.9),
        _reg_exp("EXP-STEEL-2", "CAT-STEEL-QCO-2025", "JINDALSTEL", date(2026, 6, 24), "BULLISH", 3.0, 1.2),
    ]
    steel_cust: list[dict[str, Any]] = []
    for i, mdt in enumerate(_month_seq(2024, 10, 12)):
        jit = [-20.0, 0.0, 20.0][i % 3]
        steel_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "72193390", "CHINA PR", 800.0 + jit, 1200.0))
        steel_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "72193390", "JAPAN", 100.0, 1400.0))
    for mdt in (date(2025, 10, 1), date(2025, 11, 1), date(2025, 12, 1)):
        steel_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "72193390", "CHINA PR", 780.0, 1210.0))
        steel_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "72193390", "JAPAN", 100.0, 1400.0))
    for mdt in (date(2026, 1, 1), date(2026, 2, 1), date(2026, 3, 1), date(2026, 4, 1)):
        steel_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "72193390", "CHINA PR", 180.0, 1220.0))
        steel_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "72193390", "JAPAN", 105.0, 1410.0))
    steel_bhav, steel_idx = _build_price_series(
        _iter_trading_days(date(2026, 4, 1), date(2026, 10, 15)),
        "JINDALSTEL",
        "NIFTY METAL",
        [(date(2026, 6, 11), 0.0040, 0.0005), (date(2026, 6, 25), -0.0025, 0.0005)],
    )
    created.append(
        _write_isolated_case(
            base_dir / steel_spec.slug, steel_spec, steel_cats, steel_exps, steel_cust, steel_bhav, steel_idx
        )
    )

    # 4. chem_absorption_sunset_2025_2026 (CLEAN, HS 29095090)
    chem_spec = ReplayCaseSpec(
        slug="chem_absorption_sunset_2025_2026",
        title="Specialty Chemical Foreign Duty Absorption & Anti-Absorption Duty (2025-2026)",
        ticker="CLEAN",
        benchmark_index="NIFTY 50",
        hs_codes=["29095090"],
        eval_dates=[date(2025, 10, 15), date(2026, 4, 15)],
        data_provenance="CALIBRATED_OFFLINE_FIXTURE",
    )
    chem_cats = [
        DatedCatalystSnapshot(
            as_of_date=date(2025, 5, 1),
            event=CatalystEvent(
                catalyst_id="CAT-CHEM-ADD-2025",
                ticker="CLEAN",
                exchange="NSE",
                isin="INE227W01023",
                catalyst_type=CatalystType.REGULATORY_QCO_ADD,
                forcing_date=date(2025, 5, 1),
                date_confidence=DateConfidence.REGULATORY_GAZETTE,
                title="Specialty Chemical Initial ADD Imposed",
                source_dataset_id="dgtr_trade_remedies",
                source_url="https://www.dgtr.gov.in/chem-2025",
                payload=RegulatoryPayload(
                    authority="DGTR",
                    measure_type="ANTI_DUMPING",
                    hs_codes=["29095090"],
                    enforcement_date=date(2025, 5, 1),
                    regulatory_stage="CBIC_IMPOSED",
                    measure_status="ACTIVE",
                    revenue_exposure_pct=42.0,
                    target_countries=["CHINA PR"],
                ),
            ),
        ),
        DatedCatalystSnapshot(
            as_of_date=date(2026, 2, 1),
            event=CatalystEvent(
                catalyst_id="CAT-CHEM-ANTIABS-2026",
                ticker="CLEAN",
                exchange="NSE",
                isin="INE227W01023",
                catalyst_type=CatalystType.REGULATORY_QCO_ADD,
                forcing_date=date(2026, 2, 1),
                date_confidence=DateConfidence.REGULATORY_GAZETTE,
                title="DGTR Modified Duty Following Anti-Absorption Review",
                source_dataset_id="dgtr_trade_remedies",
                source_url="https://www.dgtr.gov.in/chem-antiabs-2026",
                payload=RegulatoryPayload(
                    authority="DGTR",
                    measure_type="ANTI_DUMPING",
                    hs_codes=["29095090"],
                    enforcement_date=date(2026, 2, 1),
                    regulatory_stage="CBIC_IMPOSED",
                    measure_status="ACTIVE",
                    revenue_exposure_pct=42.0,
                    target_countries=["CHINA PR"],
                ),
            ),
        ),
    ]
    chem_exps = [
        _reg_exp("EXP-CHEM-1", "CAT-CHEM-ADD-2025", "CLEAN", date(2025, 10, 15), "BULLISH", 2.5, 1.0),
        _reg_exp("EXP-CHEM-2", "CAT-CHEM-ANTIABS-2026", "CLEAN", date(2026, 4, 15), "NEUTRAL", 1.9, 1.9),
    ]
    chem_cust: list[dict[str, Any]] = []
    # Baseline 2024-02..2025-01: China=400 @ CIF 2500
    for i, mdt in enumerate(_month_seq(2024, 2, 12)):
        jit = [-10.0, 0.0, 10.0][i % 3]
        chem_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "29095090", "CHINA PR", 400.0 + jit, 2500.0))
        chem_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "29095090", "GERMANY", 50.0, 2900.0))
    # Pre-May 2025 normal
    for mdt in (date(2025, 2, 1), date(2025, 3, 1), date(2025, 4, 1)):
        chem_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "29095090", "CHINA PR", 390.0, 2480.0))
        chem_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "29095090", "GERMANY", 50.0, 2900.0))
    # May-Aug 2025: China absorbs duty by slashing CIF from 2500 -> 2050 (-18%!) while shipping 360/mo
    for i, mdt in enumerate(_month_seq(2025, 5, 6)):
        jit = [-10.0, 0.0, 10.0][i % 3]
        chem_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "29095090", "CHINA PR", 360.0 + jit, 2050.0))
        chem_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "29095090", "GERMANY", 50.0, 2900.0))
    # Nov 2025 - Jan 2026 normal pre-modified duty
    for mdt in (date(2025, 11, 1), date(2025, 12, 1), date(2026, 1, 1)):
        chem_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "29095090", "CHINA PR", 350.0, 2060.0))
        chem_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "29095090", "GERMANY", 50.0, 2900.0))
    # Post Feb 2026 modified anti-absorption duty: China collapses to 90/mo (Z_dryup < -5.0, R_reroute=0)
    for mdt in (date(2026, 2, 1), date(2026, 3, 1)):
        chem_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "29095090", "CHINA PR", 90.0, 2400.0))
        chem_cust.append(_customs_row("MONTHLY_DGCIS", mdt, "29095090", "GERMANY", 52.0, 2900.0))
    chem_cust.append(_customs_row("DAILY_BOE", date(2026, 4, 1), "29095090", "CHINA PR", 85.0, 2450.0))

    chem_bhav, chem_idx = _build_price_series(
        _iter_trading_days(date(2025, 9, 1), date(2026, 8, 15)),
        "CLEAN",
        "NIFTY 50",
        [(date(2025, 10, 16), -0.0020, 0.0005), (date(2026, 4, 16), 0.0045, 0.0005)],
    )
    created.append(
        _write_isolated_case(
            base_dir / chem_spec.slug, chem_spec, chem_cats, chem_exps, chem_cust, chem_bhav, chem_idx
        )
    )

    # 5. chem_phantom_capex_slippage_2025_2026 (DEEPAKNTR, requires_ec_clearance=True)
    deepak_spec = ReplayCaseSpec(
        slug="chem_phantom_capex_slippage_2025_2026",
        title="Deepak Nitrite Polycarbonate Capex Slippage & Depreciation Cliff (2025-2026)",
        ticker="DEEPAKNTR",
        benchmark_index="NIFTY 50",
        hs_codes=["84198990", "29022000"],
        eval_dates=[date(2025, 11, 15), date(2026, 4, 15)],
        data_provenance="CALIBRATED_OFFLINE_FIXTURE",
    )
    deepak_cats = [
        DatedCatalystSnapshot(
            as_of_date=date(2025, 9, 1),
            event=CatalystEvent(
                catalyst_id="CAT-DEEPAK-CAPEX-2025",
                ticker="DEEPAKNTR",
                exchange="NSE",
                isin="INE288B01029",
                catalyst_type=CatalystType.CAPEX_COMMISSIONING,
                forcing_date=date(2025, 12, 30),
                date_confidence=DateConfidence.ESTIMATED_WINDOW,
                title="Dahej Polycarbonate & Nitric Acid Complex",
                source_dataset_id="capex_project_mapping",
                source_url="https://www.nseindia.com/deepak-capex",
                payload=CapexPayload(
                    project_name="Dahej Polycarbonate & Nitric Acid Complex",
                    capex_inr_cr=2200.0,
                    capacity_addition_pct=35.0,
                    plant_location="Dahej, Gujarat",
                    project_id="PRJ-DEEPAK-PHENOL-01",
                    capex_stage="EC_APPLIED",
                    plant_state="GUJARAT",
                    guided_cod=date(2025, 12, 30),
                    expected_asset_turn=1.15,
                    trailing_annual_rev_cr=7800.0,
                    cwip_to_gross_block_pct=38.0,
                    requires_ec_clearance=True,
                    requires_imported_machinery=True,
                    iec_codes=["3490005566"],
                    capex_hs_codes=["84198990", "84148011"],
                    feedstock_hs_codes=["29022000"],
                ),
            ),
        ),
        DatedCatalystSnapshot(
            as_of_date=date(2026, 2, 15),
            event=CatalystEvent(
                catalyst_id="CAT-DEEPAK-CAPEX-2025",
                ticker="DEEPAKNTR",
                exchange="NSE",
                isin="INE288B01029",
                catalyst_type=CatalystType.CAPEX_COMMISSIONING,
                forcing_date=date(2026, 2, 15),
                date_confidence=DateConfidence.REGULATORY_GAZETTE,
                title="Dahej Polycarbonate CTO & Capitalization Ramp",
                source_dataset_id="spcb_cto_clearances",
                source_url="https://ocmms.nic.in/deepak-cto",
                payload=CapexPayload(
                    project_name="Dahej Polycarbonate & Nitric Acid Complex",
                    capex_inr_cr=2200.0,
                    capacity_addition_pct=35.0,
                    plant_location="Dahej, Gujarat",
                    project_id="PRJ-DEEPAK-PHENOL-01",
                    capex_stage="CTO_GRANTED",
                    plant_state="GUJARAT",
                    guided_cod=date(2025, 12, 30),
                    cto_issue_date=date(2026, 2, 15),
                    expected_asset_turn=1.15,
                    trailing_annual_rev_cr=7800.0,
                    cwip_to_gross_block_pct=38.0,
                    requires_ec_clearance=True,
                    requires_imported_machinery=True,
                    iec_codes=["3490005566"],
                    capex_hs_codes=["84198990", "84148011"],
                    feedstock_hs_codes=["29022000"],
                ),
            ),
        ),
    ]
    deepak_exps = [
        _reg_exp("EXP-DEEPAK-1", "CAT-DEEPAK-CAPEX-2025", "DEEPAKNTR", date(2025, 11, 15), "BULLISH", 3.4, 0.9),
        _reg_exp("EXP-DEEPAK-2", "CAT-DEEPAK-CAPEX-2025", "DEEPAKNTR", date(2026, 4, 15), "BULLISH", 2.8, 1.0),
    ]
    deepak_ec_df = pl.DataFrame(
        [
            {
                "proposal_no": "IA/GJ/IND2/2025/001",
                "project_id": "PRJ-DEEPAK-PHENOL-01",
                "company_name": "DEEPAK NITRITE LIMITED",
                "project_name": "Dahej Polycarbonate & Nitric Acid Complex",
                "plant_state": "GUJARAT",
                "sector_category": "IND-2",
                "stage": "EDS_RAISED",
                "stage_date": date(2025, 10, 10),
                "approved_capacity_text": None,
                "source_url": "https://parivesh.nic.in/",
            },
            {
                "proposal_no": "IA/GJ/IND2/2025/001",
                "project_id": "PRJ-DEEPAK-PHENOL-01",
                "company_name": "DEEPAK NITRITE LIMITED",
                "project_name": "Dahej Polycarbonate & Nitric Acid Complex",
                "plant_state": "GUJARAT",
                "sector_category": "IND-2",
                "stage": "EC_GRANTED",
                "stage_date": date(2026, 1, 10),
                "approved_capacity_text": "100 KTPA",
                "source_url": "https://parivesh.nic.in/",
            },
        ]
    ).with_columns(pl.col("stage_date").cast(pl.Date))
    deepak_spcb_df = pl.DataFrame(
        [
            {
                "consent_id": "GPCB-CTO-991",
                "project_id": "PRJ-DEEPAK-PHENOL-01",
                "state_pcb": "GPCB",
                "consent_type": "CTO",
                "company_name": "DEEPAK NITRITE LIMITED",
                "plant_location": "Dahej, Gujarat",
                "plant_state": "GUJARAT",
                "status": "GRANTED",
                "issue_date": date(2026, 2, 15),
                "valid_until": date(2031, 2, 14),
                "approved_capacity_text": "100 KTPA",
                "source_url": "https://ocmms.nic.in/",
            }
        ]
    ).with_columns(pl.col("issue_date").cast(pl.Date), pl.col("valid_until").cast(pl.Date))

    deepak_cust: list[dict[str, Any]] = []
    # Pre-COD feedstock baseline (2025-01..2025-12): ~200 MTS/mo; post-CTO (2026-02..2026-04): weak 140 MTS/mo (Z < 0)
    for i, mdt in enumerate(_month_seq(2025, 1, 12)):
        jit = [-15.0, 0.0, 15.0][i % 3]
        deepak_cust.append(_boe_row(mdt.replace(day=15), "29022000", "3490005566", 200.0 + jit, (200.0 + jit) * 900.0, "SAUDI ARABIA"))
    for bdt in (date(2026, 2, 10), date(2026, 3, 15), date(2026, 4, 1)):
        deepak_cust.append(_boe_row(bdt, "29022000", "3490005566", 140.0, 140.0 * 900.0, "SAUDI ARABIA"))
    deepak_bhav, deepak_idx = _build_price_series(
        _iter_trading_days(date(2025, 10, 1), date(2026, 8, 15)),
        "DEEPAKNTR",
        "NIFTY 50",
        [(date(2025, 11, 16), -0.0022, 0.0005), (date(2026, 4, 16), -0.0025, 0.0005)],
    )
    created.append(
        _write_isolated_case(
            base_dir / deepak_spec.slug,
            deepak_spec,
            deepak_cats,
            deepak_exps,
            deepak_cust,
            deepak_bhav,
            deepak_idx,
            parivesh_df=deepak_ec_df,
            spcb_df=deepak_spcb_df,
        )
    )

    # 6. ems_silent_cto_inflection_2025_2026 (KAYNES, requires_ec_clearance=False)
    kaynes_spec = ReplayCaseSpec(
        slug="ems_silent_cto_inflection_2025_2026",
        title="Kaynes Technology Sanand OSAT Silent CTO & SMT Machinery Ramp (2025-2026)",
        ticker="KAYNES",
        benchmark_index="NIFTY 50",
        hs_codes=["84864000", "85340000"],
        eval_dates=[date(2026, 4, 20), date(2026, 5, 20)],
        data_provenance="CALIBRATED_OFFLINE_FIXTURE",
    )
    kaynes_cats = [
        DatedCatalystSnapshot(
            as_of_date=date(2026, 4, 15),
            event=CatalystEvent(
                catalyst_id="CAT-KAYNES-CTO-2026",
                ticker="KAYNES",
                exchange="NSE",
                isin="INE918Z01012",
                catalyst_type=CatalystType.CAPEX_COMMISSIONING,
                forcing_date=date(2026, 4, 15),
                date_confidence=DateConfidence.REGULATORY_GAZETTE,
                title="Sanand OSAT Silent SPCB CTO Grant",
                source_dataset_id="spcb_cto_clearances",
                source_url="https://ocmms.nic.in/kaynes-cto",
                payload=CapexPayload(
                    project_name="Sanand OSAT & High-Density EMS Line",
                    capex_inr_cr=1200.0,
                    capacity_addition_pct=45.0,
                    plant_location="Sanand, Gujarat",
                    project_id="PRJ-KAYNES-OSAT-01",
                    capex_stage="CTO_GRANTED",
                    plant_state="GUJARAT",
                    guided_cod=date(2026, 6, 30),
                    cto_issue_date=date(2026, 4, 15),
                    expected_asset_turn=1.8,
                    trailing_annual_rev_cr=2200.0,
                    cwip_to_gross_block_pct=34.0,
                    requires_ec_clearance=False,
                    requires_imported_machinery=True,
                    iec_codes=["0708019876"],
                    capex_hs_codes=["84864000", "84798999"],
                    feedstock_hs_codes=["85340000"],
                ),
            ),
        )
    ]
    kaynes_exps = [
        _reg_exp("EXP-KAYNES-1", "CAT-KAYNES-CTO-2026", "KAYNES", date(2026, 4, 20), "NEUTRAL", 1.4, 2.0),
        _reg_exp("EXP-KAYNES-2", "CAT-KAYNES-CTO-2026", "KAYNES", date(2026, 5, 20), "NEUTRAL", 9.2, 2.0),
    ]
    kaynes_spcb_df = pl.DataFrame(
        [
            {
                "consent_id": "GPCB-CTE-100",
                "project_id": "PRJ-KAYNES-OSAT-01",
                "state_pcb": "GPCB",
                "consent_type": "CTE",
                "company_name": "KAYNES TECHNOLOGY INDIA LIMITED",
                "plant_location": "Sanand, Gujarat",
                "plant_state": "GUJARAT",
                "status": "GRANTED",
                "issue_date": date(2025, 6, 1),
                "valid_until": date(2030, 5, 31),
                "approved_capacity_text": "OSAT Line",
                "source_url": "https://ocmms.nic.in/",
            },
            {
                "consent_id": "GPCB-CTO-200",
                "project_id": "PRJ-KAYNES-OSAT-01",
                "state_pcb": "GPCB",
                "consent_type": "CTO",
                "company_name": "KAYNES TECHNOLOGY INDIA LIMITED",
                "plant_location": "Sanand, Gujarat",
                "plant_state": "GUJARAT",
                "status": "GRANTED",
                "issue_date": date(2026, 4, 15),
                "valid_until": date(2031, 4, 14),
                "approved_capacity_text": "OSAT Line",
                "source_url": "https://ocmms.nic.in/",
            },
        ]
    ).with_columns(pl.col("issue_date").cast(pl.Date), pl.col("valid_until").cast(pl.Date))

    kaynes_cust: list[dict[str, Any]] = []
    # Machinery baseline (2024-09..2025-08): ~$150k/mo; peak SMT machinery arrival 2025-11 ($3.5M -> erection_lag ~ 5.7 mos)
    for i, mdt in enumerate(_month_seq(2024, 9, 12)):
        val = [140000.0, 150000.0, 160000.0][i % 3]
        kaynes_cust.append(_boe_row(mdt.replace(day=10), "84864000", "0708019876", 2.0, val, "JAPAN"))
    kaynes_cust.append(_boe_row(date(2025, 11, 10), "84864000", "0708019876", 20.0, 3500000.0, "JAPAN"))
    kaynes_cust.append(_boe_row(date(2025, 12, 10), "84798999", "0708019876", 8.0, 1200000.0, "GERMANY"))
    # Feedstock baseline (2025-07..2026-02): ~50 MTS/mo; Mar-May 2026 ramp surge: 160 MTS/mo (Z >> 1.5)
    for i, mdt in enumerate(_month_seq(2025, 7, 8)):
        q = [45.0, 50.0, 55.0][i % 3]
        kaynes_cust.append(_boe_row(mdt.replace(day=15), "85340000", "0708019876", q, q * 5000.0, "TAIWAN"))
    for bdt in (date(2026, 3, 15), date(2026, 4, 5), date(2026, 5, 5)):
        kaynes_cust.append(_boe_row(bdt, "85340000", "0708019876", 160.0, 160.0 * 5000.0, "TAIWAN"))

    kaynes_bhav, kaynes_idx = _build_price_series(
        _iter_trading_days(date(2026, 3, 1), date(2026, 9, 30)),
        "KAYNES",
        "NIFTY 50",
        [(date(2026, 4, 21), 0.0055, 0.0005), (date(2026, 5, 21), -0.0015, 0.0005)],
    )
    created.append(
        _write_isolated_case(
            base_dir / kaynes_spec.slug,
            kaynes_spec,
            kaynes_cats,
            kaynes_exps,
            kaynes_cust,
            kaynes_bhav,
            kaynes_idx,
            spcb_df=kaynes_spcb_df,
        )
    )

    # 7. epc_winners_curse_state_trap_2025_2026 (NCC, State Water/Road EPC)
    ncc_spec = ReplayCaseSpec(
        slug="epc_winners_curse_state_trap_2025_2026",
        title="NCC State Water EPC Winner's Curse & Cancellation Shock (2025-2026)",
        ticker="NCC",
        benchmark_index="NIFTY 50",
        hs_codes=["9954"],
        eval_dates=[date(2025, 11, 15), date(2026, 4, 15)],
        data_provenance="CALIBRATED_OFFLINE_FIXTURE",
    )
    ncc_cats = [
        DatedCatalystSnapshot(
            as_of_date=date(2025, 11, 10),
            event=CatalystEvent(
                catalyst_id="CAT-NCC-TENDER-2025",
                ticker="NCC",
                exchange="NSE",
                isin="INE868B01028",
                catalyst_type=CatalystType.GOVT_TENDER_AWARD,
                forcing_date=date(2025, 11, 10),
                date_confidence=DateConfidence.REGULATORY_GAZETTE,
                title="SWSM Jal Jeevan State Water EPC L1 Bid",
                source_dataset_id="cppp_gem_bid_sheets",
                source_url="https://eprocure.gov.in/ncc-swsm",
                payload=TenderPayload(
                    tender_id="TND-SWSM-2025-01",
                    issuing_authority="STATE WATER AND SANITATION MISSION",
                    order_value_inr_cr=1100.0,
                    execution_months=30,
                    tender_stage="BID_OPENED_L1",
                    counterparty_tier="STATE_DEPT_HIGH_STRESS",
                    contract_pricing_type="FIXED_PRICE",
                    authority_key="STATE_WATER_JAL_JEEVAN",
                    department_estimate_inr_cr=1317.37,
                    qualified_bidder_count=9,
                    trailing_annual_rev_cr=4500.0,
                    company_jv_share_pct=45.0,
                    is_jv_consortium=True,
                ),
            ),
        ),
        DatedCatalystSnapshot(
            as_of_date=date(2026, 4, 10),
            event=CatalystEvent(
                catalyst_id="CAT-NCC-TENDER-2025",
                ticker="NCC",
                exchange="NSE",
                isin="INE868B01028",
                catalyst_type=CatalystType.GOVT_TENDER_AWARD,
                forcing_date=date(2026, 4, 10),
                date_confidence=DateConfidence.REGULATORY_GAZETTE,
                title="SWSM Jal Jeevan Tender Cancelled / Retendered",
                source_dataset_id="cppp_gem_bid_sheets",
                source_url="https://eprocure.gov.in/ncc-swsm-cancel",
                payload=TenderPayload(
                    tender_id="TND-SWSM-2025-01",
                    issuing_authority="STATE WATER AND SANITATION MISSION",
                    order_value_inr_cr=1100.0,
                    execution_months=30,
                    tender_stage="CANCELLED_RETENDER",
                    counterparty_tier="STATE_DEPT_HIGH_STRESS",
                    contract_pricing_type="FIXED_PRICE",
                    authority_key="STATE_WATER_JAL_JEEVAN",
                    department_estimate_inr_cr=1317.37,
                    qualified_bidder_count=9,
                    trailing_annual_rev_cr=4500.0,
                    company_jv_share_pct=45.0,
                    is_jv_consortium=True,
                ),
            ),
        ),
    ]
    ncc_exps = [
        _reg_exp("EXP-NCC-1", "CAT-NCC-TENDER-2025", "NCC", date(2025, 11, 15), "BULLISH", 3.6, 1.0),
        _reg_exp("EXP-NCC-2", "CAT-NCC-TENDER-2025", "NCC", date(2026, 4, 15), "BULLISH", 2.1, 0.8),
    ]
    ncc_tenders_df = pl.DataFrame(
        [
            {
                "tender_id": "TND-SWSM-2025-01",
                "portal": "STATE_EPROC",
                "issuing_authority": "STATE WATER AND SANITATION MISSION",
                "authority_key": "STATE_WATER_JAL_JEEVAN",
                "counterparty_tier": "STATE_DEPT_HIGH_STRESS",
                "bid_open_date": date(2025, 11, 10),
                "loa_date": None,
                "status_date": date(2025, 11, 10),
                "department_estimate_inr_cr": 1317.37,
                "qualified_bidder_count": 9,
                "l1_bidder_name": "NCC - ABC INFRA JV",
                "l1_bid_inr_cr": 1100.0,
                "l2_bidder_name": "OTHER EPC",
                "l2_bid_inr_cr": 1241.54,
                "l3_bid_inr_cr": 1295.0,
                "median_bid_inr_cr": 1241.54,
                "contract_pricing_type": "FIXED_PRICE",
                "is_jv_consortium": True,
                "jv_share_pct": 45.0,
                "execution_months": 30,
                "status": "L1_DECLARED",
                "source_url": "https://eprocure.gov.in/ncc-swsm",
            },
            {
                "tender_id": "TND-SWSM-2025-01",
                "portal": "STATE_EPROC",
                "issuing_authority": "STATE WATER AND SANITATION MISSION",
                "authority_key": "STATE_WATER_JAL_JEEVAN",
                "counterparty_tier": "STATE_DEPT_HIGH_STRESS",
                "bid_open_date": date(2025, 11, 10),
                "loa_date": None,
                "status_date": date(2026, 4, 10),
                "department_estimate_inr_cr": 1317.37,
                "qualified_bidder_count": 9,
                "l1_bidder_name": "NCC - ABC INFRA JV",
                "l1_bid_inr_cr": 1100.0,
                "l2_bidder_name": "OTHER EPC",
                "l2_bid_inr_cr": 1241.54,
                "l3_bid_inr_cr": 1295.0,
                "median_bid_inr_cr": 1241.54,
                "contract_pricing_type": "FIXED_PRICE",
                "is_jv_consortium": True,
                "jv_share_pct": 45.0,
                "execution_months": 30,
                "status": "CANCELLED",
                "source_url": "https://eprocure.gov.in/ncc-swsm-cancel",
            },
        ]
    ).with_columns(
        pl.col("bid_open_date").cast(pl.Date),
        pl.col("loa_date").cast(pl.Date),
        pl.col("status_date").cast(pl.Date),
    )
    ncc_cp_df = pl.DataFrame(
        [
            {
                "authority_key": "STATE_WATER_JAL_JEEVAN",
                "authority_aliases": ["STATE WATER AND SANITATION MISSION", "SWSM"],
                "counterparty_tier": "STATE_DEPT_HIGH_STRESS",
                "avg_receivable_days": 175.0,
                "budget_payment_stress_score": 78.0,
                "alb_apsd_trigger_discount_pct": 10.0,
                "active_dispute_flag": True,
            }
        ]
    )
    ncc_bhav, ncc_idx = _build_price_series(
        _iter_trading_days(date(2025, 10, 1), date(2026, 8, 15)),
        "NCC",
        "NIFTY 50",
        [(date(2025, 11, 16), -0.0022, 0.0005), (date(2026, 4, 16), -0.0025, 0.0005)],
    )
    created.append(
        _write_isolated_case(
            base_dir / ncc_spec.slug,
            ncc_spec,
            ncc_cats,
            ncc_exps,
            [],
            ncc_bhav,
            ncc_idx,
            tenders_df=ncc_tenders_df,
            counterparty_df=ncc_cp_df,
        )
    )

    # 8. power_td_silent_l1_inflection_2025_2026 (POWERINDIA, Central PSU HVDC/GIS Substation)
    pwr_spec = ReplayCaseSpec(
        slug="power_td_silent_l1_inflection_2025_2026",
        title="Hitachi Energy India PGCIL HVDC Silent L1 & Post-LoA Chase (2025-2026)",
        ticker="POWERINDIA",
        benchmark_index="NIFTY 50",
        hs_codes=["8504"],
        eval_dates=[date(2026, 3, 10), date(2026, 4, 22)],
        data_provenance="CALIBRATED_OFFLINE_FIXTURE",
    )
    pwr_cats = [
        DatedCatalystSnapshot(
            as_of_date=date(2026, 3, 5),
            event=CatalystEvent(
                catalyst_id="CAT-POWERINDIA-L1-2026",
                ticker="POWERINDIA",
                exchange="NSE",
                isin="INE07Y701011",
                catalyst_type=CatalystType.GOVT_TENDER_AWARD,
                forcing_date=date(2026, 3, 5),
                date_confidence=DateConfidence.REGULATORY_GAZETTE,
                title="PGCIL HVDC Terminal Silent L1 Declaration",
                source_dataset_id="cppp_gem_bid_sheets",
                source_url="https://eprocure.gov.in/pgcil-hvdc",
                payload=TenderPayload(
                    tender_id="TND-PGCIL-HVDC-01",
                    issuing_authority="POWER GRID CORPORATION OF INDIA",
                    order_value_inr_cr=1500.0,
                    execution_months=36,
                    tender_stage="BID_OPENED_L1",
                    counterparty_tier="CENTRAL_PSU_DEFENSE",
                    contract_pricing_type="WITH_PVC_ESCALATION",
                    authority_key="PGCIL",
                    department_estimate_inr_cr=1522.84,
                    qualified_bidder_count=3,
                    trailing_annual_rev_cr=5800.0,
                    company_jv_share_pct=100.0,
                    is_jv_consortium=False,
                ),
            ),
        ),
        DatedCatalystSnapshot(
            as_of_date=date(2026, 4, 18),
            event=CatalystEvent(
                catalyst_id="CAT-POWERINDIA-L1-2026",
                ticker="POWERINDIA",
                exchange="NSE",
                isin="INE07Y701011",
                catalyst_type=CatalystType.GOVT_TENDER_AWARD,
                forcing_date=date(2026, 4, 18),
                date_confidence=DateConfidence.CONFIRMED_EXCHANGE,
                title="PGCIL HVDC Terminal LoA Issued",
                source_dataset_id="exchange_announcements",
                source_url="https://www.bseindia.com/pgcil-hvdc-loa",
                payload=TenderPayload(
                    tender_id="TND-PGCIL-HVDC-01",
                    issuing_authority="POWER GRID CORPORATION OF INDIA",
                    order_value_inr_cr=1500.0,
                    execution_months=36,
                    tender_stage="LOA_AWARDED",
                    counterparty_tier="CENTRAL_PSU_DEFENSE",
                    contract_pricing_type="WITH_PVC_ESCALATION",
                    authority_key="PGCIL",
                    department_estimate_inr_cr=1522.84,
                    qualified_bidder_count=3,
                    trailing_annual_rev_cr=5800.0,
                    company_jv_share_pct=100.0,
                    is_jv_consortium=False,
                ),
            ),
        ),
    ]
    pwr_exps = [
        _reg_exp("EXP-PWR-1", "CAT-POWERINDIA-L1-2026", "POWERINDIA", date(2026, 3, 10), "NEUTRAL", 1.1, 2.15),
        _reg_exp("EXP-PWR-2", "CAT-POWERINDIA-L1-2026", "POWERINDIA", date(2026, 4, 22), "NEUTRAL", 8.9, 2.05),
    ]
    pwr_tenders_df = pl.DataFrame(
        [
            {
                "tender_id": "TND-PGCIL-HVDC-01",
                "portal": "CPPP_GEPNIC",
                "issuing_authority": "POWER GRID CORPORATION OF INDIA",
                "authority_key": "PGCIL",
                "counterparty_tier": "CENTRAL_PSU_DEFENSE",
                "bid_open_date": date(2026, 3, 5),
                "loa_date": date(2026, 4, 18),
                "status_date": date(2026, 3, 5),
                "department_estimate_inr_cr": 1522.84,
                "qualified_bidder_count": 3,
                "l1_bidder_name": "HITACHI ENERGY INDIA LIMITED",
                "l1_bid_inr_cr": 1500.0,
                "l2_bidder_name": "GE T&D INDIA",
                "l2_bid_inr_cr": 1532.18,
                "l3_bid_inr_cr": 1580.0,
                "median_bid_inr_cr": 1532.18,
                "contract_pricing_type": "WITH_PVC_ESCALATION",
                "is_jv_consortium": False,
                "jv_share_pct": 100.0,
                "execution_months": 36,
                "status": "LOA_ISSUED",
                "source_url": "https://eprocure.gov.in/pgcil-hvdc",
            }
        ]
    ).with_columns(
        pl.col("bid_open_date").cast(pl.Date),
        pl.col("loa_date").cast(pl.Date),
        pl.col("status_date").cast(pl.Date),
    )
    pwr_cp_df = pl.DataFrame(
        [
            {
                "authority_key": "PGCIL",
                "authority_aliases": ["POWER GRID CORPORATION OF INDIA", "PGCIL"],
                "counterparty_tier": "CENTRAL_PSU_DEFENSE",
                "avg_receivable_days": 65.0,
                "budget_payment_stress_score": 12.0,
                "alb_apsd_trigger_discount_pct": 12.0,
                "active_dispute_flag": False,
            }
        ]
    )
    pwr_bhav, pwr_idx = _build_price_series(
        _iter_trading_days(date(2026, 2, 1), date(2026, 8, 30)),
        "POWERINDIA",
        "NIFTY 50",
        [(date(2026, 3, 11), 0.0055, 0.0005), (date(2026, 4, 23), -0.0015, 0.0005)],
    )
    created.append(
        _write_isolated_case(
            base_dir / pwr_spec.slug,
            pwr_spec,
            pwr_cats,
            pwr_exps,
            [],
            pwr_bhav,
            pwr_idx,
            tenders_df=pwr_tenders_df,
            counterparty_df=pwr_cp_df,
        )
    )

    # 9. FIRSTCRY: PE End-of-Life Forced Liquidation Trap (T-10) -> Clean Block Snapback + Coiled Spring (T+8)
    fc_spec = ReplayCaseSpec(
        slug="pe_forced_liquidation_to_block_snapback_2025_2026",
        title="FIRSTCRY — PE End-of-Life Liquidation Trap to Clean Block Snapback",
        ticker="FIRSTCRY",
        benchmark_index="NIFTY 50",
        hs_codes=["000000"],
        eval_dates=[date(2025, 8, 3), date(2025, 8, 21)],
        data_provenance="CALIBRATED_OFFLINE_FIXTURE",
        notes="SoftBank 8.5y PE lock-in liquidation overhang followed by 75% DII/FII clean block absorption.",
    )
    fc_cats = [
        DatedCatalystSnapshot(
            as_of_date=date(2025, 7, 15),
            event=CatalystEvent(
                catalyst_id="CAT-LOCKIN-FIRSTCRY-2025",
                ticker="FIRSTCRY",
                exchange="NSE",
                isin="INE02RE01045",
                catalyst_type=CatalystType.SUPPLY_LOCKIN_EXPIRY,
                forcing_date=date(2025, 8, 13),
                date_confidence=DateConfidence.REGULATORY_GAZETTE,
                title="FIRSTCRY PE Lock-in Expiry (SVF Frogbell Cayman)",
                source_dataset_id="supply_lockin_calendar",
                source_url="https://www.sebi.gov.in/filings/firstcry",
                payload=SupplyLockinPayload(
                    subtype="PE_LOCKIN",
                    shares_unlocked_pct_float=28.0,
                    lockin_stage="PRE_EXPIRY_OVERHANG",
                    seller_archetype="PE_VC_END_OF_LIFE",
                    flow_direction="SUPPLY_OVERHANG",
                    holder_name="SVF FROGBELL CAYMAN LTD",
                    fund_vintage_years=8.5,
                    estimated_moic=4.2,
                    estimated_flow_inr_cr=2800.0,
                    pct_total_equity=10.8,
                ),
            ),
        ),
        DatedCatalystSnapshot(
            as_of_date=date(2025, 8, 19),
            event=CatalystEvent(
                catalyst_id="CAT-LOCKIN-FIRSTCRY-2025",
                ticker="FIRSTCRY",
                exchange="NSE",
                isin="INE02RE01045",
                catalyst_type=CatalystType.SUPPLY_LOCKIN_EXPIRY,
                forcing_date=date(2025, 8, 13),
                date_confidence=DateConfidence.CONFIRMED_EXCHANGE,
                title="FIRSTCRY PE Block Clearance Event (SVF Frogbell absorbed by DII/FII)",
                source_dataset_id="nse_bulk_block_deals",
                source_url="https://nsearchives.nseindia.com/content/equities/block.csv",
                payload=SupplyLockinPayload(
                    subtype="PE_LOCKIN",
                    shares_unlocked_pct_float=28.0,
                    lockin_stage="BLOCK_ABSORPTION_ACTIVE",
                    seller_archetype="PE_VC_END_OF_LIFE",
                    flow_direction="SUPPLY_OVERHANG",
                    holder_name="SVF FROGBELL CAYMAN LTD",
                    fund_vintage_years=8.5,
                    estimated_moic=4.2,
                    estimated_flow_inr_cr=2800.0,
                    pct_total_equity=10.8,
                ),
            ),
        ),
    ]
    fc_exps = [
        _reg_exp("EXP-FC-1", "CAT-LOCKIN-FIRSTCRY-2025", "FIRSTCRY", date(2025, 8, 3), "BULLISH", 1.8, 0.8),
        _reg_exp("EXP-FC-2", "CAT-LOCKIN-FIRSTCRY-2025", "FIRSTCRY", date(2025, 8, 21), "BEARISH", 0.8, 2.3),
    ]
    fc_deals_df = pl.DataFrame(
        [
            {
                "trade_date": date(2025, 8, 19),
                "ticker": "FIRSTCRY",
                "deal_type": "BLOCK",
                "client_name": "SVF FROGBELL CAYMAN LTD",
                "client_archetype": "PE_VC_FUND",
                "side": "SELL",
                "quantity": 65268065,
                "trade_price": 429.0,
                "deal_value_inr_cr": 2800.0,
                "prev_close": 440.0,
                "discount_to_prev_close_pct": 2.5,
            },
            {
                "trade_date": date(2025, 8, 19),
                "ticker": "FIRSTCRY",
                "deal_type": "BLOCK",
                "client_name": "HDFC TRUSTEE CO LTD A/C HDFC MF",
                "client_archetype": "DII_MF",
                "side": "BUY",
                "quantity": 27972028,
                "trade_price": 429.0,
                "deal_value_inr_cr": 1200.0,
                "prev_close": 440.0,
                "discount_to_prev_close_pct": 2.5,
            },
            {
                "trade_date": date(2025, 8, 19),
                "ticker": "FIRSTCRY",
                "deal_type": "BLOCK",
                "client_name": "GIC PRIVATE LIMITED",
                "client_archetype": "FII_LONG_ONLY",
                "side": "BUY",
                "quantity": 20979021,
                "trade_price": 429.0,
                "deal_value_inr_cr": 900.0,
                "prev_close": 440.0,
                "discount_to_prev_close_pct": 2.5,
            },
            {
                "trade_date": date(2025, 8, 19),
                "ticker": "FIRSTCRY",
                "deal_type": "BULK",
                "client_name": "GRAVITON RESEARCH CAPITAL",
                "client_archetype": "HFT_PROP_DESK",
                "side": "BUY",
                "quantity": 5000000,
                "trade_price": 430.0,
                "deal_value_inr_cr": 215.0,
                "prev_close": 440.0,
                "discount_to_prev_close_pct": 2.27,
            },
            {
                "trade_date": date(2025, 8, 19),
                "ticker": "FIRSTCRY",
                "deal_type": "BULK",
                "client_name": "GRAVITON RESEARCH CAPITAL",
                "client_archetype": "HFT_PROP_DESK",
                "side": "SELL",
                "quantity": 5000000,
                "trade_price": 430.0,
                "deal_value_inr_cr": 215.0,
                "prev_close": 440.0,
                "discount_to_prev_close_pct": 2.27,
            },
        ]
    ).with_columns(pl.col("trade_date").cast(pl.Date))
    fc_bhav_raw, fc_idx = _build_price_series(
        _iter_trading_days(date(2025, 6, 1), date(2025, 12, 15)),
        "FIRSTCRY",
        "NIFTY 50",
        [(date(2025, 8, 4), -0.014, 0.0005), (date(2025, 8, 22), 0.0045, 0.0005)],
    )
    # Set 20d median delivery turnover = 388.8889 Cr so D_supply = 2800 / 388.8889 = 7.20 days
    fc_bhav = fc_bhav_raw.with_columns(
        (pl.lit(388.8889 * 1e7) / pl.col("close_price")).round(0).cast(pl.Int64).alias("delivery_qty")
    )
    created.append(
        _write_isolated_case(
            base_dir / fc_spec.slug,
            fc_spec,
            fc_cats,
            fc_exps,
            [],
            fc_bhav,
            fc_idx,
            deals_df=fc_deals_df,
        )
    )

    # 10. BSE: Crowded MSCI Front-Run Exit Trap (T-2) -> Phantom Anchor Overhang Long (T+5)
    bse_spec = ReplayCaseSpec(
        slug="msci_crowded_frontrun_exit_trap_2025_2026",
        title="BSE — MSCI Crowded Front-Run Exit Trap & Phantom Anchor Overhang",
        ticker="BSE",
        benchmark_index="NIFTY 50",
        hs_codes=["000000"],
        eval_dates=[date(2026, 2, 28), date(2026, 4, 15)],
        data_provenance="CALIBRATED_OFFLINE_FIXTURE",
        notes="MSCI India passive inflow front-run exit trap followed by phantom DII anchor overhang snapback.",
    )
    bse_cats = [
        DatedCatalystSnapshot(
            as_of_date=date(2026, 2, 12),
            event=CatalystEvent(
                catalyst_id="CAT-REBAL-BSE-MSCI-2026",
                ticker="BSE",
                exchange="NSE",
                isin="INE118H01025",
                catalyst_type=CatalystType.SUPPLY_LOCKIN_EXPIRY,
                forcing_date=date(2026, 3, 2),
                date_confidence=DateConfidence.CONFIRMED_EXCHANGE,
                title="BSE MSCI India Addition Effective Close",
                source_dataset_id="index_rebalance_events",
                source_url="https://www.msci.com/index-review/india-standard",
                payload=SupplyLockinPayload(
                    subtype="INDEX_REBALANCE",
                    shares_unlocked_pct_float=1.0,
                    lockin_stage="INDEX_EFFECTIVE",
                    seller_archetype="PASSIVE_INDEX_FLOW",
                    flow_direction="PASSIVE_INFLOW",
                    estimated_flow_inr_cr=1850.0,
                    index_family="MSCI_INDIA",
                ),
            ),
        ),
        DatedCatalystSnapshot(
            as_of_date=date(2026, 4, 1),
            event=CatalystEvent(
                catalyst_id="CAT-ANCHOR-BSE-DII-2026",
                ticker="BSE",
                exchange="NSE",
                isin="INE118H01025",
                catalyst_type=CatalystType.SUPPLY_LOCKIN_EXPIRY,
                forcing_date=date(2026, 4, 10),
                date_confidence=DateConfidence.REGULATORY_GAZETTE,
                title="BSE DII Anchor Tranche Expiry (Low Forcedness)",
                source_dataset_id="supply_lockin_calendar",
                source_url="https://www.sebi.gov.in/filings/bse-anchor",
                payload=SupplyLockinPayload(
                    subtype="ANCHOR_LOCKIN",
                    shares_unlocked_pct_float=4.5,
                    lockin_stage="POST_EXPIRY_CLEARED",
                    seller_archetype="DII_ANCHOR_MF",
                    flow_direction="SUPPLY_OVERHANG",
                    holder_name="DII ANCHOR MUTUAL FUND TRANCHE",
                    fund_vintage_years=0.3,
                    estimated_moic=0.95,
                    estimated_flow_inr_cr=1200.0,
                    pct_total_equity=2.1,
                ),
            ),
        ),
    ]
    bse_exps = [
        _reg_exp("EXP-BSE-1", "CAT-REBAL-BSE-MSCI-2026", "BSE", date(2026, 2, 27), "BULLISH", 9.8, 0.25),
        _reg_exp("EXP-BSE-2", "CAT-ANCHOR-BSE-DII-2026", "BSE", date(2026, 4, 14), "BEARISH", -6.2, 1.9),
    ]
    bse_bhav_raw, bse_idx = _build_price_series(
        _iter_trading_days(date(2026, 1, 15), date(2026, 8, 15)),
        "BSE",
        "NIFTY 50",
        [(date(2026, 3, 2), -0.0035, 0.0005), (date(2026, 4, 16), 0.004, 0.0005)],
    )
    bse_bhav = bse_bhav_raw.with_columns(
        (pl.lit(300.0 * 1e7) / pl.col("close_price")).round(0).cast(pl.Int64).alias("delivery_qty")
    )
    created.append(
        _write_isolated_case(
            base_dir / bse_spec.slug,
            bse_spec,
            bse_cats,
            bse_exps,
            [],
            bse_bhav,
            bse_idx,
            deals_df=pl.DataFrame(
                schema={
                    "trade_date": pl.Date,
                    "ticker": pl.Utf8,
                    "deal_type": pl.Utf8,
                    "client_name": pl.Utf8,
                    "client_archetype": pl.Utf8,
                    "side": pl.Utf8,
                    "quantity": pl.Int64,
                    "trade_price": pl.Float64,
                    "deal_value_inr_cr": pl.Float64,
                    "prev_close": pl.Float64,
                    "discount_to_prev_close_pct": pl.Float64,
                }
            ),
        )
    )

    # 11. CEATLTD: Tyre BOM Margin Squeeze Trap (T-18 Stealth + T-1 Binary Hold active trap)
    ceat_spec = ReplayCaseSpec(
        slug="tyre_bom_margin_squeeze_trap_2025_2026",
        title="CEATLTD — Rubber/Carbon-Black BOM Margin Squeeze Trap",
        ticker="CEATLTD",
        benchmark_index="NIFTY 50",
        hs_codes=["400122", "280300"],
        eval_dates=[date(2026, 4, 11), date(2026, 4, 28)],
        data_provenance="CALIBRATED_OFFLINE_FIXTURE",
        notes="IEC-isolated 45d FIFO BOM CIF spike offsets replacement tyre dispatch boom across T-18 and T-1.",
    )
    ceat_payload = EarningsPayload(
        fiscal_quarter="Q4FY26",
        is_annual_audit=True,
        earnings_window="STEALTH_ACCUMULATION",
        base_dol=2.1,
        revenue_weight=0.88,
        base_pi=1.848,
        fifo_lag_days=45,
        tier1_weight=0.45,
        iec_codes=["0388029910"],
        bom_weights={"400122": 0.65, "280300": 0.35},
    )
    ceat_cats = [
        DatedCatalystSnapshot(
            as_of_date=date(2026, 3, 25),
            event=CatalystEvent(
                catalyst_id="CAT-EARN-CEATLTD-Q4FY26",
                ticker="CEATLTD",
                exchange="NSE",
                isin="INE482A01020",
                catalyst_type=CatalystType.EARNINGS_PRINT,
                forcing_date=date(2026, 4, 29),
                date_confidence=DateConfidence.HISTORICAL_ANCHOR,
                title="CEATLTD Q4FY26 Results (HISTORICAL_ANCHOR, STEALTH_ACCUMULATION)",
                source_dataset_id="earnings_universe_specs",
                source_url="https://www.nseindia.com/get-quotes/equity?symbol=CEATLTD",
                payload=ceat_payload,
            ),
        ),
        DatedCatalystSnapshot(
            as_of_date=date(2026, 4, 18),
            event=CatalystEvent(
                catalyst_id="CAT-EARN-CEATLTD-Q4FY26",
                ticker="CEATLTD",
                exchange="NSE",
                isin="INE482A01020",
                catalyst_type=CatalystType.EARNINGS_PRINT,
                forcing_date=date(2026, 4, 29),
                date_confidence=DateConfidence.CONFIRMED_EXCHANGE,
                title="CEATLTD Q4FY26 Results (CONFIRMED_EXCHANGE, BINARY_EVENT_HOLD)",
                source_dataset_id="nse_board_meetings",
                source_url="https://www.nseindia.com/api/corporate-board-meetings",
                payload=ceat_payload.model_copy(update={"earnings_window": "BINARY_EVENT_HOLD"}),
            ),
        ),
    ]
    ceat_exps = [
        _reg_exp("EXP-CEAT-1", "CAT-EARN-CEATLTD-Q4FY26", "CEATLTD", date(2026, 4, 11), "BULLISH", 1.9, 1.4),
        _reg_exp("EXP-CEAT-2", "CAT-EARN-CEATLTD-Q4FY26", "CEATLTD", date(2026, 4, 28), "BULLISH", 2.1, 1.2),
    ]
    # IEC-isolated DAILY_BOE customs: 45d FIFO baseline [2025-10-01..2026-01-05] vs spike [2026-01-20..2026-02-20]
    ceat_customs: list[dict[str, Any]] = []
    for pdate in [date(2025, 10, 15), date(2025, 11, 15), date(2025, 12, 15), date(2026, 1, 2)]:
        ceat_customs.append(_boe_row(pdate, "400122", "0388029910", 100.0, 200.0, "INDONESIA"))
        ceat_customs.append(_boe_row(pdate, "280300", "0388029910", 80.0, 120.0, "CHINA"))
    for pdate in [date(2026, 1, 20), date(2026, 2, 5), date(2026, 2, 20)]:
        ceat_customs.append(_boe_row(pdate, "400122", "0388029910", 100.0, 234.0, "INDONESIA"))  # +17% CIF
        ceat_customs.append(_boe_row(pdate, "280300", "0388029910", 80.0, 139.2, "CHINA"))      # +16% CIF
    # Demand telemetry: 45 days baseline [02-15..03-31] -> surge [04-01..04-28]
    ceat_dem_rows: list[dict[str, Any]] = []
    cur_d = date(2026, 2, 15)
    day_k = 0
    while cur_d <= date(2026, 4, 28):
        vol = 118.0 if cur_d >= date(2026, 4, 1) else [98.0, 100.0, 102.0][day_k % 3]
        ceat_dem_rows.append(
            {
                "obs_date": cur_d,
                "ticker": "CEATLTD",
                "channel": "PHYSICAL_DISPATCH",
                "region_tier": "ALL_INDIA",
                "sku_or_asin": "PCR_TYRE",
                "raw_bsr": None,
                "stockout_pct": None,
                "dispatch_volume": vol,
                "mrp_inr": 5000.0,
                "realized_price_inr": 4900.0,
                "proxy_weight": 1.0,
            }
        )
        cur_d += timedelta(days=1)
        day_k += 1
    ceat_demand_df = pl.DataFrame(
        ceat_dem_rows,
        schema={
            "obs_date": pl.Date,
            "ticker": pl.Utf8,
            "channel": pl.Utf8,
            "region_tier": pl.Utf8,
            "sku_or_asin": pl.Utf8,
            "raw_bsr": pl.Float64,
            "stockout_pct": pl.Float64,
            "dispatch_volume": pl.Float64,
            "mrp_inr": pl.Float64,
            "realized_price_inr": pl.Float64,
            "proxy_weight": pl.Float64,
        },
    )
    ceat_bhav, ceat_idx = _build_price_series(
        _iter_trading_days(date(2026, 2, 1), date(2026, 8, 30)),
        "CEATLTD",
        "NIFTY 50",
        [(date(2026, 4, 12), -0.0045, 0.0005)],
    )
    created.append(
        _write_isolated_case(
            base_dir / ceat_spec.slug,
            ceat_spec,
            ceat_cats,
            ceat_exps,
            ceat_customs,
            ceat_bhav,
            ceat_idx,
            demand_df=ceat_demand_df,
        )
    )

    # 12. BLUESTARCO: Cooling Coiled Spring Beat (T-22) -> Crowded Chase (T-4) -> Binary Cap (T-1)
    bs_spec = ReplayCaseSpec(
        slug="cooling_coiled_spring_beat_2025_2026",
        title="BLUESTARCO — Cooling Pareto-BSR & Q-Commerce Stealth Beat to Binary Cap",
        ticker="BLUESTARCO",
        benchmark_index="NIFTY 50",
        hs_codes=["741110", "841430"],
        eval_dates=[date(2026, 4, 14), date(2026, 5, 2), date(2026, 5, 5)],
        data_provenance="CALIBRATED_OFFLINE_FIXTURE",
        notes="Summer AC demand acceleration with benign copper/compressor FIFO BOM, Coiled Spring entry, then binary cap.",
    )
    bs_payload = EarningsPayload(
        fiscal_quarter="Q4FY26",
        is_annual_audit=True,
        earnings_window="STEALTH_ACCUMULATION",
        base_dol=2.3,
        revenue_weight=0.85,
        base_pi=1.955,
        fifo_lag_days=45,
        tier1_weight=0.55,
        iec_codes=["0388014511"],
        bom_weights={"741110": 0.55, "841430": 0.45},
    )
    bs_cats = [
        DatedCatalystSnapshot(
            as_of_date=date(2026, 3, 25),
            event=CatalystEvent(
                catalyst_id="CAT-EARN-BLUESTARCO-Q4FY26",
                ticker="BLUESTARCO",
                exchange="NSE",
                isin="INE472A01039",
                catalyst_type=CatalystType.EARNINGS_PRINT,
                forcing_date=date(2026, 5, 6),
                date_confidence=DateConfidence.HISTORICAL_ANCHOR,
                title="BLUESTARCO Q4FY26 Results (STEALTH_ACCUMULATION)",
                source_dataset_id="earnings_universe_specs",
                source_url="https://www.nseindia.com/get-quotes/equity?symbol=BLUESTARCO",
                payload=bs_payload,
            ),
        ),
        DatedCatalystSnapshot(
            as_of_date=date(2026, 4, 24),
            event=CatalystEvent(
                catalyst_id="CAT-EARN-BLUESTARCO-Q4FY26",
                ticker="BLUESTARCO",
                exchange="NSE",
                isin="INE472A01039",
                catalyst_type=CatalystType.EARNINGS_PRINT,
                forcing_date=date(2026, 5, 6),
                date_confidence=DateConfidence.CONFIRMED_EXCHANGE,
                title="BLUESTARCO Q4FY26 Results (INTIMATION_DRIFT)",
                source_dataset_id="nse_board_meetings",
                source_url="https://www.nseindia.com/api/corporate-board-meetings",
                payload=bs_payload.model_copy(update={"earnings_window": "INTIMATION_DRIFT"}),
            ),
        ),
    ]
    bs_exps = [
        _reg_exp("EXP-BS-1", "CAT-EARN-BLUESTARCO-Q4FY26", "BLUESTARCO", date(2026, 4, 14), "NEUTRAL", 1.1, 2.0),
        _reg_exp("EXP-BS-2", "CAT-EARN-BLUESTARCO-Q4FY26", "BLUESTARCO", date(2026, 5, 2), "BULLISH", 8.8, 1.7),
        _reg_exp("EXP-BS-3", "CAT-EARN-BLUESTARCO-Q4FY26", "BLUESTARCO", date(2026, 5, 5), "NEUTRAL", 2.0, 1.9),
    ]
    bs_customs: list[dict[str, Any]] = []
    for pdate in [date(2025, 10, 20), date(2025, 11, 20), date(2025, 12, 20), date(2026, 1, 5)]:
        bs_customs.append(_boe_row(pdate, "741110", "0388014511", 50.0, 500.0, "MALAYSIA"))
        bs_customs.append(_boe_row(pdate, "841430", "0388014511", 50.0, 2250.0, "THAILAND"))
    for pdate in [date(2026, 1, 25), date(2026, 2, 15), date(2026, 3, 5)]:
        bs_customs.append(_boe_row(pdate, "741110", "0388014511", 50.0, 480.0, "MALAYSIA"))   # -4% benign copper
        bs_customs.append(_boe_row(pdate, "841430", "0388014511", 50.0, 2200.0, "THAILAND"))  # -2.2% benign compressor
    bs_dem_rows: list[dict[str, Any]] = []
    cur_d = date(2026, 2, 15)
    day_k = 0
    while cur_d <= date(2026, 5, 5):
        is_surge = cur_d >= date(2026, 4, 1)
        bsr_val = 110.0 if is_surge else [430.0, 400.0, 380.0][day_k % 3]
        so_t1 = 34.0 if is_surge else [8.0, 10.0, 12.0][day_k % 3]
        so_t2 = 30.0 if is_surge else [7.0, 9.0, 11.0][day_k % 3]
        realized = 43600.0 if is_surge else 43000.0
        bs_dem_rows.extend(
            [
                {
                    "obs_date": cur_d,
                    "ticker": "BLUESTARCO",
                    "channel": "MARKETPLACE_BSR",
                    "region_tier": "ALL_INDIA",
                    "sku_or_asin": "AC_15T_INV",
                    "raw_bsr": bsr_val,
                    "stockout_pct": None,
                    "dispatch_volume": None,
                    "mrp_inr": 45000.0,
                    "realized_price_inr": realized,
                    "proxy_weight": 1.0,
                },
                {
                    "obs_date": cur_d,
                    "ticker": "BLUESTARCO",
                    "channel": "QCOMMERCE_DARKSTORE",
                    "region_tier": "TIER1_METRO",
                    "sku_or_asin": "COOLER_QC",
                    "raw_bsr": None,
                    "stockout_pct": so_t1,
                    "dispatch_volume": None,
                    "mrp_inr": None,
                    "realized_price_inr": None,
                    "proxy_weight": 1.0,
                },
                {
                    "obs_date": cur_d,
                    "ticker": "BLUESTARCO",
                    "channel": "QCOMMERCE_DARKSTORE",
                    "region_tier": "TIER2_BHARAT",
                    "sku_or_asin": "COOLER_QC",
                    "raw_bsr": None,
                    "stockout_pct": so_t2,
                    "dispatch_volume": None,
                    "mrp_inr": None,
                    "realized_price_inr": None,
                    "proxy_weight": 1.0,
                },
            ]
        )
        cur_d += timedelta(days=1)
        day_k += 1
    bs_demand_df = pl.DataFrame(
        bs_dem_rows,
        schema={
            "obs_date": pl.Date,
            "ticker": pl.Utf8,
            "channel": pl.Utf8,
            "region_tier": pl.Utf8,
            "sku_or_asin": pl.Utf8,
            "raw_bsr": pl.Float64,
            "stockout_pct": pl.Float64,
            "dispatch_volume": pl.Float64,
            "mrp_inr": pl.Float64,
            "realized_price_inr": pl.Float64,
            "proxy_weight": pl.Float64,
        },
    )
    bs_bhav, bs_idx = _build_price_series(
        _iter_trading_days(date(2026, 2, 1), date(2026, 9, 10)),
        "BLUESTARCO",
        "NIFTY 50",
        [(date(2026, 4, 15), 0.012, 0.0005), (date(2026, 5, 3), -0.002, 0.0005)],
    )
    created.append(
        _write_isolated_case(
            base_dir / bs_spec.slug,
            bs_spec,
            bs_cats,
            bs_exps,
            bs_customs,
            bs_bhav,
            bs_idx,
            demand_df=bs_demand_df,
        )
    )
    return created
