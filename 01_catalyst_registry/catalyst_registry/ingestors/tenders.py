"""Government / PSU tender award catalyst ingestor (4 forcing dates + JV/BSE cross-match)."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from contracts import (
    CATALOG_PATH,
    CatalystEvent,
    CatalystType,
    DataCatalog,
    DateConfidence,
    TenderPayload,
    read_model,
)
from catalyst_registry.ingestors.base import BaseCatalystIngestor

JV_PATTERN = re.compile(r"(?:\bJV\b|\bCONSORTIUM\b|\bJOINT\s+VENTURE\b)", re.IGNORECASE)
ORDER_HEADLINE_RE = re.compile(
    r"(?:\bLOA\b|LETTER\s+OF\s+AWARD|ORDER\s+WIN|AWARDED|WORK\s+ORDER|CONTRACT\s+VALUE|\bL1\b)",
    re.IGNORECASE,
)


def _match_bidder_entity(
    l1_bidder_name: str,
    entities: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, bool]:
    norm_bidder = re.sub(r"[^A-Z0-9\s]", " ", l1_bidder_name.upper()).strip()
    is_jv = bool(JV_PATTERN.search(l1_bidder_name))
    bidder_tokens = set(norm_bidder.split())

    for ent in entities:
        aliases = [str(a).upper() for a in (ent.get("bidder_aliases") or []) if str(a).strip()]
        for alias in aliases:
            norm_alias = re.sub(r"[^A-Z0-9\s]", " ", alias).strip()
            if not norm_alias:
                continue
            if norm_alias in norm_bidder or norm_bidder in norm_alias:
                return ent, is_jv
            alias_tokens = {t for t in norm_alias.split() if t not in {"LIMITED", "LTD", "INDIA", "PVT", "PRIVATE"}}
            if alias_tokens and alias_tokens.issubset(bidder_tokens):
                return ent, is_jv
    return None, is_jv


def _resolve_counterparty(
    row: dict[str, Any],
    cp_rows: list[dict[str, Any]],
) -> tuple[str | None, str | None]:
    auth_key = row.get("authority_key")
    cp_tier = row.get("counterparty_tier")
    if auth_key and cp_tier:
        return str(auth_key).upper(), str(cp_tier).upper()

    auth_name = str(row.get("issuing_authority") or "").upper()
    for cp in cp_rows:
        if auth_key and str(cp["authority_key"]).upper() == str(auth_key).upper():
            return str(cp["authority_key"]).upper(), str(cp["counterparty_tier"]).upper()
        for alias in cp.get("authority_aliases") or []:
            if str(alias).upper() in auth_name:
                return str(cp["authority_key"]).upper(), str(cp["counterparty_tier"]).upper()
    return (str(auth_key).upper() if auth_key else None), (str(cp_tier).upper() if cp_tier else None)


class GovtTenderIngestor(BaseCatalystIngestor):
    """Reads catalog.json -> tender_entity_mapping, cppp_gem_bid_sheets, counterparty_payment_health, exchange_announcements."""

    ingestor_id = "govt_tender_ingestor"

    def _load_optional_parquet(
        self,
        catalog: DataCatalog,
        store_dir: Path,
        dataset_id: str,
    ) -> pl.DataFrame | None:
        manifest = catalog.datasets.get(dataset_id)
        if manifest is None:
            return None
        path = store_dir / manifest.relative_path
        if not path.exists():
            return None
        return pl.read_parquet(path)

    def _load_isin_lookup(self, catalog: DataCatalog, store_dir: Path) -> dict[str, str]:
        eq_df = self._load_optional_parquet(catalog, store_dir, "equity_master")
        if eq_df is None or eq_df.is_empty():
            return {}
        return {
            str(row["ticker"]).upper(): str(row["isin"]).upper()
            for row in eq_df.select(["ticker", "isin"]).iter_rows(named=True)
            if row.get("isin") and len(str(row["isin"]).strip()) == 12
        }

    def _build_payload(
        self,
        row: dict[str, Any],
        entity: dict[str, Any],
        tender_stage: str,
        auth_key: str | None,
        cp_tier: str | None,
        is_jv: bool,
    ) -> TenderPayload:
        exec_months = row.get("execution_months")
        return TenderPayload(
            tender_id=str(row["tender_id"]),
            issuing_authority=str(row["issuing_authority"]),
            order_value_inr_cr=float(row["l1_bid_inr_cr"]),
            execution_months=int(exec_months) if exec_months is not None and int(exec_months) > 0 else 24,
            tender_stage=tender_stage,  # type: ignore[arg-type]
            counterparty_tier=cp_tier,  # type: ignore[arg-type]
            contract_pricing_type=row.get("contract_pricing_type"),  # type: ignore[arg-type]
            authority_key=auth_key,
            department_estimate_inr_cr=row.get("department_estimate_inr_cr"),
            qualified_bidder_count=row.get("qualified_bidder_count"),
            trailing_annual_rev_cr=entity.get("trailing_annual_rev_cr"),
            company_jv_share_pct=float(row.get("jv_share_pct") or 100.0),
            is_jv_consortium=bool(row.get("is_jv_consortium") or is_jv),
        )

    def ingest(self, store_dir: Path) -> list[CatalystEvent]:
        catalog_path = store_dir / CATALOG_PATH.name
        if not catalog_path.exists():
            return []
        catalog = read_model(catalog_path, DataCatalog)

        entity_df = self._load_optional_parquet(catalog, store_dir, "tender_entity_mapping")
        bid_df = self._load_optional_parquet(catalog, store_dir, "cppp_gem_bid_sheets")
        if entity_df is None or entity_df.is_empty() or bid_df is None or bid_df.is_empty():
            return []

        cp_df = self._load_optional_parquet(catalog, store_dir, "counterparty_payment_health")
        ann_df = self._load_optional_parquet(catalog, store_dir, "exchange_announcements")
        isin_by_ticker = self._load_isin_lookup(catalog, store_dir)

        entities = entity_df.to_dicts()
        cp_rows = cp_df.to_dicts() if cp_df is not None and not cp_df.is_empty() else []

        # Index BSE order-win / LoA announcements by ticker
        bse_loas_by_ticker: dict[str, list[dict[str, Any]]] = {}
        if ann_df is not None and not ann_df.is_empty():
            for ann in ann_df.iter_rows(named=True):
                tk = str(ann.get("ticker") or "").strip().upper()
                headline = str(ann.get("headline") or "")
                if tk and ORDER_HEADLINE_RE.search(headline):
                    bse_loas_by_ticker.setdefault(tk, []).append(ann)

        events: list[CatalystEvent] = []
        for row in bid_df.iter_rows(named=True):
            entity, jv_detected = _match_bidder_entity(str(row["l1_bidder_name"]), entities)
            if entity is None:
                continue

            ticker = str(entity["ticker"]).upper()
            isin = isin_by_ticker.get(ticker, "INE000000000")
            tender_id = str(row["tender_id"])
            status = str(row["status"]).upper()
            bid_open_dt: date = row["bid_open_date"]
            loa_dt: date | None = row.get("loa_date")
            status_dt: date = row["status_date"]
            source_url = row.get("source_url") or "https://eprocure.gov.in/"
            auth_key, cp_tier = _resolve_counterparty(row, cp_rows)
            is_jv = bool(row.get("is_jv_consortium") or jv_detected)

            # Check for matching BSE LoA headline on or after bid_open_date
            matched_ann: dict[str, Any] | None = None
            for ann in bse_loas_by_ticker.get(ticker, []):
                pub_dt = ann.get("published_at_utc")
                pub_date = pub_dt.date() if isinstance(pub_dt, datetime) else None
                if pub_date is not None and pub_date >= bid_open_dt:
                    # Prefer explicit tender_id mention or authority mention if multiple announcements exist
                    hl_upper = str(ann.get("headline") or "").upper()
                    if tender_id.upper() in hl_upper or str(row["issuing_authority"]).upper() in hl_upper or matched_ann is None:
                        matched_ann = ann

            # 1. SILENT_L1_DECLARATION: L1 declared with no matching BSE LoA announcement yet
            if status == "L1_DECLARED" and matched_ann is None:
                events.append(
                    CatalystEvent(
                        catalyst_id=f"CAT-TENDER-L1-{tender_id}-{ticker}",
                        ticker=ticker,
                        exchange="NSE",
                        isin=isin,
                        catalyst_type=CatalystType.GOVT_TENDER_AWARD,
                        forcing_date=bid_open_dt,
                        date_confidence=DateConfidence.REGULATORY_GAZETTE,
                        title=f"Silent L1 Bid Declared: {tender_id} ({row['issuing_authority']})",
                        source_dataset_id="cppp_gem_bid_sheets",
                        source_url=source_url,
                        payload=self._build_payload(row, entity, "BID_OPENED_L1", auth_key, cp_tier, is_jv),
                    )
                )

            # 2. BSE_LOA_HEADLINE_AUDIT: LOA_ISSUED or matched BSE LoA announcement
            if status == "LOA_ISSUED" or (status == "L1_DECLARED" and matched_ann is not None):
                ann_pub = matched_ann.get("published_at_utc") if matched_ann else None
                ann_date = ann_pub.date() if isinstance(ann_pub, datetime) else None
                audit_dt = loa_dt or ann_date or status_dt
                ann_url = (matched_ann.get("pdf_url") if matched_ann else None) or source_url
                events.append(
                    CatalystEvent(
                        catalyst_id=f"CAT-TENDER-LOA-{tender_id}-{ticker}",
                        ticker=ticker,
                        exchange="NSE",
                        isin=isin,
                        catalyst_type=CatalystType.GOVT_TENDER_AWARD,
                        forcing_date=audit_dt,
                        date_confidence=DateConfidence.CONFIRMED_EXCHANGE,
                        title=f"Tender LoA Headline Audit: {tender_id} ({row['issuing_authority']})",
                        source_dataset_id="exchange_announcements" if matched_ann else "cppp_gem_bid_sheets",
                        source_url=ann_url,
                        payload=self._build_payload(row, entity, "LOA_AWARDED", auth_key, cp_tier, is_jv),
                    )
                )

            # 3. TENDER_CANCELLATION_SHOCK
            if status in ("CANCELLED", "RETENDERED"):
                events.append(
                    CatalystEvent(
                        catalyst_id=f"CAT-TENDER-CANCEL-{tender_id}-{ticker}-{status}",
                        ticker=ticker,
                        exchange="NSE",
                        isin=isin,
                        catalyst_type=CatalystType.GOVT_TENDER_AWARD,
                        forcing_date=status_dt,
                        date_confidence=DateConfidence.REGULATORY_GAZETTE,
                        title=f"Tender {status.title()} Shock: {tender_id} ({row['issuing_authority']})",
                        source_dataset_id="cppp_gem_bid_sheets",
                        source_url=source_url,
                        payload=self._build_payload(row, entity, "CANCELLED_RETENDER", auth_key, cp_tier, is_jv),
                    )
                )

            # 4. EXECUTION_MARGIN_CHECKPOINT (loa_date + 120d)
            if status == "LOA_ISSUED" and loa_dt is not None:
                events.append(
                    CatalystEvent(
                        catalyst_id=f"CAT-TENDER-EXEC-{tender_id}-{ticker}",
                        ticker=ticker,
                        exchange="NSE",
                        isin=isin,
                        catalyst_type=CatalystType.GOVT_TENDER_AWARD,
                        forcing_date=loa_dt + timedelta(days=120),
                        date_confidence=DateConfidence.ESTIMATED_WINDOW,
                        title=f"Tender Execution Margin Checkpoint: {tender_id}",
                        source_dataset_id="cppp_gem_bid_sheets",
                        source_url=source_url,
                        payload=self._build_payload(row, entity, "LOA_AWARDED", auth_key, cp_tier, is_jv),
                    )
                )

        return events
