"""Hybrid T-35 Earnings Print catalyst ingestor and smoke-test provider."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from contracts import (
    CATALOG_PATH,
    CatalystEvent,
    CatalystType,
    DataCatalog,
    DateConfidence,
    EarningsPayload,
    read_model,
)
from catalyst_registry.ingestors.base import BaseCatalystIngestor

INELIGIBLE_SECTORS = frozenset({"BFSI", "NBFC", "IT_SERVICES", "INSURANCE", "AMC"})


def _quarter_end_candidates(
    ref_today: date,
    row: dict[str, Any],
) -> list[tuple[date, str, bool]]:
    """Build projected (results_date, fiscal_quarter, is_annual_audit) across adjacent years."""
    q1_off = int(row.get("median_q1_offset_days") or 30)
    q2_off = int(row.get("median_q2_offset_days") or 30)
    q3_off = int(row.get("median_q3_offset_days") or 30)
    q4_off = int(row.get("median_q4_offset_days") or 42)

    candidates: list[tuple[date, str, bool]] = []
    for y in (ref_today.year - 1, ref_today.year, ref_today.year + 1):
        fy_next = str((y + 1) % 100).zfill(2)
        fy_curr = str(y % 100).zfill(2)
        candidates.append((date(y, 6, 30) + timedelta(days=q1_off), f"Q1FY{fy_next}", False))
        candidates.append((date(y, 9, 30) + timedelta(days=q2_off), f"Q2FY{fy_next}", False))
        candidates.append((date(y, 12, 31) + timedelta(days=q3_off), f"Q3FY{fy_next}", False))
        candidates.append((date(y, 3, 31) + timedelta(days=q4_off), f"Q4FY{fy_curr}", True))
    return sorted(candidates, key=lambda item: item[0])


def _tag_earnings_window(days_to_print: int) -> str:
    if 13 <= days_to_print <= 35:
        return "STEALTH_ACCUMULATION"
    if 2 <= days_to_print <= 12:
        return "INTIMATION_DRIFT"
    return "BINARY_EVENT_HOLD"


class EarningsPrintIngestor(BaseCatalystIngestor):
    """Hybrid T-35 earnings calendar ingestor (confirmed board meetings + historical anchors)."""

    ingestor_id = "earnings_print_ingestor"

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

    def ingest(
        self,
        store_dir: Path,
        as_of_date: date | None = None,
    ) -> list[CatalystEvent]:
        catalog_path = store_dir / CATALOG_PATH.name
        if not catalog_path.exists():
            return []
        catalog = read_model(catalog_path, DataCatalog)

        univ_df = self._load_optional_parquet(catalog, store_dir, "earnings_universe_specs")
        if univ_df is None or univ_df.is_empty():
            return []

        meetings_df = self._load_optional_parquet(catalog, store_dir, "nse_board_meetings")
        isin_by_ticker = self._load_isin_lookup(catalog, store_dir)
        ref_today = as_of_date or date.today()
        window_end = ref_today + timedelta(days=35)

        meetings_by_ticker: dict[str, list[dict[str, Any]]] = {}
        if meetings_df is not None and not meetings_df.is_empty():
            upcoming = (
                meetings_df.filter(
                    (pl.col("meeting_date") >= ref_today)
                    & (pl.col("meeting_date") <= window_end)
                )
                .sort("meeting_date")
            )
            for m_row in upcoming.iter_rows(named=True):
                tk = str(m_row["ticker"]).strip().upper()
                meetings_by_ticker.setdefault(tk, []).append(m_row)

        events: list[CatalystEvent] = []
        for row in univ_df.iter_rows(named=True):
            sector = str(row.get("sector") or "").strip().upper()
            eligible = bool(row.get("eligible_for_altdata", True))
            if not eligible or sector in INELIGIBLE_SECTORS:
                continue

            ticker = str(row["ticker"]).strip().upper()
            isin = isin_by_ticker.get(ticker, "INE000A01000")

            forcing_date: date | None = None
            confidence: DateConfidence
            fiscal_quarter: str
            is_annual_audit: bool
            src_dataset: str
            src_url: str

            confirmed_list = meetings_by_ticker.get(ticker)
            if confirmed_list:
                m = confirmed_list[0]
                forcing_date = m["meeting_date"]
                confidence = DateConfidence.CONFIRMED_EXCHANGE
                fiscal_quarter = str(m.get("fiscal_quarter") or "Q2FY27")
                is_annual_audit = bool(m.get("is_annual_audit", False))
                src_dataset = "nse_board_meetings"
                src_url = str(
                    m.get("source_url")
                    or "https://www.nseindia.com/companies-listing/corporate-filings-board-meetings"
                )
            else:
                projected = [
                    item
                    for item in _quarter_end_candidates(ref_today, row)
                    if ref_today <= item[0] <= window_end
                ]
                if not projected:
                    continue
                forcing_date, fiscal_quarter, is_annual_audit = projected[0]
                confidence = DateConfidence.HISTORICAL_ANCHOR
                src_dataset = "earnings_universe_specs"
                src_url = f"https://www.nseindia.com/get-quotes/equity?symbol={ticker}"

            assert forcing_date is not None
            days_to_print = (forcing_date - ref_today).days
            window_tag = _tag_earnings_window(days_to_print)

            base_dol = float(row["base_dol"]) if row.get("base_dol") is not None else None
            rev_w = float(row["revenue_weight"]) if row.get("revenue_weight") is not None else None
            base_pi = round(base_dol * rev_w, 4) if (base_dol is not None and rev_w is not None) else None
            fifo_lag = int(row.get("fifo_lag_days") if row.get("fifo_lag_days") is not None else 45)
            t1_w = float(row.get("tier1_weight") if row.get("tier1_weight") is not None else 0.50)
            iecs = [str(c).strip().upper() for c in (row.get("iec_codes") or []) if str(c).strip()]
            bom_raw = row.get("bom_weights_json")
            bom_weights: dict[str, float] = (
                {str(k): float(v) for k, v in json.loads(str(bom_raw)).items()}
                if bom_raw
                else {}
            )

            events.append(
                CatalystEvent(
                    catalyst_id=f"CAT-EARN-{ticker}-{fiscal_quarter}",
                    ticker=ticker,
                    exchange="NSE",
                    isin=isin,
                    catalyst_type=CatalystType.EARNINGS_PRINT,
                    forcing_date=forcing_date,
                    date_confidence=confidence,
                    title=f"{ticker} {fiscal_quarter} Results ({confidence.value}, {window_tag})",
                    source_dataset_id=src_dataset,
                    source_url=src_url,
                    payload=EarningsPayload(
                        fiscal_quarter=fiscal_quarter,
                        is_annual_audit=is_annual_audit,
                        earnings_window=window_tag,  # type: ignore[arg-type]
                        base_dol=base_dol,
                        revenue_weight=rev_w,
                        base_pi=base_pi,
                        fifo_lag_days=fifo_lag,
                        tier1_weight=t1_w,
                        iec_codes=iecs,
                        bom_weights=bom_weights,
                    ),
                )
            )

        return events


class SmokeEarningsIngestor(BaseCatalystIngestor):
    """Deterministic smoke-test ingestor reading seeded NSE earnings announcements."""

    ingestor_id = "smoke_earnings_ingestor"

    def ingest(self, store_dir: Path) -> list[CatalystEvent]:
        feed_path = store_dir / "nse_corporate_announcements.json"
        if not feed_path.exists():
            return []
        records = json.loads(feed_path.read_text(encoding="utf-8"))
        events: list[CatalystEvent] = []
        for rec in records:
            if rec.get("category") != CatalystType.EARNINGS_PRINT:
                continue
            events.append(
                CatalystEvent(
                    catalyst_id=f"CAT-{rec['announcement_id']}",
                    ticker=rec["ticker"],
                    exchange=rec["exchange"],
                    isin=rec["isin"],
                    catalyst_type=CatalystType.EARNINGS_PRINT,
                    forcing_date=date.fromisoformat(rec["forcing_date"]),
                    date_confidence=DateConfidence(
                        rec.get("date_confidence", DateConfidence.CONFIRMED_EXCHANGE)
                    ),
                    title=rec["title"],
                    source_dataset_id="nse_corporate_announcements",
                    source_url=rec["source_url"],
                    payload=EarningsPayload(
                        fiscal_quarter=rec["fiscal_quarter"],
                        is_annual_audit=rec.get("is_annual_audit", False),
                    ),
                )
            )
        return events
