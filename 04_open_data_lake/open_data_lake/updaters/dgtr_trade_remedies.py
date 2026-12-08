"""Live DGTR anti-dumping / trade remedies updater with BeautifulSoup HTML + inbox fallback."""

from __future__ import annotations

import json
import logging
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import polars as pl
from bs4 import BeautifulSoup

from contracts import DATA_LAKE_INBOX_DIR
from open_data_lake.http_client import HttpFetchError, ResilientHttpClient
from open_data_lake.updaters._common import (
    atomic_write_parquet,
    clean_str,
    parse_csv_rows,
    parse_trade_date,
)
from open_data_lake.updaters.base import BaseDatasetUpdater, iter_inbox_files

logger = logging.getLogger(__name__)

DGTR_ONGOING_URL = "https://www.dgtr.gov.in/en/anti-dumping-ongoing-investigation"
HS_CODE_RE = re.compile(r"\b(\d{4,8})\b")

DGTR_SCHEMA: dict[str, pl.DataType] = {
    "case_id": pl.Utf8,
    "file_no": pl.Utf8,
    "product_name": pl.Utf8,
    "hs_codes": pl.List(pl.Utf8),
    "subject_countries": pl.List(pl.Utf8),
    "applicant_names": pl.List(pl.Utf8),
    "investigation_type": pl.Utf8,
    "stage": pl.Utf8,
    "stage_date": pl.Date,
    "expiry_date": pl.Date,
    "pdf_url": pl.Utf8,
}


def _split_list(val: object) -> list[str]:
    if val is None:
        return []
    if isinstance(val, list):
        return [str(v).strip() for v in val if str(v).strip()]
    return [part.strip() for part in re.split(r"[;|,]", str(val)) if part.strip()]


def _infer_stage(text: str) -> str:
    upper = text.upper()
    if "CBIC" in upper or "IMPOSED" in upper or "NOTIFICATION" in upper:
        return "CBIC_IMPOSED"
    if "FINAL" in upper:
        return "FINAL_FINDINGS"
    if "PRELIM" in upper:
        return "PRELIM_FINDINGS"
    return "INITIATION"


def _infer_investigation_type(text: str) -> str:
    upper = text.upper()
    if "SUNSET" in upper or "SSR" in upper:
        return "SUNSET_REVIEW"
    if "ABSORPTION" in upper:
        return "ANTI_ABSORPTION"
    return "ORIGINAL"


def _parse_optional_date(val: object) -> date | None:
    text = clean_str(val)
    if text is None:
        return None
    try:
        return parse_trade_date(text)
    except ValueError:
        return None


def _normalize_dgtr_record(raw: dict[str, Any], fallback_date: date) -> dict[str, Any] | None:
    product_name = clean_str(raw.get("product_name") or raw.get("product"))
    file_no = clean_str(raw.get("file_no")) or ""
    case_id = clean_str(raw.get("case_id")) or (f"DGTR-{file_no}" if file_no else None)
    if not product_name or not case_id:
        return None

    raw_hs = raw.get("hs_codes") or raw.get("hs_code")
    hs_codes = _split_list(raw_hs)
    if not hs_codes:
        hs_codes = HS_CODE_RE.findall(product_name)

    stage_raw = clean_str(raw.get("stage")) or ""
    stage = stage_raw.upper() if stage_raw.upper() in {
        "INITIATION",
        "PRELIM_FINDINGS",
        "FINAL_FINDINGS",
        "CBIC_IMPOSED",
    } else _infer_stage(stage_raw)

    inv_raw = clean_str(raw.get("investigation_type")) or ""
    inv_type = inv_raw.upper() if inv_raw.upper() in {
        "ORIGINAL",
        "SUNSET_REVIEW",
        "ANTI_ABSORPTION",
    } else _infer_investigation_type(f"{inv_raw} {product_name} {stage_raw}")

    stage_date = _parse_optional_date(raw.get("stage_date")) or fallback_date
    expiry_date = _parse_optional_date(raw.get("expiry_date"))

    return {
        "case_id": case_id,
        "file_no": file_no or case_id,
        "product_name": product_name,
        "hs_codes": hs_codes,
        "subject_countries": [c.upper() for c in _split_list(raw.get("subject_countries") or raw.get("countries"))],
        "applicant_names": [a.upper() for a in _split_list(raw.get("applicant_names") or raw.get("applicants"))],
        "investigation_type": inv_type,
        "stage": stage,
        "stage_date": stage_date,
        "expiry_date": expiry_date,
        "pdf_url": clean_str(raw.get("pdf_url")),
    }


def parse_dgtr_html(html_text: str, base_url: str, fallback_date: date) -> list[dict[str, Any]]:
    """Extract DGTR trade remedy rows from HTML tables using BeautifulSoup."""
    soup = BeautifulSoup(html_text, "html.parser")
    records: list[dict[str, Any]] = []
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if len(rows) < 2:
            continue
        headers = [th.get_text(" ", strip=True).lower() for th in rows[0].find_all(["th", "td"])]
        for tr in rows[1:]:
            cells = tr.find_all(["td", "th"])
            if len(cells) < 2:
                continue
            cell_texts = [c.get_text(" ", strip=True) for c in cells]
            link_tag = tr.find("a", href=True)
            pdf_url = urljoin(base_url, link_tag["href"]) if link_tag else None

            row_map = {headers[i]: cell_texts[i] for i in range(min(len(headers), len(cell_texts)))}
            file_no = next((v for k, v in row_map.items() if "file" in k or "case" in k), cell_texts[0])
            product = next((v for k, v in row_map.items() if "product" in k or "item" in k or "title" in k), cell_texts[1])
            countries = next((v for k, v in row_map.items() if "countr" in k), "")
            applicants = next((v for k, v in row_map.items() if "applic" in k or "petition" in k), "")
            stage_text = next((v for k, v in row_map.items() if "stage" in k or "status" in k), "INITIATION")
            date_text = next((v for k, v in row_map.items() if "date" in k), "")
            hs_text = next((v for k, v in row_map.items() if "hs" in k or "itc" in k), "")

            normalized = _normalize_dgtr_record(
                {
                    "case_id": f"DGTR-{file_no}" if file_no else None,
                    "file_no": file_no,
                    "product_name": product,
                    "hs_codes": HS_CODE_RE.findall(f"{hs_text} {product}"),
                    "subject_countries": countries,
                    "applicant_names": applicants,
                    "stage": stage_text,
                    "stage_date": date_text,
                    "pdf_url": pdf_url,
                },
                fallback_date=fallback_date,
            )
            if normalized is not None:
                records.append(normalized)
    return records


class DgtrTradeRemediesUpdater(BaseDatasetUpdater):
    """Fetches DGTR anti-dumping investigation tables and merges inbox/dgtr_cases drops."""

    dataset_id = "dgtr_trade_remedies"
    source_name = "DGTR_TRADE_REMEDIES"
    file_format = "parquet"
    relative_path = "dgtr_trade_remedies.parquet"
    freshness_ttl_hours = 48

    def __init__(
        self,
        http_client: ResilientHttpClient | None = None,
        inbox_dir: Path | None = None,
    ) -> None:
        self._http_client = http_client
        self.inbox_dir = inbox_dir or DATA_LAKE_INBOX_DIR

    def _load_inbox(self, fallback_date: date) -> list[dict[str, Any]]:
        dgtr_inbox = self.inbox_dir / "dgtr_cases"
        rows: list[dict[str, Any]] = []
        for json_path in iter_inbox_files(dgtr_inbox, (".json",)):
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            items = payload if isinstance(payload, list) else payload.get("cases", [])
            for item in items:
                norm = _normalize_dgtr_record(item, fallback_date)
                if norm is not None:
                    rows.append(norm)
        for csv_path in iter_inbox_files(dgtr_inbox, (".csv",)):
            for item in parse_csv_rows(csv_path.read_text(encoding="utf-8", errors="replace")):
                norm = _normalize_dgtr_record(item, fallback_date)
                if norm is not None:
                    rows.append(norm)
        return rows

    def update(self, store_dir: Path, as_of_utc: datetime) -> tuple[Path, int]:
        out_path = store_dir / self.relative_path
        fallback_date = as_of_utc.date()
        records: list[dict[str, Any]] = []

        def _fetch(client: ResilientHttpClient) -> str | None:
            try:
                return client.get_text(DGTR_ONGOING_URL, allow_404=True)
            except HttpFetchError as exc:
                logger.warning("DGTR live scrape failed (%s); using inbox/dgtr_cases fallback.", exc)
                return None

        if self._http_client is not None:
            html_text = _fetch(self._http_client)
        else:
            with ResilientHttpClient() as client:
                html_text = _fetch(client)

        if html_text:
            records.extend(parse_dgtr_html(html_text, DGTR_ONGOING_URL, fallback_date))

        records.extend(self._load_inbox(fallback_date))

        new_df = (
            pl.DataFrame(records, schema=DGTR_SCHEMA)
            if records
            else pl.DataFrame(schema=DGTR_SCHEMA)
        )

        if out_path.exists():
            existing_df = pl.read_parquet(out_path)
            if not existing_df.is_empty():
                combined = pl.concat([existing_df.cast(DGTR_SCHEMA), new_df], how="vertical")
            else:
                combined = new_df
        else:
            combined = new_df

        if not combined.is_empty():
            combined = (
                combined.unique(subset=["case_id", "stage", "stage_date"], keep="last")
                .sort(["stage_date", "case_id"], descending=[True, False])
            )

        atomic_write_parquet(out_path, combined)
        return out_path, combined.height
