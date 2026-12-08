"""Live BIS QCO Compulsory Certification registry updater with status-transition preservation."""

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

BIS_QCO_URL = "https://www.bis.gov.in/product-certification/products-under-compulsory-certification/"
IS_STD_RE = re.compile(r"\bIS\s*\d+(?:\s*\([^)]+\))?(?::\s*\d{4})?", re.IGNORECASE)
HS_CODE_RE = re.compile(r"\b(\d{4,8})\b")
SO_NUMBER_RE = re.compile(r"\bS\.?O\.?\s*\d+\s*\(?E?\)?", re.IGNORECASE)

VALID_QCO_STATUSES = frozenset({"NOTIFIED", "ENFORCED", "DEFERRED", "SUPERSEDED", "RESCINDED"})

BIS_QCO_SCHEMA: dict[str, pl.DataType] = {
    "qco_id": pl.Utf8,
    "so_number": pl.Utf8,
    "product_name": pl.Utf8,
    "is_standards": pl.List(pl.Utf8),
    "hs_codes": pl.List(pl.Utf8),
    "status": pl.Utf8,
    "effective_date_general": pl.Date,
    "effective_date_small": pl.Date,
    "effective_date_micro": pl.Date,
    "amendment_date": pl.Date,
    "source_url": pl.Utf8,
}


def _split_list(val: object) -> list[str]:
    if val is None:
        return []
    if isinstance(val, list):
        return [str(v).strip() for v in val if str(v).strip()]
    return [part.strip() for part in re.split(r"[;|,]", str(val)) if part.strip()]


def _parse_optional_date(val: object) -> date | None:
    text = clean_str(val)
    if text is None:
        return None
    try:
        return parse_trade_date(text)
    except ValueError:
        return None


def _normalize_status(raw_status: object, context_text: str = "") -> str:
    text = (clean_str(raw_status) or "").upper()
    if text in VALID_QCO_STATUSES:
        return text
    combined = f"{text} {context_text}".upper()
    if "RESCIND" in combined or "WITHDRAW" in combined or "OMIT" in combined:
        return "RESCINDED"
    if "SUPERSED" in combined:
        return "SUPERSEDED"
    if "DEFER" in combined or "EXTEND" in combined or "POSTPON" in combined:
        return "DEFERRED"
    if "ENFORC" in combined or "IN FORCE" in combined or "IMPLEMENTED" in combined:
        return "ENFORCED"
    return "NOTIFIED"


def _normalize_qco_record(raw: dict[str, Any]) -> dict[str, Any] | None:
    product_name = clean_str(raw.get("product_name") or raw.get("product"))
    if not product_name:
        return None
    qco_id = clean_str(raw.get("qco_id"))
    so_number = clean_str(raw.get("so_number"))
    if qco_id is None:
        slug = re.sub(r"[^A-Z0-9]+", "-", product_name.upper()).strip("-")[:32]
        qco_id = f"BIS-{slug}"

    is_standards = _split_list(raw.get("is_standards") or raw.get("is_standard"))
    if not is_standards:
        is_standards = IS_STD_RE.findall(product_name)

    hs_codes = _split_list(raw.get("hs_codes") or raw.get("hs_code"))
    if not hs_codes:
        hs_codes = HS_CODE_RE.findall(product_name)

    status = _normalize_status(raw.get("status"), context_text=product_name)
    return {
        "qco_id": qco_id,
        "so_number": so_number,
        "product_name": product_name,
        "is_standards": is_standards,
        "hs_codes": hs_codes,
        "status": status,
        "effective_date_general": _parse_optional_date(raw.get("effective_date_general")),
        "effective_date_small": _parse_optional_date(raw.get("effective_date_small")),
        "effective_date_micro": _parse_optional_date(raw.get("effective_date_micro")),
        "amendment_date": _parse_optional_date(raw.get("amendment_date")),
        "source_url": clean_str(raw.get("source_url")),
    }


def parse_bis_html(html_text: str, base_url: str) -> list[dict[str, Any]]:
    """Extract BIS QCO registry table rows using BeautifulSoup."""
    soup = BeautifulSoup(html_text, "html.parser")
    records: list[dict[str, Any]] = []
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if len(rows) < 2:
            continue
        headers = [th.get_text(" ", strip=True).lower() for th in rows[0].find_all(["th", "td"])]
        for idx, tr in enumerate(rows[1:], start=1):
            cells = tr.find_all(["td", "th"])
            if len(cells) < 2:
                continue
            cell_texts = [c.get_text(" ", strip=True) for c in cells]
            link_tag = tr.find("a", href=True)
            source_url = urljoin(base_url, link_tag["href"]) if link_tag else base_url

            row_map = {headers[i]: cell_texts[i] for i in range(min(len(headers), len(cell_texts)))}
            product = next((v for k, v in row_map.items() if "product" in k or "item" in k), cell_texts[1])
            is_std_text = next((v for k, v in row_map.items() if "is " in k or "standard" in k), "")
            so_text = next((v for k, v in row_map.items() if "s.o" in k or "gazette" in k or "notification" in k), "")
            eff_gen = next((v for k, v in row_map.items() if "effective" in k or "date" in k), "")
            status_text = next((v for k, v in row_map.items() if "status" in k or "remark" in k), "")
            hs_text = next((v for k, v in row_map.items() if "hs" in k or "itc" in k), "")

            so_match = SO_NUMBER_RE.search(f"{so_text} {product}")
            so_number = so_match.group(0) if so_match else clean_str(so_text)

            norm = _normalize_qco_record(
                {
                    "qco_id": f"BIS-QCO-{idx:04d}",
                    "so_number": so_number,
                    "product_name": product,
                    "is_standards": IS_STD_RE.findall(f"{is_std_text} {product}"),
                    "hs_codes": HS_CODE_RE.findall(hs_text),
                    "status": _normalize_status(status_text, context_text=f"{so_text} {product}"),
                    "effective_date_general": eff_gen,
                    "source_url": source_url,
                }
            )
            if norm is not None:
                records.append(norm)
    return records


class BisQcoRegistryUpdater(BaseDatasetUpdater):
    """Fetches BIS compulsory certification tables and preserves QCO status transitions."""

    dataset_id = "bis_qco_registry"
    source_name = "BIS_QCO_REGISTRY"
    file_format = "parquet"
    relative_path = "bis_qco_registry.parquet"
    freshness_ttl_hours = 72

    def __init__(
        self,
        http_client: ResilientHttpClient | None = None,
        inbox_dir: Path | None = None,
    ) -> None:
        self._http_client = http_client
        self.inbox_dir = inbox_dir or DATA_LAKE_INBOX_DIR

    def _load_inbox(self) -> list[dict[str, Any]]:
        bis_inbox = self.inbox_dir / "bis_qco"
        rows: list[dict[str, Any]] = []
        for json_path in iter_inbox_files(bis_inbox, (".json",)):
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            items = payload if isinstance(payload, list) else payload.get("qcos", [])
            for item in items:
                norm = _normalize_qco_record(item)
                if norm is not None:
                    rows.append(norm)
        for csv_path in iter_inbox_files(bis_inbox, (".csv",)):
            for item in parse_csv_rows(csv_path.read_text(encoding="utf-8", errors="replace")):
                norm = _normalize_qco_record(item)
                if norm is not None:
                    rows.append(norm)
        return rows

    def update(self, store_dir: Path, as_of_utc: datetime) -> tuple[Path, int]:
        out_path = store_dir / self.relative_path
        records: list[dict[str, Any]] = []

        def _fetch(client: ResilientHttpClient) -> str | None:
            try:
                return client.get_text(BIS_QCO_URL, allow_404=True)
            except HttpFetchError as exc:
                logger.warning("BIS QCO live scrape failed (%s); using inbox/bis_qco fallback.", exc)
                return None

        if self._http_client is not None:
            html_text = _fetch(self._http_client)
        else:
            with ResilientHttpClient() as client:
                html_text = _fetch(client)

        if html_text:
            records.extend(parse_bis_html(html_text, BIS_QCO_URL))

        records.extend(self._load_inbox())

        new_df = (
            pl.DataFrame(records, schema=BIS_QCO_SCHEMA)
            if records
            else pl.DataFrame(schema=BIS_QCO_SCHEMA)
        )

        if out_path.exists():
            existing_df = pl.read_parquet(out_path)
            if not existing_df.is_empty():
                combined = pl.concat([existing_df.cast(BIS_QCO_SCHEMA), new_df], how="vertical")
            else:
                combined = new_df
        else:
            combined = new_df

        if not combined.is_empty():
            combined = (
                combined.unique(
                    subset=["qco_id", "status", "so_number", "amendment_date"],
                    keep="last",
                )
                .sort(["qco_id", "status"])
            )

        atomic_write_parquet(out_path, combined)
        return out_path, combined.height
