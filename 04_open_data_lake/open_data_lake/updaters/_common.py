"""Shared parsing, incremental date-window, and atomic Parquet helpers for Pillar 4 updaters."""

from __future__ import annotations

import csv
import io
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl

IST = timezone(timedelta(hours=5, minutes=30))
NULL_TOKENS = frozenset({"", "-", "--", "NA", "N/A", "NULL", "NONE"})


def atomic_write_parquet(path: Path, df: pl.DataFrame) -> None:
    """Write a Polars DataFrame to a sibling .tmp file and atomically swap via os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        df.write_parquet(tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def iter_weekdays(start_date: date, end_date: date) -> list[date]:
    """Return all Monday-Friday dates from start_date to end_date inclusive."""
    if end_date < start_date:
        return []
    days: list[date] = []
    cur = start_date
    while cur <= end_date:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    return days


def compute_incremental_weekdays(
    existing_min: date | None,
    existing_max: date | None,
    target_start_date: date,
    end_date: date,
    *,
    full_backfill: bool = False,
    left_tail_grace_days: int = 7,
) -> list[date]:
    """Compute missing weekdays for right-tail updates and left-tail history backfills."""
    if full_backfill or existing_min is None or existing_max is None:
        return iter_weekdays(target_start_date, end_date)

    missing: set[date] = set()
    if existing_min > target_start_date + timedelta(days=left_tail_grace_days):
        left_end = min(end_date, existing_min - timedelta(days=1))
        missing.update(iter_weekdays(target_start_date, left_end))

    right_start = max(target_start_date, existing_max + timedelta(days=1))
    missing.update(iter_weekdays(right_start, end_date))
    return sorted(missing)


def clean_str(val: object) -> str | None:
    if val is None:
        return None
    text = str(val).strip()
    if text.upper() in NULL_TOKENS:
        return None
    return text


def clean_float(val: object) -> float | None:
    text = clean_str(val)
    if text is None:
        return None
    text = text.replace(",", "")
    try:
        return float(text)
    except ValueError:
        return None


def clean_int(val: object) -> int | None:
    text = clean_str(val)
    if text is None:
        return None
    text = text.replace(",", "")
    try:
        return int(float(text))
    except ValueError:
        return None


def parse_trade_date(val: str | None, fallback: date | None = None) -> date:
    """Parse common NSE CSV date formats (DD-Mon-YYYY, DD-MM-YYYY, YYYY-MM-DD)."""
    text = clean_str(val)
    if text is None:
        if fallback is not None:
            return fallback
        raise ValueError("Empty trade date with no fallback")
    for fmt in ("%d-%b-%Y", "%d-%B-%Y", "%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y", "%d %b %Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    if fallback is not None:
        return fallback
    raise ValueError(f"Unrecognized date format: {text!r}")


def parse_csv_rows(csv_text: str) -> list[dict[str, str]]:
    """Parse CSV text with stripped BOM, stripped header names, and stripped values."""
    cleaned = csv_text.lstrip("\ufeff").strip()
    if not cleaned:
        return []
    reader = csv.DictReader(io.StringIO(cleaned))
    if reader.fieldnames is None:
        return []
    norm_fields = [name.strip() if name is not None else "" for name in reader.fieldnames]
    rows: list[dict[str, str]] = []
    for raw_row in reader:
        row: dict[str, str] = {}
        for orig_key, norm_key in zip(reader.fieldnames, norm_fields):
            if not norm_key:
                continue
            val = raw_row.get(orig_key)
            row[norm_key] = val.strip() if isinstance(val, str) else ""
        if any(row.values()):
            rows.append(row)
    return rows


def parse_bse_timestamp_utc(raw_ts: str | None) -> datetime:
    """Parse BSE IST timestamp string into timezone-aware UTC datetime."""
    text = clean_str(raw_ts)
    if text is None:
        return datetime.now(timezone.utc)

    normalized = text.replace("T", " ").split(".")[0]
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
        "%d-%m-%Y %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%d-%b-%Y %H:%M:%S",
    ):
        try:
            dt = datetime.strptime(normalized, fmt)
            return dt.replace(tzinfo=IST).astimezone(timezone.utc)
        except ValueError:
            continue
    return datetime.fromisoformat(text).astimezone(timezone.utc)
