"""YAML-frontmatter Markdown review cards, drift fingerprinting, and zero-clobber sync."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from pydantic import Field, ValidationError

from contracts import (
    AssumptionClaim,
    CatalystEvent,
    CatalystType,
    ContractBase,
    DataCatalog,
    MarketPositioningSnapshot,
    RegulatoryPayload,
    Ticker,
    VerificationStatus,
)

STARTER_METRIC_BY_TYPE: dict[CatalystType, tuple[str, str, str, str]] = {
    CatalystType.REGULATORY_QCO_ADD: (
        "realization_lift_pct",
        "pct",
        "BULLISH",
        "Draft expectation on domestic realization/margin impact from regulatory action.",
    ),
    CatalystType.EARNINGS_PRINT: (
        "eps_surprise_pct",
        "pct",
        "NEUTRAL",
        "Draft consensus expectation ahead of quarterly/annual earnings print.",
    ),
    CatalystType.CAPEX_COMMISSIONING: (
        "ramp_utilization_pct",
        "pct",
        "NEUTRAL",
        "Draft street assumption for initial post-commissioning plant utilization.",
    ),
    CatalystType.GOVT_TENDER_AWARD: (
        "l1_ebitda_margin_pct",
        "pct",
        "BULLISH",
        "Draft margin expectation on awarded government/PSU tender execution.",
    ),
    CatalystType.SUPPLY_LOCKIN_EXPIRY: (
        "supply_absorption_pct",
        "pct",
        "BEARISH",
        "Draft expectation on secondary supply absorption at lock-in expiry.",
    ),
}


class ReviewCardFrontmatter(ContractBase):
    """Strict YAML frontmatter schema for human-in-the-loop expectation review cards."""

    catalyst_id: str = Field(min_length=1)
    ticker: Ticker
    catalyst_fingerprint: str = Field(min_length=12, max_length=12)
    needs_reverification: bool = False
    assumptions: list[AssumptionClaim] = Field(min_length=1)
    notes: str | None = None


def compute_catalyst_fingerprint(event: CatalystEvent) -> str:
    """Compute deterministic 12-char SHA-256 fingerprint of catalyst date & payload."""
    canonical = {
        "forcing_date": event.forcing_date.isoformat(),
        "date_confidence": str(event.date_confidence),
        "payload": event.payload.model_dump(mode="json"),
    }
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def parse_review_card(card_path: Path) -> tuple[ReviewCardFrontmatter, str]:
    """Parse and validate a YAML-frontmatter Markdown review card."""
    text = card_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"Review card {card_path} must start with '---' YAML frontmatter delimiter on line 1.")

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        raise ValueError(f"Review card {card_path} is missing closing '---' YAML frontmatter delimiter.")

    yaml_block = "\n".join(lines[1:end_idx])
    body_markdown = "\n".join(lines[end_idx + 1 :]).lstrip("\n")

    try:
        parsed = yaml.safe_load(yaml_block)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in review card {card_path}: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError(f"Review card {card_path} frontmatter must be a YAML mapping.")

    try:
        frontmatter = ReviewCardFrontmatter.model_validate(parsed)
    except ValidationError as exc:
        raise ValueError(f"Schema validation failed for review card {card_path}: {exc}") from exc

    return frontmatter, body_markdown


def write_review_card_atomic(
    card_path: Path,
    frontmatter: ReviewCardFrontmatter,
    body_markdown: str,
) -> None:
    """Render YAML frontmatter + Markdown body and write atomically."""
    yaml_text = yaml.safe_dump(
        frontmatter.model_dump(mode="json"),
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    ).rstrip()
    full_text = f"---\n{yaml_text}\n---\n\n{body_markdown.rstrip()}\n"
    _atomic_write_text(card_path, full_text)


def load_recent_filings(
    ticker: str,
    isin: str,
    catalog: DataCatalog | None,
    store_dir: Path,
    limit: int = 5,
) -> list[dict[str, str]]:
    """Load latest exchange announcements for ticker/ISIN from Pillar 4 via catalog.json."""
    if catalog is None:
        return []
    manifest = catalog.datasets.get("exchange_announcements")
    if manifest is None:
        return []
    ann_path = store_dir / manifest.relative_path
    if not ann_path.exists():
        return []

    df = pl.read_parquet(ann_path)
    if df.is_empty():
        return []

    norm_ticker = ticker.strip().upper()
    norm_isin = isin.strip().upper()
    filtered = df.filter(
        (pl.col("ticker").fill_null("").str.to_uppercase() == norm_ticker)
        | (pl.col("isin").fill_null("").str.to_uppercase() == norm_isin)
    )
    if filtered.is_empty():
        return []

    filtered = filtered.sort("published_at_utc", descending=True).head(limit)
    filings: list[dict[str, str]] = []
    for row in filtered.iter_rows(named=True):
        pub_dt = row.get("published_at_utc")
        pub_str = pub_dt.isoformat() if isinstance(pub_dt, datetime) else str(pub_dt or "")
        filings.append(
            {
                "published_at_utc": pub_str,
                "headline": str(row.get("headline") or "").strip(),
                "pdf_url": str(row.get("pdf_url") or "").strip(),
                "category": str(row.get("category") or "").strip(),
            }
        )
    return filings


def _render_context_markdown(
    event: CatalystEvent,
    frontmatter: ReviewCardFrontmatter,
    positioning: MarketPositioningSnapshot | None,
    recent_filings: list[dict[str, str]],
) -> str:
    lines: list[str] = ["## Read-Only Context (Auto-Refreshed by Pillar 2)", ""]
    if frontmatter.needs_reverification:
        lines.extend(
            [
                "> [!WARNING] Catalyst Drift Detected",
                "> Upstream catalyst forcing date or payload changed since last review "
                f"(fingerprint `{frontmatter.catalyst_fingerprint}`). Re-verify assumptions before setting `needs_reverification: false`.",
                "",
            ]
        )

    lines.extend(
        [
            "### Catalyst Summary",
            f"- **Title**: {event.title}",
            f"- **Ticker / Exchange / ISIN**: `{event.ticker}` ({event.exchange} / `{event.isin}`)",
            f"- **Type**: `{event.catalyst_type}`",
            f"- **Forcing Date**: `{event.forcing_date.isoformat()}` (`{event.date_confidence}`)",
            f"- **Source**: [{event.source_dataset_id}]({event.source_url})",
            "",
            "### Payload Highlights",
        ]
    )

    payload_dict = event.payload.model_dump(mode="json")
    if isinstance(event.payload, RegulatoryPayload):
        highlight_keys = [
            "authority",
            "measure_type",
            "regulatory_stage",
            "measure_status",
            "hs_codes",
            "enforcement_date",
            "revenue_exposure_pct",
            "company_role",
            "target_countries",
        ]
        for key in highlight_keys:
            lines.append(f"- **{key}**: `{payload_dict.get(key)}`")
    else:
        for key, val in payload_dict.items():
            if key != "catalyst_type":
                lines.append(f"- **{key}**: `{val}`")

    lines.extend(["", "### Live Market Positioning"])
    if positioning is not None:
        lines.extend(
            [
                f"- **As Of Date**: `{positioning.as_of_date.isoformat()}`",
                f"- **15d Alpha vs {positioning.benchmark_index}**: `{positioning.alpha_15d_pct:+.2f}%`",
                f"- **5d Smoothed DAR Z-Score**: `{positioning.dar_zscore:+.2f}`",
                f"- **Single-Day DAR Z-Score**: `{positioning.single_day_dar_zscore}`",
                f"- **Already Priced In (>7% Alpha)**: `{positioning.already_priced_in}`",
            ]
        )
    else:
        lines.append("- Unavailable — insufficient Bhavcopy history")

    lines.extend(["", "### Recent Exchange Filings (Latest 5)"])
    if recent_filings:
        for f in recent_filings[:5]:
            url_part = f" — [PDF]({f['pdf_url']})" if f.get("pdf_url") else ""
            lines.append(f"- `{f['published_at_utc']}` | {f['headline']}{url_part}")
    else:
        lines.append("- No recent exchange announcements matched in Open Data Lake.")

    return "\n".join(lines)


def _build_starter_claim(event: CatalystEvent) -> AssumptionClaim:
    metric, unit, default_dir, narrative = STARTER_METRIC_BY_TYPE[event.catalyst_type]
    if isinstance(event.payload, RegulatoryPayload) and event.payload.company_role == "DOWNSTREAM_USER":
        default_dir = "BEARISH"
    return AssumptionClaim(
        claim_id=f"CLM_{event.ticker}_01",
        metric_name=metric,
        market_expected_value=None,
        unit=unit,
        narrative_statement=narrative,
        direction_assumed=default_dir,  # type: ignore[arg-type]
        verification_status=VerificationStatus.UNVERIFIED_DRAFT,
        sources=[event.source_url],
    )


def sync_review_card(
    event: CatalystEvent,
    cards_dir: Path,
    positioning: MarketPositioningSnapshot | None = None,
    recent_filings: list[dict[str, str]] | None = None,
) -> tuple[Path, ReviewCardFrontmatter, bool]:
    """Create or zero-clobber refresh a review card, flagging catalyst drift if fingerprint changed."""
    cards_dir.mkdir(parents=True, exist_ok=True)
    card_path = cards_dir / f"{event.catalyst_id}.md"
    new_fp = compute_catalyst_fingerprint(event)
    filings = recent_filings or []

    if card_path.exists():
        existing, _ = parse_review_card(card_path)
        drift_detected = existing.catalyst_fingerprint != new_fp
        needs_rev = True if drift_detected else existing.needs_reverification
        frontmatter = ReviewCardFrontmatter(
            catalyst_id=event.catalyst_id,
            ticker=event.ticker,
            catalyst_fingerprint=new_fp,
            needs_reverification=needs_rev,
            assumptions=existing.assumptions,
            notes=existing.notes,
        )
    else:
        drift_detected = False
        frontmatter = ReviewCardFrontmatter(
            catalyst_id=event.catalyst_id,
            ticker=event.ticker,
            catalyst_fingerprint=new_fp,
            needs_reverification=False,
            assumptions=[_build_starter_claim(event)],
            notes=None,
        )

    body = _render_context_markdown(event, frontmatter, positioning, filings)
    write_review_card_atomic(card_path, frontmatter, body)
    return card_path, frontmatter, drift_detected
