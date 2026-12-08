"""IDE-native Markdown draft prompt exporter (strictly isolated to UNVERIFIED_DRAFT)."""

from __future__ import annotations

import json
import os
from pathlib import Path

from contracts import (
    EXPECTATION_DRAFT_PROMPTS_DIR,
    CatalystEvent,
    MarketPositioningSnapshot,
)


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


def export_ide_draft_prompt(
    event: CatalystEvent,
    card_path: Path,
    positioning: MarketPositioningSnapshot | None = None,
    recent_filings: list[dict[str, str]] | None = None,
    prompts_dir: Path | None = None,
) -> Path:
    """Export a self-contained IDE prompt to DRAFT_<CATALYST_ID>.md atomically."""
    target_dir = prompts_dir or EXPECTATION_DRAFT_PROMPTS_DIR
    prompt_path = target_dir / f"DRAFT_{event.catalyst_id}.md"

    payload_json = json.dumps(event.payload.model_dump(mode="json"), indent=2)
    pos_block = (
        json.dumps(positioning.model_dump(mode="json"), indent=2)
        if positioning is not None
        else "Unavailable — insufficient Bhavcopy history"
    )

    filings = recent_filings or []
    if filings:
        filings_lines = "\n".join(
            f"- `{f.get('published_at_utc', '')}` | {f.get('headline', '')} | {f.get('pdf_url', '')}"
            for f in filings[:5]
        )
    else:
        filings_lines = "- No recent exchange filings matched in Open Data Lake."

    content = f"""# IDE Draft Expectation Prompt — {event.ticker} ({event.catalyst_id})

## Target Review Card
Edit ONLY the YAML frontmatter `assumptions` list in:
`{card_path}`

## Strict Verification & Zero-Hallucination Guardrails
1. Extract **1 to 3** concrete, falsifiable market assumptions from the filings, regulatory notices, or verified consensus notes below.
2. Update ONLY the YAML `assumptions` list in `{card_path}`. Do not alter `catalyst_id`, `ticker`, `catalyst_fingerprint`, or the Read-Only Context section below `---`.
3. **MANDATORY**: Every claim you draft MUST keep `verification_status: UNVERIFIED_DRAFT`. Never set `VERIFIED_HUMAN` or `VERIFIED_FILING` from an automated draft.
4. Populate `sources` on every claim with exact URLs or document citations. If a numeric consensus benchmark cannot be sourced, set `market_expected_value: null` instead of guessing.

## Catalyst Metadata
- **Catalyst ID**: `{event.catalyst_id}`
- **Ticker**: `{event.ticker}` ({event.exchange}, ISIN: `{event.isin}`)
- **Type**: `{event.catalyst_type}`
- **Forcing Date**: `{event.forcing_date.isoformat()}` (`{event.date_confidence}`)
- **Title**: {event.title}
- **Source Dataset**: `{event.source_dataset_id}` ({event.source_url})

### Catalyst Payload
```json
{payload_json}
```

## Live Market Positioning Snapshot
```json
{pos_block}
```

## Recent Exchange Filings (BSE/NSE)
{filings_lines}
"""
    _atomic_write_text(prompt_path, content)
    return prompt_path
