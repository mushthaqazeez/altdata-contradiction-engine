"""Rich keyboard-driven terminal triage CLI for human verification of expectation cards."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Callable

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from contracts import (
    AssumptionClaim,
    CatalystEvent,
    MarketPositioningSnapshot,
    RegulatoryPayload,
    VerificationStatus,
)
from market_expectations.prompt_exporter import export_ide_draft_prompt
from market_expectations.review_cards import (
    ReviewCardFrontmatter,
    parse_review_card,
    write_review_card_atomic,
)


class TriageTier(IntEnum):
    URGENT_DRIFT = 1
    ACTIONABLE = 2
    PRICED_IN = 3
    VERIFIED = 4


TIER_LABELS: dict[TriageTier, tuple[str, str]] = {
    TriageTier.URGENT_DRIFT: ("[URGENT / DRIFT]", "bold red"),
    TriageTier.ACTIONABLE: ("[ACTIONABLE]", "bold green"),
    TriageTier.PRICED_IN: ("[PRICED IN - SKIPPABLE]", "yellow"),
    TriageTier.VERIFIED: ("[VERIFIED]", "cyan"),
}


@dataclass
class TriageItem:
    """Single synced review card paired with catalyst, positioning, and triage metadata."""

    event: CatalystEvent
    card_path: Path
    frontmatter: ReviewCardFrontmatter
    body_markdown: str
    positioning: MarketPositioningSnapshot | None
    recent_filings: list[dict[str, str]]
    tier: TriageTier


def classify_triage_tier(
    event: CatalystEvent,
    frontmatter: ReviewCardFrontmatter,
    positioning: MarketPositioningSnapshot | None,
) -> TriageTier:
    """Assign priority tier (1=URGENT/DRIFT, 2=ACTIONABLE, 3=PRICED_IN, 4=VERIFIED)."""
    has_verified = any(
        c.verification_status != VerificationStatus.UNVERIFIED_DRAFT
        for c in frontmatter.assumptions
    )
    is_deferred_reg = isinstance(event.payload, RegulatoryPayload) and (
        event.payload.measure_status in ("DEFERRED", "RESCINDED")
    )

    if frontmatter.needs_reverification:
        return TriageTier.URGENT_DRIFT

    if has_verified:
        return TriageTier.VERIFIED

    if is_deferred_reg:
        return TriageTier.URGENT_DRIFT

    if positioning is not None and positioning.already_priced_in:
        return TriageTier.PRICED_IN

    return TriageTier.ACTIONABLE


def build_sorted_triage_queue(
    items: list[TriageItem],
    show_all: bool = False,
) -> list[TriageItem]:
    """Filter and sort triage queue by tier -> descending DAR_Z -> ascending forcing_date."""
    filtered = [
        item
        for item in items
        if show_all or item.tier != TriageTier.VERIFIED
    ]

    def _sort_key(item: TriageItem) -> tuple[int, float, object, str]:
        dar_z = item.positioning.dar_zscore if item.positioning is not None else -999.0
        return (
            int(item.tier),
            -dar_z,
            item.event.forcing_date,
            item.event.catalyst_id,
        )

    return sorted(filtered, key=_sort_key)


def _next_claim_id(ticker: str, claims: list[AssumptionClaim]) -> str:
    pattern = re.compile(rf"^CLM_{re.escape(ticker)}_(\d+)$")
    max_num = 0
    for c in claims:
        m = pattern.match(c.claim_id)
        if m:
            max_num = max(max_num, int(m.group(1)))
    next_num = max(max_num + 1, len(claims) + 1)
    return f"CLM_{ticker}_{next_num:02d}"


def _render_card_view(console: Console, item: TriageItem, idx: int, total: int) -> None:
    badge, badge_style = TIER_LABELS[item.tier]
    pos = item.positioning
    if pos is not None:
        alpha_style = "bold red" if pos.alpha_15d_pct > 7.0 else ("bold green" if pos.alpha_15d_pct <= 2.5 else "white")
        dar_style = "bold green" if pos.dar_zscore >= 1.5 else "white"
        pos_str = (
            f"alpha_15d ([{alpha_style}]{pos.alpha_15d_pct:+.2f}%[/{alpha_style}] vs {pos.benchmark_index}) | "
            f"DAR_Z ([{dar_style}]{pos.dar_zscore:+.2f}[/{dar_style}]) | "
            f"priced_in={pos.already_priced_in}"
        )
    else:
        pos_str = "[dim]Unavailable — insufficient Bhavcopy history[/dim]"

    header = (
        f"[{badge_style}]{badge}[/{badge_style}]  "
        f"[bold]{item.event.ticker}[/bold] | {item.event.catalyst_id} | "
        f"Forcing Date: [bold]{item.event.forcing_date.isoformat()}[/bold] ({item.event.date_confidence})\n"
        f"Title: {item.event.title}\n"
        f"Positioning: {pos_str}"
    )
    console.print(Panel(header, title=f"Review Card {idx}/{total}", expand=False))

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("#", width=3)
    table.add_column("claim_id")
    table.add_column("metric")
    table.add_column("expected")
    table.add_column("dir")
    table.add_column("status")
    table.add_column("narrative")

    for i, c in enumerate(item.frontmatter.assumptions, start=1):
        exp_str = f"{c.market_expected_value} {c.unit}" if c.market_expected_value is not None else f"null ({c.unit})"
        status_style = "green" if c.verification_status != VerificationStatus.UNVERIFIED_DRAFT else "yellow"
        table.add_row(
            str(i),
            c.claim_id,
            c.metric_name,
            exp_str,
            c.direction_assumed,
            f"[{status_style}]{c.verification_status}[/{status_style}]",
            c.narrative_statement,
        )
    console.print(table)

    if item.recent_filings:
        console.print("[bold]Recent Filings:[/bold]")
        for f in item.recent_filings[:5]:
            console.print(f"  - {f.get('published_at_utc', '')}: {f.get('headline', '')} {f.get('pdf_url', '')}")


def _save_updated_frontmatter(
    item: TriageItem,
    assumptions: list[AssumptionClaim],
    needs_reverification: bool,
) -> None:
    updated = item.frontmatter.model_copy(
        update={
            "assumptions": assumptions,
            "needs_reverification": needs_reverification,
        }
    )
    write_review_card_atomic(item.card_path, updated, item.body_markdown)
    item.frontmatter = updated


def run_review_session(
    items: list[TriageItem],
    prompts_dir: Path,
    show_all: bool = False,
    console: Console | None = None,
    input_fn: Callable[[str], str] = input,
) -> int:
    """Run interactive terminal triage session; returns number of cards modified."""
    out = console or Console()
    queue = build_sorted_triage_queue(items, show_all=show_all)

    if not queue:
        out.print("[green]No review cards pending triage.[/green]")
        return 0

    modified_count = 0
    for idx, item in enumerate(queue, start=1):
        # Reload latest frontmatter in case card was edited externally
        fm, body = parse_review_card(item.card_path)
        item.frontmatter = fm
        item.body_markdown = body

        while True:
            _render_card_view(out, item, idx, len(queue))
            choice = input_fn(
                "Action [a=approve, e=edit, +=add, d=delete, p=export prompt, s=skip, q=quit]: "
            ).strip().lower()

            if choice == "q":
                return modified_count
            if choice == "s":
                break

            if choice == "p":
                prompt_path = export_ide_draft_prompt(
                    event=item.event,
                    card_path=item.card_path,
                    positioning=item.positioning,
                    recent_filings=item.recent_filings,
                    prompts_dir=prompts_dir,
                )
                out.print(f"[cyan]Exported IDE prompt:[/cyan] {prompt_path}")
                continue

            if choice == "a":
                claims = list(item.frontmatter.assumptions)
                if len(claims) == 1:
                    target_indices = [0]
                else:
                    sel = input_fn(f"Select claim # (1-{len(claims)} or 'all') [all]: ").strip().lower()
                    if sel in ("", "all"):
                        target_indices = list(range(len(claims)))
                    else:
                        try:
                            idx_num = int(sel) - 1
                            if not (0 <= idx_num < len(claims)):
                                raise ValueError
                            target_indices = [idx_num]
                        except ValueError:
                            out.print("[red]Invalid claim selection.[/red]")
                            continue

                status_in = input_fn("Status [h=VERIFIED_HUMAN (default), f=VERIFIED_FILING]: ").strip().lower()
                new_status = (
                    VerificationStatus.VERIFIED_FILING
                    if status_in == "f"
                    else VerificationStatus.VERIFIED_HUMAN
                )
                for ti in target_indices:
                    claims[ti] = claims[ti].model_copy(update={"verification_status": new_status})
                _save_updated_frontmatter(item, claims, needs_reverification=False)
                modified_count += 1
                out.print(f"[green]Approved {len(target_indices)} claim(s) as {new_status}.[/green]")
                break

            if choice == "e":
                claims = list(item.frontmatter.assumptions)
                if len(claims) == 1:
                    target_idx = 0
                else:
                    sel = input_fn(f"Select claim # to edit (1-{len(claims)}): ").strip()
                    try:
                        target_idx = int(sel) - 1
                        if not (0 <= target_idx < len(claims)):
                            raise ValueError
                    except ValueError:
                        out.print("[red]Invalid claim selection.[/red]")
                        continue

                cur = claims[target_idx]
                val_raw = input_fn(f"market_expected_value [{cur.market_expected_value}]: ").strip()
                new_val = cur.market_expected_value
                if val_raw != "":
                    if val_raw.lower() in ("none", "null"):
                        new_val = None
                    else:
                        try:
                            new_val = float(val_raw)
                        except ValueError:
                            out.print("[red]Invalid numeric value; edit aborted.[/red]")
                            continue

                dir_raw = input_fn(f"direction_assumed (BULLISH/BEARISH/NEUTRAL) [{cur.direction_assumed}]: ").strip().upper()
                new_dir = cur.direction_assumed
                if dir_raw:
                    if dir_raw not in ("BULLISH", "BEARISH", "NEUTRAL"):
                        out.print("[red]Invalid direction; edit aborted.[/red]")
                        continue
                    new_dir = dir_raw  # type: ignore[assignment]

                narr_raw = input_fn(f"narrative_statement [{cur.narrative_statement}]: ").strip()
                new_narr = narr_raw if narr_raw else cur.narrative_statement

                src_raw = input_fn("Append source URL/citation (blank to skip): ").strip()
                new_sources = list(cur.sources)
                if src_raw:
                    new_sources.append(src_raw)

                claims[target_idx] = cur.model_copy(
                    update={
                        "market_expected_value": new_val,
                        "direction_assumed": new_dir,
                        "narrative_statement": new_narr,
                        "sources": new_sources,
                    }
                )
                _save_updated_frontmatter(item, claims, needs_reverification=item.frontmatter.needs_reverification)
                modified_count += 1
                out.print(f"[green]Updated {cur.claim_id}.[/green]")
                continue

            if choice == "+":
                claims = list(item.frontmatter.assumptions)
                metric = input_fn("metric_name: ").strip()
                if not metric:
                    out.print("[red]metric_name is required.[/red]")
                    continue
                val_raw = input_fn("market_expected_value (optional, blank for null): ").strip()
                val: float | None = None
                if val_raw:
                    try:
                        val = float(val_raw)
                    except ValueError:
                        out.print("[red]Invalid numeric value.[/red]")
                        continue
                unit = input_fn("unit [pct]: ").strip() or "pct"
                direction = input_fn("direction_assumed (BULLISH/BEARISH/NEUTRAL) [NEUTRAL]: ").strip().upper() or "NEUTRAL"
                if direction not in ("BULLISH", "BEARISH", "NEUTRAL"):
                    out.print("[red]Invalid direction.[/red]")
                    continue
                narrative = input_fn("narrative_statement: ").strip()
                if not narrative:
                    out.print("[red]narrative_statement is required.[/red]")
                    continue
                sources_raw = input_fn("sources (comma-separated, optional): ").strip()
                sources = [s.strip() for s in sources_raw.split(",") if s.strip()] if sources_raw else []
                confirm = input_fn("Mark as VERIFIED_HUMAN now? [Y/n]: ").strip().lower()
                ver_status = (
                    VerificationStatus.UNVERIFIED_DRAFT
                    if confirm == "n"
                    else VerificationStatus.VERIFIED_HUMAN
                )
                new_claim = AssumptionClaim(
                    claim_id=_next_claim_id(item.event.ticker, claims),
                    metric_name=metric,
                    market_expected_value=val,
                    unit=unit,
                    narrative_statement=narrative,
                    direction_assumed=direction,  # type: ignore[arg-type]
                    verification_status=ver_status,
                    sources=sources,
                )
                claims.append(new_claim)
                _save_updated_frontmatter(
                    item,
                    claims,
                    needs_reverification=(
                        False
                        if ver_status != VerificationStatus.UNVERIFIED_DRAFT
                        else item.frontmatter.needs_reverification
                    ),
                )
                modified_count += 1
                out.print(f"[green]Added {new_claim.claim_id} ({ver_status}).[/green]")
                continue

            if choice == "d":
                claims = list(item.frontmatter.assumptions)
                if len(claims) <= 1:
                    out.print("[red]Cannot delete the last remaining claim (assumptions requires min_length=1).[/red]")
                    continue
                sel = input_fn(f"Select claim # to delete (1-{len(claims)}): ").strip()
                try:
                    del_idx = int(sel) - 1
                    if not (0 <= del_idx < len(claims)):
                        raise ValueError
                except ValueError:
                    out.print("[red]Invalid claim selection.[/red]")
                    continue
                removed = claims.pop(del_idx)
                _save_updated_frontmatter(item, claims, needs_reverification=item.frontmatter.needs_reverification)
                modified_count += 1
                out.print(f"[yellow]Deleted {removed.claim_id}.[/yellow]")
                continue

            out.print("[red]Unknown command. Choose a, e, +, d, p, s, or q.[/red]")

    return modified_count
