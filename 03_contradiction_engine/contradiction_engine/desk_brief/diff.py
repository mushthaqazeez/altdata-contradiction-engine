"""Brief-over-Brief structural diff engine comparing consecutive Desk Execution Briefs."""

from __future__ import annotations

import re
from datetime import date
from enum import StrEnum
from pathlib import Path

from pydantic import Field

from contracts import ContractBase, Ticker
from contradiction_engine.desk_brief.models import DeskExecutionBrief, NettedTickerPlan

DATED_BRIEF_JSON_RE = re.compile(r"^DESK_EXECUTION_BRIEF_(\d{4})_(\d{2})_(\d{2})\.json$")


class DiffCategory(StrEnum):
    """Classification of material brief-over-brief ticker state changes."""

    TRAP_OR_VETO_DOWNGRADE = "TRAP_OR_VETO_DOWNGRADE"
    NEW_LONG_ENTRY = "NEW_LONG_ENTRY"
    TIER_OR_WEIGHT_CHANGE = "TIER_OR_WEIGHT_CHANGE"
    LONG_EXIT_OR_DROPPED = "LONG_EXIT_OR_DROPPED"
    NEW_TRAP_DETECTED = "NEW_TRAP_DETECTED"
    BLOCK_RESOLVED = "BLOCK_RESOLVED"


SEVERITY_ORDER: dict[DiffCategory, int] = {
    DiffCategory.TRAP_OR_VETO_DOWNGRADE: 0,
    DiffCategory.NEW_LONG_ENTRY: 1,
    DiffCategory.TIER_OR_WEIGHT_CHANGE: 2,
    DiffCategory.LONG_EXIT_OR_DROPPED: 3,
    DiffCategory.NEW_TRAP_DETECTED: 4,
    DiffCategory.BLOCK_RESOLVED: 5,
}


class BriefDiffItem(ContractBase):
    """Single ticker transition detected between prior and current DeskExecutionBrief."""

    ticker: Ticker
    category: DiffCategory
    prior_tier: str | None = None
    current_tier: str | None = None
    prior_weight_pct: float | None = None
    current_weight_pct: float | None = None
    desk_score_delta: float | None = None
    summary: str = Field(min_length=1)


class BriefDiffReport(ContractBase):
    """Structured brief-over-brief comparison report."""

    current_brief_date: date
    prior_brief_date: date | None = None
    items: list[BriefDiffItem] = Field(default_factory=list)
    counts_by_category: dict[str, int] = Field(default_factory=dict)


def find_prior_brief_json(briefs_dir: Path, current_date: date) -> Path | None:
    """Return most recent DESK_EXECUTION_BRIEF_YYYY_MM_DD.json strictly earlier than current_date."""
    if not briefs_dir.is_dir():
        return None
    candidates: list[tuple[date, Path]] = []
    for path in briefs_dir.iterdir():
        if not path.is_file():
            continue
        m = DATED_BRIEF_JSON_RE.match(path.name)
        if not m:
            continue
        try:
            dt = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            continue
        if dt < current_date:
            candidates.append((dt, path))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    return candidates[0][1]


def _index_brief_tickers(brief: DeskExecutionBrief) -> dict[str, tuple[str, NettedTickerPlan]]:
    indexed: dict[str, tuple[str, NettedTickerPlan]] = {}
    buckets: tuple[tuple[str, list[NettedTickerPlan]], ...] = (
        ("LONG_BOOK", brief.long_book),
        ("TRAP_BOOK", brief.trap_book),
        ("CROWDED_WATCHLIST", brief.crowded_watchlist),
        ("CONFLICT_VETOES", brief.conflict_vetoes),
        ("BLOCKED_VERIFICATION", brief.blocked_verification),
        ("NO_ACTION", brief.no_action),
    )
    for bucket_name, plans in buckets:
        for plan in plans:
            indexed.setdefault(plan.ticker, (bucket_name, plan))
    return indexed


def compute_brief_diff(
    current: DeskExecutionBrief,
    prior: DeskExecutionBrief | None,
    weight_delta_threshold: float = 1.0,
) -> BriefDiffReport:
    """Compare current brief against prior brief and classify all material ticker transitions."""
    if prior is None:
        return BriefDiffReport(
            current_brief_date=current.as_of_date,
            prior_brief_date=None,
            items=[],
            counts_by_category={},
        )

    prior_map = _index_brief_tickers(prior)
    curr_map = _index_brief_tickers(current)
    items: list[BriefDiffItem] = []

    for ticker in sorted(set(prior_map.keys()) | set(curr_map.keys())):
        p_bucket, p_plan = prior_map.get(ticker, (None, None))
        c_bucket, c_plan = curr_map.get(ticker, (None, None))

        p_tier = p_plan.net_tier.value if p_plan is not None else None
        c_tier = c_plan.net_tier.value if c_plan is not None else None
        p_w = p_plan.final_weight_pct if p_plan is not None else None
        c_w = c_plan.final_weight_pct if c_plan is not None else None
        score_delta = (
            round(c_plan.desk_priority_score - p_plan.desk_priority_score, 2)
            if (p_plan is not None and c_plan is not None)
            else None
        )

        # 1) Block resolution check (emitted whenever a blocked ticker leaves BLOCKED_VERIFICATION)
        if p_bucket == "BLOCKED_VERIFICATION" and c_bucket is not None and c_bucket != "BLOCKED_VERIFICATION":
            items.append(
                BriefDiffItem(
                    ticker=ticker,
                    category=DiffCategory.BLOCK_RESOLVED,
                    prior_tier=p_tier,
                    current_tier=c_tier,
                    prior_weight_pct=p_w,
                    current_weight_pct=c_w,
                    desk_score_delta=score_delta,
                    summary=f"Verification resolved: {p_tier} -> {c_tier} (weight {c_w:.2f}%).",
                )
            )

        # 2) Transitions out of or within LONG_BOOK
        if p_bucket == "LONG_BOOK":
            if c_bucket in ("TRAP_BOOK", "CONFLICT_VETOES", "CROWDED_WATCHLIST"):
                items.append(
                    BriefDiffItem(
                        ticker=ticker,
                        category=DiffCategory.TRAP_OR_VETO_DOWNGRADE,
                        prior_tier=p_tier,
                        current_tier=c_tier,
                        prior_weight_pct=p_w,
                        current_weight_pct=c_w,
                        desk_score_delta=score_delta,
                        summary=(
                            f"Downgraded from {p_tier} ({p_w:.2f}%) to {c_tier} "
                            f"(S_desk delta {score_delta:+.1f})."
                            if score_delta is not None
                            else f"Downgraded from {p_tier} ({p_w:.2f}%) to {c_tier}."
                        ),
                    )
                )
            elif c_bucket == "LONG_BOOK":
                w_diff = (c_w or 0.0) - (p_w or 0.0)
                if p_tier != c_tier or abs(w_diff) >= weight_delta_threshold:
                    items.append(
                        BriefDiffItem(
                            ticker=ticker,
                            category=DiffCategory.TIER_OR_WEIGHT_CHANGE,
                            prior_tier=p_tier,
                            current_tier=c_tier,
                            prior_weight_pct=p_w,
                            current_weight_pct=c_w,
                            desk_score_delta=score_delta,
                            summary=f"{p_tier} ({p_w:.2f}%) -> {c_tier} ({c_w:.2f}%, {w_diff:+.2f}%).",
                        )
                    )
            else:
                items.append(
                    BriefDiffItem(
                        ticker=ticker,
                        category=DiffCategory.LONG_EXIT_OR_DROPPED,
                        prior_tier=p_tier,
                        current_tier=c_tier,
                        prior_weight_pct=p_w,
                        current_weight_pct=c_w,
                        desk_score_delta=score_delta,
                        summary=f"Exited Long Book ({p_tier} {p_w:.2f}% -> {c_tier or 'ABSENT'}).",
                    )
                )
        else:
            # 3) Transitions into LONG_BOOK or TRAP_BOOK from non-long buckets
            if c_bucket == "LONG_BOOK":
                items.append(
                    BriefDiffItem(
                        ticker=ticker,
                        category=DiffCategory.NEW_LONG_ENTRY,
                        prior_tier=p_tier,
                        current_tier=c_tier,
                        prior_weight_pct=p_w,
                        current_weight_pct=c_w,
                        desk_score_delta=score_delta,
                        summary=f"New Long entry: {c_tier} at {c_w:.2f}% (was {p_tier or 'ABSENT'}).",
                    )
                )
            elif c_bucket == "TRAP_BOOK" and p_bucket != "TRAP_BOOK":
                items.append(
                    BriefDiffItem(
                        ticker=ticker,
                        category=DiffCategory.NEW_TRAP_DETECTED,
                        prior_tier=p_tier,
                        current_tier=c_tier,
                        prior_weight_pct=p_w,
                        current_weight_pct=c_w,
                        desk_score_delta=score_delta,
                        summary=f"New Fundamental Trap flagged (S_desk {c_plan.desk_priority_score:.1f}).",
                    )
                )

    items.sort(key=lambda item: (SEVERITY_ORDER[item.category], item.ticker))
    counts: dict[str, int] = {}
    for item in items:
        counts[item.category.value] = counts.get(item.category.value, 0) + 1

    return BriefDiffReport(
        current_brief_date=current.as_of_date,
        prior_brief_date=prior.as_of_date,
        items=items,
        counts_by_category=counts,
    )


__all__ = [
    "BriefDiffItem",
    "BriefDiffReport",
    "DiffCategory",
    "compute_brief_diff",
    "find_prior_brief_json",
]
