"""Unified Pillar 3 Desk Execution Brief subpackage."""

from contradiction_engine.desk_brief.aggregator import DeskBriefAggregator
from contradiction_engine.desk_brief.diff import (
    BriefDiffItem,
    BriefDiffReport,
    DiffCategory,
    compute_brief_diff,
    find_prior_brief_json,
)
from contradiction_engine.desk_brief.exporter import (
    export_desk_brief,
    render_desk_brief_console,
    render_desk_brief_markdown,
)
from contradiction_engine.desk_brief.models import (
    DatasetFreshnessStatus,
    DeskExecutionBrief,
    DeskTier,
    NettedTickerPlan,
    ThemeCapAdjustment,
)

__all__ = [
    "BriefDiffItem",
    "BriefDiffReport",
    "DatasetFreshnessStatus",
    "DeskBriefAggregator",
    "DeskExecutionBrief",
    "DeskTier",
    "DiffCategory",
    "NettedTickerPlan",
    "ThemeCapAdjustment",
    "compute_brief_diff",
    "export_desk_brief",
    "find_prior_brief_json",
    "render_desk_brief_console",
    "render_desk_brief_markdown",
]
