"""Canonical filesystem paths for data lake storage and inter-pillar workspace state."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[2]

OPEN_DATA_LAKE_DIR: Path = REPO_ROOT / "04_open_data_lake"
DATA_LAKE_STORE_DIR: Path = OPEN_DATA_LAKE_DIR / "store"
DATA_LAKE_INBOX_DIR: Path = OPEN_DATA_LAKE_DIR / "inbox"
DATA_LAKE_CONFIG_DIR: Path = OPEN_DATA_LAKE_DIR / "config"
CATALOG_PATH: Path = DATA_LAKE_STORE_DIR / "catalog.json"

WORKSPACE_STATE_DIR: Path = REPO_ROOT / "workspace_state"
CATALYSTS_DIR: Path = WORKSPACE_STATE_DIR / "catalysts"
CATALYSTS_ACTIVE_PATH: Path = CATALYSTS_DIR / "active.json"

EXPECTATIONS_DIR: Path = WORKSPACE_STATE_DIR / "expectations"
EXPECTATIONS_ACTIVE_PATH: Path = EXPECTATIONS_DIR / "active.json"
EXPECTATION_REVIEW_CARDS_DIR: Path = EXPECTATIONS_DIR / "review_cards"
EXPECTATION_DRAFT_PROMPTS_DIR: Path = EXPECTATIONS_DIR / "draft_prompts"

CONTRADICTIONS_DIR: Path = WORKSPACE_STATE_DIR / "contradictions"
CONTRADICTIONS_SIGNALS_PATH: Path = CONTRADICTIONS_DIR / "signals.json"
DESK_BRIEFS_DIR: Path = CONTRADICTIONS_DIR / "briefs"
TRADE_JOURNAL_DIR: Path = CONTRADICTIONS_DIR / "journal"
TRADE_LEDGER_PATH: Path = TRADE_JOURNAL_DIR / "trade_ledger.json"
