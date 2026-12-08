"""Pillar 2 engine: draft -> review -> compile expectation verification workflow + smoke mode."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from rich.console import Console
from rich.table import Table

from contracts import (
    CATALOG_PATH,
    CATALYSTS_ACTIVE_PATH,
    DATA_LAKE_STORE_DIR,
    EXPECTATION_DRAFT_PROMPTS_DIR,
    EXPECTATION_REVIEW_CARDS_DIR,
    EXPECTATIONS_ACTIVE_PATH,
    CatalystEvent,
    DataCatalog,
    MarketExpectation,
    MarketPositioningSnapshot,
    VerificationStatus,
    read_model,
    read_model_list,
    write_model_list_atomic,
)
from market_expectations.extractors import (
    BaseExpectationExtractor,
    FilingExpectationExtractor,
    SmokeExpectationExtractor,
)
from market_expectations.positioning import (
    BasePositioningCalculator,
    InsufficientHistoryError,
    ParquetPositioningCalculator,
    SmokePositioningCalculator,
)
from market_expectations.prompt_exporter import export_ide_draft_prompt
from market_expectations.review_cards import (
    load_recent_filings,
    parse_review_card,
    sync_review_card,
)
from market_expectations.review_cli import (
    TriageItem,
    classify_triage_tier,
    run_review_session,
)

logger = logging.getLogger(__name__)


class MarketExpectationsEngine:
    """Orchestrates Pillar 2 expectation drafting, human triage, and compilation."""

    def __init__(
        self,
        store_dir: Path | None = None,
        state_dir: Path | None = None,
        extractor: BaseExpectationExtractor | None = None,
        positioning_calculator: BasePositioningCalculator | None = None,
        smoke_test: bool = False,
        allow_stale: bool = False,
    ) -> None:
        self.store_dir = store_dir or DATA_LAKE_STORE_DIR
        self.catalysts_path = (
            state_dir / "catalysts" / "active.json"
            if state_dir is not None
            else CATALYSTS_ACTIVE_PATH
        )
        self.expectations_dir = (
            state_dir / "expectations"
            if state_dir is not None
            else EXPECTATIONS_ACTIVE_PATH.parent
        )
        self.output_path = self.expectations_dir / "active.json"
        self.review_cards_dir = (
            self.expectations_dir / "review_cards"
            if state_dir is not None
            else EXPECTATION_REVIEW_CARDS_DIR
        )
        self.draft_prompts_dir = (
            self.expectations_dir / "draft_prompts"
            if state_dir is not None
            else EXPECTATION_DRAFT_PROMPTS_DIR
        )
        self.smoke_test = smoke_test
        self.allow_stale = allow_stale

        if extractor is not None:
            self.extractor = extractor
        elif smoke_test:
            self.extractor = SmokeExpectationExtractor()
        else:
            self.extractor = FilingExpectationExtractor()

        if positioning_calculator is not None:
            self.positioning_calculator = positioning_calculator
        elif smoke_test:
            self.positioning_calculator = SmokePositioningCalculator()
        else:
            self.positioning_calculator = ParquetPositioningCalculator(allow_stale=allow_stale)

    def _load_catalysts(self, ticker: str | None = None) -> list[CatalystEvent]:
        if not self.catalysts_path.exists():
            raise FileNotFoundError(
                f"Active catalysts file not found at {self.catalysts_path}. Run Pillar 1 first."
            )
        catalysts = read_model_list(self.catalysts_path, CatalystEvent)
        if ticker is not None:
            norm = ticker.strip().upper()
            catalysts = [c for c in catalysts if c.ticker == norm]
        return catalysts

    def _load_optional_catalog(self) -> DataCatalog | None:
        catalog_path = self.store_dir / CATALOG_PATH.name
        if not catalog_path.exists():
            return None
        return read_model(catalog_path, DataCatalog)

    def _try_compute_positioning(
        self,
        ticker: str,
        as_of_date: datetime,
    ) -> tuple[MarketPositioningSnapshot | None, str | None]:
        try:
            snap = self.positioning_calculator.compute(
                ticker=ticker,
                store_dir=self.store_dir,
                as_of_date=as_of_date.date(),
                now_utc=as_of_date,
            )
            return snap, None
        except (InsufficientHistoryError, FileNotFoundError, KeyError) as exc:
            return None, str(exc)

    def draft(
        self,
        ticker: str | None = None,
        export_prompt_id: str | None = None,
        export_all_prompts: bool = False,
        now_utc: datetime | None = None,
    ) -> list[TriageItem]:
        """Zero-clobber sync of review cards for active catalysts (+ optional IDE prompt export)."""
        timestamp = now_utc or datetime.now(timezone.utc)
        catalysts = self._load_catalysts(ticker=ticker)
        catalog = self._load_optional_catalog()

        items: list[TriageItem] = []
        for event in catalysts:
            positioning, pos_err = self._try_compute_positioning(event.ticker, timestamp)
            if pos_err:
                logger.warning("Positioning unavailable during draft for %s: %s", event.ticker, pos_err)
            filings = load_recent_filings(event.ticker, event.isin, catalog, self.store_dir, limit=5)
            card_path, frontmatter, _ = sync_review_card(
                event=event,
                cards_dir=self.review_cards_dir,
                positioning=positioning,
                recent_filings=filings,
            )
            _, body_md = parse_review_card(card_path)

            if export_all_prompts or (export_prompt_id is not None and export_prompt_id == event.catalyst_id):
                export_ide_draft_prompt(
                    event=event,
                    card_path=card_path,
                    positioning=positioning,
                    recent_filings=filings,
                    prompts_dir=self.draft_prompts_dir,
                )

            tier = classify_triage_tier(event, frontmatter, positioning)
            items.append(
                TriageItem(
                    event=event,
                    card_path=card_path,
                    frontmatter=frontmatter,
                    body_markdown=body_md,
                    positioning=positioning,
                    recent_filings=filings,
                    tier=tier,
                )
            )
        return items

    def compile(
        self,
        now_utc: datetime | None = None,
        console: Console | None = None,
    ) -> list[MarketExpectation]:
        """Sync review cards, compute live positioning, enforce gates, write expectations/active.json."""
        timestamp = now_utc or datetime.now(timezone.utc)
        catalysts = self._load_catalysts()
        catalog = self._load_optional_catalog()

        counts = {
            "ready_for_contradiction_test": 0,
            "unverified_draft": 0,
            "needs_reverification": 0,
            "priced_in": 0,
            "skipped_insufficient_history": 0,
        }

        expectations: list[MarketExpectation] = []
        for event in catalysts:
            positioning, pos_err = self._try_compute_positioning(event.ticker, timestamp)
            filings = load_recent_filings(event.ticker, event.isin, catalog, self.store_dir, limit=5)
            _, card, _ = sync_review_card(
                event=event,
                cards_dir=self.review_cards_dir,
                positioning=positioning,
                recent_filings=filings,
            )

            if positioning is None:
                counts["skipped_insufficient_history"] += 1
                logger.warning(
                    "Skipping compilation for %s (%s): %s",
                    event.ticker,
                    event.catalyst_id,
                    pos_err or "insufficient Bhavcopy history",
                )
                continue

            has_verified = any(
                c.verification_status != VerificationStatus.UNVERIFIED_DRAFT
                for c in card.assumptions
            )
            ready = has_verified and (not card.needs_reverification)

            if ready:
                counts["ready_for_contradiction_test"] += 1
            if not has_verified:
                counts["unverified_draft"] += 1
            if card.needs_reverification:
                counts["needs_reverification"] += 1
            if positioning.already_priced_in:
                counts["priced_in"] += 1

            expectations.append(
                MarketExpectation(
                    expectation_id=f"EXP_{event.catalyst_id}",
                    catalyst_id=event.catalyst_id,
                    ticker=event.ticker,
                    captured_at_utc=timestamp,
                    assumptions=card.assumptions,
                    positioning=positioning,
                    ready_for_contradiction_test=ready,
                )
            )

        write_model_list_atomic(self.output_path, expectations, MarketExpectation)

        out = console or Console()
        summary_table = Table(title="Pillar 2 Compile Summary", show_header=True, header_style="bold cyan")
        summary_table.add_column("Metric")
        summary_table.add_column("Count", justify="right")
        for key, val in counts.items():
            summary_table.add_row(key, str(val))
        out.print(summary_table)
        return expectations

    def review(
        self,
        show_all: bool = False,
        ticker: str | None = None,
        no_compile: bool = False,
        console: Console | None = None,
        input_fn: Callable[[str], str] = input,
        now_utc: datetime | None = None,
    ) -> list[MarketExpectation] | None:
        """Draft/sync cards, launch Rich terminal triage, and compile on exit unless --no-compile."""
        items = self.draft(ticker=ticker, now_utc=now_utc)
        run_review_session(
            items=items,
            prompts_dir=self.draft_prompts_dir,
            show_all=show_all,
            console=console,
            input_fn=input_fn,
        )
        if no_compile:
            return None
        return self.compile(now_utc=now_utc, console=console)

    def _run_smoke(self, now_utc: datetime | None = None) -> list[MarketExpectation]:
        timestamp = now_utc or datetime.now(timezone.utc)
        catalysts = self._load_catalysts()
        expectations: list[MarketExpectation] = []
        for catalyst in catalysts:
            claims = self.extractor.extract(catalyst)
            positioning = self.positioning_calculator.compute(
                ticker=catalyst.ticker,
                store_dir=self.store_dir,
                as_of_date=timestamp.date(),
            )
            has_verified_claim = any(
                claim.verification_status != VerificationStatus.UNVERIFIED_DRAFT
                for claim in claims
            )
            expectations.append(
                MarketExpectation(
                    expectation_id=f"EXP-{catalyst.catalyst_id}",
                    catalyst_id=catalyst.catalyst_id,
                    ticker=catalyst.ticker,
                    captured_at_utc=timestamp,
                    assumptions=claims,
                    positioning=positioning,
                    ready_for_contradiction_test=has_verified_claim,
                )
            )
        write_model_list_atomic(self.output_path, expectations, MarketExpectation)
        return expectations

    def run(self, now_utc: datetime | None = None) -> list[MarketExpectation]:
        """Non-interactive default entrypoint: smoke mode or draft -> compile."""
        if self.smoke_test:
            return self._run_smoke(now_utc=now_utc)
        self.draft(now_utc=now_utc)
        return self.compile(now_utc=now_utc)
