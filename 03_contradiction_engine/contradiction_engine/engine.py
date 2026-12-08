"""Pillar 3 engine: reads catalysts + expectations + catalog, checks freshness, writes signals.json."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

from contracts import (
    CATALOG_PATH,
    CATALYSTS_ACTIVE_PATH,
    CONTRADICTIONS_SIGNALS_PATH,
    DATA_LAKE_STORE_DIR,
    DESK_BRIEFS_DIR,
    EXPECTATIONS_ACTIVE_PATH,
    CatalystEvent,
    CatalystType,
    ContradictionSignal,
    DataCatalog,
    MarketExpectation,
    read_model,
    read_model_list,
    write_model_list_atomic,
)
from contradiction_engine.desk_brief import (
    DeskBriefAggregator,
    DeskExecutionBrief,
    export_desk_brief,
)
from contradiction_engine.evaluators import BaseContradictionEvaluator, get_default_evaluators
from contradiction_engine.scoring import score_and_build_signal


class ContradictionEngine:
    """Tests verified market expectations against fresh Open Data Lake evidence."""

    def __init__(
        self,
        store_dir: Path | None = None,
        state_dir: Path | None = None,
        evaluators: dict[CatalystType, BaseContradictionEvaluator] | None = None,
        smoke_test: bool = False,
        allow_stale: bool = False,
        generate_brief: bool = True,
    ) -> None:
        self.store_dir = store_dir or DATA_LAKE_STORE_DIR
        self.catalog_path = self.store_dir / CATALOG_PATH.name
        self.catalysts_path = (
            state_dir / "catalysts" / "active.json"
            if state_dir is not None
            else CATALYSTS_ACTIVE_PATH
        )
        self.expectations_path = (
            state_dir / "expectations" / "active.json"
            if state_dir is not None
            else EXPECTATIONS_ACTIVE_PATH
        )
        self.output_path = (
            state_dir / "contradictions" / "signals.json"
            if state_dir is not None
            else CONTRADICTIONS_SIGNALS_PATH
        )
        self.briefs_dir = (
            state_dir / "contradictions" / "briefs"
            if state_dir is not None
            else DESK_BRIEFS_DIR
        )
        self.evaluators = (
            evaluators
            if evaluators is not None
            else get_default_evaluators(smoke_test=smoke_test, allow_stale=allow_stale)
        )
        self.smoke_test = smoke_test
        self.allow_stale = allow_stale
        self.generate_brief = generate_brief

    def run(self, now_utc: datetime | None = None) -> list[ContradictionSignal]:
        """Load upstream contracts, evaluate active expectations, and write signals.json."""
        for required_path, label in (
            (self.catalog_path, "Open Data Lake catalog (Pillar 4)"),
            (self.catalysts_path, "active catalysts (Pillar 1)"),
            (self.expectations_path, "active expectations (Pillar 2)"),
        ):
            if not required_path.exists():
                raise FileNotFoundError(f"Missing {label} at {required_path}")

        timestamp = now_utc or datetime.now(timezone.utc)
        catalog = read_model(self.catalog_path, DataCatalog)
        catalysts_list = read_model_list(self.catalysts_path, CatalystEvent)
        catalysts = {c.catalyst_id: c for c in catalysts_list}
        expectations = read_model_list(self.expectations_path, MarketExpectation)

        signals: list[ContradictionSignal] = []
        for expectation in expectations:
            catalyst = catalysts.get(expectation.catalyst_id)
            if catalyst is None:
                continue

            if not expectation.ready_for_contradiction_test:
                outcome = None
            else:
                evaluator = self.evaluators.get(catalyst.catalyst_type)
                outcome = (
                    evaluator.evaluate(
                        catalyst=catalyst,
                        expectation=expectation,
                        catalog=catalog,
                        store_dir=self.store_dir,
                        now_utc=timestamp,
                    )
                    if evaluator is not None
                    else None
                )

            signals.append(
                score_and_build_signal(
                    catalyst=catalyst,
                    expectation=expectation,
                    outcome=outcome,
                    now_utc=timestamp,
                )
            )

        write_model_list_atomic(self.output_path, signals, ContradictionSignal)
        if self.generate_brief:
            brief = DeskBriefAggregator().build_brief(
                signals=signals,
                catalysts=catalysts_list,
                expectations=expectations,
                catalog=catalog,
                store_dir=self.store_dir,
                as_of_date=timestamp.date(),
                now_utc=timestamp,
            )
            export_desk_brief(brief, output_dir=self.briefs_dir, catalog_path=self.catalog_path)
        return signals

    def generate_desk_brief(
        self,
        as_of_date: date | None = None,
        output_dir: Path | None = None,
        now_utc: datetime | None = None,
    ) -> tuple[DeskExecutionBrief, tuple[Path, Path, Path]]:
        """Generate and export the Unified Desk Execution Brief from existing workspace artifacts."""
        for required_path, label in (
            (self.output_path, "contradiction signals (Pillar 3)"),
            (self.catalysts_path, "active catalysts (Pillar 1)"),
            (self.expectations_path, "active expectations (Pillar 2)"),
        ):
            if not required_path.exists():
                raise FileNotFoundError(f"Missing {label} at {required_path}")

        timestamp = now_utc or datetime.now(timezone.utc)
        signals = read_model_list(self.output_path, ContradictionSignal)
        catalysts_list = read_model_list(self.catalysts_path, CatalystEvent)
        expectations = read_model_list(self.expectations_path, MarketExpectation)
        catalog = read_model(self.catalog_path, DataCatalog) if self.catalog_path.exists() else None

        brief = DeskBriefAggregator().build_brief(
            signals=signals,
            catalysts=catalysts_list,
            expectations=expectations,
            catalog=catalog,
            store_dir=self.store_dir,
            as_of_date=as_of_date or timestamp.date(),
            now_utc=timestamp,
        )
        exported_paths = export_desk_brief(
            brief,
            output_dir=output_dir or self.briefs_dir,
            catalog_path=self.catalog_path,
        )
        return brief, exported_paths
