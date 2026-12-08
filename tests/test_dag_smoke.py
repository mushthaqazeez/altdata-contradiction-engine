"""End-to-end 4-pillar DAG smoke test and Robust MAD Z-score / freshness tests."""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from contracts import (
    CatalystEvent,
    ContradictionDirection,
    ContradictionSignal,
    DataCatalog,
    MarketExpectation,
    TradeAction,
    read_model,
    read_model_list,
    write_model_atomic,
)
from contradiction_engine.engine import ContradictionEngine
from contradiction_engine.math_primitives import robust_mad_zscore

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_robust_mad_zscore_formula() -> None:
    # baseline = [10, 12, 11, 13, 12] -> med = 12, |x - med| = [2, 0, 1, 1, 0] -> mad = 1
    z = robust_mad_zscore(observed=15.0, baseline=[10.0, 12.0, 11.0, 13.0, 12.0], eps=0.0)
    assert z == pytest.approx(0.6745 * 3.0 / 1.0, rel=1e-6)


def test_end_to_end_four_pillar_dag_smoke(tmp_path: Path) -> None:
    store_dir = tmp_path / "store"
    state_dir = tmp_path / "workspace_state"

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "run_pipeline.py"),
            "--pillar",
            "all",
            "--smoke-test",
            "--store-dir",
            str(store_dir),
            "--state-dir",
            str(state_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Pipeline failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    # 1. Validate Pillar 4 catalog
    catalog_path = store_dir / "catalog.json"
    assert catalog_path.exists()
    catalog = read_model(catalog_path, DataCatalog)
    assert {
        "customs_boe_imports",
        "industrial_power_telemetry",
        "market_positioning_snapshots",
        "nse_corporate_announcements",
        "dgtr_notifications_feed",
    }.issubset(catalog.datasets.keys())
    for manifest in catalog.datasets.values():
        assert (store_dir / manifest.relative_path).exists()
        assert manifest.row_count > 0
        assert not manifest.is_stale()

    # 2. Validate Pillar 1 active catalysts
    catalysts_path = state_dir / "catalysts" / "active.json"
    assert catalysts_path.exists()
    catalysts = read_model_list(catalysts_path, CatalystEvent)
    assert len(catalysts) == 3
    assert {c.ticker for c in catalysts} == {"FINPIPE", "JINDALSTEL", "TRENT"}

    # 3. Validate Pillar 2 active expectations
    expectations_path = state_dir / "expectations" / "active.json"
    assert expectations_path.exists()
    expectations = read_model_list(expectations_path, MarketExpectation)
    assert len(expectations) == 3
    exp_by_ticker = {e.ticker: e for e in expectations}
    assert exp_by_ticker["FINPIPE"].ready_for_contradiction_test is True
    assert exp_by_ticker["JINDALSTEL"].ready_for_contradiction_test is True
    assert exp_by_ticker["JINDALSTEL"].positioning.alpha_15d_pct <= 2.5
    assert exp_by_ticker["TRENT"].ready_for_contradiction_test is False

    # 4. Validate Pillar 3 contradiction signals (Cases A, B, C)
    signals_path = state_dir / "contradictions" / "signals.json"
    assert signals_path.exists()
    signals = read_model_list(signals_path, ContradictionSignal)
    assert len(signals) == 3
    sig_by_ticker = {s.ticker: s for s in signals}

    # Case A: Regulatory QCO/ADD front-loaded imports -> NEGATIVE_TRAP -> AVOID_OR_SHORT_TRAP
    case_a = sig_by_ticker["FINPIPE"]
    assert case_a.direction == ContradictionDirection.NEGATIVE_TRAP
    assert case_a.recommended_action == TradeAction.AVOID_OR_SHORT_TRAP
    assert case_a.conviction_score >= 55.0
    assert case_a.evidence and case_a.evidence[0].contradicts_market is True

    # Case B: Capex Commissioning clean alpha <= 2.5% + strong DAR_Z -> POSITIVE_SURPRISE -> HIGH_CONVICTION_LONG
    case_b = sig_by_ticker["JINDALSTEL"]
    assert case_b.direction == ContradictionDirection.POSITIVE_SURPRISE
    assert case_b.recommended_action == TradeAction.HIGH_CONVICTION_LONG
    assert case_b.conviction_score >= 75.0
    assert case_b.evidence and case_b.evidence[0].contradicts_market is True

    # Case C: Unverified Earnings Print -> BLOCKED_UNVERIFIED -> HALTED_NEEDS_VERIFICATION
    case_c = sig_by_ticker["TRENT"]
    assert case_c.direction == ContradictionDirection.BLOCKED_UNVERIFIED
    assert case_c.recommended_action == TradeAction.HALTED_NEEDS_VERIFICATION
    assert case_c.conviction_score == 0.0

    # 5. Freshness gate check: if now_utc is 72h in the future, Pillar 3 flags stale datasets
    stale_engine = ContradictionEngine(store_dir=store_dir, state_dir=state_dir, smoke_test=True)
    stale_signals = stale_engine.run(now_utc=datetime.now(timezone.utc) + timedelta(hours=72))
    stale_by_ticker = {s.ticker: s for s in stale_signals}
    assert stale_by_ticker["FINPIPE"].recommended_action == TradeAction.NO_TRADE_INSUFFICIENT_EDGE
    assert "STALE_OR_MISSING_DATASET" in stale_by_ticker["FINPIPE"].risk_flags
    assert stale_by_ticker["JINDALSTEL"].recommended_action == TradeAction.NO_TRADE_INSUFFICIENT_EDGE
    assert "STALE_OR_MISSING_DATASET" in stale_by_ticker["JINDALSTEL"].risk_flags
