"""Tests for read-only pre-flight health check (doctor.py) and run_pipeline.py integration."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import polars as pl
import pytest

from contracts import (
    AssumptionClaim,
    CatalystEvent,
    CatalystType,
    ContradictionDirection,
    ContradictionSignal,
    DataCatalog,
    DatasetManifest,
    DateConfidence,
    EmpiricalEvidence,
    MarketExpectation,
    MarketPositioningSnapshot,
    RegulatoryPayload,
    TradeAction,
    VerificationStatus,
    write_model_atomic,
    write_model_list_atomic,
)
from doctor import (
    INBOX_SUBFOLDERS,
    PILLAR3_CONFIG_FILES,
    CheckStatus,
    DoctorReport,
    run_doctor,
)
import run_pipeline

NOW = datetime(2026, 11, 27, 8, 0, tzinfo=timezone.utc)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _seed_healthy_workspace(root: Path, *, now_utc: datetime = NOW) -> dict[str, Path]:
    """Create a complete, healthy, clean isolated workspace under root (tmp_path)."""
    # 1) Pillar 3 configs & minimal clean Python modules
    p3_cfg = root / "03_contradiction_engine" / "config"
    p3_cfg.mkdir(parents=True, exist_ok=True)
    for fname in PILLAR3_CONFIG_FILES:
        (p3_cfg / fname).write_text(
            json.dumps({"schema_version": "1.0.0", "sample_threshold": 1.5}),
            encoding="utf-8",
        )

    for pdir in (
        "00_contracts",
        "01_catalyst_registry",
        "02_market_expectations",
        "03_contradiction_engine",
        "04_open_data_lake",
    ):
        d = root / pdir
        d.mkdir(parents=True, exist_ok=True)
        (d / "__init__.py").write_text('"""Clean module."""\n', encoding="utf-8")

    # 2) Pillar 4 seed config
    p4_cfg = root / "04_open_data_lake" / "config"
    p4_cfg.mkdir(parents=True, exist_ok=True)
    (p4_cfg / "hs_to_equity_map.json").write_text("[]", encoding="utf-8")

    # 3) All 13 inbox templates + READMEs
    inbox_dir = root / "04_open_data_lake" / "inbox"
    for folder in INBOX_SUBFOLDERS:
        sub = inbox_dir / folder
        sub.mkdir(parents=True, exist_ok=True)
        (sub / f"_TEMPLATE_{folder}.csv").write_text("ticker,record_date,value\n", encoding="utf-8")
        (sub / "README.md").write_text(f"# {folder}\n", encoding="utf-8")

    # 4) Catalog + hashed Parquet
    store_dir = root / "04_open_data_lake" / "store"
    store_dir.mkdir(parents=True, exist_ok=True)
    pq_path = store_dir / "customs_import_flows.parquet"
    pl.DataFrame([{"ticker": "FINPIPE", "qty": 25.0}]).write_parquet(pq_path)
    catalog = DataCatalog(
        generated_at_utc=now_utc,
        datasets={
            "customs_import_flows": DatasetManifest(
                dataset_id="customs_import_flows",
                source_name="TEST",
                file_format="parquet",
                relative_path="customs_import_flows.parquet",
                last_updated_utc=now_utc - timedelta(hours=1),
                freshness_ttl_hours=48,
                row_count=1,
                sha256_checksum=_sha256_file(pq_path),
            )
        },
    )
    write_model_atomic(store_dir / "catalog.json", catalog, DataCatalog)

    # 5) Workspace state JSONs & verified review card
    state_dir = root / "workspace_state"
    cat = CatalystEvent(
        catalyst_id="CAT-REG-1",
        ticker="FINPIPE",
        exchange="NSE",
        isin="INE183A01024",
        catalyst_type=CatalystType.REGULATORY_QCO_ADD,
        forcing_date=date(2026, 12, 5),
        date_confidence=DateConfidence.REGULATORY_GAZETTE,
        title="PVC Resin ADD Final Findings",
        source_dataset_id="customs_import_flows",
        source_url="https://dgtr.gov.in/test",
        payload=RegulatoryPayload(
            authority="DGTR",
            measure_type="ANTI_DUMPING",
            hs_codes=["39041090"],
            enforcement_date=date(2026, 12, 5),
        ),
    )
    exp = MarketExpectation(
        expectation_id="EXP-REG-1",
        catalyst_id="CAT-REG-1",
        ticker="FINPIPE",
        captured_at_utc=now_utc - timedelta(hours=2),
        assumptions=[
            AssumptionClaim(
                claim_id="CLM-1",
                metric_name="import_volume_kt",
                market_expected_value=25.0,
                unit="kt",
                narrative_statement="Consensus expects steady imports.",
                direction_assumed="BULLISH",
                verification_status=VerificationStatus.VERIFIED_HUMAN,
                sources=["https://bseindia.com/test"],
            )
        ],
        positioning=MarketPositioningSnapshot(
            as_of_date=date(2026, 11, 27),
            alpha_15d_pct=2.1,
            dar_zscore=1.4,
            already_priced_in=False,
        ),
        ready_for_contradiction_test=True,
    )
    sig = ContradictionSignal(
        signal_id="SIG-CAT-REG-1",
        catalyst_id="CAT-REG-1",
        expectation_id="EXP-REG-1",
        ticker="FINPIPE",
        evaluated_at_utc=now_utc,
        direction=ContradictionDirection.NEGATIVE_TRAP,
        conviction_score=84.0,
        evidence=[
            EmpiricalEvidence(
                claim_id="CLM-1",
                dataset_id="customs_import_flows",
                dataset_as_of_utc=now_utc - timedelta(hours=1),
                observed_value=68.4,
                robust_mad_zscore=-3.2,
                contradiction_summary="Imports surged prior to deadline.",
                contradicts_market=True,
            )
        ],
        risk_flags=[],
        recommended_action=TradeAction.AVOID_OR_SHORT_TRAP,
        invalidation_condition="Next print below 30 kt.",
    )
    write_model_list_atomic(state_dir / "catalysts" / "active.json", [cat], CatalystEvent)
    write_model_list_atomic(state_dir / "expectations" / "active.json", [exp], MarketExpectation)
    write_model_list_atomic(state_dir / "contradictions" / "signals.json", [sig], ContradictionSignal)

    cards_dir = state_dir / "expectations" / "review_cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    card_path = cards_dir / "FINPIPE__CAT-REG-1.md"
    card_path.write_text(
        "---\n"
        "catalyst_id: CAT-REG-1\n"
        "ticker: FINPIPE\n"
        "catalyst_fingerprint: abcdef123456\n"
        "needs_reverification: false\n"
        "assumptions:\n"
        "  - claim_id: CLM-1\n"
        "    verification_status: VERIFIED_HUMAN\n"
        "---\n\n# Review Card\n",
        encoding="utf-8",
    )

    return {
        "parquet": pq_path,
        "catalog": store_dir / "catalog.json",
        "inbox": inbox_dir,
        "card": card_path,
        "store": store_dir,
        "state": state_dir,
    }


def test_clean_healthy_workspace_returns_exit_0(tmp_path: Path) -> None:
    """Clean workspace with valid configs, hashed catalog, 13 templates, and verified card passes with exit 0."""
    _seed_healthy_workspace(tmp_path)
    report = run_doctor(root_dir=tmp_path, now_utc=NOW)
    assert report.overall_status == CheckStatus.PASS
    assert report.exit_code == 0
    assert len(report.checks) == 6
    assert len(report.slice_matrix) == 5


def test_sha256_tamper_detection_and_skip_hashes_escape_hatch(tmp_path: Path) -> None:
    """Flipping 1 byte in a catalog dataset fails checksum check; skip_hashes=True bypasses hashing."""
    paths = _seed_healthy_workspace(tmp_path)
    raw = bytearray(paths["parquet"].read_bytes())
    raw[-1] ^= 0xFF
    paths["parquet"].write_bytes(bytes(raw))

    rep_fail = run_doctor(root_dir=tmp_path, now_utc=NOW)
    assert rep_fail.overall_status == CheckStatus.FAIL
    assert rep_fail.exit_code == 1
    cat_chk = next(c for c in rep_fail.checks if c.check_id == "data_lake_catalog")
    assert any("SHA-256 mismatch" in f.message for f in cat_chk.findings)

    rep_skip = run_doctor(root_dir=tmp_path, skip_hashes=True, now_utc=NOW)
    assert rep_skip.overall_status == CheckStatus.PASS
    assert rep_skip.exit_code == 0


def test_stale_dataset_and_pending_drift_review_cards_warn_and_strict_fails(tmp_path: Path) -> None:
    """Stale dataset + unverified/drift review cards yield exit 2 normally and exit 1 under strict=True."""
    paths = _seed_healthy_workspace(tmp_path)
    stale_catalog = DataCatalog(
        generated_at_utc=NOW,
        datasets={
            "customs_import_flows": DatasetManifest(
                dataset_id="customs_import_flows",
                source_name="TEST",
                file_format="parquet",
                relative_path="customs_import_flows.parquet",
                last_updated_utc=NOW - timedelta(hours=200),
                freshness_ttl_hours=48,
                row_count=1,
                sha256_checksum=_sha256_file(paths["parquet"]),
            )
        },
    )
    write_model_atomic(paths["catalog"], stale_catalog, DataCatalog)

    paths["card"].write_text(
        "---\n"
        "catalyst_id: CAT-REG-1\n"
        "ticker: FINPIPE\n"
        "catalyst_fingerprint: abcdef123456\n"
        "needs_reverification: true\n"
        "assumptions:\n"
        "  - claim_id: CLM-1\n"
        "    verification_status: UNVERIFIED_DRAFT\n"
        "---\n\n# Drift Card\n",
        encoding="utf-8",
    )

    rep_warn = run_doctor(root_dir=tmp_path, now_utc=NOW)
    assert rep_warn.overall_status == CheckStatus.WARN
    assert rep_warn.exit_code == 2

    reg_row = next(r for r in rep_warn.slice_matrix if r.catalyst_type == CatalystType.REGULATORY_QCO_ADD)
    assert reg_row.datasets_stale == 1
    assert reg_row.pending_review_cards == 1
    assert reg_row.drift_review_cards == 1

    rep_strict = run_doctor(root_dir=tmp_path, strict=True, now_utc=NOW)
    assert rep_strict.overall_status == CheckStatus.WARN
    assert rep_strict.exit_code == 1


def test_inbox_drop_hygiene_validation(tmp_path: Path) -> None:
    """Valid ISO CSV increments inbox_drops_ready; missing columns or DD-MM-YYYY dates FAIL."""
    paths = _seed_healthy_workspace(tmp_path)
    boe_dir = paths["inbox"] / "customs_boe"

    # 1) Valid ISO drop -> PASS and counted in slice_matrix
    valid_drop = boe_dir / "2026-11-26_customs_boe.csv"
    valid_drop.write_text("ticker,record_date,value\nFINPIPE,2026-11-26,42.0\n", encoding="utf-8")
    rep_ok = run_doctor(root_dir=tmp_path, now_utc=NOW)
    assert rep_ok.overall_status == CheckStatus.PASS
    reg_row = next(r for r in rep_ok.slice_matrix if r.catalyst_type == CatalystType.REGULATORY_QCO_ADD)
    assert reg_row.inbox_drops_ready == 1

    # 2) Missing required column -> FAIL
    bad_col_drop = boe_dir / "2026-11-27_missing_col.csv"
    bad_col_drop.write_text("ticker,record_date\nFINPIPE,2026-11-27\n", encoding="utf-8")
    rep_missing = run_doctor(root_dir=tmp_path, now_utc=NOW)
    assert rep_missing.overall_status == CheckStatus.FAIL
    assert rep_missing.exit_code == 1
    bad_col_drop.unlink()

    # 3) Non-ISO date (DD-MM-YYYY) -> FAIL
    bad_date_drop = boe_dir / "2026-11-27_bad_date.csv"
    bad_date_drop.write_text("ticker,record_date,value\nFINPIPE,27-11-2026,10.0\n", encoding="utf-8")
    rep_date = run_doctor(root_dir=tmp_path, now_utc=NOW)
    assert rep_date.overall_status == CheckStatus.FAIL
    assert rep_date.exit_code == 1
    inbox_chk = next(c for c in rep_date.checks if c.check_id == "inbox_drop_hygiene")
    assert any("non-ISO date '27-11-2026'" in f.message for f in inbox_chk.findings)


def test_ast_cross_pillar_boundary_violation_fails_doctor(tmp_path: Path) -> None:
    """A cross-pillar import in tmp_path/03_contradiction_engine fails Check #2 immediately."""
    _seed_healthy_workspace(tmp_path)
    bad_file = tmp_path / "03_contradiction_engine" / "bad_cross_import.py"
    bad_file.write_text("import open_data_lake\n", encoding="utf-8")

    report = run_doctor(root_dir=tmp_path, now_utc=NOW)
    assert report.overall_status == CheckStatus.FAIL
    assert report.exit_code == 1
    ast_chk = next(c for c in report.checks if c.check_id == "architecture_boundaries")
    assert ast_chk.status == CheckStatus.FAIL
    assert any("open_data_lake" in f.message for f in ast_chk.findings)


def test_doctor_json_cli_output_and_readonly_invariance() -> None:
    """run_pipeline.py --doctor --json emits pure DoctorReport JSON and leaves workspace untouched."""
    store_dir = REPO_ROOT / "04_open_data_lake" / "store"
    state_dir = REPO_ROOT / "workspace_state"

    def _snapshot(folder: Path) -> dict[str, tuple[int, int]]:
        if not folder.exists():
            return {}
        return {
            str(p.relative_to(folder)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(folder.rglob("*"))
            if p.is_file()
        }

    before_store = _snapshot(store_dir)
    before_state = _snapshot(state_dir)

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "run_pipeline.py"), "--doctor", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode in (0, 2), f"Unexpected doctor failure:\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    assert "\x1b[" not in proc.stdout

    parsed = DoctorReport.model_validate_json(proc.stdout)
    assert len(parsed.checks) == 6
    assert len(parsed.slice_matrix) == 5

    assert _snapshot(store_dir) == before_store
    assert _snapshot(state_dir) == before_state


def test_preflight_gate_blocks_on_fail_and_proceeds_on_warn(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """--preflight aborts before running any pillar on FAIL and proceeds cleanly on WARN."""
    invoked: list[str] = []

    def _spy_run_pillar(pillar_key: str, smoke_test: bool, store_dir: Path | None = None, state_dir: Path | None = None) -> int:
        invoked.append(pillar_key)
        return 0

    monkeypatch.setattr(run_pipeline, "run_pillar", _spy_run_pillar)

    fail_report = run_doctor(root_dir=tmp_path, now_utc=NOW)
    assert fail_report.exit_code == 1
    monkeypatch.setattr(run_pipeline, "run_doctor", lambda **_: fail_report)
    rc_fail = run_pipeline.main(["--pillar", "all", "--preflight"])
    assert rc_fail == 1
    assert invoked == []

    # Now mock a WARN-only report (exit_code == 2) -> preflight proceeds through all 4 pillars
    paths = _seed_healthy_workspace(tmp_path)
    paths["card"].write_text(
        "---\n"
        "catalyst_id: CAT-REG-1\n"
        "ticker: FINPIPE\n"
        "catalyst_fingerprint: abcdef123456\n"
        "needs_reverification: true\n"
        "assumptions:\n"
        "  - claim_id: CLM-1\n"
        "    verification_status: VERIFIED_HUMAN\n"
        "---\n\n# Warn Card\n",
        encoding="utf-8",
    )
    warn_report = run_doctor(root_dir=tmp_path, now_utc=NOW)
    assert warn_report.exit_code == 2
    monkeypatch.setattr(run_pipeline, "run_doctor", lambda **_: warn_report)
    rc_warn = run_pipeline.main(["--pillar", "all", "--preflight"])
    assert rc_warn == 0
    assert invoked == ["4", "1", "2", "3"]
