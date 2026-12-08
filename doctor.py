"""Read-only pre-flight diagnostic tool for the 4-Pillar Contradiction Engine."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import time
from datetime import date, datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any

import httpx
import yaml
from pydantic import Field, ValidationError
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from contracts import (
    CatalystEvent,
    CatalystType,
    ContradictionSignal,
    ContractBase,
    DataCatalog,
    MarketExpectation,
    VerificationStatus,
    read_model,
    read_model_list,
)

ROOT_DIR = Path(__file__).resolve().parent

CORE_PACKAGES: tuple[str, ...] = (
    "contracts",
    "catalyst_registry",
    "market_expectations",
    "contradiction_engine",
    "open_data_lake",
)

PILLAR_DIRS: dict[str, str] = {
    "01_catalyst_registry": "catalyst_registry",
    "02_market_expectations": "market_expectations",
    "03_contradiction_engine": "contradiction_engine",
    "04_open_data_lake": "open_data_lake",
}

PILLAR3_CONFIG_FILES: tuple[str, ...] = (
    "regulatory_thresholds.json",
    "capex_thresholds.json",
    "tender_thresholds.json",
    "lockin_thresholds.json",
    "earnings_thresholds.json",
    "desk_brief_rules.json",
)

INBOX_SUBFOLDERS: tuple[str, ...] = (
    "dgtr_cases",
    "bis_qco",
    "dgcis_monthly",
    "customs_boe",
    "parivesh_ec",
    "spcb_cto",
    "cppp_gem",
    "counterparty_health",
    "bulk_block_deals",
    "lockin_schedules",
    "index_rebalances",
    "board_meetings",
    "demand_telemetry",
)

SLICE_SPECS: dict[CatalystType, tuple[tuple[str, ...], tuple[str, ...]]] = {
    CatalystType.REGULATORY_QCO_ADD: (
        ("hs_equity_mapping", "dgtr_trade_remedies", "bis_qco_registry", "customs_import_flows"),
        ("dgtr_cases", "bis_qco", "dgcis_monthly", "customs_boe"),
    ),
    CatalystType.CAPEX_COMMISSIONING: (
        ("capex_project_mapping", "parivesh_ec_clearances", "spcb_cto_clearances", "customs_import_flows"),
        ("parivesh_ec", "spcb_cto", "customs_boe"),
    ),
    CatalystType.GOVT_TENDER_AWARD: (
        ("tender_entity_mapping", "counterparty_payment_health", "cppp_gem_bid_sheets", "exchange_announcements"),
        ("cppp_gem", "counterparty_health"),
    ),
    CatalystType.SUPPLY_LOCKIN_EXPIRY: (
        ("nse_bulk_block_deals", "supply_lockin_calendar", "index_rebalance_events", "nse_bhavcopy_delivery"),
        ("bulk_block_deals", "lockin_schedules", "index_rebalances"),
    ),
    CatalystType.EARNINGS_PRINT: (
        ("earnings_universe_specs", "nse_board_meetings", "demand_pricing_telemetry", "customs_import_flows"),
        ("board_meetings", "demand_telemetry"),
    ),
}

NETWORK_ENDPOINTS: tuple[tuple[str, str], ...] = (
    ("NSE Archives", "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"),
    ("BSE API", "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w"),
    ("DGTR Portal", "https://www.dgtr.gov.in"),
    ("BIS Portal", "https://www.bis.gov.in"),
)

ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
FRONTMATTER_RE = re.compile(r"^---\r?\n(.*?)\r?\n---", re.DOTALL)


class CheckStatus(StrEnum):
    """Health status for an individual finding, check, slice, or full doctor report."""

    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


class DiagnosticFinding(ContractBase):
    """Concrete diagnostic observation with optional copy-paste remediation CLI command."""

    severity: CheckStatus
    target: str = Field(min_length=1)
    message: str = Field(min_length=1)
    remediation: str | None = None


class CheckResult(ContractBase):
    """Outcome of one diagnostic check module."""

    check_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    status: CheckStatus
    duration_ms: float = Field(ge=0.0)
    summary: str = Field(min_length=1)
    findings: list[DiagnosticFinding] = Field(default_factory=list)


class SliceReadinessRow(ContractBase):
    """5-slice readiness matrix row aggregated across datasets, inbox drops, and reviews."""

    catalyst_type: CatalystType
    datasets_fresh: int = Field(ge=0)
    datasets_stale: int = Field(ge=0)
    datasets_missing: int = Field(ge=0)
    inbox_drops_ready: int = Field(ge=0)
    active_catalysts: int = Field(ge=0)
    pending_review_cards: int = Field(ge=0)
    drift_review_cards: int = Field(ge=0)
    status: CheckStatus


class DoctorReport(ContractBase):
    """Top-level machine- and human-readable pre-flight health report."""

    generated_at_utc: datetime
    workspace_root: str
    overall_status: CheckStatus
    exit_code: int = Field(ge=0, le=2)
    strict_mode: bool
    checks: list[CheckResult]
    slice_matrix: list[SliceReadinessRow]


def _status_from_findings(findings: list[DiagnosticFinding]) -> CheckStatus:
    if any(f.severity == CheckStatus.FAIL for f in findings):
        return CheckStatus.FAIL
    if any(f.severity == CheckStatus.WARN for f in findings):
        return CheckStatus.WARN
    return CheckStatus.PASS


def _sha256_streaming(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_env_and_configs(root_dir: Path = ROOT_DIR) -> CheckResult:
    """Check #1: Python version, editable package resolution, and Pillar 3/4 JSON configs."""
    t0 = time.perf_counter()
    findings: list[DiagnosticFinding] = []

    if sys.version_info < (3, 11):
        findings.append(
            DiagnosticFinding(
                severity=CheckStatus.FAIL,
                target="python",
                message=f"Python {sys.version_info.major}.{sys.version_info.minor} < 3.11 minimum required.",
                remediation="Use the .venv Python >= 3.11 interpreter.",
            )
        )

    is_real_workspace = root_dir.resolve() == ROOT_DIR.resolve()
    resolved_root = root_dir.resolve()
    for pkg in CORE_PACKAGES:
        spec = importlib.util.find_spec(pkg)
        if spec is None or spec.origin is None:
            findings.append(
                DiagnosticFinding(
                    severity=CheckStatus.FAIL,
                    target=pkg,
                    message=f"Package '{pkg}' is not importable in current environment.",
                    remediation='pip install -e ".[dev]"',
                )
            )
        elif is_real_workspace:
            origin_path = Path(spec.origin).resolve()
            if resolved_root not in origin_path.parents and origin_path != resolved_root:
                findings.append(
                    DiagnosticFinding(
                        severity=CheckStatus.FAIL,
                        target=pkg,
                        message=f"Package '{pkg}' resolved outside workspace ({origin_path}).",
                        remediation='pip install -e ".[dev]"',
                    )
                )

    p3_cfg_dir = root_dir / "03_contradiction_engine" / "config"
    p3_valid = 0
    for fname in PILLAR3_CONFIG_FILES:
        cfg_path = p3_cfg_dir / fname
        if not cfg_path.is_file():
            findings.append(
                DiagnosticFinding(
                    severity=CheckStatus.FAIL,
                    target=str(cfg_path),
                    message="Missing required Pillar 3 JSON threshold config.",
                    remediation=f"Restore {cfg_path.relative_to(root_dir) if root_dir in cfg_path.parents else cfg_path.name}.",
                )
            )
            continue
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Top-level JSON value must be an object.")
            for k, v in data.items():
                if k == "schema_version":
                    if not isinstance(v, str) or not v.strip():
                        raise ValueError("schema_version must be a non-empty string.")
                elif isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise ValueError(f"Field '{k}' must be numeric, got {type(v).__name__}.")
            p3_valid += 1
        except (json.JSONDecodeError, ValueError, OSError) as exc:
            findings.append(
                DiagnosticFinding(
                    severity=CheckStatus.FAIL,
                    target=str(cfg_path),
                    message=f"Invalid Pillar 3 config JSON: {exc}",
                    remediation=f"Fix syntax/types in {fname}.",
                )
            )

    p4_cfg_dir = root_dir / "04_open_data_lake" / "config"
    p4_valid = 0
    if not p4_cfg_dir.is_dir():
        findings.append(
            DiagnosticFinding(
                severity=CheckStatus.FAIL,
                target=str(p4_cfg_dir),
                message="Missing Pillar 4 config directory.",
                remediation="Create 04_open_data_lake/config/ with seed JSON mappings.",
            )
        )
    else:
        p4_jsons = sorted(p4_cfg_dir.glob("*.json"))
        if not p4_jsons:
            findings.append(
                DiagnosticFinding(
                    severity=CheckStatus.FAIL,
                    target=str(p4_cfg_dir),
                    message="No Pillar 4 JSON seed config files found.",
                    remediation="Ensure Pillar 4 reference JSON configs exist.",
                )
            )
        for cfg_path in p4_jsons:
            try:
                parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
                if not isinstance(parsed, (dict, list)):
                    raise ValueError("Seed JSON must be object or array.")
                p4_valid += 1
            except (json.JSONDecodeError, ValueError, OSError) as exc:
                findings.append(
                    DiagnosticFinding(
                        severity=CheckStatus.FAIL,
                        target=str(cfg_path),
                        message=f"Malformed Pillar 4 JSON config: {exc}",
                        remediation=f"Validate JSON syntax in {cfg_path.name}.",
                    )
                )

    status = _status_from_findings(findings)
    summary = f"Python {sys.version_info.major}.{sys.version_info.minor}; {len(CORE_PACKAGES)} pkgs; {p3_valid} P3 & {p4_valid} P4 configs valid"
    return CheckResult(
        check_id="env_and_configs",
        title="Environment & Configs",
        status=status,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        summary=summary,
        findings=findings,
    )


def check_architecture_boundaries(root_dir: Path = ROOT_DIR) -> CheckResult:
    """Check #2: AST cross-pillar import scan across Pillars 1-4 and 00_contracts."""
    t0 = time.perf_counter()
    findings: list[DiagnosticFinding] = []
    all_pillar_pkgs = set(PILLAR_DIRS.values())
    all_pillar_prefixes = set(PILLAR_DIRS.keys())
    files_scanned = 0

    scan_targets: list[tuple[str, str | None]] = list(PILLAR_DIRS.items()) + [("00_contracts", None)]
    for dir_name, own_pkg in scan_targets:
        dir_path = root_dir / dir_name
        if not dir_path.exists():
            continue
        forbidden = (all_pillar_pkgs - ({own_pkg} if own_pkg else set())) | all_pillar_prefixes
        for py_file in sorted(dir_path.rglob("*.py")):
            files_scanned += 1
            try:
                source = py_file.read_text(encoding="utf-8")
                tree = ast.parse(source)
            except (SyntaxError, UnicodeDecodeError, OSError) as exc:
                findings.append(
                    DiagnosticFinding(
                        severity=CheckStatus.FAIL,
                        target=str(py_file),
                        message=f"Python parse error: {exc}",
                        remediation=f"Fix syntax error in {py_file}.",
                    )
                )
                continue

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root_pkg = alias.name.split(".")[0]
                        if root_pkg in forbidden:
                            findings.append(
                                DiagnosticFinding(
                                    severity=CheckStatus.FAIL,
                                    target=f"{py_file}:{node.lineno}",
                                    message=f"Forbidden cross-pillar import 'import {alias.name}'.",
                                    remediation="Move shared models to 00_contracts/contracts/.",
                                )
                            )
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    root_pkg = node.module.split(".")[0]
                    if root_pkg in forbidden:
                        findings.append(
                            DiagnosticFinding(
                                severity=CheckStatus.FAIL,
                                target=f"{py_file}:{node.lineno}",
                                message=f"Forbidden cross-pillar import 'from {node.module} import ...'.",
                                remediation="Move shared models to 00_contracts/contracts/.",
                            )
                        )

    status = _status_from_findings(findings)
    summary = f"AST scanned {files_scanned} Python files; {len(findings)} boundary violations"
    return CheckResult(
        check_id="architecture_boundaries",
        title="AST Boundary Guard",
        status=status,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        summary=summary,
        findings=findings,
    )


def check_data_lake_catalog(
    root_dir: Path = ROOT_DIR,
    *,
    store_dir: Path | None = None,
    skip_hashes: bool = False,
    now_utc: datetime | None = None,
) -> tuple[CheckResult, dict[str, str]]:
    """Check #3: Audit store/catalog.json, file existence, SHA-256 checksums, TTLs, and row counts.

    Returns (CheckResult, dataset_state_map) where state in {'FRESH','STALE','MISSING','FAILED'}.
    """
    t0 = time.perf_counter()
    findings: list[DiagnosticFinding] = []
    target_store = store_dir or (root_dir / "04_open_data_lake" / "store")
    catalog_path = target_store / "catalog.json"
    dataset_states: dict[str, str] = {}
    ref_now = now_utc or datetime.now(timezone.utc)

    if not catalog_path.is_file():
        findings.append(
            DiagnosticFinding(
                severity=CheckStatus.WARN,
                target=str(catalog_path),
                message="catalog.json not found (workspace not yet populated).",
                remediation="python -m open_data_lake",
            )
        )
        return (
            CheckResult(
                check_id="data_lake_catalog",
                title="Pillar 4 Data Catalog",
                status=CheckStatus.WARN,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                summary="catalog.json missing (pre-ingestion state)",
                findings=findings,
            ),
            dataset_states,
        )

    try:
        catalog = read_model(catalog_path, DataCatalog)
    except (ValidationError, json.JSONDecodeError, OSError) as exc:
        findings.append(
            DiagnosticFinding(
                severity=CheckStatus.FAIL,
                target=str(catalog_path),
                message=f"Invalid catalog.json: {exc}",
                remediation="python -m open_data_lake",
            )
        )
        return (
            CheckResult(
                check_id="data_lake_catalog",
                title="Pillar 4 Data Catalog",
                status=CheckStatus.FAIL,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                summary="Corrupt catalog.json",
                findings=findings,
            ),
            dataset_states,
        )

    fresh_cnt = 0
    stale_cnt = 0
    fail_cnt = 0
    for ds_id, manifest in sorted(catalog.datasets.items()):
        ds_file = target_store / manifest.relative_path
        if not ds_file.is_file():
            fail_cnt += 1
            dataset_states[ds_id] = "MISSING"
            findings.append(
                DiagnosticFinding(
                    severity=CheckStatus.FAIL,
                    target=str(ds_file),
                    message=f"Dataset '{ds_id}' listed in catalog.json is missing on disk.",
                    remediation=f"python -m open_data_lake --datasets {ds_id}",
                )
            )
            continue

        if not skip_hashes:
            actual_sha = _sha256_streaming(ds_file)
            if actual_sha.lower() != manifest.sha256_checksum.lower():
                fail_cnt += 1
                dataset_states[ds_id] = "FAILED"
                findings.append(
                    DiagnosticFinding(
                        severity=CheckStatus.FAIL,
                        target=str(ds_file),
                        message=f"SHA-256 mismatch on '{ds_id}': Corrupted or manually edited dataset file; re-run updater.",
                        remediation=f"python -m open_data_lake --datasets {ds_id}",
                    )
                )
                continue

        if manifest.is_stale(ref_now):
            stale_cnt += 1
            dataset_states[ds_id] = "STALE"
            findings.append(
                DiagnosticFinding(
                    severity=CheckStatus.WARN,
                    target=ds_id,
                    message=f"Dataset '{ds_id}' exceeded {manifest.freshness_ttl_hours}h freshness TTL.",
                    remediation=f"python -m open_data_lake --datasets {ds_id}",
                )
            )
        else:
            fresh_cnt += 1
            dataset_states[ds_id] = "FRESH"

        if manifest.row_count == 0:
            findings.append(
                DiagnosticFinding(
                    severity=CheckStatus.WARN,
                    target=ds_id,
                    message=f"Dataset '{ds_id}' has 0 rows (no records or inbox drops yet).",
                    remediation="Drop dated CSVs in 04_open_data_lake/inbox/ if required.",
                )
            )

    status = _status_from_findings(findings)
    hash_note = "hashes skipped" if skip_hashes else "SHA-256 verified"
    summary = f"{len(catalog.datasets)} datasets ({fresh_cnt} fresh, {stale_cnt} stale, {fail_cnt} failed; {hash_note})"
    return (
        CheckResult(
            check_id="data_lake_catalog",
            title="Pillar 4 Data Catalog",
            status=status,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary=summary,
            findings=findings,
        ),
        dataset_states,
    )


def check_inbox_drop_hygiene(
    root_dir: Path = ROOT_DIR,
    *,
    inbox_dir: Path | None = None,
) -> tuple[CheckResult, dict[str, int], dict[str, bool]]:
    """Check #4: Audit all 13 inbox subfolders, CSV/JSON syntax, required columns, and ISO dates."""
    t0 = time.perf_counter()
    findings: list[DiagnosticFinding] = []
    target_inbox = inbox_dir or (root_dir / "04_open_data_lake" / "inbox")
    drops_ready: dict[str, int] = {folder: 0 for folder in INBOX_SUBFOLDERS}
    folder_failed: dict[str, bool] = {folder: False for folder in INBOX_SUBFOLDERS}
    user_files_checked = 0

    for folder in INBOX_SUBFOLDERS:
        subdir = target_inbox / folder
        if not subdir.is_dir():
            findings.append(
                DiagnosticFinding(
                    severity=CheckStatus.WARN,
                    target=str(subdir),
                    message=f"Inbox subfolder '{folder}/' does not exist.",
                    remediation=f"Create {subdir} with _TEMPLATE_{folder}.csv and README.md.",
                )
            )
            continue

        readme_path = subdir / "README.md"
        template_path = subdir / f"_TEMPLATE_{folder}.csv"
        if not readme_path.is_file():
            findings.append(
                DiagnosticFinding(
                    severity=CheckStatus.WARN,
                    target=str(readme_path),
                    message=f"Missing README.md in inbox/{folder}/.",
                )
            )

        required_cols: list[str] = []
        if not template_path.is_file():
            findings.append(
                DiagnosticFinding(
                    severity=CheckStatus.WARN,
                    target=str(template_path),
                    message=f"Missing _TEMPLATE_{folder}.csv in inbox/{folder}/.",
                )
            )
        else:
            try:
                tpl_text = template_path.read_text(encoding="utf-8-sig")
                tpl_rows = list(csv.reader(tpl_text.splitlines()))
                if tpl_rows:
                    required_cols = [c.strip() for c in tpl_rows[0] if c.strip()]
            except (UnicodeDecodeError, OSError) as exc:
                findings.append(
                    DiagnosticFinding(
                        severity=CheckStatus.FAIL,
                        target=str(template_path),
                        message=f"Unable to read template CSV: {exc}",
                    )
                )
                folder_failed[folder] = True

        for path in sorted(subdir.iterdir()):
            if not path.is_file():
                continue
            if path.name.startswith(("_", ".")) or path.name == "README.md":
                continue

            suffix = path.suffix.lower()
            if suffix == ".csv":
                user_files_checked += 1
                try:
                    raw_text = path.read_bytes().decode("utf-8-sig")
                except UnicodeDecodeError as exc:
                    findings.append(
                        DiagnosticFinding(
                            severity=CheckStatus.FAIL,
                            target=str(path),
                            message=f"CSV is not valid UTF-8: {exc}",
                            remediation=f"Re-save {path.name} as UTF-8 CSV.",
                        )
                    )
                    folder_failed[folder] = True
                    continue

                rows = list(csv.reader(raw_text.splitlines()))
                if not rows or not [c.strip() for c in rows[0] if c.strip()]:
                    findings.append(
                        DiagnosticFinding(
                            severity=CheckStatus.FAIL,
                            target=str(path),
                            message="User drop CSV has no header row.",
                            remediation=f"Copy header from _TEMPLATE_{folder}.csv.",
                        )
                    )
                    folder_failed[folder] = True
                    continue

                actual_cols = [c.strip() for c in rows[0]]
                missing_cols = [c for c in required_cols if c not in actual_cols]
                if missing_cols:
                    findings.append(
                        DiagnosticFinding(
                            severity=CheckStatus.FAIL,
                            target=str(path),
                            message=f"Missing required column(s): {', '.join(missing_cols)}",
                            remediation=f"Align columns with 04_open_data_lake/inbox/{folder}/_TEMPLATE_{folder}.csv.",
                        )
                    )
                    folder_failed[folder] = True
                    continue

                if required_cols:
                    extra_cols = [c for c in actual_cols if c and c not in required_cols]
                    if extra_cols:
                        findings.append(
                            DiagnosticFinding(
                                severity=CheckStatus.WARN,
                                target=str(path),
                                message=f"Unexpected extra column(s): {', '.join(extra_cols)}",
                            )
                        )

                data_rows = [r for r in rows[1:] if any(cell.strip() for cell in r)]
                if not data_rows:
                    findings.append(
                        DiagnosticFinding(
                            severity=CheckStatus.WARN,
                            target=str(path),
                            message="Empty user drop CSV (0 data rows).",
                        )
                    )
                    continue

                date_indices = [
                    idx
                    for idx, col in enumerate(actual_cols)
                    if col.endswith("_date") or col == "valid_until"
                ]
                bad_date_found = False
                for row_idx, row_vals in enumerate(data_rows[:200], start=2):
                    for col_idx in date_indices:
                        if col_idx >= len(row_vals):
                            continue
                        cell = row_vals[col_idx].strip()
                        if cell and not ISO_DATE_RE.match(cell):
                            findings.append(
                                DiagnosticFinding(
                                    severity=CheckStatus.FAIL,
                                    target=str(path),
                                    message=(
                                        f"Row {row_idx} column '{actual_cols[col_idx]}' has non-ISO date '{cell}' "
                                        "(expected YYYY-MM-DD)."
                                    ),
                                    remediation=f"Convert dates in {path.name} to YYYY-MM-DD format.",
                                )
                            )
                            folder_failed[folder] = True
                            bad_date_found = True
                if not bad_date_found:
                    drops_ready[folder] += 1

            elif suffix == ".json":
                user_files_checked += 1
                try:
                    json.loads(path.read_bytes().decode("utf-8-sig"))
                    drops_ready[folder] += 1
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    findings.append(
                        DiagnosticFinding(
                            severity=CheckStatus.FAIL,
                            target=str(path),
                            message=f"Malformed JSON inbox drop: {exc}",
                            remediation=f"Fix JSON syntax in {path.name}.",
                        )
                    )
                    folder_failed[folder] = True

    status = _status_from_findings(findings)
    total_ready = sum(drops_ready.values())
    summary = f"13 folders audited; {user_files_checked} user drop(s) inspected ({total_ready} ready)"
    return (
        CheckResult(
            check_id="inbox_drop_hygiene",
            title="Inbox Drop Hygiene",
            status=status,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary=summary,
            findings=findings,
        ),
        drops_ready,
        folder_failed,
    )


def check_workspace_and_reviews(
    root_dir: Path = ROOT_DIR,
    *,
    state_dir: Path | None = None,
) -> tuple[CheckResult, dict[CatalystType, int], dict[CatalystType, int], dict[CatalystType, int]]:
    """Check #5: Validate active workspace state JSONs & Pillar 2 review cards YAML frontmatter."""
    t0 = time.perf_counter()
    findings: list[DiagnosticFinding] = []
    target_state = state_dir or (root_dir / "workspace_state")

    cat_counts: dict[CatalystType, int] = {ct: 0 for ct in CatalystType}
    pending_counts: dict[CatalystType, int] = {ct: 0 for ct in CatalystType}
    drift_counts: dict[CatalystType, int] = {ct: 0 for ct in CatalystType}
    cat_type_by_id: dict[str, CatalystType] = {}

    catalysts_path = target_state / "catalysts" / "active.json"
    if catalysts_path.is_file():
        try:
            cats = read_model_list(catalysts_path, CatalystEvent)
            for c in cats:
                cat_counts[c.catalyst_type] += 1
                cat_type_by_id[c.catalyst_id] = c.catalyst_type
        except (ValidationError, json.JSONDecodeError, OSError) as exc:
            findings.append(
                DiagnosticFinding(
                    severity=CheckStatus.FAIL,
                    target=str(catalysts_path),
                    message=f"Invalid catalysts/active.json: {exc}",
                    remediation="python -m catalyst_registry",
                )
            )
    else:
        findings.append(
            DiagnosticFinding(
                severity=CheckStatus.WARN,
                target=str(catalysts_path),
                message="catalysts/active.json not yet generated.",
                remediation="python -m catalyst_registry",
            )
        )

    for rel_path, model_cls, cli_cmd in (
        (target_state / "expectations" / "active.json", MarketExpectation, "python -m market_expectations"),
        (target_state / "contradictions" / "signals.json", ContradictionSignal, "python -m contradiction_engine"),
    ):
        if rel_path.is_file():
            try:
                read_model_list(rel_path, model_cls)
            except (ValidationError, json.JSONDecodeError, OSError) as exc:
                findings.append(
                    DiagnosticFinding(
                        severity=CheckStatus.FAIL,
                        target=str(rel_path),
                        message=f"Invalid contract JSON in {rel_path.name}: {exc}",
                        remediation=cli_cmd,
                    )
                )
        else:
            findings.append(
                DiagnosticFinding(
                    severity=CheckStatus.WARN,
                    target=str(rel_path),
                    message=f"{rel_path.parent.name}/{rel_path.name} not yet generated.",
                    remediation=cli_cmd,
                )
            )

    cards_dir = target_state / "expectations" / "review_cards"
    pending_tickers: list[str] = []
    drift_tickers: list[str] = []
    cards_checked = 0
    if cards_dir.is_dir():
        for card_path in sorted(cards_dir.glob("*.md")):
            cards_checked += 1
            try:
                text = card_path.read_text(encoding="utf-8")
                m = FRONTMATTER_RE.match(text)
                if not m:
                    raise ValueError("Missing YAML frontmatter delimited by '---'.")
                fm = yaml.safe_load(m.group(1))
                if not isinstance(fm, dict):
                    raise ValueError("Frontmatter must deserialize to a mapping.")
                for req_key in ("catalyst_id", "ticker", "assumptions"):
                    if req_key not in fm:
                        raise ValueError(f"Missing required frontmatter key '{req_key}'.")
                assumptions = fm["assumptions"]
                if not isinstance(assumptions, list) or not assumptions:
                    raise ValueError("Frontmatter 'assumptions' must be a non-empty list.")
            except (yaml.YAMLError, ValueError, OSError) as exc:
                findings.append(
                    DiagnosticFinding(
                        severity=CheckStatus.FAIL,
                        target=str(card_path),
                        message=f"Invalid review card frontmatter: {exc}",
                        remediation="python -m market_expectations draft",
                    )
                )
                continue

            cid = str(fm["catalyst_id"])
            tk = str(fm["ticker"]).strip().upper()
            needs_rev = bool(fm.get("needs_reverification", False))
            all_unverified = all(
                str(a.get("verification_status", "")) == VerificationStatus.UNVERIFIED_DRAFT
                for a in assumptions
                if isinstance(a, dict)
            )
            ctype = cat_type_by_id.get(cid)
            if needs_rev:
                drift_tickers.append(tk)
                if ctype is not None:
                    drift_counts[ctype] += 1
            if all_unverified:
                pending_tickers.append(tk)
                if ctype is not None:
                    pending_counts[ctype] += 1

    if drift_tickers or pending_tickers:
        affected = sorted(set(drift_tickers) | set(pending_tickers))
        findings.append(
            DiagnosticFinding(
                severity=CheckStatus.WARN,
                target=str(cards_dir),
                message=(
                    f"{len(pending_tickers)} unverified card(s), {len(drift_tickers)} drift alert(s) "
                    f"[{', '.join(affected)}]."
                ),
                remediation="python -m market_expectations review",
            )
        )

    # Zero-coupled Trade Journal ledger integrity & >15d post-forcing watchdog check
    ledger_path = target_state / "contradictions" / "journal" / "trade_ledger.json"
    if ledger_path.is_file():
        overdue_trades: list[str] = []
        today = date.today()
        try:
            raw_ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            if not isinstance(raw_ledger, list):
                raise ValueError("trade_ledger.json must deserialize to a JSON array.")
            for idx, item in enumerate(raw_ledger):
                if not isinstance(item, dict):
                    raise ValueError(f"Entry #{idx} is not a JSON object.")
                for req_key in ("trade_id", "ticker", "status"):
                    if req_key not in item or not str(item[req_key]).strip():
                        raise ValueError(f"Entry #{idx} missing required key '{req_key}'.")
                if str(item["status"]).upper() == "OPEN" and not bool(item.get("is_shadow", False)):
                    forcing_raw = item.get("primary_forcing_date")
                    if forcing_raw:
                        forcing_dt = date.fromisoformat(str(forcing_raw))
                        days_past = (today - forcing_dt).days
                        if days_past > 15:
                            overdue_trades.append(f"{item['ticker']} ({item['trade_id']}, +{days_past}d)")
        except (json.JSONDecodeError, ValueError, OSError) as exc:
            findings.append(
                DiagnosticFinding(
                    severity=CheckStatus.FAIL,
                    target=str(ledger_path),
                    message=f"Corrupt or invalid trade_ledger.json: {exc}",
                    remediation="Fix or restore trade_ledger.json schema (required keys: trade_id, ticker, status).",
                )
            )
        else:
            if overdue_trades:
                findings.append(
                    DiagnosticFinding(
                        severity=CheckStatus.WARN,
                        target=str(ledger_path),
                        message=(
                            f"{len(overdue_trades)} open live journal trade(s) exceed 15-day post-forcing time-stop: "
                            f"{', '.join(overdue_trades)}."
                        ),
                        remediation="python -m contradiction_engine journal status",
                    )
                )

    status = _status_from_findings(findings)
    summary = (
        f"{sum(cat_counts.values())} catalysts; {cards_checked} review cards "
        f"({len(pending_tickers)} pending, {len(drift_tickers)} drift)"
    )
    return (
        CheckResult(
            check_id="workspace_and_reviews",
            title="Workspace & Reviews",
            status=status,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary=summary,
            findings=findings,
        ),
        cat_counts,
        pending_counts,
        drift_counts,
    )


def check_optional_deep_probes(
    root_dir: Path = ROOT_DIR,
    *,
    with_tests: bool = False,
    with_network: bool = False,
) -> CheckResult:
    """Check #6: Opt-in pytest run (--with-tests) and/or portal reachability pings (--with-network)."""
    t0 = time.perf_counter()
    if not with_tests and not with_network:
        return CheckResult(
            check_id="optional_deep_probes",
            title="Optional Deep Probes",
            status=CheckStatus.PASS,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary="Skipped (pass --with-tests or --with-network to enable)",
            findings=[],
        )

    findings: list[DiagnosticFinding] = []
    parts: list[str] = []

    if with_tests:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=str(root_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            tail = "\n".join((proc.stdout + "\n" + proc.stderr).strip().splitlines()[-12:])
            findings.append(
                DiagnosticFinding(
                    severity=CheckStatus.FAIL,
                    target="pytest",
                    message=f"pytest failed with exit code {proc.returncode}:\n{tail}",
                    remediation="pytest -v",
                )
            )
            parts.append("pytest FAILED")
        else:
            last_line = (proc.stdout.strip().splitlines() or ["passed"])[-1]
            parts.append(f"pytest: {last_line}")

    if with_network:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            )
        }
        reachable = 0
        with httpx.Client(timeout=5.0, follow_redirects=True, headers=headers) as client:
            for label, url in NETWORK_ENDPOINTS:
                try:
                    resp = client.head(url)
                    if resp.status_code == 405:
                        resp = client.get(url)
                    if resp.status_code in (403, 429) or resp.status_code >= 500:
                        findings.append(
                            DiagnosticFinding(
                                severity=CheckStatus.WARN,
                                target=url,
                                message=f"{label} returned HTTP {resp.status_code} (inbox/ fallback available).",
                                remediation="Use manual drops in 04_open_data_lake/inbox/ if blocked.",
                            )
                        )
                    else:
                        reachable += 1
                except httpx.HTTPError as exc:
                    findings.append(
                        DiagnosticFinding(
                            severity=CheckStatus.WARN,
                            target=url,
                            message=f"{label} unreachable ({exc}); offline inbox/ fallback preserves runs.",
                        )
                    )
        parts.append(f"network: {reachable}/{len(NETWORK_ENDPOINTS)} reachable")

    status = _status_from_findings(findings)
    return CheckResult(
        check_id="optional_deep_probes",
        title="Optional Deep Probes",
        status=status,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        summary="; ".join(parts),
        findings=findings,
    )


def _build_slice_matrix(
    dataset_states: dict[str, str],
    drops_ready: dict[str, int],
    folder_failed: dict[str, bool],
    cat_counts: dict[CatalystType, int],
    pending_counts: dict[CatalystType, int],
    drift_counts: dict[CatalystType, int],
) -> list[SliceReadinessRow]:
    rows: list[SliceReadinessRow] = []
    for ctype, (ds_ids, inbox_folders) in SLICE_SPECS.items():
        fresh = sum(1 for d in ds_ids if dataset_states.get(d) == "FRESH")
        stale = sum(1 for d in ds_ids if dataset_states.get(d) == "STALE")
        failed_ds = sum(1 for d in ds_ids if dataset_states.get(d) == "FAILED")
        missing = sum(1 for d in ds_ids if dataset_states.get(d, "MISSING") == "MISSING")
        inbox_ok = sum(drops_ready.get(f, 0) for f in inbox_folders)
        inbox_err = any(folder_failed.get(f, False) for f in inbox_folders)

        pend = pending_counts.get(ctype, 0)
        drift = drift_counts.get(ctype, 0)

        if failed_ds > 0 or inbox_err:
            slice_status = CheckStatus.FAIL
        elif missing > 0 or stale > 0 or pend > 0 or drift > 0:
            slice_status = CheckStatus.WARN
        else:
            slice_status = CheckStatus.PASS

        rows.append(
            SliceReadinessRow(
                catalyst_type=ctype,
                datasets_fresh=fresh,
                datasets_stale=stale,
                datasets_missing=missing,
                inbox_drops_ready=inbox_ok,
                active_catalysts=cat_counts.get(ctype, 0),
                pending_review_cards=pend,
                drift_review_cards=drift,
                status=slice_status,
            )
        )
    return rows


def run_doctor(
    root_dir: Path = ROOT_DIR,
    *,
    store_dir: Path | None = None,
    state_dir: Path | None = None,
    inbox_dir: Path | None = None,
    skip_hashes: bool = False,
    strict: bool = False,
    with_tests: bool = False,
    with_network: bool = False,
    now_utc: datetime | None = None,
) -> DoctorReport:
    """Execute all 6 read-only pre-flight checks and return a validated DoctorReport."""
    ts = now_utc or datetime.now(timezone.utc)
    c1 = check_env_and_configs(root_dir)
    c2 = check_architecture_boundaries(root_dir)
    c3, dataset_states = check_data_lake_catalog(
        root_dir, store_dir=store_dir, skip_hashes=skip_hashes, now_utc=ts
    )
    c4, drops_ready, folder_failed = check_inbox_drop_hygiene(root_dir, inbox_dir=inbox_dir)
    c5, cat_counts, pending_counts, drift_counts = check_workspace_and_reviews(
        root_dir, state_dir=state_dir
    )
    c6 = check_optional_deep_probes(root_dir, with_tests=with_tests, with_network=with_network)

    checks = [c1, c2, c3, c4, c5, c6]
    if any(c.status == CheckStatus.FAIL for c in checks):
        overall = CheckStatus.FAIL
        exit_code = 1
    elif any(c.status == CheckStatus.WARN for c in checks):
        overall = CheckStatus.WARN
        exit_code = 1 if strict else 2
    else:
        overall = CheckStatus.PASS
        exit_code = 0

    slice_matrix = _build_slice_matrix(
        dataset_states=dataset_states,
        drops_ready=drops_ready,
        folder_failed=folder_failed,
        cat_counts=cat_counts,
        pending_counts=pending_counts,
        drift_counts=drift_counts,
    )

    return DoctorReport(
        generated_at_utc=ts,
        workspace_root=str(root_dir),
        overall_status=overall,
        exit_code=exit_code,
        strict_mode=strict,
        checks=checks,
        slice_matrix=slice_matrix,
    )


def _status_style(status: CheckStatus) -> str:
    if status == CheckStatus.PASS:
        return "[green]PASS[/green]"
    if status == CheckStatus.WARN:
        return "[yellow]WARN[/yellow]"
    return "[bold red]FAIL[/bold red]"


def render_doctor_report(report: DoctorReport, console: Console | None = None) -> None:
    """Render banner, checks table, findings details, and 5-slice coverage matrix via Rich."""
    out = console or Console(highlight=False)

    if report.overall_status == CheckStatus.PASS:
        banner_label, border_style = "[bold green]READY[/bold green]", "green"
    elif report.overall_status == CheckStatus.WARN:
        banner_label, border_style = "[bold yellow]READY WITH WARNINGS[/bold yellow]", "yellow"
    else:
        banner_label, border_style = "[bold red]BLOCKED[/bold red]", "red"

    pass_cnt = sum(1 for c in report.checks if c.status == CheckStatus.PASS)
    warn_cnt = sum(1 for c in report.checks if c.status == CheckStatus.WARN)
    fail_cnt = sum(1 for c in report.checks if c.status == CheckStatus.FAIL)
    out.print(
        Panel(
            f"Status: {banner_label} | Exit Code: {report.exit_code} | "
            f"Checks: {pass_cnt} PASS / {warn_cnt} WARN / {fail_cnt} FAIL\n"
            f"Root: {report.workspace_root} | UTC: {report.generated_at_utc.isoformat()}",
            title="Pre-Flight Health Check (doctor)",
            border_style=border_style,
        )
    )

    chk_table = Table(title="Diagnostic Checks")
    chk_table.add_column("Check")
    chk_table.add_column("Status")
    chk_table.add_column("Time (ms)", justify="right")
    chk_table.add_column("Summary")
    chk_table.add_column("Top Remediation")

    all_findings: list[tuple[str, DiagnosticFinding]] = []
    for chk in report.checks:
        top_rem = next((f.remediation for f in chk.findings if f.remediation), "-")
        chk_table.add_row(
            chk.title,
            _status_style(chk.status),
            f"{chk.duration_ms:.1f}",
            chk.summary,
            top_rem,
        )
        for finding in chk.findings:
            if finding.severity in (CheckStatus.WARN, CheckStatus.FAIL):
                all_findings.append((chk.check_id, finding))
    out.print(chk_table)

    if all_findings:
        out.print("[bold]Findings Detail:[/bold]")
        for chk_id, finding in all_findings:
            rem_txt = f" -> Fix: [cyan]{finding.remediation}[/cyan]" if finding.remediation else ""
            out.print(
                f"  - [{_status_style(finding.severity)}] ({chk_id}) {finding.target}: {finding.message}{rem_txt}"
            )

    mat_table = Table(title="5-Slice Coverage Matrix")
    mat_table.add_column("Catalyst Slice")
    mat_table.add_column("Fresh/Stale/Missing", justify="center")
    mat_table.add_column("Inbox Drops", justify="right")
    mat_table.add_column("Catalysts", justify="right")
    mat_table.add_column("Pending/Drift Reviews", justify="center")
    mat_table.add_column("Status")

    for row in report.slice_matrix:
        mat_table.add_row(
            row.catalyst_type.value,
            f"{row.datasets_fresh}/{row.datasets_stale}/{row.datasets_missing}",
            str(row.inbox_drops_ready),
            str(row.active_catalysts),
            f"{row.pending_review_cards}/{row.drift_review_cards}",
            _status_style(row.status),
        )
    out.print(mat_table)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only pre-flight health check (doctor).")
    parser.add_argument("--root-dir", type=Path, default=ROOT_DIR)
    parser.add_argument("--store-dir", type=Path, default=None)
    parser.add_argument("--state-dir", type=Path, default=None)
    parser.add_argument("--inbox-dir", type=Path, default=None)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--skip-hashes", action="store_true")
    parser.add_argument("--with-tests", action="store_true")
    parser.add_argument("--with-network", action="store_true")
    parser.add_argument("--json", action="store_true", dest="json_output")
    args = parser.parse_args(argv)

    report = run_doctor(
        root_dir=args.root_dir,
        store_dir=args.store_dir,
        state_dir=args.state_dir,
        inbox_dir=args.inbox_dir,
        skip_hashes=args.skip_hashes,
        strict=args.strict,
        with_tests=args.with_tests,
        with_network=args.with_network,
    )
    if args.json_output:
        print(report.model_dump_json(indent=2))
    else:
        render_doctor_report(report)
    return report.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
