"""AST-based architectural boundary guard enforcing ZERO cross-pillar imports."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

PILLAR_DIRS: dict[str, str] = {
    "01_catalyst_registry": "catalyst_registry",
    "02_market_expectations": "market_expectations",
    "03_contradiction_engine": "contradiction_engine",
    "04_open_data_lake": "open_data_lake",
}

ALL_PILLAR_PACKAGES = set(PILLAR_DIRS.values())
ALL_PILLAR_DIR_PREFIXES = set(PILLAR_DIRS.keys())


def _find_forbidden_imports(source: str, own_package: str | None) -> list[str]:
    """Parse Python source with AST and return any imports targeting another pillar."""
    tree = ast.parse(source)
    forbidden_targets = (ALL_PILLAR_PACKAGES - ({own_package} if own_package else set())) | ALL_PILLAR_DIR_PREFIXES
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg in forbidden_targets:
                    violations.append(f"line {node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module is None:
                continue
            root_pkg = node.module.split(".")[0]
            if root_pkg in forbidden_targets:
                violations.append(f"line {node.lineno}: from {node.module} import ...")

    return violations


def test_zero_cross_pillar_imports() -> None:
    """Fail if any .py file in Pillars 1-4 imports another pillar, or if 00_contracts imports any pillar."""
    errors: list[str] = []

    for dir_name, pkg_name in PILLAR_DIRS.items():
        pillar_root = REPO_ROOT / dir_name
        assert pillar_root.exists(), f"Missing pillar directory: {pillar_root}"
        for py_file in pillar_root.rglob("*.py"):
            source = py_file.read_text(encoding="utf-8")
            violations = _find_forbidden_imports(source, own_package=pkg_name)
            for violation in violations:
                errors.append(f"{py_file.relative_to(REPO_ROOT)} -> {violation}")

    contracts_root = REPO_ROOT / "00_contracts"
    for py_file in contracts_root.rglob("*.py"):
        source = py_file.read_text(encoding="utf-8")
        violations = _find_forbidden_imports(source, own_package=None)
        for violation in violations:
            errors.append(f"{py_file.relative_to(REPO_ROOT)} -> {violation}")

    assert not errors, "Cross-pillar import boundary violated:\n" + "\n".join(errors)


def test_ast_guard_detects_synthetic_cross_pillar_import() -> None:
    """Verify the AST checker catches both 'import' and 'from ... import' across pillars."""
    bad_code = (
        "import catalyst_registry.engine\n"
        "from open_data_lake.registry import OpenDataLakeRegistry\n"
        "from contracts import CatalystEvent\n"
    )
    violations = _find_forbidden_imports(bad_code, own_package="market_expectations")
    assert len(violations) == 2
    assert any("catalyst_registry.engine" in v for v in violations)
    assert any("open_data_lake.registry" in v for v in violations)
