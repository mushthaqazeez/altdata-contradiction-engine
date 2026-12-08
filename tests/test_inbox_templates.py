"""Tests for Pillar 4 manual inbox CSV templates, READMEs, and iter_inbox_files template-skip guard."""

from __future__ import annotations

from pathlib import Path

from contracts import DATA_LAKE_INBOX_DIR
from open_data_lake.updaters.base import iter_inbox_files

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


def test_all_inbox_subfolders_have_header_only_template_and_readme() -> None:
    """Every manual-drop subfolder must contain README.md and a 1-line header-only _TEMPLATE CSV."""
    assert (DATA_LAKE_INBOX_DIR / "README.md").is_file()

    for folder in INBOX_SUBFOLDERS:
        subdir = DATA_LAKE_INBOX_DIR / folder
        assert subdir.is_dir(), f"Missing inbox subfolder: {subdir}"
        assert (subdir / "README.md").is_file(), f"Missing README.md in {subdir}"

        template_path = subdir / f"_TEMPLATE_{folder}.csv"
        assert template_path.is_file(), f"Missing template CSV: {template_path}"

        non_empty_lines = [
            line for line in template_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        assert len(non_empty_lines) == 1, (
            f"Template {template_path} must be header-only (1 non-empty line), found {len(non_empty_lines)}"
        )


def test_iter_inbox_files_skips_templates_readmes_and_dotfiles(tmp_path: Path) -> None:
    """iter_inbox_files returns [] on live template folders and selects only dated drops in tmp_path."""
    for folder in INBOX_SUBFOLDERS:
        subdir = DATA_LAKE_INBOX_DIR / folder
        assert iter_inbox_files(subdir) == []
        assert iter_inbox_files(subdir, (".csv", ".json", ".html")) == []

    (tmp_path / "_TEMPLATE_demo.csv").write_text("col_a,col_b\n", encoding="utf-8")
    (tmp_path / "_draft_ignore.json").write_text("{}", encoding="utf-8")
    (tmp_path / ".gitkeep").write_text("", encoding="utf-8")
    (tmp_path / ".hidden.csv").write_text("col_a,col_b\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# readme\n", encoding="utf-8")

    drop_csv = tmp_path / "2026-11-26_customs_boe.csv"
    drop_json = tmp_path / "2026-11-26_customs_boe.json"
    drop_csv.write_text("col_a,col_b\n1,2\n", encoding="utf-8")
    drop_json.write_text("[]", encoding="utf-8")

    found = iter_inbox_files(tmp_path)
    assert found == sorted([drop_csv, drop_json])
