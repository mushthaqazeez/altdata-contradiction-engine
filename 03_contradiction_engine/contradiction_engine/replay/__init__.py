"""Point-in-Time historical replay and threshold calibration subpackage."""

from contradiction_engine.replay.case_compiler import (
    compile_case_from_raw_csvs,
    seed_calibrated_replay_cases,
)
from contradiction_engine.replay.models import (
    CalibrationReport,
    DatedCatalystSnapshot,
    DatedExpectationSnapshot,
    ForwardOutcome,
    ParameterSensitivityRow,
    ReplayCaseSpec,
    ReplayEvalPoint,
)
from contradiction_engine.replay.pit_loader import PointInTimeCaseStore
from contradiction_engine.replay.report import (
    export_markdown_report,
    render_calibration_tables,
)
from contradiction_engine.replay.runner import ReplayRunner, grade_eval_point

__all__ = [
    "CalibrationReport",
    "DatedCatalystSnapshot",
    "DatedExpectationSnapshot",
    "ForwardOutcome",
    "ParameterSensitivityRow",
    "PointInTimeCaseStore",
    "ReplayCaseSpec",
    "ReplayEvalPoint",
    "ReplayRunner",
    "compile_case_from_raw_csvs",
    "export_markdown_report",
    "grade_eval_point",
    "render_calibration_tables",
    "seed_calibrated_replay_cases",
]
