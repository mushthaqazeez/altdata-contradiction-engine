"""Thin root DAG CLI orchestrator for the 4-pillar contradiction engine."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from doctor import render_doctor_report, run_doctor

PILLAR_MODULES: dict[str, str] = {
    "4": "open_data_lake",
    "1": "catalyst_registry",
    "2": "market_expectations",
    "3": "contradiction_engine",
}

DAG_ORDER: tuple[str, ...] = ("4", "1", "2", "3")


def run_pillar(pillar_key: str, smoke_test: bool, store_dir: Path | None = None, state_dir: Path | None = None) -> int:
    """Invoke a single pillar module as an isolated subprocess."""
    module_name = PILLAR_MODULES[pillar_key]
    cmd = [sys.executable, "-m", module_name]
    if smoke_test:
        cmd.append("--smoke-test")
    if store_dir is not None:
        cmd.extend(["--store-dir", str(store_dir)])
    if state_dir is not None and pillar_key != "4":
        cmd.extend(["--state-dir", str(state_dir)])
    elif state_dir is not None and pillar_key == "4":
        # Pillar 4 only writes to store_dir
        pass

    print(f"[orchestrator] Running Pillar {pillar_key} ({module_name})...")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print(f"[orchestrator] Pillar {pillar_key} ({module_name}) failed with exit code {result.returncode}", file=sys.stderr)
    return result.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the 4-Pillar Event-Driven Alt-Data & Market Contradiction Engine DAG.",
    )
    parser.add_argument(
        "--pillar",
        choices=["4", "1", "2", "3", "all"],
        default="all",
        help="Which pillar to run, or 'all' for the full 4 -> 1 -> 2 -> 3 DAG.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run with deterministic Smoke*/Seed* stub data across the pipeline.",
    )
    parser.add_argument(
        "--store-dir",
        type=Path,
        default=None,
        help="Optional override for 04_open_data_lake/store directory.",
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help="Optional override for workspace_state directory.",
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="Run read-only pre-flight health diagnostics and exit.",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Run pre-flight doctor checks before invoking any pillar subprocess.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat WARN findings as FAIL (exit code 1) in --doctor or --preflight.",
    )
    parser.add_argument(
        "--skip-hashes",
        action="store_true",
        help="Skip SHA-256 dataset hashing during doctor catalog audit.",
    )
    parser.add_argument(
        "--with-tests",
        action="store_true",
        help="Include pytest subprocess check inside --doctor / --preflight.",
    )
    parser.add_argument(
        "--with-network",
        action="store_true",
        help="Include live portal reachability pings inside --doctor / --preflight.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Print machine-readable DoctorReport JSON (with --doctor).",
    )
    args = parser.parse_args(argv)

    if args.doctor or args.preflight:
        report = run_doctor(
            store_dir=args.store_dir,
            state_dir=args.state_dir,
            skip_hashes=args.skip_hashes,
            strict=args.strict,
            with_tests=args.with_tests,
            with_network=args.with_network,
        )
        if args.doctor:
            if args.json_output:
                print(report.model_dump_json(indent=2))
            else:
                render_doctor_report(report)
            return report.exit_code

        render_doctor_report(report)
        if report.exit_code == 1:
            print("[orchestrator] Pre-flight check blocked pipeline execution.", file=sys.stderr)
            return 1

    smoke_tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    effective_store_dir = args.store_dir
    if args.smoke_test and args.pillar == "all" and effective_store_dir is None:
        smoke_tmp_dir = tempfile.TemporaryDirectory(prefix="alt_data_smoke_store_")
        effective_store_dir = Path(smoke_tmp_dir.name)

    try:
        targets = DAG_ORDER if args.pillar == "all" else (args.pillar,)
        for pillar_key in targets:
            rc = run_pillar(
                pillar_key,
                smoke_test=args.smoke_test,
                store_dir=effective_store_dir,
                state_dir=args.state_dir,
            )
            if rc != 0:
                return rc
    finally:
        if smoke_tmp_dir is not None:
            smoke_tmp_dir.cleanup()

    print("[orchestrator] Pipeline completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
