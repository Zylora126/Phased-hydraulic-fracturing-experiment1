#!/usr/bin/env python3
"""Fully coupled reference for the V4b injected stationary crack. The mesh, the 14 steps, and the aperture settings match the paper.

The fully coupled pressure block does not use a stabilization weight. The weight field is Lloc only so that the solve uses the momentum equation shared by L0, Lloc, Lkappa, and Lstar. Results go to results/v4b_mono/ and do not overwrite results/v4b/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from utils import Task, common_arguments, run_tasks


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / "v4b_sneddon_injection.json"
STUDY = "v4b_mono"
SOLVER_AXIS_WEIGHT = {"name": "Lloc", "k": None, "b": None}


def build_tasks() -> list[Task]:
    return [
        Task(
            STUDY,
            CONFIG,
            {"weight": SOLVER_AXIS_WEIGHT, "coupling": "monolithic"},
            "monolithic",
        )
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    args = parser.parse_args()
    rows = run_tasks(
        build_tasks(), force=args.force, dry_run=args.dry_run,
        max_runs=args.max_runs, timeout_s=args.timeout)
    return int(any(row.get("status") in {"failed", "timeout"} for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
