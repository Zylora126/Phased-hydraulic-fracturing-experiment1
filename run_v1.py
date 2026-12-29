#!/usr/bin/env python3
"""V1 crack-free consolidation: three (u, p) solves, with the weight fixed at L0."""
from __future__ import annotations

import argparse
from pathlib import Path

from utils import Task, common_arguments, run_tasks


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / "v1_consolidation.json"
COUPLINGS = ("one_pass", "fixed_stress", "monolithic")


def build_tasks() -> list[Task]:
    tasks = []
    for coupling in COUPLINGS:
        tasks.append(Task(
            "v1",
            CONFIG,
            {
                "weight": {"name": "L0", "k": None, "b": None},
                "coupling": coupling,
            },
            coupling,
        ))
    return tasks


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
