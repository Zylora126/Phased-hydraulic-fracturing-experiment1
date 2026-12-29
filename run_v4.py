#!/usr/bin/env python3
"""V4 Sneddon aperture: eight weights, ell/h = 4, 2, and 1, mesh h=0.1 m and then refined to 0.05 m.

The pressure is a prescribed field, and each task solves the mechanics once. The one-sided displacement is compared with u+, and the opening with 2u+.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from utils import Task, common_arguments, paper_weights, run_tasks


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / "v4_sneddon.json"

# Coarse mesh first. --max-runs 24 stops before the refinement.
MESHES = (
    ("h0.1", 0.1),
    ("h0.05", 0.05),
)
ELL_OVER_H = (4.0, 2.0, 1.0)


def build_tasks() -> list[Task]:
    length, height = 90.0, 60.0
    tasks = []
    for mesh_label, h in MESHES:
        nx = int(round(length / h))
        ny = int(round(height / h))
        for ratio in ELL_OVER_H:
            for label, weight in paper_weights():
                tasks.append(Task(
                    "v4",
                    CONFIG,
                    {
                        "weight": weight,
                        "coupling": "fixed_stress",
                        "mesh": {"nx": nx, "ny": ny},
                        "crack": {"ell": ratio * h},
                    },
                    f"{mesh_label}-ell{ratio:g}h-{label}",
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
