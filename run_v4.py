#!/usr/bin/env python3
"""V4 Sneddon 缝宽：八个权重，ℓ/h 取 4、2、1，网格先 h=0.1 m 再加密到 0.05 m。

压力是给定场，每个任务只解一次力学。单侧位移对 u+，开度对 2u+。
"""
from __future__ import annotations

import argparse
from pathlib import Path

from utils import Task, common_arguments, paper_weights, run_tasks


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / "v4_sneddon.json"

# 先粗网格。--max-runs 24 会停在加密之前。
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
