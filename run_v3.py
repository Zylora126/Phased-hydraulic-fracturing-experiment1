#!/usr/bin/env python3
"""V3 预制缝：固结和注水各跑八个权重。耦合保持迭代的固定应力。

加 --kappa 时只跑求解轴的 κ 扫描：Lkappa 四档和 Lstar，两个场景共 10 个任务。
动量方程与 L0、Lloc 相同，只改压力方程的稳定下限。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from solver.config import LKAPPA_VALUES
from utils import Task, common_arguments, paper_weights, run_tasks


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / "v3_prefracture.json"


def kappa_weights() -> list[tuple[str, dict]]:
    items = [
        (f"Lkappa-{kappa:.0e}".replace("e-0", "e-"), {"name": "Lkappa", "k": None, "b": None, "kappa": kappa})
        for kappa in LKAPPA_VALUES
    ]
    items.append(("Lstar", {"name": "Lstar", "k": None, "b": None}))
    return items


def build_tasks(weights: list[tuple[str, dict]] | None = None) -> list[Task]:
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    scenarios = (
        ("consolidation", {}),
        ("injection", {"scenario": "injection", "time": raw["injection_time"]}),
    )
    tasks = []
    for scenario, extra in scenarios:
        for label, weight in (paper_weights() if weights is None else weights):
            tasks.append(Task(
                "v3",
                CONFIG,
                {
                    "weight": weight,
                    "coupling": "fixed_stress",
                    "scenario": scenario,
                    **extra,
                },
                f"{scenario}-{label}",
            ))
    return tasks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    parser.add_argument("--kappa", action="store_true", help="只跑 Lkappa 四档和 Lstar")
    args = parser.parse_args()
    rows = run_tasks(
        build_tasks(kappa_weights() if args.kappa else None), force=args.force, dry_run=args.dry_run,
        max_runs=args.max_runs, timeout_s=args.timeout)
    return int(any(row.get("status") in {"failed", "timeout"} for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
