#!/usr/bin/env python3
"""V3 prefabricated crack: consolidation and injection, eight weights each. The coupling stays iterated fixed stress.

With --kappa, only the solver-axis kappa scan is run: the four Lkappa floors and Lstar, 10 tasks over the two scenarios.
The momentum equation is the same as L0 and Lloc. Only the stabilization floor of the pressure equation changes.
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
    parser.add_argument("--kappa", action="store_true", help="Run only the four Lkappa floors and Lstar")
    args = parser.parse_args()
    rows = run_tasks(
        build_tasks(kappa_weights() if args.kappa else None), force=args.force, dry_run=args.dry_run,
        max_runs=args.max_runs, timeout_s=args.timeout)
    return int(any(row.get("status") in {"failed", "timeout"} for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
