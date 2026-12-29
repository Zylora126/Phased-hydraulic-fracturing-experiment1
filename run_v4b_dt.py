#!/usr/bin/env python3
"""V4b with the time step halved. Only the step size changes. The material and mesh match the injected stationary crack of the paper.

The initial fine steps still cover t=0.1 s: first_dt=0.005 and first_steps=20.
After that dt=0.05, the end time is still t=0.5 s, and there are 28 steps.
By default the run uses kappa=1e-1 and L*. --with-lloc also adds Lloc.
Results go to results/v4b_dt/ and do not overwrite results/v4b/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from utils import Task, common_arguments, run_tasks


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / "v4b_sneddon_injection.json"
STUDY = "v4b_dt"
HALVED_TIME = {
    "first_dt": 0.005,
    "first_steps": 20,
    "dt": 0.05,
    "t_end": 0.5,
}


def dt_weights(with_lloc: bool = False) -> list[tuple[str, dict]]:
    items = [
        ("Lkappa-1e-1", {"name": "Lkappa", "k": None, "b": None, "kappa": 1e-1}),
        ("Lstar", {"name": "Lstar", "k": None, "b": None}),
    ]
    if with_lloc:
        items.append(("Lloc", {"name": "Lloc", "k": None, "b": None}))
    return items


def build_tasks(with_lloc: bool = False) -> list[Task]:
    return [
        Task(
            STUDY,
            CONFIG,
            {"weight": weight, "coupling": "fixed_stress", "time": HALVED_TIME},
            label,
        )
        for label, weight in dt_weights(with_lloc)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    parser.add_argument(
        "--with-lloc",
        action="store_true",
        help="Besides kappa=1e-1 and L*, also run the capped Lloc case",
    )
    args = parser.parse_args()
    rows = run_tasks(
        build_tasks(args.with_lloc), force=args.force, dry_run=args.dry_run,
        max_runs=args.max_runs, timeout_s=args.timeout)
    return int(any(row.get("status") in {"failed", "timeout"} for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
