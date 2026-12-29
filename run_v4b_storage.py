#!/usr/bin/env python3
"""Storage injection on a stationary crack: alpha_m=1, phi_m=0.3, c_f=1e-9.

The geometry, mesh, and 14 steps match V4b. E, nu, permeability, and viscosity also match V4b.
The permeability normal is fixed to e_y, and the stiffness floor is 3e-3. The no-storage V4b run still uses the principal-strain normal and 1e-4.
The fixed-stress scan is L0, Lloc, the four Lkappa floors, and Lstar. When alpha_m=1, L0 is no longer zero.
With --mono, one fully coupled reference is also run. Results go to results/v4b_storage/
and results/v4b_storage_mono/, and they do not overwrite results/v4b/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from solver.config import LKAPPA_VALUES
from utils import Task, common_arguments, run_tasks


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / "v4b_storage.json"
STUDY = "v4b_storage"
MONO_STUDY = "v4b_storage_mono"
SOLVER_AXIS_WEIGHT = {"name": "Lloc", "k": None, "b": None}


def storage_weights() -> list[tuple[str, dict]]:
    items = [
        ("L0", {"name": "L0", "k": None, "b": None}),
        ("Lloc", {"name": "Lloc", "k": None, "b": None}),
    ]
    items += [
        (f"Lkappa-{kappa:.0e}".replace("e-0", "e-"), {"name": "Lkappa", "k": None, "b": None, "kappa": kappa})
        for kappa in LKAPPA_VALUES
    ]
    items.append(("Lstar", {"name": "Lstar", "k": None, "b": None}))
    return items


def build_tasks() -> list[Task]:
    return [
        Task(STUDY, CONFIG, {"weight": weight, "coupling": "fixed_stress"}, label)
        for label, weight in storage_weights()
    ]


def build_mono_tasks() -> list[Task]:
    return [
        Task(
            MONO_STUDY,
            CONFIG,
            {"weight": SOLVER_AXIS_WEIGHT, "coupling": "monolithic"},
            "monolithic",
        )
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    parser.add_argument(
        "--mono",
        action="store_true",
        help="Besides the fixed-stress scan, also run one storage fully coupled reference",
    )
    parser.add_argument(
        "--mono-only",
        action="store_true",
        help="Run only the storage fully coupled reference",
    )
    args = parser.parse_args()
    if args.mono_only:
        tasks = build_mono_tasks()
    else:
        tasks = build_tasks()
        if args.mono:
            tasks.extend(build_mono_tasks())
    rows = run_tasks(
        tasks, force=args.force, dry_run=args.dry_run,
        max_runs=args.max_runs, timeout_s=args.timeout)
    return int(any(row.get("status") in {"failed", "timeout"} for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
