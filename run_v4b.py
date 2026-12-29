#!/usr/bin/env python3
"""V4b injected Sneddon crack: the same calculation gives both the iteration count and the aperture error.

The geometry, material, injection, and band mesh match V5. G_c is set large, the crack does not grow, and the run stops before breakdown.
Solver axis: L0, Lloc, the four Lkappa floors, and Lstar. The momentum equation is the same, the openings should agree, and only the iteration counts are compared.
Constitutive axis: Lk with k=1e-2 and 1e-3. Residual stiffness changes the opening.
Lmatch has zero crack-face load when alpha_m=0. V4 already records that result, so it is not run here.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from solver.config import LKAPPA_VALUES
from utils import Task, common_arguments, run_tasks


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / "v4b_sneddon_injection.json"


def v4b_weights() -> list[tuple[str, dict]]:
    items = [
        ("L0", {"name": "L0", "k": None, "b": None}),
        ("Lloc", {"name": "Lloc", "k": None, "b": None}),
    ]
    items += [
        (f"Lkappa-{kappa:.0e}".replace("e-0", "e-"), {"name": "Lkappa", "k": None, "b": None, "kappa": kappa})
        for kappa in LKAPPA_VALUES
    ]
    items.append(("Lstar", {"name": "Lstar", "k": None, "b": None}))
    items += [
        ("Lk-1e-2", {"name": "Lk", "k": 1e-2, "b": None}),
        ("Lk-1e-3", {"name": "Lk", "k": 1e-3, "b": None}),
    ]
    return items


def build_tasks() -> list[Task]:
    return [
        Task("v4b", CONFIG, {"weight": weight, "coupling": "fixed_stress"}, label)
        for label, weight in v4b_weights()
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
