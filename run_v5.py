#!/usr/bin/env python3
"""V5 toughness-dominated KGD. The weight list is decided by the V4b results. The default is the screen only.

A V4b weight passes if every step converges within the iteration cap and the opening-shape error of the aperture profile does not exceed APERTURE_GATE.
L0 and Lloc are judged by the same rule and are not kept separately.

Screen: each passing weight is run to SCREEN_T_END (before breakdown), and the residual is printed every 10 iterations.
Growth: with --propagate, each passing weight is run to PROPAGATION_T_END, past breakdown at about 0.8 s.
With --full, t_end is not overridden, and the configuration runs to 10 s in 109 steps.
The mesh is band-refined (about 31,000 elements), with K_m=1e-18 m^2.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from utils import RESULTS, Task, common_arguments, read_summary, run_tasks


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / "v5_kgd.json"

SCREEN_T_END = 0.5
SCREEN_LOG_EVERY = 10
PROPAGATION_T_END = 2.0
APERTURE_GATE = 0.1


def v4b_passing_weights() -> list[tuple[str, dict]]:
    """Read completed tasks under results/v4b and return the passing weights in label order."""
    passed = []
    for row in read_summary():
        if row.get("study") != "v4b" or row.get("status") != "completed":
            continue
        out = Path(row["output_dir"])
        metrics_file, config_file = out / "metrics.json", out / "effective_config.json"
        if not metrics_file.exists() or not config_file.exists():
            continue
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        shape = metrics.get("opening_shape_l2")
        if int(metrics.get("capped_steps", 1)) != 0 or shape is None or not float(shape) <= APERTURE_GATE:
            continue
        weight = json.loads(config_file.read_text(encoding="utf-8"))["weight"]
        label = out.name.rsplit("-", 1)[0]
        passed.append((label, weight))
    return sorted(passed, key=lambda item: item[0])


def build_tasks(weights: list[tuple[str, dict]] | None = None) -> list[Task]:
    """Run each passing weight up to breakdown. This is the default task of python3 run_v5.py."""
    weights = v4b_passing_weights() if weights is None else weights
    return [
        _task(
            f"screen-{label}",
            weight,
            {
                "time": {"t_end": SCREEN_T_END},
                "solver": {"log_every": SCREEN_LOG_EVERY},
            },
        )
        for label, weight in weights
    ]


def build_propagation_tasks(weights: list[tuple[str, dict]] | None = None) -> list[Task]:
    """Run each passing weight past breakdown, out to PROPAGATION_T_END."""
    weights = v4b_passing_weights() if weights is None else weights
    return [
        _task(
            f"propagate-{label}",
            weight,
            {
                "time": {"t_end": PROPAGATION_T_END},
                "solver": {"log_every": SCREEN_LOG_EVERY},
            },
        )
        for label, weight in weights
    ]


def build_full_tasks(weights: list[tuple[str, dict]] | None = None) -> list[Task]:
    """Run each passing weight to the configured 10 s. The first 10 steps use 0.01 s, then 0.1 s, 109 steps in all."""
    weights = v4b_passing_weights() if weights is None else weights
    return [
        _task(f"full-{label}", weight, {"solver": {"log_every": SCREEN_LOG_EVERY}})
        for label, weight in weights
    ]


def _task(label: str, weight: dict, schedule: dict) -> Task:
    overrides = {
        "weight": weight,
        "coupling": "fixed_stress",
    }
    overrides.update(schedule)
    return Task("v5", CONFIG, overrides, label)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    horizon = parser.add_mutually_exclusive_group()
    horizon.add_argument(
        "--propagate",
        action="store_true",
        help=f"Run V4b-passing weights to t={PROPAGATION_T_END:g} s; the default stops before breakdown",
    )
    horizon.add_argument(
        "--full",
        action="store_true",
        help="Run V4b-passing weights to the configured t=10 s, 109 steps",
    )
    args = parser.parse_args()
    if args.full:
        tasks = build_full_tasks()
    elif args.propagate:
        tasks = build_propagation_tasks()
    else:
        tasks = build_tasks()
    if not tasks:
        print(f"No passing weight in {RESULTS / 'v4b'}. Run python3 run_v4b.py first.")
        return 1
    print("V4b-passing weights:", ", ".join(task.label for task in tasks))
    rows = run_tasks(
        tasks, force=args.force, dry_run=args.dry_run,
        max_runs=args.max_runs, timeout_s=args.timeout)
    return int(any(row.get("status") in {"failed", "timeout"} for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
