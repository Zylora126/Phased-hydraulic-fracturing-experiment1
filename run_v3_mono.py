#!/usr/bin/env python3
"""Fully coupled comparison for the V3 prefabricated crack. The mesh, time step, and opening are the same as V3 in the paper.

By default only the solver-axis constitutive law is run: one consolidation task and one injection task. The weight field is Lloc, only so that the momentum equation shared by
L0, Lloc, Lkappa, and Lstar is used. The fully coupled pressure block does not use a stabilization weight.
With --constitutive, the same-constitutive injection comparisons Lk(k=1e-2) and Lmatch(b=0) are also run.
Results are written to results/v3_mono/ and do not overwrite results/v3/.
--diagnose reruns only the first few consolidation steps, turns on the iteration log, and writes results/v3_mono_diag/.
--switch-diag freezes the permeability, the closure, or both, on the same first 5 consolidation steps,
and writes results/v3_mono_switch/.
--relax-diag under-relaxes the displacement used to update the permeability on the same first 5 consolidation steps,
and writes results/v3_mono_relax/. The relaxation factor is first taken as 0.5. The permeability formula and the tolerances are unchanged.
--split-diag freezes the opening or the principal direction on the same first 5 consolidation steps,
and writes results/v3_mono_split/.
--newton-diag assembles K(u) from the current displacement and runs Newton on the same first 5 consolidation steps,
and writes results/v3_mono_newton/. The original Picard fully coupled solve is left unchanged.
--newton-jac-diag keeps the original K in the residual and smooths the opening kink and the principal-direction kink in the Jacobian separately,
and writes results/v3_mono_newton_jac/.
--newton-homotopy-diag continues from the frozen K(u_n) to K(u). The residual and the Jacobian
use the same K, and the default step-length cap is removed. An unconverged step is not passed to the next time step.
Results are written to results/v3_mono_newton_homotopy/.
--dt-diag runs only the first consolidation step, with Delta t reduced to 0.5 s and to 0.1 s.
The tolerances and the iteration cap are unchanged. Results are written to results/v3_mono_dt/.
--relax-strong-diag runs only the first consolidation step, with the permeability-displacement relaxation factor set to 0.2 and to 0.1.
The tolerances and the iteration cap are unchanged. Results are written to results/v3_mono_relax_strong/.
--aitken-diag runs only the first consolidation step and updates the permeability-displacement relaxation factor by Aitken.
The tolerances and the iteration cap are unchanged. Results are written to results/v3_mono_aitken/.
--anderson-diag runs only the first consolidation step and updates the permeability displacement by Anderson mixing.
The tolerances and the iteration cap are unchanged. Results are written to results/v3_mono_anderson/.
--picard-homotopy-diag runs only the first consolidation step and continues from the frozen K(u_n) to the K given by the lagged displacement.
theta=1 recovers the original Picard iteration. An unconverged step is not kept. Results are written to results/v3_mono_picard_homotopy/.
--smooth-max-diag runs only the first consolidation step and replaces max(w, 0) in the residual by a square-root smooth opening.
The width is first taken as 1e-8 m. This changes the discrete equation, and the result is not a paper reference. Results are written to results/v3_mono_smooth_max/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from utils import Task, common_arguments, run_tasks


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / "v3_prefracture.json"
STUDY = "v3_mono"
DIAG_STUDY = "v3_mono_diag"
SWITCH_STUDY = "v3_mono_switch"
RELAX_STUDY = "v3_mono_relax"
SPLIT_STUDY = "v3_mono_split"
NEWTON_STUDY = "v3_mono_newton"
NEWTON_JAC_STUDY = "v3_mono_newton_jac"
NEWTON_JAC_FIX_STUDY = "v3_mono_newton_jac_fix"
NEWTON_HOMOTOPY_STUDY = "v3_mono_newton_homotopy"
DT_STUDY = "v3_mono_dt"
RELAX_STRONG_STUDY = "v3_mono_relax_strong"
AITKEN_STUDY = "v3_mono_aitken"
ANDERSON_STUDY = "v3_mono_anderson"
PICARD_HOMOTOPY_STUDY = "v3_mono_picard_homotopy"
SMOOTH_MAX_STUDY = "v3_mono_smooth_max"
SMOOTH_MAX_EPS = 1.0e-8
SOLVER_AXIS_WEIGHT = {"name": "Lloc", "k": None, "b": None}
DIAG_STEPS = 5
DIAG_LOG_EVERY = 1
RELAX_OMEGA = 0.5
DT_VALUES = (0.5, 0.1)
RELAX_STRONG_VALUES = (0.2, 0.1)


def solver_axis_tasks() -> list[Task]:
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    return [
        Task(
            STUDY,
            CONFIG,
            {
                "weight": SOLVER_AXIS_WEIGHT,
                "coupling": "monolithic",
                "scenario": "consolidation",
            },
            "consolidation-monolithic",
        ),
        Task(
            STUDY,
            CONFIG,
            {
                "weight": SOLVER_AXIS_WEIGHT,
                "coupling": "monolithic",
                "scenario": "injection",
                "time": raw["injection_time"],
            },
            "injection-monolithic",
        ),
    ]


def constitutive_tasks() -> list[Task]:
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    injection = {"scenario": "injection", "time": raw["injection_time"], "coupling": "monolithic"}
    return [
        Task(
            STUDY,
            CONFIG,
            {**injection, "weight": {"name": "Lk", "k": 1e-2, "b": None}},
            "injection-Lk-1e-2-monolithic",
        ),
        Task(
            STUDY,
            CONFIG,
            {**injection, "weight": {"name": "Lmatch", "k": None, "b": 0}},
            "injection-Lmatch-b0-monolithic",
        ),
    ]


def diagnose_tasks() -> list[Task]:
    """Consolidation diagnostic: the same discrete setting, with fewer steps and the fully coupled increment printed at every iteration."""
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    dt = float(raw["time"]["dt"])
    return [
        Task(
            DIAG_STUDY,
            CONFIG,
            {
                "weight": SOLVER_AXIS_WEIGHT,
                "coupling": "monolithic",
                "scenario": "consolidation",
                "time": {"dt": dt, "t_end": DIAG_STEPS * dt},
                "solver": {"log_every": DIAG_LOG_EVERY},
            },
            "consolidation-monolithic-diag",
        )
    ]


def switch_tasks() -> list[Task]:
    """Consolidation switch diagnostic: the same first 5 steps, with the permeability, the closure, or both frozen."""
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    dt = float(raw["time"]["dt"])
    base = {
        "weight": SOLVER_AXIS_WEIGHT,
        "coupling": "monolithic",
        "scenario": "consolidation",
        "time": {"dt": dt, "t_end": DIAG_STEPS * dt},
        "solver": {"log_every": DIAG_LOG_EVERY},
    }
    cases = (
        ("freeze-permeability", {"freeze_permeability": True, "freeze_closure": False}),
        ("freeze-closure", {"freeze_permeability": False, "freeze_closure": True}),
        ("freeze-both", {"freeze_permeability": True, "freeze_closure": True}),
    )
    tasks = []
    for label, flags in cases:
        override = dict(base)
        override["solver"] = {**base["solver"], **flags}
        tasks.append(Task(SWITCH_STUDY, CONFIG, override, f"consolidation-{label}"))
    return tasks


def relax_tasks() -> list[Task]:
    """Consolidation under-relaxation diagnostic: the same first 5 steps, relaxing only the displacement used to update the permeability."""
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    dt = float(raw["time"]["dt"])
    return [
        Task(
            RELAX_STUDY,
            CONFIG,
            {
                "weight": SOLVER_AXIS_WEIGHT,
                "coupling": "monolithic",
                "scenario": "consolidation",
                "time": {"dt": dt, "t_end": DIAG_STEPS * dt},
                "solver": {"log_every": DIAG_LOG_EVERY, "perm_relax": RELAX_OMEGA},
            },
            "consolidation-monolithic-relax",
        )
    ]


def split_tasks() -> list[Task]:
    """Consolidation split diagnostic: the same first 5 steps, with the opening or the principal direction frozen."""
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    dt = float(raw["time"]["dt"])
    base = {
        "weight": SOLVER_AXIS_WEIGHT,
        "coupling": "monolithic",
        "scenario": "consolidation",
        "time": {"dt": dt, "t_end": DIAG_STEPS * dt},
        "solver": {"log_every": DIAG_LOG_EVERY},
    }
    cases = (
        ("freeze-opening", {"freeze_opening": True, "freeze_normal": False}),
        ("freeze-normal", {"freeze_opening": False, "freeze_normal": True}),
    )
    tasks = []
    for label, flags in cases:
        override = dict(base)
        override["solver"] = {**base["solver"], **flags}
        tasks.append(Task(SPLIT_STUDY, CONFIG, override, f"consolidation-{label}"))
    return tasks


def smooth_max_tasks(eps: float = SMOOTH_MAX_EPS) -> list[Task]:
    """First consolidation step: the opening cutoff in the residual is replaced by the square-root smooth formula."""
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    dt = float(raw["time"]["dt"])
    return [
        Task(
            SMOOTH_MAX_STUDY,
            CONFIG,
            {
                "weight": SOLVER_AXIS_WEIGHT,
                "coupling": "monolithic",
                "scenario": "consolidation",
                "time": {"dt": dt, "t_end": dt},
                "solver": {
                    "log_every": DIAG_LOG_EVERY,
                    "smooth_max": True,
                    "smooth_max_eps": eps,
                },
            },
            f"consolidation-monolithic-smooth-max-{eps:.0e}",
        )
    ]


def picard_homotopy_tasks() -> list[Task]:
    """First consolidation step: Picard continues from the frozen permeability to K(u)."""
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    dt = float(raw["time"]["dt"])
    return [
        Task(
            PICARD_HOMOTOPY_STUDY,
            CONFIG,
            {
                "weight": SOLVER_AXIS_WEIGHT,
                "coupling": "monolithic",
                "scenario": "consolidation",
                "time": {"dt": dt, "t_end": dt},
                "solver": {"log_every": DIAG_LOG_EVERY, "picard_homotopy": True},
            },
            "consolidation-monolithic-picard-homotopy",
        )
    ]


def anderson_tasks() -> list[Task]:
    """First consolidation step: Anderson mixing updates the permeability displacement."""
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    dt = float(raw["time"]["dt"])
    return [
        Task(
            ANDERSON_STUDY,
            CONFIG,
            {
                "weight": SOLVER_AXIS_WEIGHT,
                "coupling": "monolithic",
                "scenario": "consolidation",
                "time": {"dt": dt, "t_end": dt},
                "solver": {"log_every": DIAG_LOG_EVERY, "perm_anderson": True},
            },
            "consolidation-monolithic-anderson",
        )
    ]


def aitken_tasks() -> list[Task]:
    """First consolidation step: Aitken updates the permeability-displacement relaxation factor."""
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    dt = float(raw["time"]["dt"])
    return [
        Task(
            AITKEN_STUDY,
            CONFIG,
            {
                "weight": SOLVER_AXIS_WEIGHT,
                "coupling": "monolithic",
                "scenario": "consolidation",
                "time": {"dt": dt, "t_end": dt},
                "solver": {"log_every": DIAG_LOG_EVERY, "perm_aitken": True},
            },
            "consolidation-monolithic-aitken",
        )
    ]


def relax_strong_tasks() -> list[Task]:
    """First consolidation step: permeability-displacement under-relaxation stronger than 0.5."""
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    dt = float(raw["time"]["dt"])
    tasks = []
    for omega in RELAX_STRONG_VALUES:
        tasks.append(
            Task(
                RELAX_STRONG_STUDY,
                CONFIG,
                {
                    "weight": SOLVER_AXIS_WEIGHT,
                    "coupling": "monolithic",
                    "scenario": "consolidation",
                    "time": {"dt": dt, "t_end": dt},
                    "solver": {"log_every": DIAG_LOG_EVERY, "perm_relax": omega},
                },
                f"consolidation-monolithic-relax-{omega:g}",
            )
        )
    return tasks


def dt_tasks() -> list[Task]:
    """First consolidation step: only the time step is reduced, to see whether a large single-step change causes the iteration cap to be reached."""
    tasks = []
    for dt in DT_VALUES:
        tasks.append(
            Task(
                DT_STUDY,
                CONFIG,
                {
                    "weight": SOLVER_AXIS_WEIGHT,
                    "coupling": "monolithic",
                    "scenario": "consolidation",
                    "time": {"dt": dt, "t_end": dt},
                    "solver": {"log_every": DIAG_LOG_EVERY},
                },
                f"consolidation-monolithic-dt-{dt:g}",
            )
        )
    return tasks


def newton_homotopy_tasks() -> list[Task]:
    """Consolidation Newton continuation: the same first 5 steps, continuing from the frozen permeability to K(u)."""
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    dt = float(raw["time"]["dt"])
    return [
        Task(
            NEWTON_HOMOTOPY_STUDY,
            CONFIG,
            {
                "weight": SOLVER_AXIS_WEIGHT,
                "coupling": "monolithic",
                "scenario": "consolidation",
                "time": {"dt": dt, "t_end": DIAG_STEPS * dt},
                "solver": {
                    "log_every": DIAG_LOG_EVERY,
                    "newton_k": True,
                    "newton_homotopy": True,
                },
            },
            "consolidation-monolithic-newton-homotopy-block",
        )
    ]


def newton_tasks() -> list[Task]:
    """Consolidation Newton diagnostic: the same first 5 steps, with the permeability taken from the current displacement."""
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    dt = float(raw["time"]["dt"])
    return [
        Task(
            NEWTON_STUDY,
            CONFIG,
            {
                "weight": SOLVER_AXIS_WEIGHT,
                "coupling": "monolithic",
                "scenario": "consolidation",
                "time": {"dt": dt, "t_end": DIAG_STEPS * dt},
                "solver": {"log_every": DIAG_LOG_EVERY, "newton_k": True},
            },
            "consolidation-monolithic-newton",
        )
    ]


def newton_jac_tasks() -> list[Task]:
    """Consolidation Newton: the residual is unchanged, and only the opening or the principal direction in the Jacobian is smoothed separately."""
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    dt = float(raw["time"]["dt"])
    base = {
        "weight": SOLVER_AXIS_WEIGHT,
        "coupling": "monolithic",
        "scenario": "consolidation",
        "time": {"dt": dt, "t_end": DIAG_STEPS * dt},
        "solver": {"log_every": DIAG_LOG_EVERY, "newton_k": True},
    }
    cases = (
        ("jac-opening", {"newton_jac_opening": True, "newton_jac_normal": False}),
        ("jac-normal", {"newton_jac_opening": False, "newton_jac_normal": True}),
        ("jac-both", {"newton_jac_opening": True, "newton_jac_normal": True}),
    )
    tasks = []
    for label, flags in cases:
        override = dict(base)
        override["solver"] = {**base["solver"], **flags}
        tasks.append(Task(NEWTON_JAC_STUDY, CONFIG, override, f"consolidation-{label}"))
    return tasks


def newton_jac_fix_tasks() -> list[Task]:
    """After the principal-direction Jacobian uses a defined regularized formula, rerun the principal-direction case and the combined case."""
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    dt = float(raw["time"]["dt"])
    base = {
        "weight": SOLVER_AXIS_WEIGHT,
        "coupling": "monolithic",
        "scenario": "consolidation",
        "time": {"dt": dt, "t_end": DIAG_STEPS * dt},
        "solver": {"log_every": DIAG_LOG_EVERY, "newton_k": True},
    }
    cases = (
        ("jac-normal", {"newton_jac_opening": False, "newton_jac_normal": True}),
        ("jac-both", {"newton_jac_opening": True, "newton_jac_normal": True}),
    )
    tasks = []
    for label, flags in cases:
        override = dict(base)
        override["solver"] = {**base["solver"], **flags}
        tasks.append(Task(NEWTON_JAC_FIX_STUDY, CONFIG, override, f"consolidation-{label}"))
    return tasks


def build_tasks(constitutive: bool = False) -> list[Task]:
    tasks = solver_axis_tasks()
    if constitutive:
        tasks.extend(constitutive_tasks())
    return tasks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    parser.add_argument(
        "--constitutive",
        action="store_true",
        help="Besides the two solver-axis tasks, also run injection Lk(k=1e-2) and Lmatch(b=0)",
    )
    parser.add_argument(
        "--constitutive-only",
        action="store_true",
        help="Run only the same-constitutive injection comparisons Lk(k=1e-2) and Lmatch(b=0)",
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Run only the first 5 consolidation steps, and print the fully coupled relative increments of pressure and displacement",
    )
    parser.add_argument(
        "--switch-diag",
        action="store_true",
        help="Freeze-switch diagnostic of permeability and closure on the first 5 consolidation steps",
    )
    parser.add_argument(
        "--relax-diag",
        action="store_true",
        help="First 5 consolidation steps: under-relax the displacement used to update the permeability, with factor 0.5",
    )
    parser.add_argument(
        "--split-diag",
        action="store_true",
        help="First 5 consolidation steps: freeze the opening or the principal direction in the permeability",
    )
    parser.add_argument(
        "--newton-diag",
        action="store_true",
        help="First 5 consolidation steps: take the permeability from the current displacement and solve by Newton",
    )
    parser.add_argument(
        "--newton-jac-diag",
        action="store_true",
        help="First 5 consolidation steps: keep the residual unchanged and smooth only the Newton Jacobian",
    )
    parser.add_argument(
        "--newton-jac-normal-diag",
        action="store_true",
        help="First 5 consolidation steps: rerun the Jacobian diagnostic with the regularized principal direction",
    )
    parser.add_argument(
        "--newton-homotopy-diag",
        action="store_true",
        help="First 5 consolidation steps: continue from the frozen K to K(u), and stop if a step does not converge",
    )
    parser.add_argument(
        "--dt-diag",
        action="store_true",
        help="First consolidation step: reduce the time step to 0.5 s and to 0.1 s",
    )
    parser.add_argument(
        "--relax-strong-diag",
        action="store_true",
        help="First consolidation step: set the permeability-displacement relaxation factor to 0.2 and to 0.1",
    )
    parser.add_argument(
        "--aitken-diag",
        action="store_true",
        help="First consolidation step: update the permeability-displacement relaxation factor by Aitken",
    )
    parser.add_argument(
        "--anderson-diag",
        action="store_true",
        help="First consolidation step: update the permeability displacement by Anderson mixing",
    )
    parser.add_argument(
        "--picard-homotopy-diag",
        action="store_true",
        help="First consolidation step: Picard continues from the frozen K to K(u)",
    )
    parser.add_argument(
        "--smooth-max-diag",
        action="store_true",
        help="First consolidation step: replace max(w, 0) by a square-root smooth opening",
    )
    parser.add_argument(
        "--smooth-max-eps",
        type=float,
        default=SMOOTH_MAX_EPS,
        help="Width of the square-root smooth opening, in m. Default 1e-8",
    )
    args = parser.parse_args()
    if args.smooth_max_diag:
        tasks = smooth_max_tasks(args.smooth_max_eps)
    elif args.picard_homotopy_diag:
        tasks = picard_homotopy_tasks()
    elif args.anderson_diag:
        tasks = anderson_tasks()
    elif args.aitken_diag:
        tasks = aitken_tasks()
    elif args.relax_strong_diag:
        tasks = relax_strong_tasks()
    elif args.dt_diag:
        tasks = dt_tasks()
    elif args.newton_homotopy_diag:
        tasks = newton_homotopy_tasks()
    elif args.newton_jac_normal_diag:
        tasks = newton_jac_fix_tasks()
    elif args.newton_jac_diag:
        tasks = newton_jac_tasks()
    elif args.newton_diag:
        tasks = newton_tasks()
    elif args.split_diag:
        tasks = split_tasks()
    elif args.relax_diag:
        tasks = relax_tasks()
    elif args.switch_diag:
        tasks = switch_tasks()
    elif args.diagnose:
        tasks = diagnose_tasks()
    elif args.constitutive_only:
        tasks = constitutive_tasks()
    else:
        tasks = build_tasks(constitutive=args.constitutive)
    rows = run_tasks(
        tasks, force=args.force, dry_run=args.dry_run,
        max_runs=args.max_runs, timeout_s=args.timeout)
    return int(any(row.get("status") in {"failed", "timeout"} for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
