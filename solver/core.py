"""One (u, p, v) solve.

dolfinx is imported inside the case functions, so configuration tests and --dry-run do not depend on FEniCSx.
Inside a time step, displacement and pressure are iterated to convergence at a frozen phase field, and then the phase field is updated once.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def solve(cfg: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    """Return the scalars written to metrics.json. dolfinx is imported inside each case function."""
    case = cfg.get("case")
    if case == "v1":
        from .consolidation import solve_v1

        return solve_v1(cfg, output_dir)
    if case == "v2":
        from .mandel_solver import solve_v2

        return solve_v2(cfg, output_dir)
    if case == "v3":
        from .prefracture import solve_v3

        return solve_v3(cfg, output_dir)
    if case == "v4":
        from .sneddon import solve_v4

        return solve_v4(cfg, output_dir)
    if case == "v5":
        from .kgd import solve_v5

        return solve_v5(cfg, output_dir)
    raise NotImplementedError(
        "Implemented cases are V1 consolidation, V2 Mandel, V3 prefabricated crack, V4 Sneddon, and V5 KGD."
    )
