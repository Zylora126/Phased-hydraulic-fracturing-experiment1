"""V4: stationary Sneddon crack of You-Yoshioka 2023 Section 4.3.

Figure 7 is a 90 m x 60 m plate, with rollers on all four edges and a centered horizontal crack of length 2.2 m. The pressure is a prescribed field, not a fluid-solid coupled solution: when localized, it equals 1e5 Pa only on the crack-core nodes with v=0.
Each weight therefore solves the momentum equation once, and n_iter in steps.csv is recorded as 1.
L0, Lloc, Lkappa, and Lstar have the same (g_star, alpha_star), so the openings should agree. Differences appear only for Lk and Lmatch.

The phase field stays on the initial crack and is not updated. When alpha_m=0, the micromechanical alpha is still 1 on an open crack.
Lmatch uses alpha_m beta, and the crack-face load becomes 0. This is the constitutive law of that weight, not a solve failure.
The effective half-length uses equation (68), and c_n is the value 1/2 of this model with n=2. Their figures use AT1.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from mesh.factories import build_mesh, element_size
from solver.prefracture import (
    _broken_cell_count,
    _constitutive,
    _initialize_phase,
    _l2,
    _require_converged,
    _stabilization_floor,
    _write_csv,
)
from solver.weights import (
    constant_weight,
    crack_density_constant,
    drained_moduli,
    relative_l2,
    sneddon_half_opening,
    effective_half_length,
)


def solve_v4(cfg: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    from dolfinx import fem
    from dolfinx.fem.petsc import LinearProblem
    import ufl

    data = _problem_data(cfg)
    if data["n_power"] != 2:
        raise ValueError("V4 uses n=2 for the phase field, as the other cases do, and is not changed to the AT1 used in the Section 4.3 figures.")
    msh = build_mesh(cfg)
    scalar = fem.functionspace(msh, ("Lagrange", 1))
    vector = fem.functionspace(msh, ("Lagrange", 1, (msh.geometry.dim,)))
    u = fem.Function(vector, name="displacement")
    p = fem.Function(scalar, name="pressure")
    v = fem.Function(scalar, name="phase")
    _initialize_phase(v, data)
    _assign_pressure(p, v, data)
    broken, cells = _broken_cell_count(msh, v)
    if msh.comm.rank == 0:
        print(
            f"[V4] crack-core cells {broken}/{cells}, pressure field {data['pressure_field']}, "
            f"a_eff={data['a_eff']:.6g} m, ell/h={data['ell'] / data['h_e']:.4g}",
            flush=True,
        )
    if data["pressure_field"] == "localized" and broken == 0:
        raise RuntimeError("A localized pressure needs at least one layer of crack-core cells whose nodes are all 0.")

    displacement_bc = _rollers(msh, data, vector)
    u_lag = fem.Function(vector)
    g_star, alpha_star, _weight = _constitutive(v, u_lag, data)
    trial_u, test_u = ufl.TrialFunction(vector), ufl.TestFunction(vector)
    strain_trial = ufl.sym(ufl.grad(trial_u))
    lam, mu = data["moduli"]["lambda"], data["moduli"]["mu"]
    elastic = lam * ufl.tr(strain_trial) * ufl.Identity(2) + 2.0 * mu * strain_trial
    momentum = ufl.inner(g_star * elastic, ufl.sym(ufl.grad(test_u))) * ufl.dx
    # When alpha_m=0, the Lmatch load coefficient is the Python value 0, and multiplying dx directly would drop the integration domain.
    if data["weight"] == "Lmatch" and data["alpha"] == 0.0:
        from dolfinx import default_scalar_type

        rhs = fem.Constant(msh, default_scalar_type(0.0)) * ufl.div(test_u) * ufl.dx
    else:
        rhs = alpha_star * p * ufl.div(test_u) * ufl.dx
    mechanics = LinearProblem(
        momentum, rhs, u=u, bcs=displacement_bc,
        petsc_options_prefix="v4_mech_", petsc_options=_mechanics_options(),
    )
    mechanics.solve()
    _require_converged(mechanics, "V4 mechanics")

    profile = _aperture_profile(u, data)
    u_error = relative_l2(profile["u_plus"], profile["u_plus_exact"])
    opening_error = relative_l2(profile["opening"], profile["opening_exact"])
    pressure_l2 = _l2(msh.comm, p * p * ufl.dx)
    row = {
        "step": 0,
        "time": 0.0,
        "n_iter": 1,
        "pressure_l2": pressure_l2,
        "aperture_u_plus_l2": u_error,
        "aperture_opening_l2": opening_error,
    }
    if msh.comm.rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        _write_csv(output_dir / "steps.csv", list(row), [row])
        _write_csv(
            output_dir / "aperture.csv",
            ["x", "u_plus", "u_plus_exact", "opening", "opening_exact"],
            [
                {
                    "x": float(x_value),
                    "u_plus": float(u_plus),
                    "u_plus_exact": float(u_exact),
                    "opening": float(opening),
                    "opening_exact": float(opening_exact),
                }
                for x_value, u_plus, u_exact, opening, opening_exact in zip(
                    profile["x"], profile["u_plus"], profile["u_plus_exact"],
                    profile["opening"], profile["opening_exact"],
                )
            ],
        )
        print(
            f"[V4] one-sided relative error {u_error:.3e}, opening relative error {opening_error:.3e}",
            flush=True,
        )
    _write_fields(msh, u, p, v, output_dir)
    return {
        "n_iter": 1,
        "pressure_l2": pressure_l2,
        "aperture_u_plus_l2": u_error,
        "aperture_opening_l2": opening_error,
        "a0": data["a0"],
        "a_eff": data["a_eff"],
        "ell_over_h": data["ell"] / data["h_e"],
        "pressure_field": data["pressure_field"],
        "broken_cells": broken,
        "L0": data["L0"],
    }


def _mechanics_options() -> dict[str, Any]:
    """Out-of-core MUMPS factorization. The in-core factors of the 1800 x 1200 mesh exceed the 8 GB of this machine."""
    directory = Path("/tmp/v4-mumps")
    directory.mkdir(parents=True, exist_ok=True)
    return {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
        "mat_mumps_icntl_22": 1,
        "mat_mumps_icntl_23": 2500,
        "mat_mumps_ooc_tmpdir": str(directory),
        "ksp_error_if_not_converged": True,
    }


def _problem_data(cfg: dict[str, Any]) -> dict[str, Any]:
    geometry = cfg["geometry"]
    crack = cfg["crack"]
    material = cfg["material"]
    mesh_cfg = cfg["mesh"]
    length, height = float(geometry["length"]), float(geometry["height"])
    a0 = float(geometry["half_length"])
    nx, ny = int(mesh_cfg["nx"]), int(mesh_cfg["ny"])
    if length <= 0.0 or height <= 0.0 or a0 <= 0.0 or nx < 1 or ny < 1:
        raise ValueError("The V4 domain, half-length, and mesh must be positive.")
    if a0 >= 0.5 * length:
        raise ValueError("The crack half-length must be smaller than half the domain width.")
    h_e = element_size(cfg)
    ell = float(crack["ell"])
    pressure_field = geometry.get("pressure_field", "localized")
    if pressure_field not in {"localized", "distributed"}:
        raise ValueError("pressure_field must be localized or distributed.")
    moduli = drained_moduli(float(material["E"]), float(material["nu"]))
    alpha = float(material["alpha_m"])
    c_n = crack_density_constant(float(crack.get("n", 2)))
    weight = cfg["weight"]
    center = 0.5 * length
    return {
        "weight": weight["name"],
        "k": 0.0 if weight.get("k") is None else float(weight["k"]),
        "b": 0.0 if weight.get("b") is None else float(weight["b"]),
        "kappa": _stabilization_floor(
            weight, float(material["E"]), float(material["nu"]), h_e, a0, moduli["K_dr"]),
        "moduli": moduli,
        "young": float(material["E"]),
        "poisson": float(material["nu"]),
        "alpha": alpha,
        "L0": constant_weight(alpha, moduli["K_dr"]),
        "length": length,
        "height": height,
        "a0": a0,
        "pressure": float(geometry["pressure"]),
        "pressure_field": pressure_field,
        "x0": center - a0,
        "x1": center + a0,
        "crack_y": 0.5 * height,
        "ell": ell,
        "h_e": h_e,
        "a_eff": effective_half_length(a0, ell, h_e, c_n),
        "v_core": float(crack.get("v_core", 0.0)),
        "g_floor": float(crack.get("g_floor", 1e-16)),
        "core_band": bool(crack.get("core_band", True)),
        "mechanics_floor": float(crack.get("mechanics_floor", 0.0)),
        "n_power": int(crack.get("n", 2)),
    }


def _assign_pressure(p, v, data: dict[str, Any]) -> None:
    owned = p.function_space.dofmap.index_map.size_local
    if data["pressure_field"] == "distributed":
        p.x.array[:owned] = data["pressure"]
    else:
        phase = v.x.array[:owned]
        p.x.array[:owned] = np.where(np.abs(phase) <= 1e-14, data["pressure"], 0.0)
    p.x.scatter_forward()


def _rollers(msh, data: dict[str, Any], vector):
    """Figure 7: rollers on all four edges. The left and right edges constrain ux, and the top and bottom constrain uy."""
    from dolfinx import default_scalar_type, fem, mesh

    facet_dim = msh.topology.dim - 1
    left = mesh.locate_entities_boundary(msh, facet_dim, lambda x: np.isclose(x[0], 0.0))
    right = mesh.locate_entities_boundary(msh, facet_dim, lambda x: np.isclose(x[0], data["length"]))
    bottom = mesh.locate_entities_boundary(msh, facet_dim, lambda x: np.isclose(x[1], 0.0))
    top = mesh.locate_entities_boundary(msh, facet_dim, lambda x: np.isclose(x[1], data["height"]))
    vertical = np.unique(np.concatenate((left, right)))
    horizontal = np.unique(np.concatenate((bottom, top)))
    zero = default_scalar_type(0.0)
    return [
        fem.dirichletbc(zero, fem.locate_dofs_topological(vector.sub(0), facet_dim, vertical), vector.sub(0)),
        fem.dirichletbc(zero, fem.locate_dofs_topological(vector.sub(1), facet_dim, horizontal), vector.sub(1)),
    ]


def _aperture_profile(u, data: dict[str, Any]) -> dict[str, np.ndarray]:
    """Displacement jump on the first v=0 boundaries above and below the crack. The one-sided value is half the opening."""
    uy = u.sub(1).collapse()
    offset = data["h_e"]
    x_upper, u_upper = _horizontal_row(uy, data["crack_y"] + offset, data["x0"], data["x1"])
    x_lower, u_lower = _horizontal_row(uy, data["crack_y"] - offset, data["x0"], data["x1"])
    gathered_upper = uy.function_space.mesh.comm.gather(
        np.column_stack((x_upper, u_upper)) if len(x_upper) else np.zeros((0, 2)), root=0)
    gathered_lower = uy.function_space.mesh.comm.gather(
        np.column_stack((x_lower, u_lower)) if len(x_lower) else np.zeros((0, 2)), root=0)
    if uy.function_space.mesh.comm.rank != 0:
        empty = np.zeros(0)
        return {
            "x": empty, "u_plus": empty, "u_plus_exact": empty,
            "opening": empty, "opening_exact": empty,
        }
    upper = _unique_row(gathered_upper)
    lower = _unique_row(gathered_lower)
    if len(upper) < 2 or len(upper) != len(lower):
        raise RuntimeError("The sample points above and below the crack do not match.")
    if not np.allclose(upper[:, 0], lower[:, 0]):
        raise RuntimeError("The x coordinates above and below the crack are not aligned.")
    opening = upper[:, 1] - lower[:, 1]
    local = upper[:, 0] - 0.5 * (data["x0"] + data["x1"])
    exact = sneddon_half_opening(
        local, data["pressure"], data["a_eff"], data["young"], data["poisson"])
    return {
        "x": local,
        "u_plus": 0.5 * opening,
        "u_plus_exact": exact,
        "opening": opening,
        "opening_exact": 2.0 * exact,
    }


def _horizontal_row(func, y_target: float, x0: float, x1: float):
    space = func.function_space
    coordinates = space.tabulate_dof_coordinates()
    owned = space.dofmap.index_map.size_local
    points = coordinates[:owned]
    nodal = np.asarray(func.x.array)[:owned]
    if len(points) == 0:
        return np.zeros(0), np.zeros(0)
    y_line = points[np.argmin(np.abs(points[:, 1] - y_target)), 1]
    mask = np.isclose(points[:, 1], y_line) & (points[:, 0] >= x0 - 1e-8) & (points[:, 0] <= x1 + 1e-8)
    order = np.argsort(points[mask, 0])
    return points[mask, 0][order], nodal[mask][order]


def _unique_row(parts) -> np.ndarray:
    rows = [part for part in parts if len(part)]
    if not rows:
        return np.zeros((0, 2))
    samples = np.vstack(rows)
    samples = samples[np.argsort(samples[:, 0])]
    _, unique = np.unique(np.round(samples[:, 0], decimals=8), return_index=True)
    return samples[np.sort(unique)]


def _write_fields(msh, u, p, v, output_dir: Path) -> None:
    from dolfinx.io import XDMFFile

    with XDMFFile(msh.comm, str(output_dir / "final_fields.xdmf"), "w") as handle:
        handle.write_mesh(msh)
        handle.write_function(u, 0.0)
        handle.write_function(p, 0.0)
        handle.write_function(v, 0.0)
