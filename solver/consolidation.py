"""V1: three (u, p) solves on crack-free one-dimensional consolidation.

The phase field is frozen at v=1 and is not solved. The fixed-stress weight is L0=alpha_m^2/(lambda+mu).
The analytical solution uses the constrained modulus lambda+2 mu. The converged pressure does not depend on L0; L0 appears only in the iteration.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np

from mesh.factories import build_mesh
from solver.terzaghi import consolidation_coefficients, displacement, pressure
from solver.weights import constant_weight, drained_moduli, volumetric_weight


STEPS_COLUMNS = [
    "step", "time", "n_iter", "pressure_l2",
    "aperture_u_plus_l2", "aperture_opening_l2",
]
LINE_COLUMNS = [
    "time", "x", "pressure", "pressure_exact",
    "displacement_x", "displacement_exact",
]


def solve_v1(cfg: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    """Run one coupling, write steps.csv and the centerline samples, and return the last-step errors."""
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    comm.barrier()
    data = _problem_data(cfg)
    if cfg["coupling"] == "monolithic":
        rows, line = _run_monolithic(cfg, data, output_dir)
    elif cfg["coupling"] == "one_pass":
        rows, line = _run_split(cfg, data, output_dir, stabilized=False)
    elif cfg["coupling"] == "fixed_stress":
        rows, line = _run_split(cfg, data, output_dir, stabilized=True)
    else:
        raise ValueError(f"V1 does not support coupling={cfg['coupling']!r}")

    if comm.rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        _write_csv(output_dir / "steps.csv", STEPS_COLUMNS, rows)
        _write_csv(output_dir / "centerline.csv", LINE_COLUMNS, line)
        print(
            f"[V1] coupling={cfg['coupling']} steps={len(rows)} "
            f"max_iter={max(int(row['n_iter']) for row in rows)} "
            f"last_pressure_l2={rows[-1]['pressure_l2']:.3e}"
        )
    last = rows[-1]
    iterations = [int(row["n_iter"]) for row in rows]
    return {
        "n_iter": last["n_iter"],
        "pressure_l2": last["pressure_l2"],
        "displacement_l2": last["displacement_l2"],
        "aperture_u_plus_l2": "",
        "aperture_opening_l2": "",
        "max_n_iter": max(iterations),
        "mean_n_iter": sum(iterations) / len(iterations),
        "max_pressure_l2": max(float(row["pressure_l2"]) for row in rows),
        "L0": data["L0"],
        "L_3km": data["L_3km"],
        "L_ratio": data["L0"] / data["L_3km"],
        "diffusivity": data["coef"]["c"],
        "undrained_pressure": data["coef"]["d"] * data["coef"]["traction"],
        "drained_end_displacement": data["coef"]["a"] * data["coef"]["traction"] * data["coef"]["L"],
    }


def _problem_data(cfg: dict[str, Any]) -> dict[str, Any]:
    material, geometry, time_cfg = cfg["material"], cfg["geometry"], cfg["time"]
    length, height = geometry.get("length"), geometry.get("height")
    traction = geometry.get("traction")
    if length is None or height is None or traction is None:
        raise ValueError("V1 needs geometry.length, height, and traction.")
    dt, t_end = float(time_cfg["dt"]), float(time_cfg["t_end"])
    n_steps = int(round(t_end / dt))
    if n_steps < 1 or abs(n_steps * dt - t_end) > 1e-8 * max(dt, 1.0):
        raise ValueError("t_end must be a positive integer multiple of dt.")
    moduli = drained_moduli(float(material["E"]), float(material["nu"]))
    alpha = float(material["alpha_m"])
    coef = consolidation_coefficients(
        young=float(material["E"]),
        poisson=float(material["nu"]),
        alpha=alpha,
        porosity=float(material["porosity"]),
        fluid_compressibility=float(material["fluid_compressibility"]),
        permeability=float(material["permeability"]),
        viscosity=float(material["viscosity"]),
        length=float(length),
        traction=float(traction),
    )
    if cfg["weight"]["name"] != "L0":
        raise ValueError("The V1 weight is fixed at L0.")
    return {
        "moduli": moduli,
        "coef": coef,
        "alpha": alpha,
        "storage_modulus": 1.0 / coef["S"],
        "L0": constant_weight(alpha, moduli["K_dr"]),
        "L_3km": volumetric_weight(alpha, moduli["K_bulk"]),
        "dt": dt,
        "n_steps": n_steps,
        "height": float(height),
        "permeability": float(material["permeability"]),
        "viscosity": float(material["viscosity"]),
        "rel_tol": float(cfg["solver"]["rel_tol"]),
        "max_iter": int(cfg["solver"]["max_iter"]),
    }


def _run_monolithic(cfg: dict[str, Any], data: dict[str, Any], output_dir: Path):
    from dolfinx import fem
    from dolfinx.fem.petsc import LinearProblem
    import ufl

    msh = build_mesh(cfg)
    vu, vp, displacement_bc, pressure_bc, traction, ds = _spaces_and_bcs(msh, data)
    u, u_n = fem.Function(vu, name="displacement"), fem.Function(vu)
    p, p_n = fem.Function(vp, name="pressure"), fem.Function(vp)
    trial_u, trial_p = ufl.TrialFunction(vu), ufl.TrialFunction(vp)
    test_u, test_p = ufl.TestFunction(vu), ufl.TestFunction(vp)
    dt = data["dt"]
    alpha, modulus = data["alpha"], data["storage_modulus"]
    flow = alpha * test_p * ufl.div(trial_u) / dt * ufl.dx
    mass = (
        test_p * trial_p / (modulus * dt)
        + _mobility(data) * ufl.dot(ufl.grad(trial_p), ufl.grad(test_p))
    ) * ufl.dx
    momentum = _elastic_form(trial_u, test_u, data) * ufl.dx
    coupling = -alpha * trial_p * ufl.div(test_u) * ufl.dx
    load_u = ufl.dot(traction, test_u) * ds
    load_p = (
        test_p * p_n / (modulus * dt) + alpha * test_p * ufl.div(u_n) / dt
    ) * ufl.dx
    problem = LinearProblem(
        [[momentum, coupling], [flow, mass]],
        [load_u, load_p],
        u=[u, p],
        bcs=[*displacement_bc, *pressure_bc],
        petsc_options_prefix="v1_mono_",
        petsc_options=_direct_options(),
    )
    rows, line = [], []
    for step in range(1, data["n_steps"] + 1):
        problem.solve()
        _require_converged(problem, "monolithic")
        row, samples = _record(msh, u, p, step, 1, data)
        rows.append(row)
        line.extend(samples)
        if msh.comm.rank == 0:
            print(
                f"[V1] step={step} t={step * data['dt']:.4g} "
                f"n_iter=1 pressure_l2={row['pressure_l2']:.3e}",
                flush=True,
            )
        _copy(u_n, u)
        _copy(p_n, p)
    _write_fields(msh, u, p, data["n_steps"] * data["dt"], output_dir)
    return rows, line


def _run_split(cfg: dict[str, Any], data: dict[str, Any], output_dir: Path, stabilized: bool):
    from dolfinx import fem
    from dolfinx.fem.petsc import LinearProblem
    import ufl

    msh = build_mesh(cfg)
    vu, vp, displacement_bc, pressure_bc, traction, ds = _spaces_and_bcs(msh, data)
    u, u_n = fem.Function(vu, name="displacement"), fem.Function(vu)
    u_lag = fem.Function(vu)
    p, p_n = fem.Function(vp, name="pressure"), fem.Function(vp)
    p_lag = fem.Function(vp)
    trial_u, test_u = ufl.TrialFunction(vu), ufl.TestFunction(vu)
    trial_p, test_p = ufl.TrialFunction(vp), ufl.TestFunction(vp)
    dt = data["dt"]
    alpha, modulus = data["alpha"], data["storage_modulus"]
    weight = fem.Constant(msh, float(data["L0"] if stabilized else 0.0))
    # The stabilization term uses the increment of this iteration, the volumetric strain uses the previous displacement, and the time difference uses the previous time step.
    mass = (
        test_p * trial_p / (modulus * dt)
        + test_p * weight * trial_p / dt
        + _mobility(data) * ufl.dot(ufl.grad(trial_p), ufl.grad(test_p))
    ) * ufl.dx
    pressure_rhs = (
        test_p * p_n / (modulus * dt)
        + test_p * weight * p_lag / dt
        - alpha * test_p * (ufl.div(u_lag) - ufl.div(u_n)) / dt
    ) * ufl.dx
    momentum = _elastic_form(trial_u, test_u, data) * ufl.dx
    mechanics_rhs = ufl.dot(traction, test_u) * ds + alpha * p * ufl.div(test_u) * ufl.dx
    flow = LinearProblem(
        mass, pressure_rhs, u=p, bcs=pressure_bc,
        petsc_options_prefix="v1_flow_", petsc_options=_direct_options(),
    )
    mechanics = LinearProblem(
        momentum, mechanics_rhs, u=u, bcs=displacement_bc,
        petsc_options_prefix="v1_mech_", petsc_options=_direct_options(),
    )
    rows, line = [], []
    for step in range(1, data["n_steps"] + 1):
        _copy(u, u_n)
        _copy(p, p_n)
        if not stabilized:
            _copy(u_lag, u_n)
            _copy(p_lag, p_n)
            flow.solve()
            _require_converged(flow, "one-pass pressure")
            mechanics.solve()
            _require_converged(mechanics, "one-pass displacement")
            n_iter = 1
        else:
            n_iter = _fixed_stress(flow, mechanics, u, p, u_lag, p_lag, data)
        row, samples = _record(msh, u, p, step, n_iter, data)
        rows.append(row)
        line.extend(samples)
        if msh.comm.rank == 0:
            print(
                f"[V1] step={step} t={step * data['dt']:.4g} "
                f"n_iter={n_iter} pressure_l2={row['pressure_l2']:.3e}",
                flush=True,
            )
        _copy(u_n, u)
        _copy(p_n, p)
    _write_fields(msh, u, p, data["n_steps"] * data["dt"], output_dir)
    return rows, line


def _fixed_stress(flow, mechanics, u, p, u_lag, p_lag, data: dict[str, Any]) -> int:
    import ufl

    comm = u.function_space.mesh.comm
    last_pressure = last_displacement = math.inf
    for iteration in range(1, data["max_iter"] + 1):
        _copy(u_lag, u)
        _copy(p_lag, p)
        flow.solve()
        _require_converged(flow, "fixed-stress pressure")
        mechanics.solve()
        _require_converged(mechanics, "fixed-stress displacement")
        pressure_change = _l2(comm, (p - p_lag) ** 2 * ufl.dx)
        displacement_change = _l2(comm, ufl.inner(u - u_lag, u - u_lag) * ufl.dx)
        pressure_norm = _l2(comm, p ** 2 * ufl.dx)
        displacement_norm = _l2(comm, ufl.inner(u, u) * ufl.dx)
        last_pressure = _relative(pressure_change, pressure_norm)
        last_displacement = _relative(displacement_change, displacement_norm)
        if last_pressure < data["rel_tol"] and last_displacement < data["rel_tol"]:
            return iteration
    raise RuntimeError(
        "Fixed stress did not reach the relative tolerance "
        f"{data['rel_tol']:g} within {data['max_iter']} iterations: "
        f"pressure {last_pressure:.3e}, displacement {last_displacement:.3e}."
    )


def _spaces_and_bcs(msh, data: dict[str, Any]):
    from dolfinx import default_scalar_type, fem, mesh
    import ufl

    length = data["coef"]["L"]
    height = data["height"]
    vector = fem.functionspace(msh, ("Lagrange", 1, (msh.geometry.dim,)))
    scalar = fem.functionspace(msh, ("Lagrange", 1))
    facet_dim = msh.topology.dim - 1
    left = mesh.locate_entities_boundary(msh, facet_dim, lambda x: np.isclose(x[0], 0.0))
    right = mesh.locate_entities_boundary(msh, facet_dim, lambda x: np.isclose(x[0], length))
    rollers = mesh.locate_entities_boundary(
        msh, facet_dim,
        lambda x: np.isclose(x[1], 0.0) | np.isclose(x[1], height) | np.isclose(x[0], length),
    )
    zero = default_scalar_type(0.0)
    pressure_bc = [
        fem.dirichletbc(zero, fem.locate_dofs_topological(scalar, facet_dim, left), scalar),
    ]
    displacement_bc = [
        fem.dirichletbc(zero, fem.locate_dofs_topological(vector.sub(0), facet_dim, right), vector.sub(0)),
        fem.dirichletbc(zero, fem.locate_dofs_topological(vector.sub(1), facet_dim, rollers), vector.sub(1)),
    ]
    left = np.sort(left)
    tags = mesh.meshtags(msh, facet_dim, left, np.ones(len(left), dtype=np.int32))
    ds = ufl.Measure("ds", domain=msh, subdomain_data=tags)
    traction = fem.Constant(
        msh, np.array([data["coef"]["traction"], 0.0], dtype=default_scalar_type))
    return vector, scalar, displacement_bc, pressure_bc, traction, ds(1)


def _elastic_form(trial, test, data: dict[str, Any]):
    """Isotropic plane-strain stiffness. When nu=0, lambda=0, and the constrained response is given by 2 mu=E."""
    import ufl

    lam, mu = data["moduli"]["lambda"], data["moduli"]["mu"]
    strain_trial = ufl.sym(ufl.grad(trial))
    strain_test = ufl.sym(ufl.grad(test))
    stress = lam * ufl.tr(strain_trial) * ufl.Identity(2) + 2.0 * mu * strain_trial
    return ufl.inner(stress, strain_test)


def _mobility(data: dict[str, Any]) -> float:
    return data["permeability"] / data["viscosity"]


def _record(msh, u, p, step: int, n_iter: int, data: dict[str, Any]):
    import ufl
    from dolfinx import fem

    time = step * data["dt"]
    coef = data["coef"]
    p_exact, u_exact = fem.Function(p.function_space), fem.Function(u.function_space)
    p_exact.interpolate(lambda x: pressure(x[0], time, coef))
    u_exact.interpolate(lambda x: _vector_displacement(x, time, coef))
    comm = msh.comm
    pressure_error = _l2(comm, (p - p_exact) ** 2 * ufl.dx)
    pressure_norm = _l2(comm, p_exact ** 2 * ufl.dx)
    displacement_error = _l2(comm, ufl.inner(u - u_exact, u - u_exact) * ufl.dx)
    displacement_norm = _l2(comm, ufl.inner(u_exact, u_exact) * ufl.dx)
    row = {
        "step": step,
        "time": time,
        "n_iter": n_iter,
        "pressure_l2": pressure_error / pressure_norm,
        "displacement_l2": displacement_error / displacement_norm,
        "aperture_u_plus_l2": "",
        "aperture_opening_l2": "",
    }
    return row, _centerline(u, p, time, coef, data["height"])


def _centerline(u, p, time: float, coef: dict[str, float], height: float):
    ux = u.sub(0).collapse()
    x_p, p_values = _nodal_line(p.function_space, p.x.array, height / 2.0)
    x_u, u_values = _nodal_line(ux.function_space, ux.x.array, height / 2.0)
    if len(x_p) != len(x_u) or not np.allclose(x_p, x_u):
        raise RuntimeError("The centerline nodes of displacement and pressure are not aligned.")
    gathered = u.function_space.mesh.comm.gather(
        np.column_stack((x_p, p_values, u_values)), root=0)
    if u.function_space.mesh.comm.rank != 0:
        return []
    samples = np.vstack([part for part in gathered if len(part)])
    samples = samples[np.argsort(samples[:, 0])]
    # Each subspace has a node on the boundary, and corner nodes may be duplicated in parallel.
    _, unique = np.unique(np.round(samples[:, 0], decimals=10), return_index=True)
    samples = samples[np.sort(unique)]
    rows = []
    for x_value, p_value, u_value in samples:
        rows.append({
            "time": time,
            "x": float(x_value),
            "pressure": float(p_value),
            "pressure_exact": float(pressure(x_value, time, coef)),
            "displacement_x": float(u_value),
            "displacement_exact": float(displacement(x_value, time, coef)),
        })
    return rows


def _nodal_line(space, values, y_target: float):
    coordinates = space.tabulate_dof_coordinates()
    owned = space.dofmap.index_map.size_local
    points = coordinates[:owned]
    nodal = np.asarray(values)[:owned]
    y_line = points[np.argmin(np.abs(points[:, 1] - y_target)), 1]
    mask = np.isclose(points[:, 1], y_line)
    order = np.argsort(points[mask, 0])
    return points[mask, 0][order], nodal[mask][order]


def _vector_displacement(x, time: float, coef: dict[str, float]) -> np.ndarray:
    axial = np.asarray(displacement(x[0], time, coef), dtype=float)
    return np.vstack((axial, np.zeros_like(axial)))


def _write_fields(msh, u, p, time: float, output_dir: Path) -> None:
    from dolfinx.io import XDMFFile

    with XDMFFile(msh.comm, str(output_dir / "final_fields.xdmf"), "w") as handle:
        handle.write_mesh(msh)
        handle.write_function(u, time)
        handle.write_function(p, time)


def _copy(target, source) -> None:
    target.x.array[:] = source.x.array
    target.x.scatter_forward()


def _l2(comm, integrand) -> float:
    from dolfinx import fem
    from mpi4py import MPI

    local = fem.assemble_scalar(fem.form(integrand))
    return math.sqrt(max(float(comm.allreduce(local, op=MPI.SUM)), 0.0))


def _relative(change: float, norm: float) -> float:
    if norm < 1e-30:
        return 0.0 if change < 1e-30 else 1.0
    return change / norm


def _require_converged(problem, name: str) -> None:
    reason = int(problem.solver.getConvergedReason())
    if reason < 0:
        raise RuntimeError(f"{name} linear solve failed, PETSc convergence reason {reason}.")


def _direct_options() -> dict[str, Any]:
    return {"ksp_type": "preonly", "pc_type": "lu", "ksp_error_if_not_converged": True}


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
