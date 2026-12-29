"""V2: crack-free Mandel problem, three (u, p) solves.

The phase field is frozen at v = 1. Fixed stress uses only L0 = alpha_m^2 / (lambda + mu), and the frozen quantity is the in-plane mean total stress (sigma_xx + sigma_yy) / 2. The analytical diffusivity uses K + 4G/3.
The two moduli are not interchangeable.

The settlement of the rigid plate uses the analytical solution as the Dirichlet condition on y = b. This is the DuMux Mandel benchmark: the plate reaction is produced by that displacement constraint and is then compared with -F.
dolfinx is imported only inside solve_v2.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np

from mesh.factories import build_mesh
from solver.mandel import (
    displacement,
    mandel_coefficients,
    plate_displacement,
    pressure,
    undrained_displacement,
)
from solver.weights import constant_weight, drained_moduli


STEPS_COLUMNS = [
    "step", "time", "n_iter", "pressure_l2",
    "aperture_u_plus_l2", "aperture_opening_l2",
]
LINE_COLUMNS = [
    "time", "x", "pressure", "pressure_exact",
    "displacement_x", "displacement_exact",
    "displacement_y", "displacement_y_exact",
]
HISTORY_COLUMNS = [
    "time", "center_pressure", "center_pressure_exact",
    "reaction", "reaction_exact", "pressure_l2", "displacement_l2", "n_iter",
]


def solve_v2(cfg: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    """Run one coupling and write steps.csv, the centerline, and the reaction history."""
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    comm.barrier()
    data = _problem_data(cfg)
    rows, line, history = _integrate(cfg, data, output_dir)
    if comm.rank == 0:
        _write_csv(output_dir / "steps.csv", STEPS_COLUMNS, rows)
        _write_csv(output_dir / "centerline.csv", LINE_COLUMNS, line)
        _write_csv(output_dir / "history.csv", HISTORY_COLUMNS, history)
        print(
            f"[V2] coupling={cfg['coupling']} steps={len(rows)} "
            f"max_iter={max(int(row['n_iter']) for row in rows)} "
            f"last_pressure_l2={rows[-1]['pressure_l2']:.3e}"
        )
    last = rows[-1]
    iterations = [int(row["n_iter"]) for row in rows]
    center_peak = max(float(item["center_pressure"]) for item in history)
    reaction_errors = [float(item["reaction_rel"]) for item in history]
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
        "p_plus": data["coef"]["p_plus"],
        "nu_u": data["coef"]["nu_u"],
        "skempton_B": data["coef"]["B"],
        "diffusivity": data["coef"]["c"],
        "cryer_ratio": center_peak / data["coef"]["p_plus"],
        "center_pressure": history[-1]["center_pressure"],
        "center_pressure_exact": history[-1]["center_pressure_exact"],
        "reaction_rel": reaction_errors[-1],
        "max_reaction_rel": max(reaction_errors),
    }


def _problem_data(cfg: dict[str, Any]) -> dict[str, Any]:
    material, geometry, time_cfg = cfg["material"], cfg["geometry"], cfg["time"]
    half_width, half_height = geometry.get("length"), geometry.get("height")
    force = geometry.get("force")
    if half_width is None or half_height is None or force is None:
        raise ValueError("V2 needs geometry.length, geometry.height, and geometry.force.")
    if cfg["weight"]["name"] != "L0":
        raise ValueError("The V2 weight is fixed at L0.")
    dt, t_end = float(time_cfg["dt"]), float(time_cfg["t_end"])
    if dt <= 0.0 or t_end <= 0.0:
        raise ValueError("dt and t_end must be positive")
    n_steps = int(round(t_end / dt))
    if not math.isclose(n_steps * dt, t_end, rel_tol=0.0, abs_tol=1e-9 * dt):
        raise ValueError("t_end must be an integer multiple of dt")
    moduli = drained_moduli(float(material["E"]), float(material["nu"]))
    alpha = float(material["alpha_m"])
    coef = mandel_coefficients(
        young=float(material["E"]),
        poisson=float(material["nu"]),
        alpha=alpha,
        porosity=float(material["porosity"]),
        fluid_compressibility=float(material["fluid_compressibility"]),
        permeability=float(material["permeability"]),
        viscosity=float(material["viscosity"]),
        half_width=float(half_width),
        half_height=float(half_height),
        force=float(force),
    )
    return {
        "moduli": moduli,
        "coef": coef,
        "alpha": alpha,
        "storage_modulus": float(coef["M"]),
        "L0": constant_weight(alpha, moduli["K_dr"]),
        "dt": dt,
        "n_steps": n_steps,
        "height": float(half_height),
        "permeability": float(material["permeability"]),
        "viscosity": float(material["viscosity"]),
        "rel_tol": float(cfg["solver"]["rel_tol"]),
        "max_iter": int(cfg["solver"]["max_iter"]),
    }


def _integrate(cfg: dict[str, Any], data: dict[str, Any], output_dir: Path):
    from dolfinx import default_scalar_type, fem
    from dolfinx.fem.petsc import LinearProblem
    import ufl

    mode = cfg["coupling"]
    msh = build_mesh(cfg)
    prepared = _spaces_and_bcs(msh, data)
    vu, vp = prepared["vector"], prepared["scalar"]
    displacement_bc, pressure_bc = prepared["displacement_bc"], prepared["pressure_bc"]
    plate, ds_top = prepared["plate"], prepared["ds_top"]
    u, u_n = fem.Function(vu, name="displacement"), fem.Function(vu)
    u_prev, u_lag = fem.Function(vu), fem.Function(vu)
    p, p_n = fem.Function(vp, name="pressure"), fem.Function(vp)
    p_lag = fem.Function(vp)
    _set_initial(u, p, data)
    _copy(u_n, u)
    _copy(u_prev, u)
    _copy(p_n, p)

    dt = data["dt"]
    alpha, modulus = data["alpha"], data["storage_modulus"]
    trial_u, test_u = ufl.TrialFunction(vu), ufl.TestFunction(vu)
    trial_p, test_p = ufl.TrialFunction(vp), ufl.TestFunction(vp)
    dx = ufl.Measure("dx", domain=msh)
    body_force = fem.Constant(msh, np.zeros(2, dtype=default_scalar_type))
    zero_load = ufl.inner(body_force, test_u) * dx

    if mode == "monolithic":
        flow = alpha * test_p * ufl.div(trial_u) / dt * ufl.dx
        mass = (
            test_p * trial_p / (modulus * dt)
            + _mobility(data) * ufl.dot(ufl.grad(trial_p), ufl.grad(test_p))
        ) * ufl.dx
        momentum = _elastic_form(trial_u, test_u, data) * ufl.dx
        coupling = -alpha * trial_p * ufl.div(test_u) * ufl.dx
        load_p = (
            test_p * p_n / (modulus * dt) + alpha * test_p * ufl.div(u_n) / dt
        ) * ufl.dx
        monolithic = LinearProblem(
            [[momentum, coupling], [flow, mass]],
            [zero_load, load_p],
            u=[u, p],
            bcs=[*displacement_bc, *pressure_bc],
            petsc_options_prefix="v2_mono_",
            petsc_options=_direct_options(),
        )
        flow_problem = mechanics = None
    else:
        weight = fem.Constant(
            msh, default_scalar_type(data["L0"] if mode == "fixed_stress" else 0.0))
        known_u = u_lag if mode == "fixed_stress" else u_n
        known_old = u_n if mode == "fixed_stress" else u_prev
        mass = (
            test_p * trial_p / (modulus * dt)
            + test_p * weight * trial_p / dt
            + _mobility(data) * ufl.dot(ufl.grad(trial_p), ufl.grad(test_p))
        ) * ufl.dx
        pressure_rhs = (
            test_p * p_n / (modulus * dt)
            + test_p * weight * p_lag / dt
            - alpha * test_p * (ufl.div(known_u) - ufl.div(known_old)) / dt
        ) * ufl.dx
        momentum = _elastic_form(trial_u, test_u, data) * ufl.dx
        mechanics_rhs = alpha * p * ufl.div(test_u) * ufl.dx
        flow_problem = LinearProblem(
            mass, pressure_rhs, u=p, bcs=pressure_bc,
            petsc_options_prefix="v2_flow_", petsc_options=_direct_options(),
        )
        mechanics = LinearProblem(
            momentum, mechanics_rhs, u=u, bcs=displacement_bc,
            petsc_options_prefix="v2_mech_", petsc_options=_direct_options(),
        )
        monolithic = None

    rows, line, history = [], [], []
    for step in range(1, data["n_steps"] + 1):
        _copy(u, u_n)
        _copy(p, p_n)
        plate.value = default_scalar_type(plate_displacement(step * dt, data["coef"]))
        if mode == "monolithic":
            monolithic.solve()
            _require_converged(monolithic, "monolithic")
            n_iter = 1
        elif mode == "one_pass":
            _copy(p_lag, p_n)
            flow_problem.solve()
            _require_converged(flow_problem, "one-pass pressure")
            mechanics.solve()
            _require_converged(mechanics, "one-pass displacement")
            n_iter = 1
        else:
            n_iter = _fixed_stress(flow_problem, mechanics, u, p, u_lag, p_lag, data)
        row, samples, hist = _record(msh, u, p, step, n_iter, data, ds_top)
        rows.append(row)
        line.extend(samples)
        history.append(hist)
        if msh.comm.rank == 0:
            print(
                f"[V2] step={step} t={step * dt:.4g} n_iter={n_iter} "
                f"pressure_l2={row['pressure_l2']:.3e} "
                f"reaction_rel={hist['reaction_rel']:.3e}",
                flush=True,
            )
        _copy(u_prev, u_n)
        _copy(u_n, u)
        _copy(p_n, p)
    _write_fields(msh, u, p, data["n_steps"] * dt, output_dir)
    return rows, line, history


def _spaces_and_bcs(msh, data: dict[str, Any]):
    from dolfinx import default_scalar_type, fem, mesh
    import ufl

    width = float(data["coef"]["a"])
    height = float(data["coef"]["b"])
    vector = fem.functionspace(msh, ("Lagrange", 1, (msh.geometry.dim,)))
    scalar = fem.functionspace(msh, ("Lagrange", 1))
    facet_dim = msh.topology.dim - 1
    left = mesh.locate_entities_boundary(msh, facet_dim, lambda x: np.isclose(x[0], 0.0))
    right = mesh.locate_entities_boundary(msh, facet_dim, lambda x: np.isclose(x[0], width))
    bottom = mesh.locate_entities_boundary(msh, facet_dim, lambda x: np.isclose(x[1], 0.0))
    top = mesh.locate_entities_boundary(msh, facet_dim, lambda x: np.isclose(x[1], height))
    plate = fem.Constant(msh, default_scalar_type(undrained_plate(data)))
    displacement_bc = [
        fem.dirichletbc(
            default_scalar_type(0.0),
            fem.locate_dofs_topological(vector.sub(0), facet_dim, left),
            vector.sub(0),
        ),
        fem.dirichletbc(
            default_scalar_type(0.0),
            fem.locate_dofs_topological(vector.sub(1), facet_dim, bottom),
            vector.sub(1),
        ),
        fem.dirichletbc(
            plate,
            fem.locate_dofs_topological(vector.sub(1), facet_dim, top),
            vector.sub(1),
        ),
    ]
    pressure_bc = [
        fem.dirichletbc(
            default_scalar_type(0.0),
            fem.locate_dofs_topological(scalar, facet_dim, right),
            scalar,
        ),
    ]
    top = np.sort(top)
    tags = mesh.meshtags(msh, facet_dim, top, np.ones(len(top), dtype=np.int32))
    ds_top = ufl.Measure("ds", domain=msh, subdomain_data=tags)(1)
    return {
        "vector": vector,
        "scalar": scalar,
        "displacement_bc": displacement_bc,
        "pressure_bc": pressure_bc,
        "plate": plate,
        "ds_top": ds_top,
    }


def undrained_plate(data: dict[str, Any]) -> float:
    _ux, uy = undrained_displacement(0.0, data["coef"]["b"], data["coef"])
    return float(uy)


def _elastic_form(trial, test, data: dict[str, Any]):
    """Plane-strain effective stress. The total stress minus alpha p I is placed in the coupling term."""
    import ufl

    lam, mu = data["moduli"]["lambda"], data["moduli"]["mu"]
    strain_trial = ufl.sym(ufl.grad(trial))
    strain_test = ufl.sym(ufl.grad(test))
    stress = lam * ufl.tr(strain_trial) * ufl.Identity(2) + 2.0 * mu * strain_trial
    return ufl.inner(stress, strain_test)


def _mobility(data: dict[str, Any]) -> float:
    return data["permeability"] / data["viscosity"]


def _set_initial(u, p, data: dict[str, Any]) -> None:
    coef = data["coef"]
    p.interpolate(lambda x: np.full(x.shape[1], coef["p_plus"]))
    u.interpolate(lambda x: _undrained_vector(x, coef))


def _undrained_vector(x, coef: dict) -> np.ndarray:
    ux, uy = undrained_displacement(x[0], x[1], coef)
    return np.vstack((np.asarray(ux, dtype=float), np.asarray(uy, dtype=float)))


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


def _record(msh, u, p, step: int, n_iter: int, data: dict[str, Any], ds_top):
    import ufl
    from dolfinx import fem

    time = step * data["dt"]
    coef = data["coef"]
    p_exact, u_exact = fem.Function(p.function_space), fem.Function(u.function_space)
    p_exact.interpolate(lambda x: np.asarray(pressure(x[0], time, coef), dtype=float))
    u_exact.interpolate(lambda x: _exact_vector(x, time, coef))
    comm = msh.comm
    pressure_error = _l2(comm, (p - p_exact) ** 2 * ufl.dx)
    pressure_norm = _l2(comm, p_exact ** 2 * ufl.dx)
    displacement_error = _l2(comm, ufl.inner(u - u_exact, u - u_exact) * ufl.dx)
    displacement_norm = _l2(comm, ufl.inner(u_exact, u_exact) * ufl.dx)
    reaction = _reaction(msh, u, p, data, ds_top)
    reaction_exact = -coef["F"]
    row = {
        "step": step,
        "time": time,
        "n_iter": n_iter,
        "pressure_l2": pressure_error / pressure_norm,
        "displacement_l2": displacement_error / displacement_norm,
        "aperture_u_plus_l2": "",
        "aperture_opening_l2": "",
    }
    samples = _centerline(u, p, time, coef, data["height"])
    center = _point_value(p, 0.0, data["height"] / 2.0)
    center_exact = float(pressure(0.0, time, coef))
    hist = {
        "time": time,
        "center_pressure": center,
        "center_pressure_exact": center_exact,
        "reaction": reaction,
        "reaction_exact": reaction_exact,
        "reaction_rel": abs(reaction - reaction_exact) / coef["F"],
        "pressure_l2": row["pressure_l2"],
        "displacement_l2": row["displacement_l2"],
        "n_iter": n_iter,
    }
    return row, samples, hist


def _point_value(func, x_target: float, y_target: float) -> float:
    """Take the local node nearest the target, then keep the nearest value across ranks."""
    space = func.function_space
    owned = space.dofmap.index_map.size_local
    points = space.tabulate_dof_coordinates()[:owned]
    values = np.asarray(func.x.array)[:owned]
    if len(points):
        distance = (points[:, 0] - x_target) ** 2 + (points[:, 1] - y_target) ** 2
        index = int(np.argmin(distance))
        payload = (float(distance[index]), float(values[index]))
    else:
        payload = (math.inf, 0.0)
    gathered = space.mesh.comm.allgather(payload)
    return min(gathered, key=lambda item: item[0])[1]


def _reaction(msh, u, p, data: dict[str, Any], ds_top) -> float:
    import ufl
    from dolfinx import fem
    from mpi4py import MPI

    lam, mu = data["moduli"]["lambda"], data["moduli"]["mu"]
    strain = ufl.sym(ufl.grad(u))
    sigma_yy = (
        lam * ufl.tr(strain) + 2.0 * mu * strain[1, 1] - data["alpha"] * p
    )
    local = fem.assemble_scalar(fem.form(sigma_yy * ds_top))
    return float(msh.comm.allreduce(local, op=MPI.SUM))


def _exact_vector(x, time: float, coef: dict) -> np.ndarray:
    ux, uy = displacement(x[0], x[1], time, coef)
    return np.vstack((np.asarray(ux, dtype=float), np.asarray(uy, dtype=float)))


def _centerline(u, p, time: float, coef: dict, height: float):
    ux = u.sub(0).collapse()
    uy = u.sub(1).collapse()
    x_p, p_values = _nodal_line(p.function_space, p.x.array, height / 2.0)
    x_u, u_values = _nodal_line(ux.function_space, ux.x.array, height / 2.0)
    _x_v, v_values = _nodal_line(uy.function_space, uy.x.array, height / 2.0)
    if len(x_p) != len(x_u) or not np.allclose(x_p, x_u):
        raise RuntimeError("The centerline nodes of displacement and pressure are not aligned.")
    gathered = u.function_space.mesh.comm.gather(
        np.column_stack((x_p, p_values, u_values, v_values)), root=0)
    if u.function_space.mesh.comm.rank != 0:
        return []
    samples = np.vstack([part for part in gathered if len(part)])
    samples = samples[np.argsort(samples[:, 0])]
    _unique_x, unique = np.unique(np.round(samples[:, 0], decimals=10), return_index=True)
    samples = samples[np.sort(unique)]
    rows = []
    for x_value, p_value, ux_value, uy_value in samples:
        exact_p = float(pressure(float(x_value), time, coef))
        exact_ux, exact_uy = displacement(float(x_value), height / 2.0, time, coef)
        rows.append({
            "time": time,
            "x": float(x_value),
            "pressure": float(p_value),
            "pressure_exact": exact_p,
            "displacement_x": float(ux_value),
            "displacement_exact": float(exact_ux),
            "displacement_y": float(uy_value),
            "displacement_y_exact": float(exact_uy),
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
