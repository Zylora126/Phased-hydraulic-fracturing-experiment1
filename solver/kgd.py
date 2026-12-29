"""V5: toughness-dominated KGD of You-Yoshioka 2023 Section 4.4.

Figure 11 is a half-model, 45 m x 120 m. The left edge is the symmetry edge: only ux is constrained, and p=0 is not imposed.
Fluid is injected at the mouth at Q/2. The top, right, and bottom edges are rollers with p=0. The initial crack runs 2 m into the domain from the midpoint of the left edge.
The fluid is incompressible, phi_m=0, c_f=0, and the storage term is 0. The aperture enters the permeability through equation (44), w = h_e tr(epsilon).
The phase field remains n=2 of this model, with c_n=1/2, and is not changed to the AT1 used in their Sneddon figures.

Reaching the iteration cap is recorded and the run continues. A capped step is not treated as a task failure.
The analytical half-length starts from 0, and the initial crack length on the mesh is 2 m, so the two do not coincide at early times.
Before breakdown the crack length is fixed. history.csv also records the Sneddon volume-balance pressure and mouth opening, computed with a_eff.

scenario="sneddon_injection" is V4b: the same geometry, with G_c set large so that the crack does not grow.
The mouth pressure is compared with the volume-balance solution, the opening profile is compared with the Sneddon ellipse, and the iteration count and the aperture come from the same calculation.
The opening profile reports two errors: the Sneddon error formed with the numerical mouth pressure (shape only, not affected by leak-off),
and the Sneddon error formed with the volume-balance pressure (leak-off and the volume outside the tip are included).

When freeze_in_step is on, the aperture in the permeability and the opening test in alpha use the displacement of the previous time step.
On the first step u_n=0, so the crack permeability reduces to K_m. The default is therefore off.

V4b with coupling=monolithic solves (u, p) fully coupled. The permeability uses the previous displacement,
and the pressure block contains no stabilization weight. Growing KGD does not accept monolithic in this round.

When phi_m c_f = 0 the pressure equation has no storage term, and the present V4b and V5 runs use that branch.
phi_m c_f > 0 is used only for the injected stationary crack, and it requires alpha_m=1. The storage modulus is the constant M=1/(phi_m c_f).
With storage, the injected volume is no longer the crack volume. The opening-shape error still uses the numerical mouth pressure.
Both sides of the fixed-stress stabilization term use quadrature degree 4 on their own. The storage scan fixes the permeability normal to e_y.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from mesh.factories import build_mesh, element_size
from solver.kgd_analytics import (
    breakdown_time,
    dimensionless_viscosity,
    effective_fracture_energy,
    kgd_half_length,
    kgd_mouth_opening,
    kgd_mouth_pressure,
    plane_strain_modulus,
    prebreakdown_mouth_opening,
    prebreakdown_pressure,
    time_steps,
    toughness_prime,
)
from solver.prefracture import (
    _constitutive,
    _copy,
    _direct_options,
    _fixed_stress,
    _initialize_phase,
    _monolithic,
    _permeability,
    _permeability_normal_name,
    _phase_forms,
    _sample_point,
    _stagger,
    _stabilization_floor,
    _strain_energy,
    _write_csv,
    mechanics_problem,
)
from solver.sneddon import _horizontal_row, _unique_row
from solver.weights import (
    compliance_floor,
    constant_weight,
    crack_density_constant,
    drained_moduli,
    effective_half_length,
    relative_l2,
    sneddon_half_opening,
)

SCENARIOS = {"kgd", "sneddon_injection"}


def solve_v5(cfg: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    from dolfinx import default_scalar_type, fem
    from dolfinx.fem.petsc import LinearProblem
    import ufl

    data = _problem_data(cfg)
    msh = build_mesh(cfg)
    scalar = fem.functionspace(msh, ("Lagrange", 1))
    vector = fem.functionspace(msh, ("Lagrange", 1, (msh.geometry.dim,)))
    displacement_bc, pressure_bc = _boundary(msh, data, vector, scalar)
    u = fem.Function(vector, name="displacement")
    u_n, u_lag = fem.Function(vector), fem.Function(vector)
    p = fem.Function(scalar, name="pressure")
    p_n, p_lag = fem.Function(scalar), fem.Function(scalar)
    v = fem.Function(scalar, name="phase")
    v_ceiling = fem.Function(scalar)
    history = fem.Function(scalar, name="history")
    _initialize_phase(v, data)
    _copy(v_ceiling, v)
    source = _mouth_source(msh, data)
    dt_const = fem.Constant(msh, default_scalar_type(data["steps"][0]))
    kappa_const = None
    if data["weight"] == "Lstar" and data["scenario"] == "kgd":
        # kappa* decreases as the crack length grows. The flow matrix is rebuilt at every iteration, so updating the constant is enough.
        kappa_const = fem.Constant(msh, default_scalar_type(data["kappa"]))
        data["kappa"] = kappa_const

    trial_u, test_u = ufl.TrialFunction(vector), ufl.TestFunction(vector)
    trial_p, test_p = ufl.TrialFunction(scalar), ufl.TestFunction(scalar)
    trial_v, test_v = ufl.TrialFunction(scalar), ufl.TestFunction(scalar)
    state = u_n if data["freeze_in_step"] else u_lag
    g_star, alpha_star, weight = _constitutive(v, state, data)
    permeability = _permeability(v, state, data)
    mobility = (1.0 / data["viscosity"]) * ufl.dot(
        permeability * ufl.grad(trial_p), ufl.grad(test_p)) * ufl.dx
    strain_trial = ufl.sym(ufl.grad(trial_u))
    lam, mu = data["moduli"]["lambda"], data["moduli"]["mu"]
    elastic = lam * ufl.tr(strain_trial) * ufl.Identity(2) + 2.0 * mu * strain_trial
    momentum = ufl.inner(g_star * elastic, ufl.sym(ufl.grad(test_u))) * ufl.dx
    phase_form, phase_rhs = _phase_forms(trial_v, test_v, history, data)
    options = _direct_options()
    phase = LinearProblem(
        phase_form, phase_rhs, u=v, bcs=[],
        petsc_options_prefix="v5_phase_", petsc_options=options,
    )
    storage = None
    storage_history = None
    if data["storage_modulus"] is not None:
        storage = test_p * trial_p / (data["storage_modulus"] * dt_const) * ufl.dx
        storage_history = test_p * p_n / (data["storage_modulus"] * dt_const) * ufl.dx
    if data["coupling"] == "monolithic":
        # The pressure block is the permeability term. With storage, p/(M Delta t) is added. The stabilization weight does not enter the fully coupled solve.
        # The unknown pressure is placed in the off-diagonal momentum block, and the right-hand side no longer uses the lagged pressure.
        zero_load = ufl.dot(
            fem.Constant(msh, default_scalar_type((0.0, 0.0))), test_u) * ufl.dx
        pressure_block = mobility if storage is None else storage + mobility
        pressure_history = (
            alpha_star * test_p * ufl.div(u_n) / dt_const + test_p * source
        ) * ufl.dx
        if storage_history is not None:
            pressure_history = storage_history + pressure_history
        coupled = LinearProblem(
            [[momentum, -alpha_star * trial_p * ufl.div(test_u) * ufl.dx],
             [alpha_star * test_p * ufl.div(trial_u) / dt_const * ufl.dx, pressure_block]],
            [zero_load, pressure_history],
            u=[u, p],
            bcs=[*displacement_bc, *pressure_bc],
            petsc_options_prefix="v4b_mono_",
            petsc_options=options,
        )
        advance = lambda: _monolithic(coupled, u, p, u_lag, p_lag, data)
        phase_changed = None
    else:
        stabilization = _weight_term(test_p, trial_p, weight, dt_const)
        mass = mobility if stabilization is None else stabilization + mobility
        if storage is not None:
            mass = storage + mass
        lagged = -alpha_star * test_p * (ufl.div(u_lag) - ufl.div(u_n)) / dt_const * ufl.dx
        source_term = test_p * source * ufl.dx
        held = _weight_term(test_p, p_lag, weight, dt_const)
        pressure_rhs = lagged + source_term if held is None else held + lagged + source_term
        if storage_history is not None:
            pressure_rhs = storage_history + pressure_rhs
        mechanics_rhs = alpha_star * p * ufl.div(test_u) * ufl.dx
        flow = LinearProblem(
            mass, pressure_rhs, u=p, bcs=pressure_bc,
            petsc_options_prefix="v5_flow_", petsc_options=options,
        )
        mechanics = mechanics_problem(
            momentum, mechanics_rhs, u, displacement_bc, "v5_mech_", options, data)
        advance = lambda: _fixed_stress(flow, mechanics, u, p, u_lag, p_lag, data)
        phase_changed = getattr(mechanics, "mark_stale", None)
    psi = _strain_energy(u, data)
    tag = data["log_prefix"]
    if msh.comm.rank == 0:
        cells = msh.topology.index_map(msh.topology.dim).size_global
        print(
            f"[{tag}] scenario={data['scenario']} coupling={data['coupling']} "
            f"half-model {data['length']:.4g} m x {data['height']:.4g} m, "
            f"{cells} cells, h={data['h_e']:.4g}, initial crack {data['a0']:.4g} m, a_eff={data['a_eff']:.4g}, "
            f"ell/h={data['ell'] / data['h_e']:.4g}, M={data['viscosity_number']:.3e}, "
            f"breakdown near t={data['breakdown_time']:.3g} s, {len(data['steps'])} steps, "
            f"end t={sum(data['steps']):.4g} s, iteration cap {data['max_iter']}, "
            f"storage modulus={'-' if data['storage_modulus'] is None else format(data['storage_modulus'], '.3e')}, "
            f"normal={data['permeability_normal']}, floor={data['mechanics_floor']:.3g}, "
            f"κ={data['kappa_value'] if data['kappa_value'] is not None else '-'}",
            flush=True,
        )

    rows, history_rows = [], []
    elapsed = 0.0
    iterations, totals = [], []
    capped_steps = 0
    profile = None
    for step, step_dt in enumerate(data["steps"], start=1):
        dt_const.value = default_scalar_type(step_dt)
        data["dt"] = step_dt
        clock = time.perf_counter()
        n_iter, n_outer, capped = _stagger(
            advance, phase, v, v_ceiling, history, psi, data, phase_changed)
        wall = time.perf_counter() - clock
        _copy(u_n, u)
        _copy(p_n, p)
        _copy(v_ceiling, v)
        elapsed += step_dt
        sample = _sample(u, p, v, elapsed, data)
        if data["scenario"] == "sneddon_injection":
            profile = _aperture_profile(u, sample["pressure"], sample["pressure_sneddon"], data)
            sample.update(profile["errors"])
        if kappa_const is not None:
            data["kappa_value"] = compliance_floor(
                data["e_prime"], data["h_e"], max(sample["length"], data["a0"]), data["moduli"]["K_dr"])
            kappa_const.value = default_scalar_type(data["kappa_value"])
        iterations.append(n_iter)
        totals.append(data["step_total_iter"])
        capped_steps += int(capped)
        if data["scenario"] == "sneddon_injection":
            row = {
                "step": step,
                "time": elapsed,
                "n_iter": n_iter,
                "pressure_l2": sample["pressure_sneddon_rel"],
                "aperture_u_plus_l2": sample["opening_shape_l2"],
                "aperture_opening_l2": sample["opening_shape_l2"],
            }
        else:
            row = {
                "step": step,
                "time": elapsed,
                "n_iter": n_iter,
                "pressure_l2": sample["pressure_rel"],
                "aperture_u_plus_l2": sample["opening_rel"],
                "aperture_opening_l2": sample["opening_rel"],
            }
        rows.append(row)
        record = {
            "time": elapsed,
            "dt": step_dt,
            "n_iter": n_iter,
            "n_iter_total": data["step_total_iter"],
            "n_outer": n_outer,
            "capped": int(capped),
            "wall_s": wall,
            "pressure": sample["pressure"],
            "opening": sample["opening"],
            "length": sample["length"],
            "pressure_exact": sample["pressure_exact"],
            "opening_exact": sample["opening_exact"],
            "length_exact": sample["length_exact"],
            "pressure_sneddon": sample["pressure_sneddon"],
            "opening_sneddon": sample["opening_sneddon"],
        }
        if data["scenario"] == "sneddon_injection":
            record.update(
                opening_shape_l2=sample["opening_shape_l2"],
                opening_balance_l2=sample["opening_balance_l2"],
            )
        if data["kappa_value"] is not None:
            record["kappa"] = data["kappa_value"]
        history_rows.append(record)
        if msh.comm.rank == 0:
            extra = (
                f" shape error={sample['opening_shape_l2']:.3e} balance error={sample['opening_balance_l2']:.3e}"
                if data["scenario"] == "sneddon_injection" else "")
            print(
                f"[{tag}] step={step} t={elapsed:.4g} n_iter={n_iter} total={data['step_total_iter']} outer={n_outer} "
                f"capped={int(capped)} {wall:.1f}s p={sample['pressure']:.3e} "
                f"(Sneddon {sample['pressure_sneddon']:.3e}) "
                f"w={sample['opening']:.3e} L={sample['length']:.3e}{extra}",
                flush=True,
            )
    if msh.comm.rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        _write_csv(output_dir / "steps.csv", list(rows[0]), rows)
        _write_csv(output_dir / "history.csv", list(history_rows[-1]), history_rows)
        if profile is not None:
            _write_csv(output_dir / "aperture.csv", list(profile["rows"][0]), profile["rows"])
    _write_fields(msh, u, p, v, elapsed, output_dir)
    last = history_rows[-1]
    metrics = {
        "n_iter": rows[-1]["n_iter"],
        "pressure_l2": rows[-1]["pressure_l2"],
        "aperture_u_plus_l2": rows[-1]["aperture_u_plus_l2"],
        "aperture_opening_l2": rows[-1]["aperture_opening_l2"],
        "max_n_iter": max(iterations),
        "mean_n_iter": sum(iterations) / len(iterations),
        "total_n_iter": sum(totals),
        "max_step_n_iter": max(totals),
        "capped_steps": capped_steps,
        "wall_s": sum(item["wall_s"] for item in history_rows),
        "final_pressure": last["pressure"],
        "final_opening": last["opening"],
        "final_length": last["length"],
        "final_pressure_exact": last["pressure_exact"],
        "final_opening_exact": last["opening_exact"],
        "final_length_exact": last["length_exact"],
        "final_pressure_sneddon": last["pressure_sneddon"],
        "final_opening_sneddon": last["opening_sneddon"],
        "viscosity_number": data["viscosity_number"],
        "g_eff": data["g_eff"],
        "a_eff": data["a_eff"],
        "scenario": data["scenario"],
        "coupling": data["coupling"],
        "kappa": "" if data["kappa_value"] is None else data["kappa_value"],
    }
    if data["scenario"] == "sneddon_injection":
        metrics.update(
            opening_shape_l2=last["opening_shape_l2"],
            opening_balance_l2=last["opening_balance_l2"],
            pressure_sneddon_rel=rows[-1]["pressure_l2"],
        )
    return metrics


def _problem_data(cfg: dict[str, Any]) -> dict[str, Any]:
    geometry = cfg["geometry"]
    crack = cfg["crack"]
    material = cfg["material"]
    timing = cfg["time"]
    mesh_cfg = cfg["mesh"]
    length, height = float(geometry["length"]), float(geometry["height"])
    a0 = float(geometry["initial_length"])
    nx, ny = int(mesh_cfg["nx"]), int(mesh_cfg["ny"])
    if min(length, height, a0) <= 0.0 or nx < 1 or ny < 1:
        raise ValueError("The V5 domain, initial crack length, and mesh must be positive.")
    if a0 >= length:
        raise ValueError("The initial crack length must be smaller than the half-model width.")
    h_e = element_size(cfg)
    ell = float(crack["ell"])
    n_power = int(crack.get("n", 2))
    if n_power != 2:
        raise ValueError("V5 uses n=2 for the phase field, as the other cases do.")
    xi = float(crack["xi"])
    if xi < 1.0:
        raise ValueError("The permeability exponent xi must be >= 1.")
    gc = float(crack["Gc"])
    injection = float(geometry["injection_rate"])
    moduli = drained_moduli(float(material["E"]), float(material["nu"]))
    e_prime = plane_strain_modulus(float(material["E"]), float(material["nu"]))
    c_n = crack_density_constant(n_power)
    g_eff = effective_fracture_energy(gc, h_e, ell, c_n)
    k_prime = toughness_prime(g_eff, e_prime)
    viscosity = float(material["viscosity"])
    alpha = float(material["alpha_m"])
    weight = cfg["weight"]
    scenario = cfg.get("scenario", "kgd")
    if scenario not in SCENARIOS:
        raise ValueError(f"The V5 scenario must be one of {sorted(SCENARIOS)}.")
    coupling = cfg.get("coupling", "fixed_stress")
    if coupling not in {"fixed_stress", "monolithic"}:
        raise ValueError("The V5/V4b coupling must be fixed_stress or monolithic.")
    if coupling == "monolithic" and scenario != "sneddon_injection":
        raise ValueError("Growing KGD does not add a fully coupled solve in this round; monolithic is used only for the V4b injected stationary crack.")
    porosity = float(material.get("porosity", 0.0))
    compressibility = float(material.get("fluid_compressibility", 0.0))
    storage = porosity * compressibility
    if storage < 0.0:
        raise ValueError("Porosity and fluid compressibility cannot be negative.")
    if storage > 0.0 and scenario != "sneddon_injection":
        raise ValueError("Growing KGD does not accept a storage term in this round; storage is used only for the injected stationary crack.")
    if storage > 0.0 and abs(alpha - 1.0) > 1e-12:
        raise ValueError("The storage injected stationary crack uses a constant storage modulus at alpha_m=1.")
    storage_modulus = None if storage == 0.0 else 1.0 / storage
    steps = time_steps(
        float(timing["first_dt"]), int(timing["first_steps"]),
        float(timing["dt"]), float(timing["t_end"]),
    )
    if not steps:
        raise ValueError("V5 needs at least one time step.")
    a_eff = effective_half_length(a0, ell, h_e, c_n)
    kappa = _stabilization_floor(
        weight, float(material["E"]), float(material["nu"]), h_e, a0, moduli["K_dr"])
    return {
        "scenario": scenario,
        "coupling": coupling,
        "weight": weight["name"],
        "k": 0.0 if weight.get("k") is None else float(weight["k"]),
        "b": 0.0 if weight.get("b") is None else float(weight["b"]),
        "kappa": kappa,
        "kappa_value": kappa,
        "moduli": moduli,
        "young": float(material["E"]),
        "poisson": float(material["nu"]),
        "e_prime": e_prime,
        "k_prime": k_prime,
        "g_eff": g_eff,
        "a_eff": a_eff,
        "breakdown_time": breakdown_time(injection, e_prime, k_prime, a_eff),
        "freeze_in_step": bool(cfg["solver"].get("freeze_in_step", False)),
        "viscosity_number": dimensionless_viscosity(viscosity, injection, e_prime, k_prime),
        "alpha": alpha,
        "storage_modulus": storage_modulus,
        "L0": constant_weight(alpha, moduli["K_dr"]),
        "length": length,
        "height": height,
        "a0": a0,
        "injection_rate": injection,
        "x0": 0.0,
        "x1": a0,
        "crack_y": 0.5 * height,
        "ell": ell,
        "h_e": h_e,
        "v_core": float(crack.get("v_core", 0.0)),
        "g_floor": float(crack.get("g_floor", 1e-16)),
        "core_band": bool(crack.get("core_band", True)),
        "alpha_closure": bool(crack.get("alpha_closure", True)),
        "mechanics_floor": float(crack.get("mechanics_floor", 0.0)),
        "permeability_normal": _permeability_normal_name(crack),
        "n_power": n_power,
        "xi": xi,
        "Gc": gc,
        "w0": float(crack.get("initial_aperture", 0.0)),
        "permeability": float(material["permeability"]),
        "viscosity": viscosity,
        "rel_tol": float(cfg["solver"]["rel_tol"]),
        "max_iter": int(cfg["solver"]["max_iter"]),
        "log_every": int(cfg["solver"].get("log_every", 0)),
        "reuse_mechanics": bool(cfg["solver"].get("reuse_mechanics", True)),
        "log_prefix": "V4b" if scenario == "sneddon_injection" else "V5",
        "max_outer": int(cfg.get("phase", {}).get("max_outer", 5)),
        "steps": steps,
        "dt": steps[0],
    }


def _weight_term(test_p, trial_or_function, weight, dt_const):
    """When alpha_m=0, the L0 stabilization coefficient is the Python value 0 and cannot be multiplied onto dx by itself.

    Both sides must use the same quadrature degree. If the stabilization term shares one dx with the permeability term,
    UFL changes the degree from the combined integrand, and L p and L p_lag do not cancel at convergence.
    """
    import ufl
    from ufl.core.expr import Expr

    dx_weight = ufl.dx(metadata={"quadrature_degree": 4})
    if isinstance(weight, Expr):
        return test_p * (weight / dt_const) * trial_or_function * dx_weight
    if float(weight) == 0.0:
        return None
    return test_p * (float(weight) / dt_const) * trial_or_function * dx_weight


def _boundary(msh, data: dict[str, Any], vector, scalar):
    """Figure 11: rollers on all four edges. p=0 on the top, right, and bottom, and the left edge is the undrained symmetry edge."""
    from dolfinx import default_scalar_type, fem, mesh

    facet_dim = msh.topology.dim - 1
    left = mesh.locate_entities_boundary(msh, facet_dim, lambda x: np.isclose(x[0], 0.0))
    right = mesh.locate_entities_boundary(msh, facet_dim, lambda x: np.isclose(x[0], data["length"]))
    bottom = mesh.locate_entities_boundary(msh, facet_dim, lambda x: np.isclose(x[1], 0.0))
    top = mesh.locate_entities_boundary(msh, facet_dim, lambda x: np.isclose(x[1], data["height"]))
    vertical = np.unique(np.concatenate((left, right)))
    horizontal = np.unique(np.concatenate((bottom, top)))
    drained = np.unique(np.concatenate((right, bottom, top)))
    zero = default_scalar_type(0.0)
    displacement_bc = [
        fem.dirichletbc(zero, fem.locate_dofs_topological(vector.sub(0), facet_dim, vertical), vector.sub(0)),
        fem.dirichletbc(zero, fem.locate_dofs_topological(vector.sub(1), facet_dim, horizontal), vector.sub(1)),
    ]
    pressure_bc = [
        fem.dirichletbc(zero, fem.locate_dofs_topological(scalar, facet_dim, drained), scalar),
    ]
    return displacement_bc, pressure_bc


def _mouth_source(msh, data: dict[str, Any]):
    """Spread Q/2 over the cells near the mouth so that the integral equals Q/2."""
    from dolfinx import fem
    from mpi4py import MPI

    source = fem.Function(fem.functionspace(msh, ("DG", 0)))
    tdim = msh.topology.dim
    geometry, nodes = msh.geometry.x, msh.geometry.dofmap
    n_local = msh.topology.index_map(tdim).size_local
    mouth = np.array([0.0, data["crack_y"]])
    cells, areas, centroids = [], [], []
    for cell in range(n_local):
        vertices = geometry[nodes[cell]]
        area = 0.5 * abs(
            (vertices[1, 0] - vertices[0, 0]) * (vertices[2, 1] - vertices[0, 1])
            - (vertices[2, 0] - vertices[0, 0]) * (vertices[1, 1] - vertices[0, 1])
        )
        cells.append(cell)
        areas.append(area)
        centroids.append(vertices.mean(axis=0)[:2])
    centroids = np.asarray(centroids) if centroids else np.zeros((0, 2))
    areas = np.asarray(areas, dtype=float)
    chosen = np.nonzero(np.linalg.norm(centroids - mouth, axis=1) <= data["h_e"])[0] if len(areas) else np.array([], dtype=int)
    if len(areas) and len(chosen) == 0:
        chosen = np.array([int(np.argmin(np.linalg.norm(centroids - mouth, axis=1)))])
    local_area = float(areas[chosen].sum()) if len(chosen) else 0.0
    total_area = msh.comm.allreduce(local_area, op=MPI.SUM)
    if total_area <= 0.0:
        raise RuntimeError("Mouth injection found no supporting cells.")
    intensity = 0.5 * data["injection_rate"] / total_area
    dofmap = source.function_space.dofmap
    for index in chosen:
        source.x.array[dofmap.cell_dofs(int(cells[index]))[0]] = intensity
    source.x.scatter_forward()
    return source


def _sample(u, p, v, time: float, data: dict[str, Any]) -> dict[str, float]:
    import ufl

    opening = _mouth_opening(u, data)
    pressure = _sample_point(p, np.array([0.0, data["crack_y"]]))
    length = _crack_length(v, data)
    exact_length = kgd_half_length(time, data["injection_rate"], data["e_prime"], data["k_prime"])
    exact_pressure = kgd_mouth_pressure(time, data["injection_rate"], data["e_prime"], data["k_prime"])
    exact_opening = kgd_mouth_opening(time, data["injection_rate"], data["e_prime"], data["k_prime"])
    balance_pressure = prebreakdown_pressure(time, data["injection_rate"], data["e_prime"], data["a_eff"])
    balance_opening = prebreakdown_mouth_opening(time, data["injection_rate"], data["e_prime"], data["a_eff"])
    return {
        "pressure": pressure,
        "opening": opening,
        "length": length,
        "pressure_exact": exact_pressure,
        "opening_exact": exact_opening,
        "length_exact": exact_length,
        "pressure_rel": _relative_error(pressure, exact_pressure),
        "opening_rel": _relative_error(opening, exact_opening),
        "pressure_sneddon": balance_pressure,
        "opening_sneddon": balance_opening,
        "pressure_sneddon_rel": _relative_error(pressure, balance_pressure),
    }


def _aperture_profile(u, measured_pressure: float, balance_pressure: float, data: dict[str, Any]):
    """Difference of uy on the first v=0 nodes above and below the crack, with x from the mouth 0 to a0.

    The reference is the full opening 2u+, and the half-length is a_eff. The shape error uses the numerical mouth pressure, and the volume-balance error uses the analytical pressure before breakdown.
    """
    uy = u.sub(1).collapse()
    comm = uy.function_space.mesh.comm
    parts = []
    for offset in (data["h_e"], -data["h_e"]):
        x_row, u_row = _horizontal_row(uy, data["crack_y"] + offset, 0.0, data["a0"])
        parts.append(comm.gather(
            np.column_stack((x_row, u_row)) if len(x_row) else np.zeros((0, 2)), root=0))
    nan = float("nan")
    if comm.rank != 0:
        return {"rows": [], "errors": {"opening_shape_l2": nan, "opening_balance_l2": nan}}
    upper, lower = _unique_row(parts[0]), _unique_row(parts[1])
    if len(upper) < 2 or len(upper) != len(lower) or not np.allclose(upper[:, 0], lower[:, 0]):
        raise RuntimeError("The sample points above and below the crack do not match.")
    x = upper[:, 0]
    opening = upper[:, 1] - lower[:, 1]
    shape = 2.0 * sneddon_half_opening(x, measured_pressure, data["a_eff"], data["young"], data["poisson"])
    balance = 2.0 * sneddon_half_opening(x, balance_pressure, data["a_eff"], data["young"], data["poisson"])
    return {
        "rows": [
            {"x": float(a), "opening": float(b), "opening_shape": float(c), "opening_balance": float(d)}
            for a, b, c, d in zip(x, opening, shape, balance)
        ],
        "errors": {
            "opening_shape_l2": relative_l2(opening, shape) if np.any(shape) else nan,
            "opening_balance_l2": relative_l2(opening, balance),
        },
    }


def _mouth_opening(u, data: dict[str, Any]) -> float:
    """Difference of uy one element above and below the mouth. This is the full opening, compared with the analytical w."""
    uy = u.sub(1).collapse()
    upper = _sample_point(uy, np.array([0.0, data["crack_y"] + data["h_e"]]))
    lower = _sample_point(uy, np.array([0.0, data["crack_y"] - data["h_e"]]))
    return upper - lower


def _crack_length(v, data: dict[str, Any]) -> float:
    """Equation (70). The numerator is the crack surface energy on the half-model, and the denominator is G_eff."""
    import ufl

    vv = ufl.min_value(ufl.max_value(v, 0.0), 1.0)
    c_n = crack_density_constant(data["n_power"])
    density = data["Gc"] / (4.0 * c_n) * (
        (1.0 - vv) ** data["n_power"] / data["ell"]
        + data["ell"] * ufl.dot(ufl.grad(vv), ufl.grad(vv))
    )
    surface = _integrate(v.function_space.mesh.comm, density * ufl.dx)
    return surface / data["g_eff"]


def _integrate(comm, integrand) -> float:
    from dolfinx import fem
    from mpi4py import MPI

    local = fem.assemble_scalar(fem.form(integrand))
    return float(comm.allreduce(local, op=MPI.SUM))


def _relative_error(value: float, exact: float) -> float:
    if abs(exact) <= 0.0:
        return float("nan")
    return abs(value - exact) / abs(exact)


def _write_fields(msh, u, p, v, time: float, output_dir: Path) -> None:
    from dolfinx.io import XDMFFile

    with XDMFFile(msh.comm, str(output_dir / "final_fields.xdmf"), "w") as handle:
        handle.write_mesh(msh)
        handle.write_function(u, time)
        handle.write_function(p, time)
        handle.write_function(v, time)
