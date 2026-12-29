"""V3: fixed stress on a prefabricated crack, with scalar weights.

The two scenarios share the rectangle of ARMA 25-498 Figures 1 and 4: width 30 m, height 15 m,
and a centered horizontal crack of length 6 m. The coordinate y still points upward. In their figures, x is measured downward from the top.
In consolidation the base is fixed, the top has p=0 and a pressure of 2 MPa, and the other edges are undrained.
In injection all four edges are rollers with p=0, and the source is at the crack center.

The phase field v=1 is intact. By default only the crack line is set to v_core. With core_band on, every node of the one-element crack core is 0,
so g=v^2=0 at the quadrature points. The mechanical stiffness may also take mechanics_floor, only so that the matrix can be factorized.
That floor does not enter any stabilization weight. The residual stiffness of L_k still comes only from k.
Irreversibility uses two conditions together: the history field H=max psi+, and v not exceeding the previous time step.
The history field alone does not hold the prefabricated crack, because g'(0)=0 and, with no load, the phase-field equation is solved by the intact state.

The storage modulus is first taken as the constant M=1/(phi c_f). When alpha_m=1 the grains are incompressible, and (alpha-phi)/k_s in preprint equation (41) is zero. M does not depend on the phase field, so the phase-field equation has no p^2 term.
The denominator of the stabilization weight is the plane-strain modulus K_dr=lambda+mu, not 3 k_m.
Both sides of the fixed-stress stabilization term use quadrature degree 4 on their own, so that combining them with the permeability term does not change the degree.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np

from mesh.factories import build_mesh, element_size
from solver.config import SOLVER_ONLY_WEIGHTS
from solver.kgd_analytics import plane_strain_modulus
from solver.weights import (
    compliance_floor,
    constant_weight,
    crack_density_constant,
    drained_moduli,
    initial_phase,
    stabilization_weight,
)


STEPS_COLUMNS = [
    "step", "time", "n_iter", "pressure_l2",
    "aperture_u_plus_l2", "aperture_opening_l2",
]
SCAN_COLUMNS = ["time", "x", "pressure", "phase", "displacement_y"]
HISTORY_COLUMNS = [
    "time", "n_iter", "n_outer", "capped",
    "point_pressure", "min_phase", "pressure_l2_norm",
]


def solve_v3(cfg: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    """Run one weight and one scenario, and write the step records, the scanline, and the crack-center pressure."""
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    comm.barrier()
    data = _problem_data(cfg)
    rows, scan, history = _integrate(cfg, data, output_dir)
    if comm.rank == 0:
        _write_csv(output_dir / "steps.csv", STEPS_COLUMNS, rows)
        _write_csv(output_dir / "scanline.csv", SCAN_COLUMNS, scan)
        _write_csv(output_dir / "history.csv", HISTORY_COLUMNS, history)
        print(
            f"[V3] scenario={data['scenario']} coupling={data['coupling']} "
            f"weight={data['weight']} "
            f"steps={len(rows)} max_iter={max(int(row['n_iter']) for row in rows)} "
            f"capped_steps={sum(int(item['capped']) for item in history)}",
            flush=True,
        )
    last = rows[-1]
    iterations = [int(row["n_iter"]) for row in rows]
    return {
        "n_iter": last["n_iter"],
        "pressure_l2": "",
        "displacement_l2": "",
        "aperture_u_plus_l2": "",
        "aperture_opening_l2": "",
        "max_n_iter": max(iterations),
        "mean_n_iter": sum(iterations) / len(iterations),
        "capped_steps": sum(int(item["capped"]) for item in history),
        "point_pressure": history[-1]["point_pressure"],
        "min_phase": history[-1]["min_phase"],
        "L0": data["L0"],
        "kappa": "" if data["kappa"] is None else data["kappa"],
        "L_crack": data["L_crack"],
        "weight_ratio": data["L_crack"] / data["L0"],
        "scenario": data["scenario"],
        "storage_modulus": data["storage_modulus"],
    }


def _problem_data(cfg: dict[str, Any]) -> dict[str, Any]:
    coupling = cfg.get("coupling", "fixed_stress")
    if coupling not in {"fixed_stress", "monolithic"}:
        raise ValueError("V3 runs fixed stress, and the fully coupled solve used to compare the pressure.")
    scenario = cfg.get("scenario", "consolidation")
    if scenario not in {"consolidation", "injection"}:
        raise ValueError("The V3 scenario must be consolidation or injection.")
    material, geometry = cfg["material"], cfg["geometry"]
    length, height = geometry.get("length"), geometry.get("height")
    if length is None or height is None:
        raise ValueError("V3 needs geometry.length and geometry.height.")
    crack, time_cfg = cfg["crack"], cfg["time"]
    dt, t_end = float(time_cfg["dt"]), float(time_cfg["t_end"])
    n_steps = int(round(t_end / dt))
    if n_steps < 1 or abs(n_steps * dt - t_end) > 1e-8 * max(dt, 1.0):
        raise ValueError("t_end must be a positive integer multiple of dt.")
    alpha = float(material["alpha_m"])
    if not math.isclose(alpha, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("V3 uses a constant storage modulus at alpha_m=1. Table 1 does not give a grain modulus.")
    moduli = drained_moduli(float(material["E"]), float(material["nu"]))
    storage = float(material["porosity"]) * float(material["fluid_compressibility"])
    if storage <= 0.0:
        raise ValueError("The storage coefficient phi c_f must be positive.")
    weight = cfg["weight"]
    name = weight["name"]
    ell = float(crack["ell"])
    h_e = element_size(cfg)
    if h_e > 0.5 * ell + 1e-14:
        print(
            f"[V3] warning: element size h={h_e:.3g} is larger than ell/2={0.5 * ell:.3g}, "
            "and the crack-core transition band is not resolved by the mesh.",
            flush=True,
        )
    g_floor = float(crack.get("g_floor", 1e-16))
    v_core = float(crack.get("v_core", 1e-3))
    kappa = _stabilization_floor(
        weight, float(material["E"]), float(material["nu"]), h_e,
        0.5 * (float(crack["x1"]) - float(crack["x0"])), moduli["K_dr"])
    L0 = constant_weight(alpha, moduli["K_dr"])
    L_crack = stabilization_weight(
        name, v_core, 0.0, alpha, moduli["K_dr"],
        weight.get("k"), weight.get("b"), g_floor, kappa,
    )
    perm_relax = float(cfg.get("solver", {}).get("perm_relax", 1.0))
    if not (0.0 < perm_relax <= 1.0):
        raise ValueError("solver.perm_relax must lie in (0, 1]. The value 1 means no relaxation.")
    perm_aitken = bool(cfg.get("solver", {}).get("perm_aitken", False))
    perm_anderson = bool(cfg.get("solver", {}).get("perm_anderson", False))
    if perm_aitken and perm_relax < 1.0:
        raise ValueError("Aitken relaxation is not combined with fixed under-relaxation.")
    if perm_anderson and (perm_relax < 1.0 or perm_aitken):
        raise ValueError("Anderson acceleration is not combined with fixed under-relaxation or Aitken.")
    newton_k = bool(cfg.get("solver", {}).get("newton_k", False))
    freeze_flags = (
        bool(cfg.get("solver", {}).get("freeze_permeability", False))
        or bool(cfg.get("solver", {}).get("freeze_closure", False))
        or bool(cfg.get("solver", {}).get("freeze_opening", False))
        or bool(cfg.get("solver", {}).get("freeze_normal", False))
    )
    if newton_k and coupling != "monolithic":
        raise ValueError("solver.newton_k is used only for the fully coupled solve.")
    if newton_k and (freeze_flags or perm_relax < 1.0 or perm_aitken or perm_anderson):
        raise ValueError("The Newton diagnostic is not combined with freeze switches, under-relaxation, Aitken, or Anderson.")
    newton_jac_opening = bool(cfg.get("solver", {}).get("newton_jac_opening", False))
    newton_jac_normal = bool(cfg.get("solver", {}).get("newton_jac_normal", False))
    if (newton_jac_opening or newton_jac_normal) and not newton_k:
        raise ValueError("Jacobian smoothing is used only for the Newton diagnostic.")
    newton_homotopy = bool(cfg.get("solver", {}).get("newton_homotopy", False))
    if newton_homotopy and not newton_k:
        raise ValueError("Permeability continuation is used only for the Newton diagnostic.")
    if newton_homotopy and (newton_jac_opening or newton_jac_normal):
        raise ValueError("The residual and the Jacobian of the continuation diagnostic must come from the same K.")
    picard_homotopy = bool(cfg.get("solver", {}).get("picard_homotopy", False))
    if picard_homotopy and coupling != "monolithic":
        raise ValueError("Picard continuation is used only for the fully coupled solve.")
    if picard_homotopy and (
        newton_k or freeze_flags or perm_relax < 1.0 or perm_aitken or perm_anderson
    ):
        raise ValueError("Picard continuation is not combined with Newton, freeze switches, or relaxation.")
    smooth_max = bool(cfg.get("solver", {}).get("smooth_max", False))
    smooth_max_eps = float(cfg.get("solver", {}).get("smooth_max_eps", 1.0e-8))
    if smooth_max and coupling != "monolithic":
        raise ValueError("The smooth-opening diagnostic is used only for the fully coupled solve.")
    if smooth_max and (
        newton_k or freeze_flags or perm_relax < 1.0 or perm_aitken
        or perm_anderson or picard_homotopy
    ):
        raise ValueError("The smooth-opening diagnostic is not combined with Newton, freeze switches, relaxation, or continuation.")
    if smooth_max and not (0.0 < smooth_max_eps < 1.0e-4):
        raise ValueError("The smooth-opening width must lie in (0, 1e-4) m.")
    return {
        "scenario": scenario,
        "coupling": coupling,
        "weight": name,
        "k": 0.0 if weight.get("k") is None else float(weight["k"]),
        "b": 0.0 if weight.get("b") is None else float(weight["b"]),
        "kappa": kappa,
        "moduli": moduli,
        "alpha": alpha,
        "storage_modulus": 1.0 / storage,
        "L0": L0,
        "L_crack": L_crack,
        "dt": dt,
        "n_steps": n_steps,
        "length": float(length),
        "height": float(height),
        "traction": 0.0 if scenario == "injection" else float(geometry["traction"]),
        "permeability": float(material["permeability"]),
        "viscosity": float(material["viscosity"]),
        "rel_tol": float(cfg["solver"]["rel_tol"]),
        "max_iter": int(cfg["solver"]["max_iter"]),
        "log_every": int(cfg["solver"].get("log_every", 0)),
        "reuse_mechanics": bool(cfg["solver"].get("reuse_mechanics", True)),
        "max_outer": int(cfg.get("phase", {}).get("max_outer", 3)),
        "x0": float(crack["x0"]),
        "x1": float(crack["x1"]),
        "crack_y": float(crack["y"]),
        "ell": ell,
        "xi": int(crack["xi"]),
        "n_power": int(crack.get("n", 2)),
        "Gc": float(crack["Gc"]),
        "v_core": v_core,
        "g_floor": g_floor,
        "core_band": bool(crack.get("core_band", False)),
        "mechanics_floor": float(crack.get("mechanics_floor", 0.0)),
        "permeability_normal": _permeability_normal_name(crack),
        "w0": float(crack["initial_aperture"]),
        "h_e": h_e,
        "injection_rate": float(cfg["injection"]["rate"]),
        "injection_radius": float(cfg["injection"]["radius"]),
        "freeze_permeability": bool(cfg.get("solver", {}).get("freeze_permeability", False)),
        "freeze_closure": bool(cfg.get("solver", {}).get("freeze_closure", False)),
        "freeze_opening": bool(cfg.get("solver", {}).get("freeze_opening", False)),
        "freeze_normal": bool(cfg.get("solver", {}).get("freeze_normal", False)),
        "newton_k": newton_k,
        "newton_jac_opening": newton_jac_opening,
        "newton_jac_normal": newton_jac_normal,
        "newton_homotopy": newton_homotopy,
        "perm_relax": perm_relax,
        "perm_aitken": perm_aitken,
        "perm_anderson": perm_anderson,
        "picard_homotopy": picard_homotopy,
        "smooth_max": smooth_max,
        "smooth_max_eps": smooth_max_eps,
    }


def _stabilization_floor(weight, young, poisson, h_e, half_length, K_dr):
    """Lkappa uses kappa from the configuration. Lstar uses kappa* = E' h_e/(4 a K_dr). The other weights have no kappa."""
    if weight["name"] == "Lkappa":
        return float(weight["kappa"])
    if weight["name"] == "Lstar":
        return compliance_floor(plane_strain_modulus(young, poisson), h_e, half_length, K_dr)
    return None


def _integrate(cfg: dict[str, Any], data: dict[str, Any], output_dir: Path):
    from dolfinx import fem
    from dolfinx.fem.petsc import LinearProblem
    import ufl

    if data["n_power"] != 2:
        raise ValueError("The first version implements only n=2 in the phase-field equation, where it is linear in v.")
    if data["xi"] < 1:
        raise ValueError("The permeability exponent xi must be >= 1.")
    msh = build_mesh(cfg)
    scalar = fem.functionspace(msh, ("Lagrange", 1))
    vector = fem.functionspace(msh, ("Lagrange", 1, (msh.geometry.dim,)))
    displacement_bc, pressure_bc, traction, ds = _boundary(msh, data, vector, scalar)
    u, u_n, u_lag = (fem.Function(vector, name="displacement"), fem.Function(vector), fem.Function(vector))
    p, p_n, p_lag = (fem.Function(scalar, name="pressure"), fem.Function(scalar), fem.Function(scalar))
    v = fem.Function(scalar, name="phase")
    v_ceiling = fem.Function(scalar)
    history = fem.Function(scalar, name="history")
    _initialize_phase(v, data)
    _copy(v_ceiling, v)
    broken, cells = _broken_cell_count(msh, v)
    if msh.comm.rank == 0:
        print(
            f"[V3] coupling={data['coupling']} scenario={data['scenario']} "
            f"weight={data['weight']}. "
            f"crack-core cells with all nodes 0: {broken}/{cells}, "
            f"core_band={data['core_band']} mechanics_floor={data['mechanics_floor']:.3g} "
            f"freeze_permeability={data['freeze_permeability']} "
            f"freeze_closure={data['freeze_closure']} "
            f"freeze_opening={data['freeze_opening']} "
            f"freeze_normal={data['freeze_normal']} "
            f"newton_k={data['newton_k']} "
            f"newton_jac_opening={data['newton_jac_opening']} "
            f"newton_jac_normal={data['newton_jac_normal']} "
            f"newton_homotopy={data['newton_homotopy']} "
            f"perm_relax={data['perm_relax']:.3g} "
            f"perm_aitken={data['perm_aitken']} "
            f"perm_anderson={data['perm_anderson']} "
            f"picard_homotopy={data['picard_homotopy']} "
            f"smooth_max={data['smooth_max']} "
            f"smooth_max_eps={data['smooth_max_eps']:.3g}",
            flush=True,
        )
    source = _injection_source(msh, data)
    trial_u, test_u = ufl.TrialFunction(vector), ufl.TestFunction(vector)
    trial_p, test_p = ufl.TrialFunction(scalar), ufl.TestFunction(scalar)
    trial_v, test_v = ufl.TrialFunction(scalar), ufl.TestFunction(scalar)
    # The diagnostic switches change only the fully coupled solve: after a freeze, the corresponding quantity stays at the previous time-step displacement during that step.
    # The fixed-stress path still uses the previous-iteration displacement and is not affected by these switches.
    freeze_perm = data["coupling"] == "monolithic" and data["freeze_permeability"]
    opening_state = u_n if freeze_perm or (
        data["coupling"] == "monolithic" and data["freeze_opening"]) else u_lag
    normal_state = u_n if freeze_perm or (
        data["coupling"] == "monolithic" and data["freeze_normal"]) else u_lag
    alpha_state = u_n if data["coupling"] == "monolithic" and data["freeze_closure"] else u_lag
    g_star, alpha_star, weight = _constitutive(v, alpha_state, data)
    permeability = _permeability(v, opening_state, data, normal_state)
    theta_picard = None
    if data["picard_homotopy"]:
        # At every linear step, K continues from the previous time-step displacement to the lagged displacement. theta=1 recovers the original Picard iteration.
        from dolfinx import default_scalar_type

        theta_picard = fem.Constant(msh, default_scalar_type(1.0))
        permeability = (
            (1.0 - theta_picard) * _permeability(v, u_n, data)
            + theta_picard * permeability
        )
    dt = data["dt"]
    modulus = data["storage_modulus"]
    # The stabilization term is integrated on its own. If it shares one dx with the permeability term, UFL changes the degree from the combined integrand,
    # and L p and L p_lag on the two sides do not cancel at convergence.
    dx_weight = ufl.dx(metadata={"quadrature_degree": 4})
    mass = (
        test_p * trial_p / (modulus * dt) * ufl.dx
        + test_p * weight * trial_p / dt * dx_weight
        + (1.0 / data["viscosity"]) * ufl.dot(
            permeability * ufl.grad(trial_p), ufl.grad(test_p)) * ufl.dx
    )
    pressure_rhs = (
        test_p * p_n / (modulus * dt) * ufl.dx
        + test_p * weight * p_lag / dt * dx_weight
        - alpha_star * test_p * (ufl.div(u_lag) - ufl.div(u_n)) / dt * ufl.dx
        + test_p * source * ufl.dx
    )
    strain_trial = ufl.sym(ufl.grad(trial_u))
    elastic = data["moduli"]["lambda"] * ufl.tr(strain_trial) * ufl.Identity(2) + 2.0 * data["moduli"]["mu"] * strain_trial
    momentum = ufl.inner(g_star * elastic, ufl.sym(ufl.grad(test_u))) * ufl.dx
    mechanics_rhs = (
        alpha_star * p * ufl.div(test_u) * ufl.dx
        + ufl.dot(traction, test_u) * ds
    )
    phase_form, phase_rhs = _phase_forms(trial_v, test_v, history, data)
    phase = LinearProblem(
        phase_form, phase_rhs, u=v, bcs=[],
        petsc_options_prefix="v3_phase_", petsc_options=_direct_options(),
    )
    if data["coupling"] == "monolithic" and data["newton_k"]:
        # The permeability in the residual uses the unknown displacement. The momentum, storage, and previous-time-step terms keep their original form.
        from dolfinx import default_scalar_type
        from dolfinx.fem.forms import derivative_block
        from dolfinx.fem.petsc import NonlinearProblem

        theta = fem.Constant(msh, default_scalar_type(1.0))
        if data["newton_homotopy"]:
            # The residual and the Jacobian use the same K(theta). theta=1 recovers the original K(u).
            permeability_u = (
                (1.0 - theta) * _permeability(v, u_n, data)
                + theta * _permeability(v, u, data)
            )
        else:
            permeability_u = _permeability(v, u, data)
        residual_u, residual_p = _newton_residual(
            u, p, u_n, p_n, v, test_u, test_p, traction, ds, source,
            g_star, alpha_star, permeability_u, data, modulus, dt)
        jacobian = None
        if data["newton_jac_opening"] or data["newton_jac_normal"]:
            # The residual keeps the original K. Only the Jacobian changes the kinks, and the discrete problem is unchanged.
            permeability_j = _permeability(
                v, u, data,
                smooth_opening=data["newton_jac_opening"],
                safe_normal=data["newton_jac_normal"],
            )
            jac_u, jac_p = _newton_residual(
                u, p, u_n, p_n, v, test_u, test_p, traction, ds, source,
                g_star, alpha_star, permeability_j, data, modulus, dt)
            jacobian = derivative_block([jac_u, jac_p], [u, p])
        coupled = NonlinearProblem(
            [residual_u, residual_p],
            [u, p],
            J=jacobian,
            bcs=[*displacement_bc, *pressure_bc],
            petsc_options_prefix="v3_mono_newton_",
            petsc_options=_newton_options(maxstep=1.0e20 if data["newton_homotopy"] else None),
        )
        if data["newton_homotopy"]:
            advance = lambda: _monolithic_homotopy(coupled, u, p, u_n, p_n, theta, data)
        else:
            advance = lambda: _monolithic_newton(coupled, u, p, data)
        phase_changed = None
    elif data["coupling"] == "monolithic":
        coupled = LinearProblem(
            [[momentum, -alpha_star * trial_p * ufl.div(test_u) * ufl.dx],
             [alpha_star * test_p * ufl.div(trial_u) / dt * ufl.dx, _mass_without_weight(
                 test_p, trial_p, permeability, data, modulus)]],
            [ufl.dot(traction, test_u) * ds,
             _pressure_history(test_p, p_n, u_n, alpha_star, source, data, modulus)],
            u=[u, p],
            bcs=[*displacement_bc, *pressure_bc],
            petsc_options_prefix="v3_mono_",
            petsc_options=_direct_options(),
        )
        if data["picard_homotopy"]:
            advance = lambda: _picard_homotopy(
                coupled, u, p, u_lag, p_lag, theta_picard, data)
        else:
            advance = lambda: _monolithic(coupled, u, p, u_lag, p_lag, data)
        phase_changed = None
    else:
        flow = LinearProblem(
            mass, pressure_rhs, u=p, bcs=pressure_bc,
            petsc_options_prefix="v3_flow_", petsc_options=_direct_options(),
        )
        mechanics = mechanics_problem(
            momentum, mechanics_rhs, u, displacement_bc, "v3_mech_", _direct_options(), data)
        advance = lambda: _fixed_stress(flow, mechanics, u, p, u_lag, p_lag, data)
        phase_changed = getattr(mechanics, "mark_stale", None)
    psi = _strain_energy(u, data)
    rows, scan, trace = [], [], []
    point = np.array([(data["x0"] + data["x1"]) / 2.0, data["crack_y"]])
    for step in range(1, data["n_steps"] + 1):
        n_iter, n_outer, capped = _stagger(
            advance, phase, v, v_ceiling, history, psi, data, phase_changed,
        )
        if capped and (data.get("newton_homotopy") or data.get("picard_homotopy")):
            # Unconverged displacement and pressure are not passed to the next time step.
            _copy(u, u_n)
            _copy(p, p_n)
            if msh.comm.rank == 0:
                print(f"[V3] step={step} did not converge; later time steps are stopped.", flush=True)
            point_pressure = _sample_point(p, point)
            min_phase = _global_min(v)
            pressure_norm = _l2(msh.comm, p ** 2 * ufl.dx)
            rows.append({
                "step": step, "time": step * dt, "n_iter": n_iter,
                "pressure_l2": "", "aperture_u_plus_l2": "", "aperture_opening_l2": "",
            })
            trace.append({
                "time": step * dt, "n_iter": n_iter, "n_outer": n_outer, "capped": 1,
                "point_pressure": point_pressure, "min_phase": min_phase,
                "pressure_l2_norm": pressure_norm,
            })
            scan.extend(_scanline(u, p, v, step * dt, data))
            break
        _copy(u_n, u)
        _copy(p_n, p)
        _copy(v_ceiling, v)
        point_pressure = _sample_point(p, point)
        min_phase = _global_min(v)
        pressure_norm = _l2(msh.comm, p ** 2 * ufl.dx)
        row = {
            "step": step,
            "time": step * dt,
            "n_iter": n_iter,
            "pressure_l2": "",
            "aperture_u_plus_l2": "",
            "aperture_opening_l2": "",
        }
        rows.append(row)
        trace.append({
            "time": step * dt,
            "n_iter": n_iter,
            "n_outer": n_outer,
            "capped": int(capped),
            "point_pressure": point_pressure,
            "min_phase": min_phase,
            "pressure_l2_norm": pressure_norm,
        })
        scan.extend(_scanline(u, p, v, step * dt, data))
        if msh.comm.rank == 0:
            print(
                f"[V3] step={step} t={step * dt:.4g} n_iter={n_iter} "
                f"outer={n_outer} capped={int(capped)} "
                f"point_p={point_pressure:.3e} min_v={min_phase:.3e}",
                flush=True,
            )
    _write_fields(msh, u, p, v, data["n_steps"] * dt, output_dir)
    return rows, scan, trace


def _newton_residual(
    u, p, u_n, p_n, v, test_u, test_p, traction, ds, source,
    g_star, alpha_star, permeability, data, modulus, dt,
):
    """Fully coupled residual. The caller chooses the permeability, and the momentum and storage terms keep their original form."""
    import ufl

    strain_u = ufl.sym(ufl.grad(u))
    stress_u = (
        data["moduli"]["lambda"] * ufl.tr(strain_u) * ufl.Identity(2)
        + 2.0 * data["moduli"]["mu"] * strain_u
    )
    residual_u = (
        ufl.inner(g_star * stress_u, ufl.sym(ufl.grad(test_u))) * ufl.dx
        - alpha_star * p * ufl.div(test_u) * ufl.dx
        - ufl.dot(traction, test_u) * ds
    )
    residual_p = (
        alpha_star * test_p * ufl.div(u) / dt
        + test_p * p / (modulus * dt)
        + (1.0 / data["viscosity"]) * ufl.dot(
            permeability * ufl.grad(p), ufl.grad(test_p))
        - test_p * p_n / (modulus * dt)
        - alpha_star * test_p * ufl.div(u_n) / dt
        - test_p * source
    ) * ufl.dx
    return residual_u, residual_p


def _mass_without_weight(test_p, trial_p, permeability, data, modulus):
    """Pressure block of the fully coupled solve. It has no fixed-stress stabilization term."""
    import ufl

    return (
        test_p * trial_p / (modulus * data["dt"])
        + (1.0 / data["viscosity"]) * ufl.dot(permeability * ufl.grad(trial_p), ufl.grad(test_p))
    ) * ufl.dx


def _pressure_history(test_p, p_n, u_n, alpha_star, source, data, modulus):
    """Right-hand side of the fully coupled solve: storage and volumetric strain from the previous time step, plus the source."""
    import ufl

    return (
        test_p * p_n / (modulus * data["dt"])
        + alpha_star * test_p * ufl.div(u_n) / data["dt"]
        + test_p * source
    ) * ufl.dx


def mechanics_problem(momentum, rhs, u, bcs, prefix, options, data):
    """With reuse_mechanics on, the matrix is factorized only after the phase field changes. With it off, the matrix is rebuilt at every iteration as a check."""
    from dolfinx.fem.petsc import LinearProblem
    from solver.linear import FactoredProblem

    problem = FactoredProblem if data.get("reuse_mechanics", True) else LinearProblem
    return problem(momentum, rhs, u=u, bcs=bcs, petsc_options_prefix=prefix, petsc_options=options)


def _stagger(advance, phase, v, v_ceiling, history, psi, data, phase_changed=None):
    """The inner loop solves (u, p), and then the phase field is solved once. v is projected back to the ceiling, so the prefabricated crack does not heal.

    phase_changed is called after every phase-field update and tells the mechanical problem to factorize the matrix again.
    The returned n_iter is the iteration count of the last inner loop. The sum over the outer loops is stored in data["step_total_iter"].
    """
    import ufl

    comm = v.function_space.mesh.comm
    n_iter = n_outer = 0
    capped = False
    data["step_total_iter"] = 0
    for outer in range(1, data["max_outer"] + 1):
        n_outer = outer
        n_iter, capped = advance()
        data["step_total_iter"] += n_iter
        if capped:
            # Unconverged displacement is not written into the history field and is not used to update the phase field.
            break
        _update_history(history, psi)
        phase.solve()
        _require_converged(phase, "phase field")
        _project_phase(v, v_ceiling)
        if phase_changed is not None:
            phase_changed()
        healed = _l2(comm, (v - v_ceiling) ** 2 * ufl.dx)
        ceiling_norm = _l2(comm, v_ceiling ** 2 * ufl.dx)
        if _relative(healed, ceiling_norm) < data["rel_tol"] or capped:
            break
    return n_iter, n_outer, capped


def _log_tag(data) -> str:
    return str(data.get("log_prefix") or "V3")


def _log_iteration(comm, kind: str, iteration: int, rel_p: float, rel_u: float, pressure_norm: float, data) -> None:
    every = int(data.get("log_every", 0))
    if every <= 0 or iteration % every != 0 or comm.rank != 0:
        return
    print(
        f"[{_log_tag(data)}] {kind} iter={iteration} rel_p={rel_p:.3e} rel_u={rel_u:.3e} ||p||={pressure_norm:.3e}",
        flush=True,
    )


def _monolithic_homotopy(problem, u, p, u_n, p_n, theta, data) -> tuple[int, bool]:
    """Continue from the frozen K(u_n) to K(u). On every stage the residual and the Jacobian use the same K."""
    from dolfinx import default_scalar_type

    total = 0
    saved_u = fem_copy(u)
    saved_p = fem_copy(p)
    for value in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        theta.value = default_scalar_type(value)
        n_iter, capped = _monolithic_newton(problem, u, p, data)
        total += n_iter
        if u.function_space.mesh.comm.rank == 0:
            print(
                f"[{_log_tag(data)}] homotopy theta={value:.1f} "
                f"iter={n_iter} capped={int(capped)}",
                flush=True,
            )
        if capped:
            _copy(u, saved_u)
            _copy(p, saved_p)
            return total, True
        _copy(saved_u, u)
        _copy(saved_p, p)
    return total, False


def fem_copy(source):
    from dolfinx import fem

    copied = fem.Function(source.function_space)
    _copy(copied, source)
    return copied


def _monolithic_newton(problem, u, p, data) -> tuple[int, bool]:
    """Assemble K(u) from the current displacement, and use SNES to find (u, p) with zero residual."""
    import ufl
    from dolfinx import fem

    comm = u.function_space.mesh.comm
    state = data.setdefault("_newton_monitor", {})
    if "u_prev" not in state:
        state["u_prev"] = fem.Function(u.function_space)
        state["p_prev"] = fem.Function(p.function_space)
        state["last"] = {"rel_p": math.inf, "rel_u": math.inf}

        def monitor(snes, iteration, residual_norm):
            u_prev = state["u_prev"]
            p_prev = state["p_prev"]
            pressure_change = _l2(comm, (p - p_prev) ** 2 * ufl.dx)
            displacement_change = _l2(comm, ufl.inner(u - u_prev, u - u_prev) * ufl.dx)
            pressure_norm = _l2(comm, p ** 2 * ufl.dx)
            displacement_norm = _l2(comm, ufl.inner(u, u) * ufl.dx)
            state["last"]["rel_p"] = _relative(pressure_change, pressure_norm)
            state["last"]["rel_u"] = _relative(displacement_change, displacement_norm)
            if int(data.get("log_every", 0)) > 0 and comm.rank == 0:
                ru, rp = _block_norms_from_vector(problem.b, comm)
                print(
                    f"[{_log_tag(data)}] Newton iter={iteration} "
                    f"residual={residual_norm:.3e} ru={ru:.3e} rp={rp:.3e} "
                    f"rel_p={state['last']['rel_p']:.3e} rel_u={state['last']['rel_u']:.3e} "
                    f"||p||={pressure_norm:.3e}",
                    flush=True,
                )
            if not (math.isfinite(residual_norm) and math.isfinite(pressure_norm)
                    and math.isfinite(displacement_norm)):
                raise FloatingPointError(f"Newton produced NaN or Inf at iteration {iteration}")
            _copy(u_prev, u)
            _copy(p_prev, p)

        problem.solver.setMonitor(monitor)
    _copy(state["u_prev"], u)
    _copy(state["p_prev"], p)
    state["last"] = {"rel_p": math.inf, "rel_u": math.inf}
    ru0, rp0 = _newton_block_residuals(problem, comm)
    residual0 = math.hypot(ru0, rp0)
    if comm.rank == 0 and int(data.get("log_every", 0)) > 0:
        print(
            f"[{_log_tag(data)}] Newton initial ru={ru0:.3e} rp={rp0:.3e}",
            flush=True,
        )
    problem.solve()
    reason = int(problem.solver.getConvergedReason())
    n_iter = int(problem.solver.getIterationNumber())
    residual = float(problem.solver.getFunctionNorm())
    ru, rp = _newton_block_residuals(problem, comm)
    last = state["last"]
    rtol, atol, _, _ = problem.solver.getTolerances()
    # If one block starts with a zero residual, the combined residual is used as the reference so that an already small residual is not judged as a failure.
    ref_u = ru0 if ru0 > 0.0 else residual0
    ref_p = rp0 if rp0 > 0.0 else residual0
    block_ok = (
        ru <= atol + rtol * ref_u
        and rp <= atol + rtol * ref_p
    )
    if comm.rank == 0:
        print(
            f"[{_log_tag(data)}] Newton finished iter={n_iter} reason={reason} "
            f"residual={residual:.3e} ru={ru:.3e} rp={rp:.3e} "
            f"rel_p={last['rel_p']:.3e} rel_u={last['rel_u']:.3e}",
            flush=True,
        )
    if not (math.isfinite(residual) and math.isfinite(ru) and math.isfinite(rp)):
        raise FloatingPointError("The Newton residual contains NaN or Inf")
    # The combined residual can be dominated by the pressure block. Both the displacement block and the pressure block must decrease.
    return n_iter, reason <= 0 or not block_ok


def _picard_homotopy(problem, u, p, u_lag, p_lag, theta, data) -> tuple[int, bool]:
    """Continue from the frozen K(u_n) to the K given by the lagged displacement. theta=1 recovers the original Picard iteration."""
    from dolfinx import default_scalar_type

    total = 0
    saved_u = fem_copy(u)
    saved_p = fem_copy(p)
    for value in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        theta.value = default_scalar_type(value)
        n_iter, capped = _monolithic(problem, u, p, u_lag, p_lag, data)
        total += n_iter
        if u.function_space.mesh.comm.rank == 0:
            print(
                f"[{_log_tag(data)}] picard homotopy theta={value:.1f} "
                f"iter={n_iter} capped={int(capped)}",
                flush=True,
            )
        if capped:
            _copy(u, saved_u)
            _copy(p, saved_p)
            return total, True
        _copy(saved_u, u)
        _copy(saved_p, p)
    return total, False


def _monolithic(problem, u, p, u_lag, p_lag, data) -> tuple[int, bool]:
    """The permeability uses the previous displacement. The same fully coupled system is solved until (u, p) no longer changes.

    When perm_relax=1, the next permeability still uses the displacement just solved, as in the original algorithm.
    When perm_relax<1, only the displacement used to update the permeability is under-relaxed. Convergence still uses the unrelaxed
    relative increments of pressure and displacement. After those increments pass, the unrelaxed displacement is checked once more to confirm that the iteration has returned to
    the original discrete problem rather than stopping on the relaxed lag.
    When perm_aitken is on, the relaxation factor is updated from two successive lagged residuals by the Aitken formula.
    When perm_anderson is on, the most recent lagged residuals are mixed by Anderson.
    """
    import ufl
    from dolfinx import fem

    comm = u.function_space.mesh.comm
    omega = float(data.get("perm_relax", 1.0))
    aitken = bool(data.get("perm_aitken", False))
    anderson = bool(data.get("perm_anderson", False))
    if not (0.0 < omega <= 1.0):
        raise ValueError("The permeability-displacement relaxation factor must lie in (0, 1].")
    u_prev = fem.Function(u.function_space)
    # Every time step starts from the current displacement. The permeability of the first step still uses the previous time-step displacement.
    _copy(u_lag, u)
    last_pressure = last_displacement = math.inf
    confirming = False
    residual_prev = None
    omega_prev = 1.0
    g_hist: list = []
    f_hist: list = []
    relaxed = aitken or anderson or omega < 1.0
    for iteration in range(1, data["max_iter"] + 1):
        _copy(u_prev, u)
        _copy(p_lag, p)
        problem.solve()
        _require_converged(problem, "fully coupled")
        pressure_change = _l2(comm, (p - p_lag) ** 2 * ufl.dx)
        displacement_change = _l2(comm, ufl.inner(u - u_prev, u - u_prev) * ufl.dx)
        pressure_norm = _l2(comm, p ** 2 * ufl.dx)
        displacement_norm = _l2(comm, ufl.inner(u, u) * ufl.dx)
        last_pressure = _relative(pressure_change, pressure_norm)
        last_displacement = _relative(displacement_change, displacement_norm)
        _log_iteration(comm, "fully coupled", iteration, last_pressure, last_displacement, pressure_norm, data)
        if not (math.isfinite(pressure_norm) and math.isfinite(displacement_norm)):
            if comm.rank == 0:
                print(f"[{_log_tag(data)}] fully coupled produced NaN or Inf at iteration {iteration}", flush=True)
            raise FloatingPointError(f"fully coupled diverged at iteration {iteration}")
        if last_pressure < data["rel_tol"] and last_displacement < data["rel_tol"]:
            if not relaxed or confirming:
                return iteration, False
            # The relaxed lagged displacement may still differ from the current solution. The next pass uses the unrelaxed displacement.
            _copy(u_lag, u)
            confirming = True
            g_hist.clear()
            f_hist.clear()
            continue
        confirming = False
        if anderson:
            g_hist.append(_owned_values(u))
            f_hist.append(_owned_values(u) - _owned_values(u_lag))
            mixed = _anderson_mix(g_hist, f_hist, comm)
            size = mixed.size
            u_lag.x.array[:size] = mixed
            u_lag.x.scatter_forward()
        elif aitken:
            residual = _owned_values(u) - _owned_values(u_lag)
            omega_now = _aitken_omega(residual, residual_prev, omega_prev, comm)
            if int(data.get("log_every", 0)) > 0 and comm.rank == 0:
                print(
                    f"[{_log_tag(data)}] Aitken iter={iteration} omega={omega_now:.3e}",
                    flush=True,
                )
            u_lag.x.array[:] = u_lag.x.array + omega_now * (u.x.array - u_lag.x.array)
            u_lag.x.scatter_forward()
            residual_prev = residual
            omega_prev = omega_now
        elif omega >= 1.0:
            _copy(u_lag, u)
        else:
            u_lag.x.array[:] = (1.0 - omega) * u_lag.x.array + omega * u.x.array
            u_lag.x.scatter_forward()
    if comm.rank == 0:
        print(
            f"[{_log_tag(data)}] fully coupled reached the cap {data['max_iter']}: "
            f"pressure increment {last_pressure:.3e}, displacement increment {last_displacement:.3e}",
            flush=True,
        )
    return data["max_iter"], True


def _fixed_stress(flow, mechanics, u, p, u_lag, p_lag, data) -> tuple[int, bool]:
    import ufl

    comm = u.function_space.mesh.comm
    last_pressure = last_displacement = math.inf
    for iteration in range(1, data["max_iter"] + 1):
        _copy(u_lag, u)
        _copy(p_lag, p)
        try:
            flow.solve()
            _require_converged(flow, "fixed-stress pressure")
        except Exception:
            if comm.rank == 0:
                print(f"[{_log_tag(data)}] fixed-stress pressure equation failed at iteration {iteration}", flush=True)
            raise
        try:
            mechanics.solve()
            _require_converged(mechanics, "fixed-stress displacement")
        except Exception:
            if comm.rank == 0:
                print(f"[{_log_tag(data)}] fixed-stress displacement equation failed at iteration {iteration}", flush=True)
            raise
        pressure_change = _l2(comm, (p - p_lag) ** 2 * ufl.dx)
        displacement_change = _l2(comm, ufl.inner(u - u_lag, u - u_lag) * ufl.dx)
        pressure_norm = _l2(comm, p ** 2 * ufl.dx)
        displacement_norm = _l2(comm, ufl.inner(u, u) * ufl.dx)
        last_pressure = _relative(pressure_change, pressure_norm)
        last_displacement = _relative(displacement_change, displacement_norm)
        _log_iteration(comm, "fixed stress", iteration, last_pressure, last_displacement, pressure_norm, data)
        if not (math.isfinite(pressure_norm) and math.isfinite(displacement_norm)):
            if comm.rank == 0:
                print(f"[{_log_tag(data)}] fixed stress produced NaN or Inf at iteration {iteration}", flush=True)
            raise FloatingPointError(f"fixed stress diverged at iteration {iteration}")
        if last_pressure < data["rel_tol"] and last_displacement < data["rel_tol"]:
            return iteration, False
    if comm.rank == 0:
        print(
            f"[{_log_tag(data)}] fixed stress reached the cap {data['max_iter']}: "
            f"pressure increment {last_pressure:.3e}, displacement increment {last_displacement:.3e}",
            flush=True,
        )
    return data["max_iter"], True


def _constitutive(v, u_lag, data: dict[str, Any]):
    """g_star, alpha_star, and L. They depend only on the frozen v and the previous displacement."""
    import ufl

    vv = ufl.min_value(ufl.max_value(v, 0.0), 1.0)
    g = vv * vv
    if data.get("alpha_closure", True):
        trace = ufl.tr(ufl.sym(ufl.grad(u_lag)))
        opened = ufl.conditional(ufl.ge(trace, 0.0), 1.0, 0.0)
    else:
        # When alpha_m<1, the closure test switches alpha cell by cell. A midline node of two soft crack-core rows can stretch only one row,
        # so storage counts only the stretched row while the true volume is unchanged. A crack that stays in compression turns the test off.
        opened = 1.0
    alpha = 1.0 - (g * opened + (1.0 - opened)) * (1.0 - data["alpha"])
    k, b = data["k"], data["b"]
    name = data["weight"]
    if name in SOLVER_ONLY_WEIGHTS:
        g_star, alpha_star = g, alpha
    elif name == "Lk":
        g_star, alpha_star = (1.0 - k) * g + k, alpha
    elif name == "Lmatch":
        beta = vv ** (1.0 + b)
        g_star, alpha_star = (1.0 - k) * g + k, data["alpha"] * beta
    else:
        raise ValueError(f"unsupported weight {name}")
    if data["mechanics_floor"] > 0.0:
        # The floor is added only to the mechanical matrix so that crack-core cells with v=0 can be factorized. It is not written into any L.
        g_star = ufl.max_value(g_star, data["mechanics_floor"])
    K_dr = data["moduli"]["K_dr"]
    if name == "L0":
        weight = data["L0"]
    elif name == "Lloc":
        weight = alpha ** 2 / (ufl.max_value(g, data["g_floor"]) * K_dr)
    elif name in {"Lkappa", "Lstar"}:
        # V5 passes Lstar as a fem.Constant and updates it from the crack length at every time step.
        weight = alpha ** 2 / (ufl.max_value(g, data["kappa"]) * K_dr)
    elif name == "Lk":
        weight = alpha ** 2 / (((1.0 - k) * g + k) * K_dr)
    else:
        ratio = ufl.conditional(
            ufl.lt(vv, 1e-12),
            1.0 if b == 0.0 and k == 0.0 else 0.0,
            (vv ** (2.0 + 2.0 * b)) / ufl.max_value((1.0 - k) * g + k, data["g_floor"]),
        )
        weight = data["alpha"] ** 2 * ratio / K_dr
    return g_star, alpha_star, weight


def _permeability(v, u_lag, data: dict[str, Any], u_normal=None,
                 smooth_opening=False, safe_normal=False):
    """K = K_m I + (1-v)^xi w^2/12 (I-n tensor n), with w not smaller than the prefabricated opening on the crack.

    The opening uses u_lag. The principal direction also uses u_lag by default. A diagnostic may use another displacement.
    smooth_opening and safe_normal are used only in the Newton Jacobian and do not change the default residual.
    When solver.smooth_max is on, max(w, 0) in the residual is replaced by the square-root smooth formula.
    """
    import ufl

    vv = ufl.min_value(ufl.max_value(v, 0.0), 1.0)
    strain = ufl.sym(ufl.grad(u_lag))
    intact = max(1.0 - data["v_core"], 1e-15)
    opening = data["w0"] * (1.0 - vv) / intact + data["h_e"] * ufl.tr(strain)
    if smooth_opening or data.get("smooth_max", False):
        # Square-root smoothing: positive everywhere and differentiable everywhere. The width is in meters.
        eps = 1.0e-8 if smooth_opening else float(data["smooth_max_eps"])
        opening = 0.5 * (opening + ufl.sqrt(opening * opening + eps * eps))
    else:
        opening = ufl.max_value(opening, 0.0)
    enhanced = (1.0 - vv) ** data["xi"] * opening * opening / 12.0
    if data.get("permeability_normal", "principal") == "ey":
        # Geometric normal of the horizontal prefabricated crack. With storage and alpha_m=1, the principal-strain normal flips in the transition band.
        normal = ufl.as_vector((0.0, 1.0))
    else:
        normal_strain = strain if u_normal is None else ufl.sym(ufl.grad(u_normal))
        normal = _principal_normal(normal_strain, safe=safe_normal)
    tangent = ufl.Identity(2) - ufl.outer(normal, normal)
    return data["permeability"] * ufl.Identity(2) + enhanced * tangent


def _permeability_normal_name(crack: dict[str, Any]) -> str:
    """principal uses the principal-strain direction. ey fixes the normal to e_y of the horizontal prefabricated crack."""
    name = str(crack.get("permeability_normal", "principal"))
    if name not in {"principal", "ey"}:
        raise ValueError("crack.permeability_normal must be principal or ey.")
    return name


def _principal_normal(strain, safe=False):
    """Direction of the maximum principal strain. When the shear strain can be neglected, the direction returns to the prefabricated-crack normal e_y."""
    import ufl

    e00, e11, e01 = strain[0, 0], strain[1, 1], strain[0, 1]
    difference = e00 - e11
    discriminant = ufl.sqrt(difference * difference + 4.0 * e01 * e01)
    if safe:
        # Used only in the Jacobian. At zero strain the vertical normal strain is raised by 1e-12 so that the principal direction returns to e_y
        # and the derivative of atan2 stays defined. The residual still uses the original fallback.
        difference = e00 - (e11 + 1.0e-12)
        theta = 0.5 * ufl.atan2(2.0 * e01, difference)
        return ufl.as_vector((ufl.cos(theta), ufl.sin(theta)))
    theta = 0.5 * ufl.atan2(2.0 * e01, difference)
    normal = ufl.as_vector((ufl.cos(theta), ufl.sin(theta)))
    fallback = ufl.as_vector((0.0, 1.0))
    return ufl.conditional(ufl.lt(discriminant, 1e-14), fallback, normal)


def _phase_forms(trial, test, history, data: dict[str, Any]):
    """For n=2 the phase-field equation is linear in v. The gradient term takes the positive sign of the energy variation."""
    import ufl

    c_n = crack_density_constant(data["n_power"])
    g_lin = 2.0 * (1.0 - data["k"]) if data["weight"] in {"Lk", "Lmatch"} else 2.0
    crack_mass = data["Gc"] / (4.0 * c_n) * data["n_power"] / data["ell"]
    crack_grad = data["Gc"] / (2.0 * c_n) * data["ell"]
    bilinear = (
        g_lin * history * trial * test
        + crack_mass * trial * test
        + crack_grad * ufl.dot(ufl.grad(trial), ufl.grad(test))
    ) * ufl.dx
    rhs = crack_mass * test * ufl.dx
    return bilinear, rhs


def _strain_energy(u, data: dict[str, Any]):
    """There is no volumetric-deviatoric split. The driving energy is the full linear elastic energy."""
    import ufl

    strain = ufl.sym(ufl.grad(u))
    lam, mu = data["moduli"]["lambda"], data["moduli"]["mu"]
    return 0.5 * lam * ufl.tr(strain) ** 2 + mu * ufl.inner(strain, strain)


def _initialize_phase(v, data: dict[str, Any]) -> None:
    space = v.function_space
    owned = space.dofmap.index_map.size_local
    coordinates = space.tabulate_dof_coordinates()[:owned]
    distance = _distance_to_segment(
        coordinates[:, 0], coordinates[:, 1], data["x0"], data["x1"], data["crack_y"])
    values = initial_phase(distance, data["ell"], data["v_core"])
    if data["core_band"]:
        # Every node within one element of the crack is set to zero, so the cells between them have all three nodes equal to 0.
        values = np.where(distance <= data["h_e"] + 1e-12, 0.0, values)
    v.x.array[:owned] = values
    v.x.scatter_forward()


def _broken_cell_count(msh, v) -> tuple[int, int]:
    """Cells whose three nodes are all 0. For P1, g=0 at the quadrature points of such a cell."""
    from mpi4py import MPI

    tdim = msh.topology.dim
    n_local = msh.topology.index_map(tdim).size_local
    dofmap = v.function_space.dofmap
    broken = 0
    for cell in range(n_local):
        dofs = dofmap.cell_dofs(cell)
        if max(abs(float(v.x.array[dof])) for dof in dofs) <= 1e-14:
            broken += 1
    return (
        int(msh.comm.allreduce(broken, op=MPI.SUM)),
        int(msh.comm.allreduce(n_local, op=MPI.SUM)),
    )


def _distance_to_segment(x, y, x0: float, x1: float, y_crack: float) -> np.ndarray:
    clamped = np.clip(np.asarray(x, dtype=float), min(x0, x1), max(x0, x1))
    return np.hypot(np.asarray(x, dtype=float) - clamped, np.asarray(y, dtype=float) - y_crack)


def _injection_source(msh, data: dict[str, Any]):
    """Spread Q uniformly over the cells near the crack center so that the integral equals Q. It is zero in consolidation."""
    from dolfinx import fem

    source = fem.Function(fem.functionspace(msh, ("DG", 0)))
    if data["scenario"] != "injection":
        return source
    tdim = msh.topology.dim
    geometry, nodes = msh.geometry.x, msh.geometry.dofmap
    n_local = msh.topology.index_map(tdim).size_local
    center = np.array([(data["x0"] + data["x1"]) / 2.0, data["crack_y"]])
    cells, areas, centroids = [], [], []
    for cell in range(n_local):
        vertices = geometry[nodes[cell]]
        area = 0.5 * abs(
            (vertices[1, 0] - vertices[0, 0]) * (vertices[2, 1] - vertices[0, 1])
            - (vertices[2, 0] - vertices[0, 0]) * (vertices[1, 1] - vertices[0, 1])
        )
        centroid = vertices.mean(axis=0)
        cells.append(cell)
        areas.append(area)
        centroids.append(centroid[:2])
    centroids = np.asarray(centroids) if centroids else np.zeros((0, 2))
    areas = np.asarray(areas, dtype=float)
    chosen = np.nonzero(np.linalg.norm(centroids - center, axis=1) <= data["injection_radius"])[0] if len(areas) else np.array([], dtype=int)
    if len(areas) and len(chosen) == 0:
        chosen = np.array([int(np.argmin(np.linalg.norm(centroids - center, axis=1)))])
    local_area = float(areas[chosen].sum()) if len(chosen) else 0.0
    from mpi4py import MPI
    total_area = msh.comm.allreduce(local_area, op=MPI.SUM)
    if total_area <= 0.0:
        raise RuntimeError("Injection found no supporting cells.")
    intensity = data["injection_rate"] / total_area
    dofmap = source.function_space.dofmap
    for index in chosen:
        source.x.array[dofmap.cell_dofs(int(cells[index]))[0]] = intensity
    source.x.scatter_forward()
    return source


def _boundary(msh, data: dict[str, Any], vector, scalar):
    from dolfinx import default_scalar_type, fem, mesh
    import ufl

    facet_dim = msh.topology.dim - 1
    length, height = data["length"], data["height"]
    left = mesh.locate_entities_boundary(msh, facet_dim, lambda x: np.isclose(x[0], 0.0))
    right = mesh.locate_entities_boundary(msh, facet_dim, lambda x: np.isclose(x[0], length))
    bottom = mesh.locate_entities_boundary(msh, facet_dim, lambda x: np.isclose(x[1], 0.0))
    top = mesh.locate_entities_boundary(msh, facet_dim, lambda x: np.isclose(x[1], height))
    zero = default_scalar_type(0.0)
    if data["scenario"] == "consolidation":
        # Figure 1: the base is fixed, and the top is drained and loaded in compression. Tensile stress is positive, and the outward-normal component of a compressive stress points downward.
        displacement_bc = [
            fem.dirichletbc(zero, fem.locate_dofs_topological(vector.sub(0), facet_dim, bottom), vector.sub(0)),
            fem.dirichletbc(zero, fem.locate_dofs_topological(vector.sub(1), facet_dim, bottom), vector.sub(1)),
        ]
        pressure_bc = [
            fem.dirichletbc(zero, fem.locate_dofs_topological(scalar, facet_dim, top), scalar),
        ]
        tagged = np.sort(top)
        traction_value = np.array([0.0, -data["traction"]], dtype=default_scalar_type)
    else:
        # Figure 4: rollers on all four edges, and p=0 on all four edges. The tangential displacement is free.
        vertical_sides = np.unique(np.concatenate((left, right)))
        horizontal_sides = np.unique(np.concatenate((bottom, top)))
        all_edges = np.unique(np.concatenate((vertical_sides, horizontal_sides)))
        displacement_bc = [
            fem.dirichletbc(zero, fem.locate_dofs_topological(vector.sub(0), facet_dim, vertical_sides), vector.sub(0)),
            fem.dirichletbc(zero, fem.locate_dofs_topological(vector.sub(1), facet_dim, horizontal_sides), vector.sub(1)),
        ]
        pressure_bc = [
            fem.dirichletbc(zero, fem.locate_dofs_topological(scalar, facet_dim, all_edges), scalar),
        ]
        tagged = np.sort(bottom)
        traction_value = np.array([0.0, 0.0], dtype=default_scalar_type)
    tags = mesh.meshtags(msh, facet_dim, tagged, np.ones(len(tagged), dtype=np.int32))
    ds = ufl.Measure("ds", domain=msh, subdomain_data=tags)
    traction = fem.Constant(msh, traction_value)
    return displacement_bc, pressure_bc, traction, ds(1)


def _update_history(history, psi) -> None:
    from dolfinx import fem

    space = history.function_space
    estimate = fem.Function(space)
    estimate.interpolate(fem.Expression(psi, space.element.interpolation_points))
    owned = space.dofmap.index_map.size_local
    history.x.array[:owned] = np.maximum(history.x.array[:owned], estimate.x.array[:owned])
    history.x.scatter_forward()


def _project_phase(v, ceiling) -> None:
    owned = v.function_space.dofmap.index_map.size_local
    v.x.array[:owned] = np.clip(
        np.minimum(v.x.array[:owned], ceiling.x.array[:owned]), 0.0, 1.0)
    v.x.scatter_forward()


def _scanline(u, p, v, time: float, data: dict[str, Any]):
    """Vertical line through the domain center. x is measured downward from the drained top, in the same direction as the horizontal axis of ARMA Figures 2 and 3."""
    uy = u.sub(1).collapse()
    x_target = 0.5 * data["length"]
    y_p, p_values = _nodal_vertical(p.function_space, p.x.array, x_target)
    y_v, v_values = _nodal_vertical(v.function_space, v.x.array, x_target)
    y_u, u_values = _nodal_vertical(uy.function_space, uy.x.array, x_target)
    if len(y_p) != len(y_v) or len(y_p) != len(y_u):
        raise RuntimeError("The three fields on the scanline do not have the same number of nodes.")
    location = data["height"] - y_p
    gathered = p.function_space.mesh.comm.gather(
        np.column_stack((location, p_values, v_values, u_values)), root=0)
    if p.function_space.mesh.comm.rank != 0:
        return []
    samples = np.vstack([part for part in gathered if len(part)])
    samples = samples[np.argsort(samples[:, 0])]
    _, unique = np.unique(np.round(samples[:, 0], decimals=10), return_index=True)
    samples = samples[np.sort(unique)]
    return [
        {
            "time": time,
            "x": float(x_value),
            "pressure": float(p_value),
            "phase": float(v_value),
            "displacement_y": float(u_value),
        }
        for x_value, p_value, v_value, u_value in samples
    ]


def _nodal_vertical(space, values, x_target: float):
    coordinates = space.tabulate_dof_coordinates()
    owned = space.dofmap.index_map.size_local
    points = coordinates[:owned]
    nodal = np.asarray(values)[:owned]
    if len(points) == 0:
        return np.zeros(0), np.zeros(0)
    x_line = points[np.argmin(np.abs(points[:, 0] - x_target)), 0]
    mask = np.isclose(points[:, 0], x_line)
    order = np.argsort(points[mask, 1])
    return points[mask, 1][order], nodal[mask][order]


def _sample_point(func, point: np.ndarray) -> float:
    space = func.function_space
    coordinates = space.tabulate_dof_coordinates()
    owned = space.dofmap.index_map.size_local
    if owned == 0:
        best = (1.0e300, 0.0)
    else:
        delta = coordinates[:owned, :2] - point
        index = int(np.argmin(np.einsum("ij,ij->i", delta, delta)))
        best = (float(np.linalg.norm(delta[index])), float(func.x.array[index]))
    gathered = space.mesh.comm.allgather(best)
    return min(gathered, key=lambda item: item[0])[1]


def _global_min(func) -> float:
    from mpi4py import MPI

    owned = func.function_space.dofmap.index_map.size_local
    local = float(np.min(func.x.array[:owned])) if owned else math.inf
    return float(func.function_space.mesh.comm.allreduce(local, op=MPI.MIN))


def _write_fields(msh, u, p, v, time: float, output_dir: Path) -> None:
    from dolfinx.io import XDMFFile

    with XDMFFile(msh.comm, str(output_dir / "final_fields.xdmf"), "w") as handle:
        handle.write_mesh(msh)
        handle.write_function(u, time)
        handle.write_function(p, time)
        handle.write_function(v, time)


def _owned_values(func):
    """Extract the degrees of freedom owned by this process, for the Aitken inner product."""
    space = func.function_space
    size = space.dofmap.index_map.size_local * space.dofmap.index_map_bs
    return np.array(func.x.array[:size], copy=True)


def _anderson_mix(g_hist, f_hist, comm, depth: int = 3):
    """Mix the most recent Picard residuals by Anderson. If the equation is ill-conditioned, return the latest displacement."""
    from mpi4py import MPI

    newest = g_hist[-1]
    depth = min(depth, len(f_hist) - 1)
    if depth < 1:
        return newest
    residual = f_hist[-1]
    columns = np.column_stack([residual - f_hist[-1 - i] for i in range(1, depth + 1)])
    gram = columns.T @ columns
    rhs = columns.T @ residual
    gram = comm.allreduce(gram, op=MPI.SUM)
    rhs = comm.allreduce(rhs, op=MPI.SUM)
    try:
        gamma = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        return newest
    if not np.all(np.isfinite(gamma)):
        return newest
    mixed = newest.copy()
    for i, coeff in enumerate(gamma, start=1):
        mixed -= coeff * (g_hist[-1] - g_hist[-1 - i])
    if not np.all(np.isfinite(mixed)):
        return newest
    return mixed


def _aitken_omega(residual, residual_prev, omega_prev: float, comm) -> float:
    """Update the relaxation factor from two successive lagged residuals. If the formula fails, return 0.5."""
    from mpi4py import MPI

    if residual_prev is None:
        return 1.0
    delta = residual - residual_prev
    denom = float(comm.allreduce(float(np.dot(delta, delta)), op=MPI.SUM))
    if denom < 1e-30:
        return omega_prev
    numer = float(comm.allreduce(float(np.dot(residual_prev, delta)), op=MPI.SUM))
    omega = -omega_prev * numer / denom
    if not math.isfinite(omega):
        return 0.5
    return min(1.5, max(0.05, omega))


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
        raise RuntimeError(f"{name} linear solve failed with PETSc convergence code {reason}.")


def _direct_options() -> dict[str, Any]:
    return {"ksp_type": "preonly", "pc_type": "lu", "ksp_error_if_not_converged": True}


def _block_norms_from_vector(vector, comm) -> tuple[float, float]:
    """Compute the Euclidean norms of the displacement block and the pressure block from the blocked residual vector."""
    from mpi4py import MPI

    owned, _ghost = vector.getAttr("_blocks")
    residual = vector.array
    ru_local = float(np.dot(residual[owned[0]:owned[1]], residual[owned[0]:owned[1]]))
    rp_local = float(np.dot(residual[owned[1]:owned[2]], residual[owned[1]:owned[2]]))
    ru = math.sqrt(max(float(comm.allreduce(ru_local, op=MPI.SUM)), 0.0))
    rp = math.sqrt(max(float(comm.allreduce(rp_local, op=MPI.SUM)), 0.0))
    return ru, rp


def _newton_block_residuals(problem, comm) -> tuple[float, float]:
    """Reassemble the residual from the current displacement and pressure, then take the norm of each block."""
    from dolfinx.fem.petsc import assign

    assign(problem.u, problem.x)
    problem.solver.computeFunction(problem.x, problem.b)
    return _block_norms_from_vector(problem.b, comm)


def _newton_options(maxstep: float | None = None) -> dict[str, Any]:
    """The Jacobian still uses a direct solver. If it does not converge, the reason is recorded and the task is not judged as failed immediately."""
    options = {
        "snes_type": "newtonls",
        "snes_linesearch_type": "bt",
        "snes_max_it": 50,
        "snes_error_if_not_converged": False,
        "ksp_type": "preonly",
        "pc_type": "lu",
        "ksp_error_if_not_converged": True,
    }
    if maxstep is not None:
        # Displacement is in meters and pressure is in pascals, so the default step-length cap of 1e8 would truncate a full Newton step.
        options["snes_linesearch_maxstep"] = maxstep
    return options


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
