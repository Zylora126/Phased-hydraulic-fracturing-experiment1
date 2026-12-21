"""V5：You–Yoshioka 2023 第 4.4 节的韧性主导 KGD。

图 11 是半模型，45 m × 120 m。左边是对称边，只约束 ux，不设 p=0，
缝口注入 Q/2。上、右、下三边辊轴且 p=0。初始缝从左边中点伸进域内 2 m。
流体不可压、φ_m=0、c_f=0，储存项为 0。缝宽进渗透率时用式 (44)，w = h_e tr(ε)。
相场仍是本模型的 n=2，c_n=1/2，不改成他们 Sneddon 图里的 AT1。

达到迭代上限时记录并继续，不把顶满当成任务失败。
解析半长从 0 起算，网格上的初始缝长是 2 m，早期两者本来就不会重合。
破裂前缝长不变，history.csv 另记 Sneddon 体积平衡的压力和缝口开度，用 a_eff 计算。

scenario="sneddon_injection" 是 V4b：同一几何，G_c 取很大，缝不扩展。
缝口压力对照体积平衡解，开度剖面对照 Sneddon 椭圆，迭代次数和缝宽来自同一次计算。
开度剖面给两个误差：按数值缝口压力的 Sneddon（只看形状，不受滤失影响），
以及按体积平衡压力的 Sneddon（滤失和缝尖外的体积都算进误差）。

freeze_in_step 打开时，渗透率里的缝宽和 α 的张开判据改用上一时间步的位移。
第一步的 u_n=0，缝内渗透率只剩 K_m，所以默认关闭。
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
    _permeability,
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
        # κ* 随缝长变小。流动矩阵每次迭代都重组，改常数即可生效。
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
    stabilization = _weight_term(test_p, trial_p, weight, dt_const)
    mass = mobility if stabilization is None else stabilization + mobility
    coupling = -alpha_star * test_p * (ufl.div(u_lag) - ufl.div(u_n)) / dt_const * ufl.dx
    source_term = test_p * source * ufl.dx
    held = _weight_term(test_p, p_lag, weight, dt_const)
    pressure_rhs = coupling + source_term if held is None else held + coupling + source_term
    strain_trial = ufl.sym(ufl.grad(trial_u))
    lam, mu = data["moduli"]["lambda"], data["moduli"]["mu"]
    elastic = lam * ufl.tr(strain_trial) * ufl.Identity(2) + 2.0 * mu * strain_trial
    momentum = ufl.inner(g_star * elastic, ufl.sym(ufl.grad(test_u))) * ufl.dx
    mechanics_rhs = alpha_star * p * ufl.div(test_u) * ufl.dx
    phase_form, phase_rhs = _phase_forms(trial_v, test_v, history, data)
    options = _direct_options()
    flow = LinearProblem(
        mass, pressure_rhs, u=p, bcs=pressure_bc,
        petsc_options_prefix="v5_flow_", petsc_options=options,
    )
    mechanics = mechanics_problem(
        momentum, mechanics_rhs, u, displacement_bc, "v5_mech_", options, data)
    phase = LinearProblem(
        phase_form, phase_rhs, u=v, bcs=[],
        petsc_options_prefix="v5_phase_", petsc_options=options,
    )
    advance = lambda: _fixed_stress(flow, mechanics, u, p, u_lag, p_lag, data)
    psi = _strain_energy(u, data)
    tag = data["log_prefix"]
    if msh.comm.rank == 0:
        cells = msh.topology.index_map(msh.topology.dim).size_global
        print(
            f"[{tag}] scenario={data['scenario']} 半模型 {data['length']:.4g} m × {data['height']:.4g} m，"
            f"{cells} 个单元，h={data['h_e']:.4g}，初始缝 {data['a0']:.4g} m，a_eff={data['a_eff']:.4g}，"
            f"ℓ/h={data['ell'] / data['h_e']:.4g}，M={data['viscosity_number']:.3e}，"
            f"破裂约在 t={data['breakdown_time']:.3g} s，共 {len(data['steps'])} 步，"
            f"算到 t={sum(data['steps']):.4g} s，迭代上限 {data['max_iter']}，"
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
            advance, phase, v, v_ceiling, history, psi, data,
            getattr(mechanics, "mark_stale", None))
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
                f" 形状误差={sample['opening_shape_l2']:.3e} 体积平衡误差={sample['opening_balance_l2']:.3e}"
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
        raise ValueError("V5 的域、初始缝长和网格必须为正。")
    if a0 >= length:
        raise ValueError("初始缝长必须小于半模型的宽度。")
    h_e = element_size(cfg)
    ell = float(crack["ell"])
    n_power = int(crack.get("n", 2))
    if n_power != 2:
        raise ValueError("V5 的相场和其余算例一样用 n=2。")
    xi = float(crack["xi"])
    if xi < 1.0:
        raise ValueError("渗透率指数 ξ 必须 ≥ 1。")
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
        raise ValueError(f"V5 的 scenario 只能是 {sorted(SCENARIOS)}。")
    steps = time_steps(
        float(timing["first_dt"]), int(timing["first_steps"]),
        float(timing["dt"]), float(timing["t_end"]),
    )
    if not steps:
        raise ValueError("V5 至少需要一个时间步。")
    a_eff = effective_half_length(a0, ell, h_e, c_n)
    kappa = _stabilization_floor(
        weight, float(material["E"]), float(material["nu"]), h_e, a0, moduli["K_dr"])
    return {
        "scenario": scenario,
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
    """L0 在 α_m=0 时稳定系数是 Python 的 0，不能单独乘到 dx 上。"""
    import ufl
    from ufl.core.expr import Expr

    if isinstance(weight, Expr):
        return test_p * (weight / dt_const) * trial_or_function * ufl.dx
    if float(weight) == 0.0:
        return None
    return test_p * (float(weight) / dt_const) * trial_or_function * ufl.dx


def _boundary(msh, data: dict[str, Any], vector, scalar):
    """图 11：四边辊轴。p=0 在上、右、下三边，左边是不排水的对称边。"""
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
    """把 Q/2 铺到缝口附近的单元上，积分等于 Q/2。"""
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
        raise RuntimeError("缝口注水没有找到承载单元。")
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
    """缝上下第一排 v=0 节点的 uy 之差，x 从缝口 0 到 a0。

    参照是全开度 2u⁺，半长用 a_eff。形状误差用数值缝口压力，体积平衡误差用破裂前的解析压力。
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
        raise RuntimeError("缝上下两侧的采样点不一致。")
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
    """缝口上下相距一个单元的 uy 之差。这是全开度，对解析的 w。"""
    uy = u.sub(1).collapse()
    upper = _sample_point(uy, np.array([0.0, data["crack_y"] + data["h_e"]]))
    lower = _sample_point(uy, np.array([0.0, data["crack_y"] - data["h_e"]]))
    return upper - lower


def _crack_length(v, data: dict[str, Any]) -> float:
    """式 (70)。分子是半模型上的裂缝表面能，分母是 G_eff。"""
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
