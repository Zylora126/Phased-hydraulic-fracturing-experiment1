"""V3：预制缝上的固定应力，四种标量权重。

两个场景共用 ARMA 25-498 图 1、图 4 的矩形：宽 30 m、高 15 m，
水平缝长 6 m，放在中心。坐标仍是 y 向上；他们图上的 x 从顶边向下。
固结的底边固定，顶边 p=0 并受 2 MPa 压力，其余边不排水。
注水四边都是辊轴，并且四边 p=0，源在缝中心。

相场 v=1 完好。默认只把缝线放到 v_core。core_band 打开后，缝核一整层单元的节点都是 0，
积分点上 g=v²=0。力学刚度可以另加 mechanics_floor，只为让矩阵可分解；
这个下限不进入任何稳定权重。L_k 的残余刚度仍然只来自 k。
不可逆用两件事一起做：历史场 H=max ψ⁺，以及 v 不超过上一时间步。
只靠历史场压不住预制缝，因为 g'(0)=0，没有载荷时相场方程的解是完好状态。

储存模量先取常数 M=1/(φ c_f)。α_m=1 时颗粒不可压，预印本式 (41)
里的 (α-φ)/k_s 为零。M 不随相场变化，相场方程里也就没有 p² 项。
稳定权重的分母是平面应变 K_dr=λ+μ，不是 3k_m。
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
    """跑完一个权重和一个场景，写出步记录、扫描线和缝中心压力。"""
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
            f"[V3] scenario={data['scenario']} weight={data['weight']} "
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
        raise ValueError("V3 只做固定应力，以及用来对照压力的全耦合。")
    scenario = cfg.get("scenario", "consolidation")
    if scenario not in {"consolidation", "injection"}:
        raise ValueError("V3 的 scenario 只能是 consolidation 或 injection。")
    material, geometry = cfg["material"], cfg["geometry"]
    length, height = geometry.get("length"), geometry.get("height")
    if length is None or height is None:
        raise ValueError("V3 需要 geometry.length 和 geometry.height。")
    crack, time_cfg = cfg["crack"], cfg["time"]
    dt, t_end = float(time_cfg["dt"]), float(time_cfg["t_end"])
    n_steps = int(round(t_end / dt))
    if n_steps < 1 or abs(n_steps * dt - t_end) > 1e-8 * max(dt, 1.0):
        raise ValueError("t_end 必须是 dt 的正整数倍。")
    alpha = float(material["alpha_m"])
    if not math.isclose(alpha, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("V3 按 α_m=1 取常数储存模量。表 1 没有颗粒模量。")
    moduli = drained_moduli(float(material["E"]), float(material["nu"]))
    storage = float(material["porosity"]) * float(material["fluid_compressibility"])
    if storage <= 0.0:
        raise ValueError("储存系数 φ c_f 必须为正。")
    weight = cfg["weight"]
    name = weight["name"]
    ell = float(crack["ell"])
    h_e = element_size(cfg)
    if h_e > 0.5 * ell + 1e-14:
        print(
            f"[V3] 警告：单元尺寸 h={h_e:.3g} 大于 ℓ/2={0.5 * ell:.3g}，"
            "缝核过渡带没有被网格分开。",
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
        "w0": float(crack["initial_aperture"]),
        "h_e": h_e,
        "injection_rate": float(cfg["injection"]["rate"]),
        "injection_radius": float(cfg["injection"]["radius"]),
    }


def _stabilization_floor(weight, young, poisson, h_e, half_length, K_dr):
    """Lkappa 取配置里的 κ；Lstar 取 κ* = E' h_e/(4 a K_dr)；其余权重没有 κ。"""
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
        raise ValueError("第一版相场方程只实现 n=2，这时它对 v 是线性的。")
    if data["xi"] < 1:
        raise ValueError("渗透率指数 ξ 必须 ≥ 1。")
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
            f"[V3] 节点全为 0 的缝核单元 {broken}/{cells}，"
            f"core_band={data['core_band']} mechanics_floor={data['mechanics_floor']:.3g}",
            flush=True,
        )
    source = _injection_source(msh, data)
    trial_u, test_u = ufl.TrialFunction(vector), ufl.TestFunction(vector)
    trial_p, test_p = ufl.TrialFunction(scalar), ufl.TestFunction(scalar)
    trial_v, test_v = ufl.TrialFunction(scalar), ufl.TestFunction(scalar)
    g_star, alpha_star, weight = _constitutive(v, u_lag, data)
    permeability = _permeability(v, u_lag, data)
    dt = data["dt"]
    modulus = data["storage_modulus"]
    mass = (
        test_p * trial_p / (modulus * dt)
        + test_p * weight * trial_p / dt
        + (1.0 / data["viscosity"]) * ufl.dot(permeability * ufl.grad(trial_p), ufl.grad(test_p))
    ) * ufl.dx
    pressure_rhs = (
        test_p * p_n / (modulus * dt)
        + test_p * weight * p_lag / dt
        - alpha_star * test_p * (ufl.div(u_lag) - ufl.div(u_n)) / dt
        + test_p * source
    ) * ufl.dx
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
    if data["coupling"] == "monolithic":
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


def _mass_without_weight(test_p, trial_p, permeability, data, modulus):
    """全耦合的压力块。没有固定应力的稳定项。"""
    import ufl

    return (
        test_p * trial_p / (modulus * data["dt"])
        + (1.0 / data["viscosity"]) * ufl.dot(permeability * ufl.grad(trial_p), ufl.grad(test_p))
    ) * ufl.dx


def _pressure_history(test_p, p_n, u_n, alpha_star, source, data, modulus):
    """全耦合右端：上一时间步的储存和体积应变，加上源。"""
    import ufl

    return (
        test_p * p_n / (modulus * data["dt"])
        + alpha_star * test_p * ufl.div(u_n) / data["dt"]
        + test_p * source
    ) * ufl.dx


def mechanics_problem(momentum, rhs, u, bcs, prefix, options, data):
    """reuse_mechanics 打开时矩阵只在相场变化后分解；关闭时每次迭代重组，用来核对。"""
    from dolfinx.fem.petsc import LinearProblem
    from solver.linear import FactoredProblem

    problem = FactoredProblem if data.get("reuse_mechanics", True) else LinearProblem
    return problem(momentum, rhs, u=u, bcs=bcs, petsc_options_prefix=prefix, petsc_options=options)


def _stagger(advance, phase, v, v_ceiling, history, psi, data, phase_changed=None):
    """内层把 (u, p) 解完，随后解一次相场。v 被投影回天花板，预制缝不会愈合。

    phase_changed 在每次相场更新后调用，通知力学问题重新分解矩阵。
    返回的 n_iter 是最后一次内层的迭代数；各次外层之和记在 data["step_total_iter"]。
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
            # 未收敛的位移不写入历史场，也不用来改相场。
            break
        _update_history(history, psi)
        phase.solve()
        _require_converged(phase, "相场")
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


def _monolithic(problem, u, p, u_lag, p_lag, data) -> tuple[int, bool]:
    """渗透率用上一次位移。反复解同一个全耦合系统，直到 (u, p) 不再变。"""
    import ufl

    comm = u.function_space.mesh.comm
    last_pressure = last_displacement = math.inf
    for iteration in range(1, data["max_iter"] + 1):
        _copy(u_lag, u)
        _copy(p_lag, p)
        problem.solve()
        _require_converged(problem, "全耦合")
        pressure_change = _l2(comm, (p - p_lag) ** 2 * ufl.dx)
        displacement_change = _l2(comm, ufl.inner(u - u_lag, u - u_lag) * ufl.dx)
        pressure_norm = _l2(comm, p ** 2 * ufl.dx)
        displacement_norm = _l2(comm, ufl.inner(u, u) * ufl.dx)
        last_pressure = _relative(pressure_change, pressure_norm)
        last_displacement = _relative(displacement_change, displacement_norm)
        _log_iteration(comm, "全耦合", iteration, last_pressure, last_displacement, pressure_norm, data)
        if last_pressure < data["rel_tol"] and last_displacement < data["rel_tol"]:
            return iteration, False
    if comm.rank == 0:
        print(
            f"[{_log_tag(data)}] 全耦合达到上限 {data['max_iter']}："
            f"压力增量 {last_pressure:.3e}，位移增量 {last_displacement:.3e}",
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
            _require_converged(flow, "固定应力压力")
        except Exception:
            if comm.rank == 0:
                print(f"[{_log_tag(data)}] 固定应力压力方程在第 {iteration} 次失败", flush=True)
            raise
        try:
            mechanics.solve()
            _require_converged(mechanics, "固定应力位移")
        except Exception:
            if comm.rank == 0:
                print(f"[{_log_tag(data)}] 固定应力位移方程在第 {iteration} 次失败", flush=True)
            raise
        pressure_change = _l2(comm, (p - p_lag) ** 2 * ufl.dx)
        displacement_change = _l2(comm, ufl.inner(u - u_lag, u - u_lag) * ufl.dx)
        pressure_norm = _l2(comm, p ** 2 * ufl.dx)
        displacement_norm = _l2(comm, ufl.inner(u, u) * ufl.dx)
        last_pressure = _relative(pressure_change, pressure_norm)
        last_displacement = _relative(displacement_change, displacement_norm)
        _log_iteration(comm, "固定应力", iteration, last_pressure, last_displacement, pressure_norm, data)
        if not (math.isfinite(pressure_norm) and math.isfinite(displacement_norm)):
            if comm.rank == 0:
                print(f"[{_log_tag(data)}] 固定应力在第 {iteration} 次出现 NaN 或 Inf", flush=True)
            raise FloatingPointError(f"固定应力在第 {iteration} 次迭代发散")
        if last_pressure < data["rel_tol"] and last_displacement < data["rel_tol"]:
            return iteration, False
    if comm.rank == 0:
        print(
            f"[{_log_tag(data)}] 固定应力达到上限 {data['max_iter']}："
            f"压力增量 {last_pressure:.3e}，位移增量 {last_displacement:.3e}",
            flush=True,
        )
    return data["max_iter"], True


def _constitutive(v, u_lag, data: dict[str, Any]):
    """g_star、α_star 和 L。都只依赖已冻结的 v 和上一次位移。"""
    import ufl

    vv = ufl.min_value(ufl.max_value(v, 0.0), 1.0)
    g = vv * vv
    if data.get("alpha_closure", True):
        trace = ufl.tr(ufl.sym(ufl.grad(u_lag)))
        opened = ufl.conditional(ufl.ge(trace, 0.0), 1.0, 0.0)
    else:
        # α_m<1 时闭合判据逐单元切换 α，两排软缝核的中线节点可以只拉伸一排，
        # 储流量只计被拉伸的一排，真实体积却不变。持续受压的缝关掉判据。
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
        raise ValueError(f"不支持的权重 {name}")
    if data["mechanics_floor"] > 0.0:
        # 只垫力学矩阵，好让 v=0 的缝核单元可以分解。不写入任何 L。
        g_star = ufl.max_value(g_star, data["mechanics_floor"])
    K_dr = data["moduli"]["K_dr"]
    if name == "L0":
        weight = data["L0"]
    elif name == "Lloc":
        weight = alpha ** 2 / (ufl.max_value(g, data["g_floor"]) * K_dr)
    elif name in {"Lkappa", "Lstar"}:
        # V5 的 Lstar 传入 fem.Constant，每个时间步按缝长更新。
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


def _permeability(v, u_lag, data: dict[str, Any]):
    """K = K_m I + (1-v)^ξ w²/12 (I-n⊗n)，w 不小于预制开度在缝上的值。"""
    import ufl

    vv = ufl.min_value(ufl.max_value(v, 0.0), 1.0)
    strain = ufl.sym(ufl.grad(u_lag))
    intact = max(1.0 - data["v_core"], 1e-15)
    opening = data["w0"] * (1.0 - vv) / intact + data["h_e"] * ufl.tr(strain)
    opening = ufl.max_value(opening, 0.0)
    enhanced = (1.0 - vv) ** data["xi"] * opening * opening / 12.0
    normal = _principal_normal(strain)
    tangent = ufl.Identity(2) - ufl.outer(normal, normal)
    return data["permeability"] * ufl.Identity(2) + enhanced * tangent


def _principal_normal(strain):
    """最大主应变方向。剪应变可以忽略时退回预制缝的法向 e_y。"""
    import ufl

    e00, e11, e01 = strain[0, 0], strain[1, 1], strain[0, 1]
    difference = e00 - e11
    discriminant = ufl.sqrt(difference * difference + 4.0 * e01 * e01)
    theta = 0.5 * ufl.atan2(2.0 * e01, difference)
    normal = ufl.as_vector((ufl.cos(theta), ufl.sin(theta)))
    fallback = ufl.as_vector((0.0, 1.0))
    return ufl.conditional(ufl.lt(discriminant, 1e-14), fallback, normal)


def _phase_forms(trial, test, history, data: dict[str, Any]):
    """n=2 时相场方程对 v 线性。梯度项取能量变分的正号。"""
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
    """未做体积–偏差分解，驱动能用完整的线弹性能。"""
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
        # 距离不超过一个单元的节点全部置零，夹在中间的单元三个节点都是 0。
        values = np.where(distance <= data["h_e"] + 1e-12, 0.0, values)
    v.x.array[:owned] = values
    v.x.scatter_forward()


def _broken_cell_count(msh, v) -> tuple[int, int]:
    """三个节点都是 0 的单元。P1 在这种单元的积分点上 g=0。"""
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
    """把 Q 均匀铺到缝中心附近的单元上，使积分等于 Q。固结时为零。"""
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
        raise RuntimeError("注水没有找到承载单元。")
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
        # 图 1：底边固定，顶边排水并受压。拉应力为正，压应力的外法向分量向下。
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
        # 图 4：四边辊轴，四边 p=0。切向自由。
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
    """过域中心的竖直线。x 从排水顶边向下量，与 ARMA 图 2、图 3 的横轴同一方向。"""
    uy = u.sub(1).collapse()
    x_target = 0.5 * data["length"]
    y_p, p_values = _nodal_vertical(p.function_space, p.x.array, x_target)
    y_v, v_values = _nodal_vertical(v.function_space, v.x.array, x_target)
    y_u, u_values = _nodal_vertical(uy.function_space, uy.x.array, x_target)
    if len(y_p) != len(y_v) or len(y_p) != len(y_u):
        raise RuntimeError("扫描线上三个场的节点数不一致。")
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
        raise RuntimeError(f"{name}线性求解失败，PETSc 收敛码 {reason}。")


def _direct_options() -> dict[str, Any]:
    return {"ksp_type": "preonly", "pc_type": "lu", "ksp_error_if_not_converged": True}


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
