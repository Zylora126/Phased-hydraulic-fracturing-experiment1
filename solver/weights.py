"""平面应变模量和 V1 用的常数稳定权重。

不导入 dolfinx。三个模量不能互相替换：

- K_bulk = λ + 2μ/3，三维排水体积模量。表 1 在 ν=0 时等于 E/3。
- K_dr = λ + μ，平面应变固定应力用的约化模量（Both 等，d=2）。
- M_v = λ + 2μ，一维固结解析解里的侧限模量。ν=0 时等于 E。

α_m=1 时，二维权重 L0 = α_m²/K_dr，三维写法 α²/(3 k_m) 在 k_m=K_bulk
时与 L0 相差常数 2。这个常数只应改变迭代次数。
"""
from __future__ import annotations

import math

import numpy as np


def drained_moduli(young: float, poisson: float) -> dict[str, float]:
    """由杨氏模量和泊松比给出 λ、μ 以及三个不可混用的模量。"""
    if poisson < 0.0 or poisson >= 0.5:
        raise ValueError(f"泊松比必须落在 [0, 0.5) 内，收到 {poisson}")
    if abs(poisson) < 1e-15:
        lam = 0.0
    else:
        lam = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    mu = young / (2.0 * (1.0 + poisson))
    return {
        "lambda": lam,
        "mu": mu,
        "K_dr": lam + mu,
        "K_bulk": lam + 2.0 * mu / 3.0,
        "M_v": lam + 2.0 * mu,
    }


def constant_weight(alpha_m: float, K_dr: float) -> float:
    """L0 = α_m² / K_dr。V1 的固定应力只用这一支。"""
    if K_dr <= 0.0:
        raise ValueError("K_dr 必须为正")
    return alpha_m ** 2 / K_dr


def volumetric_weight(alpha_m: float, K_bulk: float) -> float:
    """α_m² / (3 k_m)，k_m 取三维体积模量。只用于和 L0 做常数因子对照。"""
    if K_bulk <= 0.0:
        raise ValueError("K_bulk 必须为正")
    return alpha_m ** 2 / (3.0 * K_bulk)


def initial_phase(distance, ell: float, v_core: float):
    """预制缝的初始相场。缝线上为 v_core，向外按 1-exp(-d/ell) 升到 1。

    v_core 是缝线上的数值下限。取 0 会使穿过该节点的单元失去正定刚度。
    """
    if ell <= 0.0:
        raise ValueError("正则化长度 ell 必须为正")
    if not 0.0 <= v_core < 1.0:
        raise ValueError("v_core 必须落在 [0, 1) 内")
    distance = np.asarray(distance, dtype=float)
    rise = 1.0 - np.exp(-np.maximum(distance, 0.0) / ell)
    values = v_core + (1.0 - v_core) * rise
    if values.ndim == 0:
        return float(values)
    return values


def effective_half_length(a0: float, ell: float, h: float, c_n: float) -> float:
    """You–Yoshioka 2023 式 (68)。ℓ→0 时回到 a0。

    他们作图用的是 AT1。这里的 c_n 用当前相场模型自己的常数，不换成 AT1 的值。
    """
    if a0 <= 0.0 or ell <= 0.0 or h <= 0.0 or c_n <= 0.0:
        raise ValueError("a0、ell、h、c_n 都必须为正")
    correction = (math.pi * ell / 4.0) / (a0 * (h / (4.0 * c_n * ell) + 1.0))
    return a0 * (1.0 + correction)


def sneddon_half_opening(x, pressure: float, a_eff: float, young: float, poisson: float):
    """单侧法向位移 u⁺ = (2 p a_eff / E') sqrt(1-(x/a_eff)²)，E'=E/(1-ν²)。

    半长用有效长度 a_eff。|x|>a_eff 处为 0。开度参照是 2u⁺。
    """
    if a_eff <= 0.0:
        raise ValueError("a_eff 必须为正")
    if abs(poisson) >= 1.0:
        raise ValueError("泊松比的绝对值必须小于 1")
    e_prime = young / (1.0 - poisson * poisson)
    if e_prime <= 0.0:
        raise ValueError("平面应变模量 E' 必须为正")
    local = np.asarray(x, dtype=float)
    xi = np.abs(local) / a_eff
    opening = np.zeros(local.shape, dtype=float)
    inside = xi <= 1.0
    opening[inside] = (2.0 * pressure * a_eff / e_prime) * np.sqrt(1.0 - xi[inside] ** 2)
    if opening.ndim == 0:
        return float(opening)
    return opening


def relative_l2(values, reference) -> float:
    """离散相对 L2。分母是参照曲线自己的范数。"""
    numer = np.asarray(values, dtype=float) - np.asarray(reference, dtype=float)
    denom = float(np.sqrt(np.sum(np.asarray(reference, dtype=float) ** 2)))
    if denom <= 0.0:
        raise ValueError("参照曲线的 L2 范数为 0")
    return float(np.sqrt(np.sum(numer ** 2)) / denom)


def crack_density_constant(n: float) -> float:
    """c_n = ∫_0^1 (1-ω)^{n/2} dω = 2/(n+2)。n=2 时为 1/2。"""
    if n <= 0.0:
        raise ValueError("相场指数 n 必须为正")
    return 2.0 / (n + 2.0)


def degradation(v: float, k: float) -> float:
    """g(v)=v²；k>0 时为残余刚度 g_k=(1-k)v²+k。"""
    vv = min(1.0, max(0.0, float(v)))
    residual = max(0.0, float(k))
    return (1.0 - residual) * vv * vv + residual


def micromechanical_alpha(v: float, trace: float, alpha_m: float) -> float:
    """预印本式 (39)。H(0)=1。α_m=1 时恒为 1。"""
    g = degradation(v, 0.0)
    opened = 1.0 if trace >= 0.0 else 0.0
    closed = 1.0 - opened
    return 1.0 - (g * opened + closed) * (1.0 - alpha_m)


def compliance_floor(e_prime: float, h_e: float, half_length: float, K_dr: float) -> float:
    """按 Sneddon 缝柔度估出的稳定下限 κ* = E' h_e / (4 a K_dr)。

    缝内单元的体积应变约为 w/h_e，缝口全开度 w = 4 p a / E'，
    所以 ∂(tr ε)/∂p ≈ 4a/(E' h_e)。令 α²/(κ K_dr) 等于它（α=1）即得 κ*。
    这是量级估计，不是收敛定理。结果截在 (0, 1]。
    """
    if min(e_prime, h_e, half_length, K_dr) <= 0.0:
        raise ValueError("E'、h_e、半长和 K_dr 都必须为正")
    return min(1.0, e_prime * h_e / (4.0 * half_length * K_dr))


def stabilization_weight(
    name: str,
    v: float,
    trace: float,
    alpha_m: float,
    K_dr: float,
    k: float | None = None,
    b: float | None = None,
    g_floor: float = 1e-16,
    kappa: float | None = None,
) -> float:
    """标量权重。分母用平面应变 K_dr，不用 3k_m。

    Lloc 在 v=0 时用 g_floor 避免 0 作除数，对应的权重约为 1/g_floor 倍的完好值。
    Lkappa 和 Lstar 是 α²/(max(g, κ) K_dr)；Lstar 的 κ 由 compliance_floor 给出。
    Lmatch 在 v=0 且 k=0 时先取极限：b=0 为 1，b>0 为 0，不计算 0/0。
    """
    if K_dr <= 0.0:
        raise ValueError("K_dr 必须为正")
    if g_floor <= 0.0:
        raise ValueError("g_floor 必须为正")
    if name == "L0":
        return constant_weight(alpha_m, K_dr)
    vv = min(1.0, max(0.0, float(v)))
    residual = 0.0 if k is None else float(k)
    if name == "Lloc":
        alpha = micromechanical_alpha(vv, trace, alpha_m)
        return alpha ** 2 / (max(degradation(vv, 0.0), g_floor) * K_dr)
    if name in {"Lkappa", "Lstar"}:
        if kappa is None or not 0.0 < float(kappa) <= 1.0:
            raise ValueError(f"{name} 需要 0<κ≤1")
        alpha = micromechanical_alpha(vv, trace, alpha_m)
        return alpha ** 2 / (max(degradation(vv, 0.0), float(kappa)) * K_dr)
    if name == "Lk":
        if residual <= 0.0:
            raise ValueError("Lk 需要 k>0")
        alpha = micromechanical_alpha(vv, trace, alpha_m)
        return alpha ** 2 / (degradation(vv, residual) * K_dr)
    if name == "Lmatch":
        exponent = 0.0 if b is None else float(b)
        if vv <= 0.0 and residual == 0.0:
            ratio = 1.0 if exponent == 0.0 else 0.0
        else:
            ratio = vv ** (2.0 + 2.0 * exponent) / degradation(vv, residual)
        return (alpha_m ** 2) * ratio / K_dr
    raise ValueError(f"不支持的 weight.name={name!r}")


def coupling_coefficients(name: str, v: float, trace: float, alpha_m: float, k: float | None, b: float | None) -> tuple[float, float]:
    """动量方程里的 (g_star, α_star)。L0、Lloc、Lkappa、Lstar 共用 You 的本构。"""
    vv = min(1.0, max(0.0, float(v)))
    residual = 0.0 if k is None else float(k)
    if name in {"L0", "Lloc", "Lkappa", "Lstar"}:
        return degradation(vv, 0.0), micromechanical_alpha(vv, trace, alpha_m)
    if name == "Lk":
        return degradation(vv, residual), micromechanical_alpha(vv, trace, alpha_m)
    if name == "Lmatch":
        exponent = 0.0 if b is None else float(b)
        beta = vv ** (1.0 + exponent)
        return degradation(vv, residual), alpha_m * beta
    raise ValueError(f"不支持的 weight.name={name!r}")
