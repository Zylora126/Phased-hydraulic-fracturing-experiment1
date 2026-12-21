"""韧性主导、不滤失的 KGD 半长、缝口压力和缝口开度。

不导入 dolfinx。半长来自均匀压力的 Sneddon 缝、K_I = K_Ic 和体积守恒。
K' = sqrt(32 G_eff E' / π)，与 You–Yoshioka 2023 式 (71) 的定义相同。
G_eff 用式 (69)。无量纲粘度是式 (71)：M = (μ' Q / E') (E' / K')^4，μ' = 12μ。
他们给出的 M = 3.8e-7 用的是其作图时的 c_n。这里 c_n 用本模型 n=2 的 1/2。
"""
from __future__ import annotations

import math


def plane_strain_modulus(young: float, poisson: float) -> float:
    if abs(poisson) >= 1.0:
        raise ValueError("泊松比的绝对值必须小于 1")
    modulus = young / (1.0 - poisson * poisson)
    if modulus <= 0.0:
        raise ValueError("平面应变模量 E' 必须为正")
    return modulus


def effective_fracture_energy(gc: float, h: float, ell: float, c_n: float) -> float:
    """式 (69)：G_eff = G_c (1 + h / (4 c_n ℓ))。"""
    if gc <= 0.0 or h <= 0.0 or ell <= 0.0 or c_n <= 0.0:
        raise ValueError("G_c、h、ell、c_n 都必须为正")
    return gc * (1.0 + h / (4.0 * c_n * ell))


def toughness_prime(g_eff: float, e_prime: float) -> float:
    """K' = sqrt(32 G_eff E' / π)。"""
    if g_eff <= 0.0 or e_prime <= 0.0:
        raise ValueError("G_eff 和 E' 都必须为正")
    return math.sqrt(32.0 * g_eff * e_prime / math.pi)


def dimensionless_viscosity(viscosity: float, injection: float, e_prime: float, k_prime: float) -> float:
    """式 (71)。M < 3.4e-3 时论文把扩展视为韧性主导。"""
    if viscosity < 0.0 or injection <= 0.0 or k_prime <= 0.0:
        raise ValueError("粘度不能为负，注入率和 K' 必须为正")
    mu_prime = 12.0 * viscosity
    return (mu_prime * injection / e_prime) * (e_prime / k_prime) ** 4


def kgd_half_length(time: float, injection: float, e_prime: float, k_prime: float) -> float:
    """从注入点量起的半长。t=0 时为 0，不是网格上的初始缝长。"""
    if time < 0.0:
        raise ValueError("时间不能为负")
    if time == 0.0:
        return 0.0
    factor = e_prime * injection * time * 2.0 * math.sqrt(2.0) / (math.pi * k_prime)
    return factor ** (2.0 / 3.0)


def kgd_mouth_pressure(time: float, injection: float, e_prime: float, k_prime: float) -> float:
    """缝口净压力。K_I = p sqrt(π L) = K_Ic。"""
    length = kgd_half_length(time, injection, e_prime, k_prime)
    if length <= 0.0:
        raise ValueError("t=0 时韧性主导解的压力无界，不在这里取值")
    k_ic = k_prime * math.sqrt(math.pi / 32.0)
    return k_ic / math.sqrt(math.pi * length)


def kgd_mouth_opening(time: float, injection: float, e_prime: float, k_prime: float) -> float:
    """缝口全开度 w = 4 p L / E'。单侧位移是 w/2。"""
    length = kgd_half_length(time, injection, e_prime, k_prime)
    pressure = kgd_mouth_pressure(time, injection, e_prime, k_prime)
    return 4.0 * pressure * length / e_prime


def prebreakdown_pressure(time: float, injection: float, e_prime: float, half_length: float) -> float:
    """破裂前的缝内压力。缝长不变、流体不可压、不滤失。

    均匀压力 Sneddon 缝的全缝体积是 2π p a² / E'，等于注入量 Q t：
    p = Q t E' / (2π a²)。半模型注入 Q/2、体积也减半，结果相同。
    """
    if time < 0.0 or injection <= 0.0 or e_prime <= 0.0 or half_length <= 0.0:
        raise ValueError("时间不能为负，注入率、E' 和半长必须为正")
    return injection * time * e_prime / (2.0 * math.pi * half_length * half_length)


def prebreakdown_mouth_opening(time: float, injection: float, e_prime: float, half_length: float) -> float:
    """破裂前缝口全开度 w = 4 p a / E' = 2 Q t / (π a)。"""
    pressure = prebreakdown_pressure(time, injection, e_prime, half_length)
    return 4.0 * pressure * half_length / e_prime


def breakdown_time(injection: float, e_prime: float, k_prime: float, half_length: float) -> float:
    """压力升到 K_I = K_Ic 的时刻，此后缝才开始扩展。"""
    k_ic = k_prime * math.sqrt(math.pi / 32.0)
    critical = k_ic / math.sqrt(math.pi * half_length)
    return critical * 2.0 * math.pi * half_length * half_length / (injection * e_prime)


def time_steps(first_dt: float, first_steps: int, later_dt: float, t_end: float) -> list[float]:
    """前 first_steps 步用 first_dt，之后用 later_dt，直到 t_end。"""
    if first_dt <= 0.0 or later_dt <= 0.0 or t_end <= 0.0 or first_steps < 0:
        raise ValueError("时间步长和终止时间必须为正，起步步数不能为负")
    steps: list[float] = []
    elapsed = 0.0
    for _ in range(first_steps):
        if elapsed >= t_end - 1e-12:
            break
        step = min(first_dt, t_end - elapsed)
        steps.append(step)
        elapsed += step
    while elapsed < t_end - 1e-12:
        step = min(later_dt, t_end - elapsed)
        steps.append(step)
        elapsed += step
    return steps
