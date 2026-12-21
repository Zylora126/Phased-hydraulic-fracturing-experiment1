"""You–Yoshioka 2023 预印本第 4.1 节的一维固结级数解。

几何是长为 L 的柱。x=0 排水且作用压应力大小 σ_x，x=L 固定且不排水。
α_m=1 意味着颗粒不可压，储存系数里的 1/N 取 0，S=φ c_f。

预印本网页把级数写成从 m=1 起。正弦级数要表示初始压力平台 d σ_x，
求和必须从 m=0 开始；缺掉 m=0 会丢掉主模态。这里按这个恒等式实现。
"""
from __future__ import annotations

import math

import numpy as np


def consolidation_coefficients(
    young: float,
    poisson: float,
    alpha: float,
    porosity: float,
    fluid_compressibility: float,
    permeability: float,
    viscosity: float,
    length: float,
    traction: float,
) -> dict[str, float]:
    """返回解析解系数 a, b, d, c, c_m, S 以及载荷和柱长。"""
    if alpha <= 0.0:
        raise ValueError("Biot 系数必须为正")
    if not math.isclose(alpha, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            "V1 按 α_m=1 取颗粒不可压，1/N=0。表 1 没有单独给出颗粒模量。"
        )
    if poisson < 0.0 or poisson >= 0.5:
        raise ValueError(f"泊松比必须落在 [0, 0.5) 内，收到 {poisson}")
    storage = porosity * fluid_compressibility
    if storage <= 0.0:
        raise ValueError("储存系数 S=φ c_f 必须为正")
    uniaxial = (1.0 + poisson) * (1.0 - 2.0 * poisson) / (young * (1.0 - poisson))
    drained_over_storage = uniaxial * alpha ** 2 / storage
    b = uniaxial / (1.0 + drained_over_storage)
    d = (uniaxial - b) / (uniaxial * alpha)
    diffusivity = permeability / ((uniaxial * alpha ** 2 + storage) * viscosity)
    return {
        "a": uniaxial,
        "b": b,
        "d": d,
        "c_m": (uniaxial - b) / d,
        "c": diffusivity,
        "S": storage,
        "alpha": alpha,
        "L": length,
        "traction": traction,
    }


def _modes(x: np.ndarray, time: float, coef: dict[str, float], n_terms: int):
    length = coef["L"]
    rate = coef["c"] * time / (4.0 * length * length)
    odd = np.arange(1, 2 * n_terms, 2, dtype=float)[:, None]
    decay = np.exp(-(odd ** 2) * (np.pi ** 2) * rate)
    angle = odd * np.pi * np.asarray(x, dtype=float)[None, :] / (2.0 * length)
    return odd, decay, angle


def pressure(x, time: float, coef: dict[str, float], n_terms: int = 400) -> np.ndarray:
    """孔隙压力。x=0 处每一项都是 0，x=L 是不排水端。"""
    odd, decay, angle = _modes(np.atleast_1d(np.asarray(x, dtype=float)), time, coef, n_terms)
    series = np.sum((1.0 / odd) * decay * np.sin(angle), axis=0)
    values = (4.0 * coef["d"] * coef["traction"] / np.pi) * series
    return values[0] if np.ndim(x) == 0 else values


def displacement(x, time: float, coef: dict[str, float], n_terms: int = 400) -> np.ndarray:
    """轴向位移。指向柱内为正，固定端 x=L 处恒为 0。"""
    samples = np.atleast_1d(np.asarray(x, dtype=float))
    odd, decay, angle = _modes(samples, time, coef, n_terms)
    series = np.sum((1.0 / odd ** 2) * decay * np.cos(angle), axis=0)
    length = coef["L"]
    bracket = (length - samples) - (8.0 * length / np.pi ** 2) * series
    load = coef["traction"]
    values = coef["c_m"] * coef["d"] * load * bracket + coef["b"] * load * (length - samples)
    return values[0] if np.ndim(x) == 0 else values
