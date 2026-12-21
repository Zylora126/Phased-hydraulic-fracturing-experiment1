"""Mandel 问题的平面应变解析解。

级数取 Cheng 与 Detournay (1988) 的标准形式，和 DuMux、GEOS 的
Mandel 算例一致。几何是四分之一试样 [0, a] × [0, b]。x = a 排水且
无面力，y = b 是刚性、无摩擦、不透水的压板。F 是这一半压板上的
压力（压缩为正）。

材料沿用 ARMA 表 1，并且和 V1 一样要求 α_m = 1、颗粒不可压，
因此 1/M = φ c_f。扩散系数用

    c = (k/μ) M (K + 4G/3) / (K_u + 4G/3)，

不要和固定应力里的 K_dr = λ + μ 互换。本文件不导入 dolfinx。
"""
from __future__ import annotations

import math

import numpy as np


N_TERMS = 400


def mandel_coefficients(
    young: float,
    poisson: float,
    alpha: float,
    porosity: float,
    fluid_compressibility: float,
    permeability: float,
    viscosity: float,
    half_width: float,
    half_height: float,
    force: float,
    n_terms: int = N_TERMS,
) -> dict[str, float | np.ndarray]:
    """返回模量、Skempton 系数、根和 p+。"""
    if alpha <= 0.0:
        raise ValueError("Biot 系数必须为正")
    if not math.isclose(alpha, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("V2 按 α_m=1 取颗粒不可压，1/N=0。表 1 没有单独给出颗粒模量。")
    if poisson < 0.0 or poisson >= 0.5:
        raise ValueError(f"泊松比必须落在 [0, 0.5) 内，收到 {poisson}")
    if half_width <= 0.0 or half_height <= 0.0 or force <= 0.0:
        raise ValueError("半宽、半高和压力 F 必须为正")
    storage = porosity * fluid_compressibility
    if storage <= 0.0:
        raise ValueError("储存系数 S=φ c_f 必须为正")
    if abs(poisson) < 1e-15:
        lam = 0.0
    else:
        lam = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    shear = young / (2.0 * (1.0 + poisson))
    bulk = lam + 2.0 * shear / 3.0
    biot = 1.0 / storage
    undrained_bulk = bulk + alpha ** 2 * biot
    skempton = alpha * biot / undrained_bulk
    nu_u = (3.0 * undrained_bulk - 2.0 * shear) / (2.0 * (3.0 * undrained_bulk + shear))
    if nu_u <= poisson or nu_u >= 0.5:
        raise ValueError(f"不排水泊松比 {nu_u} 没有落在 (ν, 0.5) 内")
    constrained = bulk + 4.0 * shear / 3.0
    diffusivity = (
        permeability / viscosity * biot * constrained / (undrained_bulk + 4.0 * shear / 3.0)
    )
    eta = (1.0 - poisson) / (nu_u - poisson)
    p_plus = force * skempton * (1.0 + nu_u) / (3.0 * half_width)
    return {
        "a": half_width,
        "b": half_height,
        "F": force,
        "lambda": lam,
        "G": shear,
        "K": bulk,
        "K_u": undrained_bulk,
        "M": biot,
        "nu": poisson,
        "nu_u": nu_u,
        "B": skempton,
        "eta": eta,
        "c": diffusivity,
        "p_plus": p_plus,
        "alpha": alpha,
        "roots": _roots(eta, n_terms),
    }


def _roots(eta: float, n_terms: int) -> np.ndarray:
    """tan β / β = η 的前 n_terms 个正根，用 sin β - η β cos β = 0 避开极点。"""
    if n_terms < 1:
        raise ValueError("级数至少要一项")

    def residual(beta: float) -> float:
        return math.sin(beta) - eta * beta * math.cos(beta)

    roots = np.empty(n_terms, dtype=float)
    for index in range(n_terms):
        left = index * math.pi + 1e-12
        right = (index + 0.5) * math.pi - 1e-10
        fl, fr = residual(left), residual(right)
        if fl * fr > 0.0:
            raise RuntimeError(f"第 {index + 1} 个 Mandel 根的括号 [{left}, {right}] 没有变号")
        for _ in range(80):
            mid = 0.5 * (left + right)
            fm = residual(mid)
            if abs(right - left) < 1e-14:
                break
            if fl * fm <= 0.0:
                right, fr = mid, fm
            else:
                left, fl = mid, fm
        roots[index] = 0.5 * (left + right)
    return roots


def _series_parts(x, time: float, coef: dict, n_terms: int | None):
    roots = np.asarray(coef["roots"], dtype=float)
    count = len(roots) if n_terms is None else min(int(n_terms), len(roots))
    beta = roots[:count]
    samples = np.atleast_1d(np.asarray(x, dtype=float))
    decay = np.exp(-(beta ** 2) * (coef["c"] * time / coef["a"] ** 2))
    denom = beta - np.sin(beta) * np.cos(beta)
    angle = beta[:, None] * samples[None, :] / coef["a"]
    return beta, decay, denom, angle, samples


def pressure(x, time: float, coef: dict, n_terms: int | None = None) -> np.ndarray:
    """孔隙压力。与 y 无关，x = a 处每一项都是 0。"""
    _beta, decay, denom, angle, samples = _series_parts(x, time, coef, n_terms)
    amplitude = np.sin(_beta) / denom
    series = np.sum(
        amplitude[:, None] * (np.cos(angle) - np.cos(_beta)[:, None]) * decay[:, None],
        axis=0,
    )
    values = 2.0 * coef["p_plus"] * series
    return values[0] if np.ndim(x) == 0 else values


def _mode_sum(time: float, coef: dict, n_terms: int | None) -> float:
    beta, decay, denom, _angle, _samples = _series_parts(0.0, time, coef, n_terms)
    return float(np.sum(np.sin(beta) * np.cos(beta) / denom * decay))


def displacement(x, y, time: float, coef: dict, n_terms: int | None = None):
    """返回 (u_x, u_y)。压缩时 u_y 为负。"""
    mode_sum = _mode_sum(time, coef, n_terms)
    beta, decay, denom, angle, samples = _series_parts(x, time, coef, n_terms)
    lateral = np.sum(
        (np.cos(beta) / denom)[:, None] * np.sin(angle) * decay[:, None],
        axis=0,
    )
    scale = coef["F"] / coef["G"]
    ux = (coef["nu"] / 2.0 - coef["nu_u"] * mode_sum) * scale * samples / coef["a"]
    ux = ux + scale * lateral
    ys = np.atleast_1d(np.asarray(y, dtype=float))
    uy = (
        (-(1.0 - coef["nu"]) / 2.0 + (1.0 - coef["nu_u"]) * mode_sum)
        * scale
        * ys
        / coef["a"]
    )
    if np.ndim(x) == 0 and np.ndim(y) == 0:
        return float(ux[0]), float(uy[0])
    if uy.shape != ux.shape:
        uy = np.broadcast_to(uy, ux.shape).copy()
    return ux, uy


def undrained_displacement(x, y, coef: dict):
    """t = 0+ 的封闭形式。P1 可以精确表示这个线性场。"""
    xs = np.asarray(x, dtype=float)
    ys = np.asarray(y, dtype=float)
    factor = coef["F"] / (2.0 * coef["G"] * coef["a"])
    ux = factor * coef["nu_u"] * xs
    uy = -factor * (1.0 - coef["nu_u"]) * ys
    if np.ndim(x) == 0 and np.ndim(y) == 0:
        return float(ux), float(uy)
    return ux, uy


def plate_displacement(time: float, coef: dict, n_terms: int | None = None) -> float:
    """压板沉降 u_y(y=b)。刚性板沿 x 是常数。"""
    _ux, uy = displacement(0.0, coef["b"], time, coef, n_terms=n_terms)
    return float(uy)


def undrained_plate_displacement(coef: dict) -> float:
    _ux, uy = undrained_displacement(0.0, coef["b"], coef)
    return float(uy)
