"""Plane-strain analytical solution of the Mandel problem.

The series is the standard form of Cheng and Detournay (1988), the same form used by the DuMux and GEOS Mandel examples. The geometry is the quarter specimen [0, a] x [0, b]. The side x = a is drained and traction-free, and y = b is a rigid, frictionless, impermeable plate. F is the force on this half plate (compression positive).

The material follows ARMA Table 1 and, as in V1, requires alpha_m = 1 and incompressible grains, so 1/M = phi c_f. The diffusivity is

    c = (k/mu) M (K + 4G/3) / (K_u + 4G/3).

Do not interchange it with K_dr = lambda + mu used by fixed stress. This file does not import dolfinx.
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
    """Return the moduli, the Skempton coefficient, the roots, and p+."""
    if alpha <= 0.0:
        raise ValueError("The Biot coefficient must be positive")
    if not math.isclose(alpha, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("V2 takes incompressible grains at alpha_m=1, so 1/N=0. Table 1 does not give a separate grain modulus.")
    if poisson < 0.0 or poisson >= 0.5:
        raise ValueError(f"Poisson's ratio must lie in [0, 0.5), got {poisson}")
    if half_width <= 0.0 or half_height <= 0.0 or force <= 0.0:
        raise ValueError("The half-width, half-height, and force F must be positive")
    storage = porosity * fluid_compressibility
    if storage <= 0.0:
        raise ValueError("The storage coefficient S=phi c_f must be positive")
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
        raise ValueError(f"The undrained Poisson ratio {nu_u} does not lie in (nu, 0.5)")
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
    """The first n_terms positive roots of tan beta / beta = eta, using sin beta - eta beta cos beta = 0 to avoid the poles."""
    if n_terms < 1:
        raise ValueError("The series needs at least one term")

    def residual(beta: float) -> float:
        return math.sin(beta) - eta * beta * math.cos(beta)

    roots = np.empty(n_terms, dtype=float)
    for index in range(n_terms):
        left = index * math.pi + 1e-12
        right = (index + 0.5) * math.pi - 1e-10
        fl, fr = residual(left), residual(right)
        if fl * fr > 0.0:
            raise RuntimeError(f"The bracket [{left}, {right}] of Mandel root {index + 1} does not change sign")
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
    """Pore pressure. It is independent of y, and every term vanishes at x = a."""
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
    """Return (u_x, u_y). u_y is negative in compression."""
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
    """Closed form at t = 0+. P1 can represent this linear field exactly."""
    xs = np.asarray(x, dtype=float)
    ys = np.asarray(y, dtype=float)
    factor = coef["F"] / (2.0 * coef["G"] * coef["a"])
    ux = factor * coef["nu_u"] * xs
    uy = -factor * (1.0 - coef["nu_u"]) * ys
    if np.ndim(x) == 0 and np.ndim(y) == 0:
        return float(ux), float(uy)
    return ux, uy


def plate_displacement(time: float, coef: dict, n_terms: int | None = None) -> float:
    """Plate settlement u_y(y=b). The rigid plate is constant along x."""
    _ux, uy = displacement(0.0, coef["b"], time, coef, n_terms=n_terms)
    return float(uy)


def undrained_plate_displacement(coef: dict) -> float:
    _ux, uy = undrained_displacement(0.0, coef["b"], coef)
    return float(uy)
