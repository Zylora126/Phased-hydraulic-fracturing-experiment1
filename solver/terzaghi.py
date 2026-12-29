"""One-dimensional consolidation series of You-Yoshioka 2023 preprint Section 4.1.

The geometry is a column of length L. At x=0 the column is drained and a compressive stress of magnitude sigma_x is applied. At x=L the column is fixed and undrained.
alpha_m=1 means that the grains are incompressible, so 1/N in the storage coefficient is 0 and S=phi c_f.

The preprint page writes the series from m=1. A sine series that represents the initial pressure plateau d sigma_x must start at m=0. Omitting m=0 drops the fundamental mode. This file implements that identity.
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
    """Return the analytical coefficients a, b, d, c, c_m, and S, together with the load and the column length."""
    if alpha <= 0.0:
        raise ValueError("The Biot coefficient must be positive")
    if not math.isclose(alpha, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            "V1 takes incompressible grains at alpha_m=1, so 1/N=0. Table 1 does not give a separate grain modulus."
        )
    if poisson < 0.0 or poisson >= 0.5:
        raise ValueError(f"Poisson's ratio must lie in [0, 0.5), got {poisson}")
    storage = porosity * fluid_compressibility
    if storage <= 0.0:
        raise ValueError("The storage coefficient S=phi c_f must be positive")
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
    """Pore pressure. Every term vanishes at x=0, and x=L is the undrained end."""
    odd, decay, angle = _modes(np.atleast_1d(np.asarray(x, dtype=float)), time, coef, n_terms)
    series = np.sum((1.0 / odd) * decay * np.sin(angle), axis=0)
    values = (4.0 * coef["d"] * coef["traction"] / np.pi) * series
    return values[0] if np.ndim(x) == 0 else values


def displacement(x, time: float, coef: dict[str, float], n_terms: int = 400) -> np.ndarray:
    """Axial displacement. Positive into the column, and identically 0 at the fixed end x=L."""
    samples = np.atleast_1d(np.asarray(x, dtype=float))
    odd, decay, angle = _modes(samples, time, coef, n_terms)
    series = np.sum((1.0 / odd ** 2) * decay * np.cos(angle), axis=0)
    length = coef["L"]
    bracket = (length - samples) - (8.0 * length / np.pi ** 2) * series
    load = coef["traction"]
    values = coef["c_m"] * coef["d"] * load * bracket + coef["b"] * load * (length - samples)
    return values[0] if np.ndim(x) == 0 else values
