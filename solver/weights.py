"""Plane-strain moduli and the constant stabilization weight used by V1.

Does not import dolfinx. The three moduli are not interchangeable:

- K_bulk = lambda + 2 mu/3, the three-dimensional drained bulk modulus. Table 1 equals E/3 when nu=0.
- K_dr = lambda + mu, the reduced modulus used by plane-strain fixed stress (Both et al., d=2).
- M_v = lambda + 2 mu, the constrained modulus in the one-dimensional consolidation solution. It equals E when nu=0.

When alpha_m=1, the two-dimensional weight is L0 = alpha_m^2/K_dr. The three-dimensional form alpha^2/(3 k_m) differs from L0 by the constant 2 when k_m=K_bulk. That constant should change only the iteration count.
"""
from __future__ import annotations

import math

import numpy as np


def drained_moduli(young: float, poisson: float) -> dict[str, float]:
    """Return lambda, mu, and the three non-interchangeable moduli from Young's modulus and Poisson's ratio."""
    if poisson < 0.0 or poisson >= 0.5:
        raise ValueError(f"Poisson's ratio must lie in [0, 0.5), got {poisson}")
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
    """L0 = alpha_m^2 / K_dr. V1 fixed stress uses only this branch."""
    if K_dr <= 0.0:
        raise ValueError("K_dr must be positive")
    return alpha_m ** 2 / K_dr


def volumetric_weight(alpha_m: float, K_bulk: float) -> float:
    """alpha_m^2 / (3 k_m), with k_m equal to the three-dimensional bulk modulus. Used only to compare the constant factor with L0."""
    if K_bulk <= 0.0:
        raise ValueError("K_bulk must be positive")
    return alpha_m ** 2 / (3.0 * K_bulk)


def initial_phase(distance, ell: float, v_core: float):
    """Initial phase field of the prefabricated crack. It equals v_core on the crack line and rises to 1 as 1-exp(-d/ell).

    v_core is the numerical floor on the crack line. Setting it to 0 removes positive-definite stiffness from elements that contain that node.
    """
    if ell <= 0.0:
        raise ValueError("The regularization length ell must be positive")
    if not 0.0 <= v_core < 1.0:
        raise ValueError("v_core must lie in [0, 1)")
    distance = np.asarray(distance, dtype=float)
    rise = 1.0 - np.exp(-np.maximum(distance, 0.0) / ell)
    values = v_core + (1.0 - v_core) * rise
    if values.ndim == 0:
        return float(values)
    return values


def effective_half_length(a0: float, ell: float, h: float, c_n: float) -> float:
    """You-Yoshioka 2023 equation (68). It returns a0 as ell -> 0.

    Their figures use AT1. Here c_n is the constant of the current phase-field model, and it is not replaced by the AT1 value.
    """
    if a0 <= 0.0 or ell <= 0.0 or h <= 0.0 or c_n <= 0.0:
        raise ValueError("a0, ell, h, and c_n must all be positive")
    correction = (math.pi * ell / 4.0) / (a0 * (h / (4.0 * c_n * ell) + 1.0))
    return a0 * (1.0 + correction)


def sneddon_half_opening(x, pressure: float, a_eff: float, young: float, poisson: float):
    """One-sided normal displacement u+ = (2 p a_eff / E') sqrt(1-(x/a_eff)^2), with E'=E/(1-nu^2).

    The half-length is the effective length a_eff. The value is 0 where |x|>a_eff. The opening reference is 2u+.
    """
    if a_eff <= 0.0:
        raise ValueError("a_eff must be positive")
    if abs(poisson) >= 1.0:
        raise ValueError("The absolute value of Poisson's ratio must be less than 1")
    e_prime = young / (1.0 - poisson * poisson)
    if e_prime <= 0.0:
        raise ValueError("The plane-strain modulus E' must be positive")
    local = np.asarray(x, dtype=float)
    xi = np.abs(local) / a_eff
    opening = np.zeros(local.shape, dtype=float)
    inside = xi <= 1.0
    opening[inside] = (2.0 * pressure * a_eff / e_prime) * np.sqrt(1.0 - xi[inside] ** 2)
    if opening.ndim == 0:
        return float(opening)
    return opening


def relative_l2(values, reference) -> float:
    """Discrete relative L2 error. The denominator is the norm of the reference curve itself."""
    numer = np.asarray(values, dtype=float) - np.asarray(reference, dtype=float)
    denom = float(np.sqrt(np.sum(np.asarray(reference, dtype=float) ** 2)))
    if denom <= 0.0:
        raise ValueError("The L2 norm of the reference curve is 0")
    return float(np.sqrt(np.sum(numer ** 2)) / denom)


def crack_density_constant(n: float) -> float:
    """c_n = integral_0^1 (1-omega)^{n/2} d omega = 2/(n+2). It equals 1/2 when n=2."""
    if n <= 0.0:
        raise ValueError("The phase-field exponent n must be positive")
    return 2.0 / (n + 2.0)


def degradation(v: float, k: float) -> float:
    """g(v)=v^2. When k>0, the residual stiffness is g_k=(1-k)v^2+k."""
    vv = min(1.0, max(0.0, float(v)))
    residual = max(0.0, float(k))
    return (1.0 - residual) * vv * vv + residual


def micromechanical_alpha(v: float, trace: float, alpha_m: float) -> float:
    """Preprint equation (39). H(0)=1. It is identically 1 when alpha_m=1."""
    g = degradation(v, 0.0)
    opened = 1.0 if trace >= 0.0 else 0.0
    closed = 1.0 - opened
    return 1.0 - (g * opened + closed) * (1.0 - alpha_m)


def compliance_floor(e_prime: float, h_e: float, half_length: float, K_dr: float) -> float:
    """Stabilization floor estimated from the Sneddon crack compliance, kappa* = E' h_e / (4 a K_dr).

    The volumetric strain in a crack element is about w/h_e, and the full mouth opening is w = 4 p a / E',
    so partial(tr epsilon)/partial p is about 4a/(E' h_e). Setting alpha^2/(kappa K_dr) equal to that compliance, with alpha=1, gives kappa*.
    This is a magnitude estimate, not a convergence theorem. The result is clipped to (0, 1].
    """
    if min(e_prime, h_e, half_length, K_dr) <= 0.0:
        raise ValueError("E', h_e, the half-length, and K_dr must all be positive")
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
    """Scalar weight. The denominator uses the plane-strain modulus K_dr, not 3 k_m.

    Lloc uses g_floor at v=0 to avoid division by zero. The corresponding weight is about 1/g_floor times the intact value.
    Lkappa and Lstar are alpha^2/(max(g, kappa) K_dr). The kappa of Lstar is given by compliance_floor.
    Lmatch takes the limit first when v=0 and k=0: the ratio is 1 if b=0 and 0 if b>0, and 0/0 is not evaluated.
    """
    if K_dr <= 0.0:
        raise ValueError("K_dr must be positive")
    if g_floor <= 0.0:
        raise ValueError("g_floor must be positive")
    if name == "L0":
        return constant_weight(alpha_m, K_dr)
    vv = min(1.0, max(0.0, float(v)))
    residual = 0.0 if k is None else float(k)
    if name == "Lloc":
        alpha = micromechanical_alpha(vv, trace, alpha_m)
        return alpha ** 2 / (max(degradation(vv, 0.0), g_floor) * K_dr)
    if name in {"Lkappa", "Lstar"}:
        if kappa is None or not 0.0 < float(kappa) <= 1.0:
            raise ValueError(f"{name} needs 0<kappa<=1")
        alpha = micromechanical_alpha(vv, trace, alpha_m)
        return alpha ** 2 / (max(degradation(vv, 0.0), float(kappa)) * K_dr)
    if name == "Lk":
        if residual <= 0.0:
            raise ValueError("Lk needs k>0")
        alpha = micromechanical_alpha(vv, trace, alpha_m)
        return alpha ** 2 / (degradation(vv, residual) * K_dr)
    if name == "Lmatch":
        exponent = 0.0 if b is None else float(b)
        if vv <= 0.0 and residual == 0.0:
            ratio = 1.0 if exponent == 0.0 else 0.0
        else:
            ratio = vv ** (2.0 + 2.0 * exponent) / degradation(vv, residual)
        return (alpha_m ** 2) * ratio / K_dr
    raise ValueError(f"Unsupported weight.name={name!r}")


def coupling_coefficients(name: str, v: float, trace: float, alpha_m: float, k: float | None, b: float | None) -> tuple[float, float]:
    """(g_star, alpha_star) in the momentum equation. L0, Lloc, Lkappa, and Lstar share You's constitutive law."""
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
    raise ValueError(f"Unsupported weight.name={name!r}")
