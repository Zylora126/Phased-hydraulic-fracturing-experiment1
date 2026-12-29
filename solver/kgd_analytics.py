"""Toughness-dominated, no-leak-off KGD half-length, mouth pressure, and mouth opening.

Does not import dolfinx. The half-length comes from a uniform-pressure Sneddon crack, K_I = K_Ic, and volume conservation.
K' = sqrt(32 G_eff E' / pi), the same definition as equation (71) of You-Yoshioka 2023.
G_eff uses equation (69). The dimensionless viscosity is equation (71): M = (mu' Q / E') (E' / K')^4, with mu' = 12 mu.
Their reported M = 3.8e-7 uses the c_n of their figures. Here c_n is the value 1/2 of this model with n=2.
"""
from __future__ import annotations

import math


def plane_strain_modulus(young: float, poisson: float) -> float:
    if abs(poisson) >= 1.0:
        raise ValueError("The absolute value of Poisson's ratio must be less than 1")
    modulus = young / (1.0 - poisson * poisson)
    if modulus <= 0.0:
        raise ValueError("The plane-strain modulus E' must be positive")
    return modulus


def effective_fracture_energy(gc: float, h: float, ell: float, c_n: float) -> float:
    """Equation (69): G_eff = G_c (1 + h / (4 c_n ell))."""
    if gc <= 0.0 or h <= 0.0 or ell <= 0.0 or c_n <= 0.0:
        raise ValueError("G_c, h, ell, and c_n must all be positive")
    return gc * (1.0 + h / (4.0 * c_n * ell))


def toughness_prime(g_eff: float, e_prime: float) -> float:
    """K' = sqrt(32 G_eff E' / pi)."""
    if g_eff <= 0.0 or e_prime <= 0.0:
        raise ValueError("G_eff and E' must both be positive")
    return math.sqrt(32.0 * g_eff * e_prime / math.pi)


def dimensionless_viscosity(viscosity: float, injection: float, e_prime: float, k_prime: float) -> float:
    """Equation (71). The paper treats growth as toughness-dominated when M < 3.4e-3."""
    if viscosity < 0.0 or injection <= 0.0 or k_prime <= 0.0:
        raise ValueError("Viscosity cannot be negative, and the injection rate and K' must be positive")
    mu_prime = 12.0 * viscosity
    return (mu_prime * injection / e_prime) * (e_prime / k_prime) ** 4


def kgd_half_length(time: float, injection: float, e_prime: float, k_prime: float) -> float:
    """Half-length measured from the injection point. It is 0 at t=0, not the initial crack length on the mesh."""
    if time < 0.0:
        raise ValueError("Time cannot be negative")
    if time == 0.0:
        return 0.0
    factor = e_prime * injection * time * 2.0 * math.sqrt(2.0) / (math.pi * k_prime)
    return factor ** (2.0 / 3.0)


def kgd_mouth_pressure(time: float, injection: float, e_prime: float, k_prime: float) -> float:
    """Mouth net pressure. K_I = p sqrt(pi L) = K_Ic."""
    length = kgd_half_length(time, injection, e_prime, k_prime)
    if length <= 0.0:
        raise ValueError("The toughness-dominated pressure is unbounded at t=0 and is not evaluated here")
    k_ic = k_prime * math.sqrt(math.pi / 32.0)
    return k_ic / math.sqrt(math.pi * length)


def kgd_mouth_opening(time: float, injection: float, e_prime: float, k_prime: float) -> float:
    """Full mouth opening w = 4 p L / E'. The one-sided displacement is w/2."""
    length = kgd_half_length(time, injection, e_prime, k_prime)
    pressure = kgd_mouth_pressure(time, injection, e_prime, k_prime)
    return 4.0 * pressure * length / e_prime


def prebreakdown_pressure(time: float, injection: float, e_prime: float, half_length: float) -> float:
    """Crack pressure before breakdown. The crack length is fixed, the fluid is incompressible, and there is no leak-off.

    The full volume of a uniform-pressure Sneddon crack is 2 pi p a^2 / E' and equals the injected volume Q t:
    p = Q t E' / (2 pi a^2). The half-model injects Q/2 and the volume is also halved, so the result is the same.
    """
    if time < 0.0 or injection <= 0.0 or e_prime <= 0.0 or half_length <= 0.0:
        raise ValueError("Time cannot be negative, and the injection rate, E', and half-length must be positive")
    return injection * time * e_prime / (2.0 * math.pi * half_length * half_length)


def prebreakdown_mouth_opening(time: float, injection: float, e_prime: float, half_length: float) -> float:
    """Full mouth opening before breakdown, w = 4 p a / E' = 2 Q t / (pi a)."""
    pressure = prebreakdown_pressure(time, injection, e_prime, half_length)
    return 4.0 * pressure * half_length / e_prime


def breakdown_time(injection: float, e_prime: float, k_prime: float, half_length: float) -> float:
    """Time at which the pressure reaches K_I = K_Ic. The crack starts to grow after that time."""
    k_ic = k_prime * math.sqrt(math.pi / 32.0)
    critical = k_ic / math.sqrt(math.pi * half_length)
    return critical * 2.0 * math.pi * half_length * half_length / (injection * e_prime)


def time_steps(first_dt: float, first_steps: int, later_dt: float, t_end: float) -> list[float]:
    """Use first_dt for the first first_steps steps, then later_dt, until t_end."""
    if first_dt <= 0.0 or later_dt <= 0.0 or t_end <= 0.0 or first_steps < 0:
        raise ValueError("Time steps and the end time must be positive, and the number of initial steps cannot be negative")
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
