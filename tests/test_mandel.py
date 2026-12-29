"""Mandel analytical solution. Does not import dolfinx."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from solver.mandel import (  # noqa: E402
    displacement,
    mandel_coefficients,
    plate_displacement,
    pressure,
    undrained_displacement,
    undrained_plate_displacement,
)


def _table_coefficients(**overrides):
    values = dict(
        young=3.0e8,
        poisson=0.0,
        alpha=1.0,
        porosity=0.3,
        fluid_compressibility=1.0e-9,
        permeability=2.0e-12,
        viscosity=1.0e-3,
        half_width=1.0,
        half_height=1.0,
        force=2.0e6,
    )
    values.update(overrides)
    return mandel_coefficients(**values)


class MandelTests(unittest.TestCase):
    def test_table_moduli_and_instant_pressure(self):
        coef = _table_coefficients()
        self.assertAlmostEqual(coef["nu_u"], 100.0 / 209.0, places=12)
        self.assertAlmostEqual(coef["B"], 100.0 / 103.0, places=12)
        self.assertAlmostEqual(coef["p_plus"], 2.0e8 / 209.0, places=6)
        self.assertAlmostEqual(coef["c"], 0.5504587155963303, places=8)
        self.assertAlmostEqual(coef["a"] ** 2 / coef["c"], 1.8166666666666667, places=6)

    def test_roots_satisfy_the_transcendental_equation(self):
        coef = _table_coefficients()
        beta = float(coef["roots"][0])
        self.assertGreater(beta, 0.0)
        self.assertLess(beta, math.pi / 2.0)
        residual = math.sin(beta) - coef["eta"] * beta * math.cos(beta)
        self.assertAlmostEqual(residual, 0.0, places=10)

    def test_drained_boundary_is_zero_and_series_opens_at_the_undrained_state(self):
        coef = _table_coefficients()
        self.assertAlmostEqual(float(pressure(coef["a"], 0.05, coef)), 0.0, places=10)
        self.assertAlmostEqual(
            float(pressure(0.0, 0.0, coef)), coef["p_plus"], delta=coef["p_plus"] * 2e-3)
        ux, uy = displacement(0.3, 0.4, 0.0, coef)
        exact_ux, exact_uy = undrained_displacement(0.3, 0.4, coef)
        self.assertAlmostEqual(ux, exact_ux, delta=abs(exact_ux) * 2e-3 + 1e-8)
        self.assertAlmostEqual(uy, exact_uy, delta=abs(exact_uy) * 2e-3 + 1e-8)

    def test_center_pressure_rises_before_it_decays(self):
        coef = _table_coefficients()
        times = np.linspace(0.02, 0.6, 30)
        center = np.array([float(pressure(0.0, time, coef)) for time in times])
        self.assertGreater(float(center.max()), coef["p_plus"] * 1.01)
        self.assertLess(float(pressure(0.0, 20.0, coef)), coef["p_plus"] * 1e-3)

    def test_late_settlement_is_the_drained_value(self):
        coef = _table_coefficients()
        drained = -(1.0 - coef["nu"]) * coef["F"] * coef["b"] / (2.0 * coef["G"] * coef["a"])
        self.assertAlmostEqual(drained, -0.006666666666666667, places=12)
        self.assertAlmostEqual(plate_displacement(30.0, coef), drained, delta=abs(drained) * 1e-6)
        self.assertAlmostEqual(
            undrained_plate_displacement(coef),
            -(1.0 - coef["nu_u"]) * coef["F"] * coef["b"] / (2.0 * coef["G"] * coef["a"]),
            places=12,
        )


if __name__ == "__main__":
    unittest.main()
