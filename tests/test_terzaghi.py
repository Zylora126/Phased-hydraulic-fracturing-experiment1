"""One-dimensional consolidation analytical solution and moduli. Does not import dolfinx."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from solver.terzaghi import consolidation_coefficients, displacement, pressure  # noqa: E402
from solver.weights import constant_weight, drained_moduli, volumetric_weight  # noqa: E402


def _table_coefficients():
    return consolidation_coefficients(
        young=3.0e8,
        poisson=0.0,
        alpha=1.0,
        porosity=0.3,
        fluid_compressibility=1.0e-9,
        permeability=2.0e-12,
        viscosity=1.0e-3,
        length=15.0,
        traction=2.0e6,
    )


class TerzaghiTests(unittest.TestCase):
    def test_plane_strain_weight_is_twice_the_volumetric_form(self):
        moduli = drained_moduli(3.0e8, 0.0)
        self.assertAlmostEqual(moduli["K_dr"], 1.5e8)
        self.assertAlmostEqual(moduli["K_bulk"], 1.0e8)
        self.assertAlmostEqual(moduli["M_v"], 3.0e8)
        ratio = constant_weight(1.0, moduli["K_dr"]) / volumetric_weight(1.0, moduli["K_bulk"])
        self.assertAlmostEqual(ratio, 2.0)

    def test_drained_end_displacement_and_fixed_end(self):
        coef = _table_coefficients()
        samples = np.linspace(0.0, coef["L"], 5)
        drained = displacement(samples, 1.0e6, coef)
        expected = coef["a"] * coef["traction"] * (coef["L"] - samples)
        self.assertTrue(np.allclose(drained, expected, rtol=1e-10, atol=1e-12))
        self.assertAlmostEqual(float(drained[0]), 0.1, places=12)
        self.assertAlmostEqual(float(drained[-1]), 0.0, places=12)

    def test_initial_pressure_matches_the_undrained_plateau(self):
        coef = _table_coefficients()
        plateau = coef["d"] * coef["traction"]
        self.assertAlmostEqual(plateau, 1.834862385e6, delta=1.0)
        midpoint = float(pressure(coef["L"] / 2.0, 0.0, coef, n_terms=2000))
        self.assertAlmostEqual(midpoint, plateau, delta=plateau * 1e-3)
        self.assertAlmostEqual(float(pressure(0.0, 0.2, coef)), 0.0, places=10)

    def test_storage_uses_incompressible_grains(self):
        coef = _table_coefficients()
        self.assertAlmostEqual(coef["S"], 0.3e-9)
        self.assertAlmostEqual(coef["c"], 0.5504587155963303, places=8)
        with self.assertRaises(ValueError):
            consolidation_coefficients(
                3.0e8, 0.0, 0.8, 0.3, 1.0e-9, 2.0e-12, 1.0e-3, 15.0, 2.0e6)

    def test_diffusion_time_is_much_longer_than_the_preprint_step(self):
        coef = _table_coefficients()
        diffusion_time = coef["L"] ** 2 / coef["c"]
        self.assertAlmostEqual(diffusion_time, 408.75, places=2)
        self.assertGreater(diffusion_time, 1.0)


if __name__ == "__main__":
    unittest.main()
