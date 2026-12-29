"""Four stabilization weights and the initial phase field of the prefabricated crack. Does not import dolfinx."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_v3 import build_tasks  # noqa: E402
from solver.config import load_config  # noqa: E402
from run_v4 import build_tasks as build_v4_tasks  # noqa: E402
from solver.weights import (  # noqa: E402
    constant_weight,
    coupling_coefficients,
    crack_density_constant,
    drained_moduli,
    effective_half_length,
    initial_phase,
    relative_l2,
    sneddon_half_opening,
    stabilization_weight,
)


class WeightTests(unittest.TestCase):
    def setUp(self):
        moduli = drained_moduli(3.0e8, 0.0)
        self.K_dr = moduli["K_dr"]
        self.L0 = constant_weight(1.0, self.K_dr)

    def test_plane_strain_modulus(self):
        self.assertAlmostEqual(self.K_dr, 1.5e8)
        self.assertAlmostEqual(self.L0, 1.0 / 1.5e8)

    def test_local_weight_is_bounded_only_by_the_floor(self):
        intact = stabilization_weight("Lloc", 1.0, 0.0, 1.0, self.K_dr, g_floor=1e-16)
        crack = stabilization_weight("Lloc", 0.0, 1.0, 1.0, self.K_dr, g_floor=1e-16)
        self.assertAlmostEqual(intact, self.L0)
        self.assertAlmostEqual(crack / self.L0, 1e16)

    def test_residual_weight_respects_its_bound(self):
        for k in (1e-1, 1e-2, 1e-3, 1e-4):
            value = stabilization_weight("Lk", 0.0, 1.0, 1.0, self.K_dr, k=k)
            self.assertAlmostEqual(value, self.L0 / k)
            self.assertLessEqual(value, 1.0 / (k * self.K_dr) + 1e-30)

    def test_matched_weight_takes_the_limit_at_a_fully_broken_point(self):
        intact = stabilization_weight("Lmatch", 1.0, 0.0, 1.0, self.K_dr, k=0.0, b=0)
        opened = stabilization_weight("Lmatch", 0.0, 1.0, 1.0, self.K_dr, k=0.0, b=0)
        vanished = stabilization_weight("Lmatch", 0.0, 1.0, 1.0, self.K_dr, k=0.0, b=1)
        self.assertAlmostEqual(intact, self.L0)
        self.assertAlmostEqual(opened, self.L0)
        self.assertAlmostEqual(vanished, 0.0)
        for v in (0.2, 0.5, 0.9):
            value = stabilization_weight("Lmatch", v, 0.0, 1.0, self.K_dr, k=0.0, b=1)
            self.assertLessEqual(value, self.L0 + 1e-20)
            self.assertAlmostEqual(value, self.L0 * v * v)

    def test_crack_profile_is_broken_on_the_line_and_intact_far_away(self):
        self.assertAlmostEqual(crack_density_constant(2), 0.5)
        self.assertAlmostEqual(initial_phase(0.0, 0.1, 1e-3), 1e-3)
        self.assertGreater(initial_phase(0.05, 0.1, 1e-3), 0.3)
        self.assertAlmostEqual(initial_phase(2.0, 0.1, 1e-3), 1.0, places=6)

    def test_v3_runs_both_scenarios_at_eight_weights(self):
        tasks = build_tasks()
        labels = [task.label for task in tasks]
        self.assertEqual(len(labels), 16)
        self.assertEqual(labels[0], "consolidation-L0")
        self.assertEqual(labels[8], "injection-L0")
        self.assertEqual(labels[-1], "injection-Lmatch-b1")
        consolidation = tasks[0].effective_config
        injection = tasks[8].effective_config
        self.assertEqual(consolidation["scenario"], "consolidation")
        self.assertEqual(consolidation["geometry"]["length"], 30.0)
        self.assertEqual(consolidation["geometry"]["height"], 15.0)
        self.assertEqual(consolidation["geometry"]["traction"], 2_000_000.0)
        self.assertEqual(consolidation["crack"]["x0"], 12.0)
        self.assertEqual(consolidation["crack"]["x1"], 18.0)
        self.assertEqual(consolidation["crack"]["y"], 7.5)
        self.assertTrue(consolidation["crack"]["core_band"])
        self.assertEqual(consolidation["time"]["t_end"], 100.0)
        self.assertEqual(injection["scenario"], "injection")
        self.assertEqual(injection["injection"]["rate"], 0.1)
        self.assertEqual(injection["crack"]["initial_aperture"], 0.001)
        self.assertEqual(injection["time"]["t_end"], 100.0)
        self.assertEqual(injection["material"], consolidation["material"])
        self.assertEqual(injection["coupling"], "fixed_stress")

    def test_v3_config_loads_without_inventing_a_different_material(self):
        cfg = load_config(ROOT / "configs" / "v3_prefracture.json")
        self.assertEqual(cfg["material"]["E"], 3.0e8)
        self.assertEqual(cfg["material"]["K_dr"], "lambda+mu")
        self.assertEqual(cfg["mesh"]["nx"], 120)
        self.assertEqual(cfg["mesh"]["ny"], 60)

    def test_effective_length_returns_to_a0_as_ell_vanishes(self):
        a0, h, c_n = 1.1, 0.1, crack_density_constant(2)
        self.assertAlmostEqual(c_n, 0.5)
        coarse = effective_half_length(a0, 0.4, h, c_n)
        self.assertGreater(coarse, a0)
        self.assertAlmostEqual(
            coarse,
            a0 * (1.0 + (3.141592653589793 * 0.4 / 4.0) / (a0 * (h / (4.0 * c_n * 0.4) + 1.0))),
        )
        self.assertAlmostEqual(effective_half_length(a0, 1.0e-6, h, c_n), a0, places=4)

    def test_sneddon_opening_is_the_ellipse_and_twice_the_one_sided_value(self):
        a_eff = 1.2
        one = sneddon_half_opening(0.0, 1.0e5, a_eff, 1.7e10, 0.2)
        e_prime = 1.7e10 / (1.0 - 0.2 ** 2)
        self.assertAlmostEqual(one, 2.0 * 1.0e5 * a_eff / e_prime)
        self.assertAlmostEqual(sneddon_half_opening(a_eff, 1.0e5, a_eff, 1.7e10, 0.2), 0.0)
        self.assertAlmostEqual(sneddon_half_opening(a_eff + 0.1, 1.0e5, a_eff, 1.7e10, 0.2), 0.0)
        self.assertAlmostEqual(relative_l2([one, 0.0], [one, 0.0]), 0.0)

    def test_matched_weight_drops_the_crack_load_when_alpha_m_is_zero(self):
        g_star, alpha_star = coupling_coefficients("L0", 0.0, 1.0, 0.0, None, None)
        self.assertAlmostEqual(g_star, 0.0)
        self.assertAlmostEqual(alpha_star, 1.0)
        g_match, alpha_match = coupling_coefficients("Lmatch", 0.0, 1.0, 0.0, None, 0)
        self.assertAlmostEqual(g_match, 0.0)
        self.assertAlmostEqual(alpha_match, 0.0)

    def test_v4_scans_weights_length_scales_and_one_refinement(self):
        tasks = build_v4_tasks()
        self.assertEqual(len(tasks), 48)
        self.assertEqual(tasks[0].label, "h0.1-ell4h-L0")
        self.assertEqual(tasks[23].label, "h0.1-ell1h-Lmatch-b1")
        self.assertEqual(tasks[24].label, "h0.05-ell4h-L0")
        first = tasks[0].effective_config
        refined = tasks[24].effective_config
        self.assertEqual(first["geometry"]["length"], 90.0)
        self.assertEqual(first["geometry"]["height"], 60.0)
        self.assertEqual(first["geometry"]["half_length"], 1.1)
        self.assertEqual(first["geometry"]["pressure"], 1.0e5)
        self.assertEqual(first["geometry"]["pressure_field"], "localized")
        self.assertEqual(first["material"]["E"], 1.7e10)
        self.assertEqual(first["material"]["nu"], 0.2)
        self.assertEqual(first["material"]["alpha_m"], 0.0)
        self.assertEqual(first["material"]["porosity"], 0.0)
        self.assertEqual(first["material"]["K_dr"], "lambda+mu")
        self.assertEqual(first["mesh"]["nx"], 900)
        self.assertEqual(first["mesh"]["ny"], 600)
        self.assertAlmostEqual(first["crack"]["ell"], 0.4)
        self.assertTrue(first["crack"]["core_band"])
        self.assertEqual(refined["mesh"]["nx"], 1800)
        self.assertEqual(refined["mesh"]["ny"], 1200)
        self.assertAlmostEqual(refined["crack"]["ell"], 0.2)


if __name__ == "__main__":
    unittest.main()
