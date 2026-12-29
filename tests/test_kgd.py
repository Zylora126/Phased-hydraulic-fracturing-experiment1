"""KGD analytical half-length, opening, pressure, and time steps. Does not import dolfinx."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mesh.factories import element_size  # noqa: E402
from run_v5 import (  # noqa: E402
    SCREEN_LOG_EVERY,
    SCREEN_T_END,
    PROPAGATION_T_END,
    build_full_tasks,
    build_propagation_tasks,
    build_tasks,
)
from solver.config import load_config  # noqa: E402
from solver.kgd import _problem_data  # noqa: E402
from solver.kgd_analytics import (  # noqa: E402
    dimensionless_viscosity,
    effective_fracture_energy,
    kgd_half_length,
    kgd_mouth_opening,
    kgd_mouth_pressure,
    plane_strain_modulus,
    time_steps,
    toughness_prime,
)
from solver.weights import crack_density_constant  # noqa: E402


class KgdTests(unittest.TestCase):
    def setUp(self):
        self.e_prime = plane_strain_modulus(1.7e10, 0.2)
        self.k_prime = toughness_prime(300.0, self.e_prime)
        self.injection = 2.0e-3

    def test_volume_balance_and_toughness_close_the_mouth_solution(self):
        time = 10.0
        length = kgd_half_length(time, self.injection, self.e_prime, self.k_prime)
        pressure = kgd_mouth_pressure(time, self.injection, self.e_prime, self.k_prime)
        opening = kgd_mouth_opening(time, self.injection, self.e_prime, self.k_prime)
        k_ic = self.k_prime * math.sqrt(math.pi / 32.0)
        self.assertAlmostEqual(pressure * math.sqrt(math.pi * length), k_ic)
        self.assertAlmostEqual(opening, 4.0 * pressure * length / self.e_prime)
        full_volume = 2.0 * math.pi * pressure * length * length / self.e_prime
        self.assertAlmostEqual(full_volume, self.injection * time)
        self.assertAlmostEqual(length, 12.339631399871772, places=6)

    def test_effective_energy_uses_equation_69_and_changes_the_viscosity_number(self):
        c_n = crack_density_constant(2)
        g_eff = effective_fracture_energy(300.0, 0.1, 0.4, c_n)
        self.assertAlmostEqual(g_eff, 300.0 * 1.125)
        bare = dimensionless_viscosity(1.0e-8, self.injection, self.e_prime, self.k_prime)
        masked = dimensionless_viscosity(
            1.0e-8, self.injection, self.e_prime, toughness_prime(g_eff, self.e_prime))
        self.assertLess(bare, 3.4e-3)
        self.assertLess(masked, bare)

    def test_schedule_matches_the_ten_second_figure(self):
        steps = time_steps(0.01, 10, 0.1, 10.0)
        self.assertEqual(len(steps), 109)
        self.assertEqual(steps[:10], [0.01] * 10)
        self.assertTrue(all(math.isclose(step, 0.1) for step in steps[10:]))
        self.assertAlmostEqual(sum(steps), 10.0)

    def test_screen_stops_before_breakdown_and_propagation_at_two_seconds(self):
        screen_steps = time_steps(0.01, 10, 0.1, SCREEN_T_END)
        self.assertEqual(len(screen_steps), 14)
        self.assertAlmostEqual(sum(screen_steps), 0.5)
        propagation_steps = time_steps(0.01, 10, 0.1, PROPAGATION_T_END)
        self.assertEqual(len(propagation_steps), 29)
        self.assertEqual(propagation_steps[:10], [0.01] * 10)
        self.assertTrue(all(math.isclose(step, 0.1) for step in propagation_steps[10:]))
        self.assertAlmostEqual(sum(propagation_steps), 2.0)

    def test_v5_runs_the_weights_it_is_given_on_the_band_mesh(self):
        weights = [
            ("Lstar", {"name": "Lstar", "k": None, "b": None}),
            ("Lloc", {"name": "Lloc", "k": None, "b": None}),
        ]
        tasks = build_tasks(weights)
        labels = [task.label for task in tasks]
        self.assertEqual(labels, ["screen-Lstar", "screen-Lloc"])
        cfg = tasks[1].effective_config
        self.assertEqual(cfg["geometry"]["length"], 45.0)
        self.assertEqual(cfg["geometry"]["height"], 120.0)
        self.assertEqual(cfg["geometry"]["initial_length"], 2.0)
        self.assertEqual(cfg["geometry"]["injection_rate"], 2.0e-3)
        self.assertEqual(cfg["material"]["E"], 1.7e10)
        self.assertEqual(cfg["material"]["nu"], 0.2)
        self.assertEqual(cfg["material"]["alpha_m"], 0.0)
        self.assertEqual(cfg["material"]["porosity"], 0.0)
        self.assertEqual(cfg["material"]["fluid_compressibility"], 0.0)
        self.assertEqual(cfg["material"]["permeability"], 1.0e-18)
        self.assertEqual(cfg["material"]["viscosity"], 1.0e-8)
        self.assertEqual(cfg["material"]["K_dr"], "lambda+mu")
        self.assertEqual(cfg["crack"]["Gc"], 300.0)
        self.assertEqual(cfg["crack"]["xi"], 10)
        self.assertEqual(cfg["crack"]["ell"], 0.4)
        self.assertEqual(cfg["crack"]["g_floor"], 1.0e-16)
        self.assertEqual(cfg["crack"]["mechanics_floor"], 1.0e-4)
        self.assertTrue(cfg["crack"]["core_band"])
        self.assertFalse(cfg["crack"]["alpha_closure"])
        self.assertEqual(cfg["crack"]["initial_aperture"], 1.0e-4)
        self.assertEqual(cfg["mesh"]["nx"], 56)
        self.assertEqual(cfg["mesh"]["ny"], 150)
        self.assertEqual(cfg["mesh"]["band"], {"x": [0.0, 16.0], "y": [58.0, 62.0], "levels": 3})
        self.assertAlmostEqual(element_size(cfg), 0.1)
        self.assertEqual(cfg["time"]["t_end"], SCREEN_T_END)
        self.assertEqual(cfg["time"]["first_dt"], 0.01)
        self.assertEqual(cfg["solver"]["max_iter"], 300)
        self.assertEqual(cfg["solver"]["rel_tol"], 1.0e-6)
        self.assertEqual(cfg["solver"]["log_every"], SCREEN_LOG_EVERY)
        self.assertFalse(cfg["solver"]["freeze_in_step"])
        self.assertEqual(cfg["weight"]["name"], "Lloc")
        loaded = load_config(ROOT / "configs" / "v5_kgd.json")
        self.assertEqual(loaded["case"], "v5")
        self.assertEqual(loaded["time"]["t_end"], 10.0)
        self.assertEqual(loaded["solver"]["max_iter"], 300)

    def test_propagation_crosses_breakdown_for_the_given_weights(self):
        tasks = build_propagation_tasks([("Lstar", {"name": "Lstar", "k": None, "b": None})])
        self.assertEqual([task.label for task in tasks], ["propagate-Lstar"])
        cfg = tasks[0].effective_config
        self.assertEqual(cfg["weight"], {"name": "Lstar", "k": None, "b": None})
        self.assertEqual(cfg["time"]["t_end"], PROPAGATION_T_END)
        self.assertEqual(cfg["time"]["first_dt"], 0.01)
        self.assertEqual(cfg["time"]["dt"], 0.1)
        self.assertEqual(cfg["solver"]["max_iter"], 300)
        self.assertEqual(cfg["solver"]["log_every"], SCREEN_LOG_EVERY)
        self.assertEqual(cfg["material"]["permeability"], 1.0e-18)
        self.assertEqual(cfg["material"]["alpha_m"], 0.0)

    def test_kgd_rejects_monolithic(self):
        cfg = load_config(ROOT / "configs" / "v5_kgd.json", {"coupling": "monolithic"})
        self.assertEqual(cfg.get("scenario", "kgd"), "kgd")
        with self.assertRaisesRegex(ValueError, "monolithic"):
            _problem_data(cfg)

    def test_kgd_rejects_storage(self):
        cfg = load_config(ROOT / "configs" / "v5_kgd.json", {
            "material": {"porosity": 0.3, "fluid_compressibility": 1.0e-9, "alpha_m": 1.0},
        })
        self.assertEqual(cfg.get("scenario", "kgd"), "kgd")
        with self.assertRaisesRegex(ValueError, "storage"):
            _problem_data(cfg)

    def test_storage_injection_uses_the_constant_storage_modulus(self):
        cfg = load_config(ROOT / "configs" / "v4b_storage.json")
        data = _problem_data(cfg)
        self.assertAlmostEqual(data["storage_modulus"], 1.0 / (0.3 * 1.0e-9))
        self.assertEqual(data["alpha"], 1.0)
        self.assertEqual(data["mechanics_floor"], 3.0e-3)
        self.assertEqual(data["permeability_normal"], "ey")
        bare = _problem_data(load_config(ROOT / "configs" / "v4b_sneddon_injection.json"))
        self.assertIsNone(bare["storage_modulus"])
        self.assertEqual(bare["mechanics_floor"], 1.0e-4)
        self.assertEqual(bare["permeability_normal"], "principal")
        bad = load_config(ROOT / "configs" / "v4b_storage.json", {
            "crack": {"permeability_normal": "ex"},
        })
        with self.assertRaisesRegex(ValueError, "permeability_normal"):
            _problem_data(bad)

    def test_full_schedule_is_the_ten_second_figure(self):
        tasks = build_full_tasks([("Lstar", {"name": "Lstar", "k": None, "b": None})])
        self.assertEqual([task.label for task in tasks], ["full-Lstar"])
        cfg = tasks[0].effective_config
        self.assertEqual(cfg["time"]["t_end"], 10.0)
        steps = time_steps(cfg["time"]["first_dt"], cfg["time"]["first_steps"], cfg["time"]["dt"], cfg["time"]["t_end"])
        self.assertEqual(len(steps), 109)
        self.assertAlmostEqual(sum(steps), 10.0)


if __name__ == "__main__":
    unittest.main()
