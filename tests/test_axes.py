"""Solver axis (Lkappa, Lstar), V4b, and band-mesh sizes. Does not import dolfinx."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mesh.factories import element_size  # noqa: E402
from run_v3 import build_tasks as build_v3_tasks, kappa_weights  # noqa: E402
from run_v4b import build_tasks as build_v4b_tasks  # noqa: E402
from run_v4b_dt import HALVED_TIME, build_tasks as build_v4b_dt_tasks  # noqa: E402
from run_v4b_mono import STUDY as V4B_MONO_STUDY, build_tasks as build_v4b_mono_tasks  # noqa: E402
from run_v4b_storage import (  # noqa: E402
    MONO_STUDY as V4B_STORAGE_MONO_STUDY,
    STUDY as V4B_STORAGE_STUDY,
    build_mono_tasks as build_v4b_storage_mono_tasks,
    build_tasks as build_v4b_storage_tasks,
)
from solver.config import load_config  # noqa: E402
from solver.kgd_analytics import (  # noqa: E402
    breakdown_time,
    effective_fracture_energy,
    plane_strain_modulus,
    prebreakdown_mouth_opening,
    prebreakdown_pressure,
    time_steps,
    toughness_prime,
)
from solver.weights import (  # noqa: E402
    compliance_floor,
    constant_weight,
    coupling_coefficients,
    crack_density_constant,
    drained_moduli,
    effective_half_length,
    stabilization_weight,
)


class SolverAxisTests(unittest.TestCase):
    def test_compliance_floor_values_quoted_in_the_plan(self):
        v3 = drained_moduli(3.0e8, 0.0)
        self.assertAlmostEqual(
            compliance_floor(plane_strain_modulus(3.0e8, 0.0), 0.25, 3.0, v3["K_dr"]), 0.25 / 6.0)
        v5 = drained_moduli(1.7e10, 0.2)
        self.assertAlmostEqual(v5["K_dr"], 1.7e10 / (2.0 * 1.2 * 0.6), places=-2)
        kappa = compliance_floor(plane_strain_modulus(1.7e10, 0.2), 0.1, 2.0, v5["K_dr"])
        self.assertAlmostEqual(kappa, 0.01875, places=10)
        longer = compliance_floor(plane_strain_modulus(1.7e10, 0.2), 0.1, 12.3, v5["K_dr"])
        self.assertLess(longer, kappa)
        self.assertEqual(compliance_floor(1.0, 10.0, 1.0, 1.0), 1.0)
        with self.assertRaises(ValueError):
            compliance_floor(1.0, 0.0, 1.0, 1.0)

    def test_kappa_family_interpolates_between_l0_and_lloc(self):
        K_dr = drained_moduli(3.0e8, 0.0)["K_dr"]
        L0 = constant_weight(1.0, K_dr)
        self.assertAlmostEqual(stabilization_weight("Lkappa", 0.0, 1.0, 1.0, K_dr, kappa=1.0), L0)
        for kappa in (1e-1, 1e-2, 1e-3, 1e-4):
            crack = stabilization_weight("Lkappa", 0.0, 1.0, 1.0, K_dr, kappa=kappa)
            intact = stabilization_weight("Lkappa", 1.0, 1.0, 1.0, K_dr, kappa=kappa)
            self.assertAlmostEqual(crack / L0, 1.0 / kappa)
            self.assertAlmostEqual(intact, L0)
            local = stabilization_weight("Lloc", 0.5, 1.0, 1.0, K_dr)
            self.assertAlmostEqual(
                stabilization_weight("Lkappa", 0.5, 1.0, 1.0, K_dr, kappa=kappa), min(local, L0 / kappa))
        with self.assertRaises(ValueError):
            stabilization_weight("Lstar", 0.0, 1.0, 1.0, K_dr)

    def test_solver_axis_keeps_the_momentum_equation_of_l0(self):
        for v in (0.0, 0.3, 1.0):
            reference = coupling_coefficients("L0", v, 1.0, 0.0, None, None)
            for name in ("Lloc", "Lkappa", "Lstar"):
                self.assertEqual(coupling_coefficients(name, v, 1.0, 0.0, None, None), reference)

    def test_config_accepts_only_the_planned_kappa_values(self):
        path = ROOT / "configs" / "v3_prefracture.json"
        cfg = load_config(path, {"weight": {"name": "Lkappa", "k": None, "b": None, "kappa": 1e-3}})
        self.assertEqual(cfg["weight"]["kappa"], 1e-3)
        with self.assertRaises(ValueError):
            load_config(path, {"weight": {"name": "Lkappa", "k": None, "b": None, "kappa": 0.5}})
        with self.assertRaises(ValueError):
            load_config(path, {"weight": {"name": "Lstar", "k": None, "b": None, "kappa": 1e-3}})
        with self.assertRaises(ValueError):
            load_config(ROOT / "configs" / "v1_consolidation.json",
                        {"weight": {"name": "Lstar", "k": None, "b": None}})

    def test_v3_kappa_scan_is_ten_new_tasks_and_old_ids_are_unchanged(self):
        old = build_v3_tasks()
        self.assertEqual(len(old), 16)
        self.assertNotIn("kappa", old[0].effective_config["weight"])
        scan = build_v3_tasks(kappa_weights())
        labels = [task.label for task in scan]
        self.assertEqual(len(scan), 10)
        self.assertEqual(labels[:5], [
            "consolidation-Lkappa-1e-1", "consolidation-Lkappa-1e-2",
            "consolidation-Lkappa-1e-3", "consolidation-Lkappa-1e-4", "consolidation-Lstar"])
        self.assertTrue(set(task.run_id for task in scan).isdisjoint(task.run_id for task in old))


class V4bTests(unittest.TestCase):
    def setUp(self):
        self.e_prime = plane_strain_modulus(1.7e10, 0.2)
        self.injection = 2.0e-3

    def test_prebreakdown_solution_is_sneddon_volume_balance(self):
        a, t = 2.279, 0.3
        pressure = prebreakdown_pressure(t, self.injection, self.e_prime, a)
        opening = prebreakdown_mouth_opening(t, self.injection, self.e_prime, a)
        self.assertAlmostEqual(2.0 * math.pi * pressure * a * a / self.e_prime, self.injection * t)
        self.assertAlmostEqual(opening, 2.0 * self.injection * t / (math.pi * a))
        self.assertEqual(prebreakdown_pressure(0.0, self.injection, self.e_prime, a), 0.0)

    def test_breakdown_time_is_where_the_toughness_is_reached(self):
        c_n = crack_density_constant(2)
        a_eff = effective_half_length(2.0, 0.4, 0.1, c_n)
        self.assertAlmostEqual(a_eff, 2.0 + (math.pi * 0.4 / 4.0) / 1.125, places=12)
        k_prime = toughness_prime(effective_fracture_energy(300.0, 0.1, 0.4, c_n), self.e_prime)
        t_c = breakdown_time(self.injection, self.e_prime, k_prime, a_eff)
        p_c = prebreakdown_pressure(t_c, self.injection, self.e_prime, a_eff)
        k_ic = k_prime * math.sqrt(math.pi / 32.0)
        self.assertAlmostEqual(p_c * math.sqrt(math.pi * a_eff), k_ic, places=3)
        self.assertTrue(0.5 < t_c < 1.0)

    def test_v4b_runs_the_solver_axis_and_two_residual_stiffnesses(self):
        tasks = build_v4b_tasks()
        self.assertEqual([task.label for task in tasks], [
            "L0", "Lloc", "Lkappa-1e-1", "Lkappa-1e-2", "Lkappa-1e-3", "Lkappa-1e-4",
            "Lstar", "Lk-1e-2", "Lk-1e-3"])
        self.assertTrue(all(task.study == "v4b" for task in tasks))
        self.assertTrue(all(task.effective_config["coupling"] == "fixed_stress" for task in tasks))
        cfg = tasks[0].effective_config
        self.assertEqual(cfg["case"], "v5")
        self.assertEqual(cfg["scenario"], "sneddon_injection")
        self.assertEqual(cfg["material"]["permeability"], 1.0e-18)
        self.assertEqual(cfg["crack"]["Gc"], 1.0e12)
        self.assertFalse(cfg["crack"]["alpha_closure"])
        self.assertEqual(cfg["crack"]["initial_aperture"], 1.0e-4)
        self.assertEqual(cfg["mesh"]["band"]["levels"], 3)
        self.assertAlmostEqual(element_size(cfg), 0.1)

    def test_v4b_monolithic_is_one_solver_axis_task(self):
        tasks = build_v4b_mono_tasks()
        self.assertEqual(len(tasks), 1)
        task = tasks[0]
        self.assertEqual(task.study, V4B_MONO_STUDY)
        self.assertEqual(task.label, "monolithic")
        cfg = task.effective_config
        self.assertEqual(cfg["coupling"], "monolithic")
        self.assertEqual(cfg["scenario"], "sneddon_injection")
        self.assertEqual(cfg["weight"]["name"], "Lloc")
        self.assertEqual(cfg["crack"]["mechanics_floor"], 1.0e-4)
        self.assertEqual(cfg["crack"]["initial_aperture"], 1.0e-4)
        self.assertFalse(cfg["crack"]["alpha_closure"])
        self.assertEqual(cfg["time"]["first_dt"], 0.01)
        self.assertEqual(cfg["time"]["first_steps"], 10)
        self.assertEqual(cfg["time"]["dt"], 0.1)
        self.assertEqual(cfg["time"]["t_end"], 0.5)
        steps = time_steps(
            cfg["time"]["first_dt"], cfg["time"]["first_steps"],
            cfg["time"]["dt"], cfg["time"]["t_end"])
        self.assertEqual(len(steps), 14)

    def test_v4b_halved_steps_keep_the_same_endpoint(self):
        steps = time_steps(
            HALVED_TIME["first_dt"], HALVED_TIME["first_steps"],
            HALVED_TIME["dt"], HALVED_TIME["t_end"])
        self.assertEqual(len(steps), 28)
        self.assertEqual(steps[:20], [0.005] * 20)
        self.assertTrue(all(math.isclose(step, 0.05) for step in steps[20:]))
        self.assertAlmostEqual(sum(steps), 0.5)
        tasks = build_v4b_dt_tasks()
        self.assertEqual([task.label for task in tasks], ["Lkappa-1e-1", "Lstar"])
        self.assertTrue(all(task.study == "v4b_dt" for task in tasks))
        self.assertTrue(all(task.effective_config["coupling"] == "fixed_stress" for task in tasks))
        self.assertEqual(tasks[0].effective_config["time"]["first_dt"], 0.005)
        self.assertEqual(tasks[0].effective_config["time"]["first_steps"], 20)
        self.assertEqual(tasks[0].effective_config["time"]["dt"], 0.05)
        self.assertEqual(tasks[0].effective_config["time"]["t_end"], 0.5)
        with_lloc = build_v4b_dt_tasks(with_lloc=True)
        self.assertEqual([task.label for task in with_lloc], ["Lkappa-1e-1", "Lstar", "Lloc"])

    def test_v4b_storage_scan_keeps_the_injected_crack_mechanics(self):
        tasks = build_v4b_storage_tasks()
        self.assertEqual([task.label for task in tasks], [
            "L0", "Lloc", "Lkappa-1e-1", "Lkappa-1e-2", "Lkappa-1e-3", "Lkappa-1e-4", "Lstar"])
        self.assertTrue(all(task.study == V4B_STORAGE_STUDY for task in tasks))
        self.assertTrue(all(task.effective_config["coupling"] == "fixed_stress" for task in tasks))
        cfg = tasks[0].effective_config
        self.assertEqual(cfg["scenario"], "sneddon_injection")
        self.assertEqual(cfg["material"]["alpha_m"], 1.0)
        self.assertEqual(cfg["material"]["porosity"], 0.3)
        self.assertEqual(cfg["material"]["fluid_compressibility"], 1.0e-9)
        self.assertEqual(cfg["material"]["E"], 1.7e10)
        self.assertEqual(cfg["material"]["nu"], 0.2)
        self.assertEqual(cfg["material"]["permeability"], 1.0e-18)
        self.assertEqual(cfg["material"]["viscosity"], 1.0e-8)
        self.assertEqual(cfg["crack"]["mechanics_floor"], 3.0e-3)
        self.assertEqual(cfg["crack"]["permeability_normal"], "ey")
        self.assertEqual(cfg["time"]["t_end"], 0.5)
        bare = load_config(ROOT / "configs" / "v4b_sneddon_injection.json")
        self.assertEqual(bare["material"]["porosity"] * bare["material"]["fluid_compressibility"], 0.0)
        self.assertEqual(bare["crack"]["mechanics_floor"], 1.0e-4)
        self.assertNotIn("permeability_normal", bare["crack"])
        mono = build_v4b_storage_mono_tasks()
        self.assertEqual(len(mono), 1)
        self.assertEqual(mono[0].study, V4B_STORAGE_MONO_STUDY)
        self.assertEqual(mono[0].effective_config["coupling"], "monolithic")
        self.assertEqual(mono[0].effective_config["weight"]["name"], "Lloc")
        self.assertEqual(mono[0].effective_config["crack"]["mechanics_floor"], 3.0e-3)
        self.assertEqual(mono[0].effective_config["crack"]["permeability_normal"], "ey")


class BandMeshTests(unittest.TestCase):
    def test_element_size_reads_the_band(self):
        cfg = {"geometry": {"length": 45.0, "height": 120.0}, "mesh": {"nx": 56, "ny": 150}}
        self.assertAlmostEqual(element_size(cfg), 0.8)
        cfg["mesh"]["band"] = {"x": [0.0, 16.0], "y": [58.0, 62.0], "levels": 3}
        self.assertAlmostEqual(element_size(cfg), 0.1)
        # y=60 m must fall on a coarse-mesh node
        self.assertEqual((60.0 / (120.0 / 150)) % 1.0, 0.0)
        cfg["mesh"]["band"]["levels"] = 0
        with self.assertRaises(ValueError):
            element_size(cfg)


if __name__ == "__main__":
    unittest.main()
