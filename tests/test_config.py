"""Configuration and summary tests that do not need FEniCSx."""
from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from postprocess import STEPS_COLUMNS, summarize_steps  # noqa: E402
from run_v1 import build_tasks  # noqa: E402
from run_v2 import build_tasks as build_v2_tasks  # noqa: E402
from solver.config import load_config  # noqa: E402
from solver.core import solve  # noqa: E402
from utils import Task, paper_weights  # noqa: E402


class ConfigTests(unittest.TestCase):
    def test_coupling_does_not_change_material(self):
        config = ROOT / "configs" / "v1_consolidation.json"
        base = load_config(config, {"coupling": "one_pass"})
        other = load_config(config, {"coupling": "monolithic"})
        self.assertEqual(base["material"], other["material"])
        self.assertEqual(base["weight"]["name"], "L0")

    def test_weight_does_not_change_material(self):
        config = ROOT / "configs" / "v3_prefracture.json"
        local = load_config(config, {"weight": {"name": "Lloc", "k": None, "b": None}})
        matched = load_config(config, {"weight": {"name": "Lmatch", "k": None, "b": 1}})
        self.assertEqual(local["material"], matched["material"])
        self.assertEqual(matched["weight"]["b"], 1)

    def test_run_id_is_deterministic(self):
        task = Task("v1", ROOT / "configs" / "v1_consolidation.json", {}, "fixed_stress")
        self.assertEqual(task.run_id, task.run_id)
        again = Task("v1", ROOT / "configs" / "v1_consolidation.json", {}, "fixed_stress")
        self.assertEqual(task.run_id, again.run_id)

    def test_fixed_strain_is_rejected(self):
        with self.assertRaises(ValueError):
            load_config(ROOT / "configs" / "v1_consolidation.json", {"coupling": "fixed_strain"})

    def test_v1_geometry_comes_from_the_preprint(self):
        cfg = load_config(ROOT / "configs" / "v1_consolidation.json")
        self.assertEqual(cfg["geometry"]["length"], 15.0)
        self.assertEqual(cfg["geometry"]["traction"], 2_000_000.0)
        self.assertEqual(cfg["time"]["preprint_dt"], 1.0)

    def test_v1_tasks_are_three_couplings_at_l0(self):
        tasks = build_tasks()
        self.assertEqual([task.label for task in tasks], ["one_pass", "fixed_stress", "monolithic"])
        for task in tasks:
            cfg = task.effective_config
            self.assertEqual(cfg["weight"]["name"], "L0")
            self.assertEqual(cfg["material"]["K_dr"], "lambda+mu")

    def test_v2_tasks_are_three_couplings_at_l0(self):
        tasks = build_v2_tasks()
        self.assertEqual([task.label for task in tasks], ["one_pass", "fixed_stress", "monolithic"])
        for task in tasks:
            cfg = task.effective_config
            self.assertEqual(cfg["case"], "v2")
            self.assertEqual(cfg["weight"]["name"], "L0")
            self.assertEqual(cfg["geometry"]["length"], 1.0)
            self.assertEqual(cfg["geometry"]["force"], 2_000_000.0)
            self.assertEqual(cfg["material"]["K_dr"], "lambda+mu")

    def test_weight_scan_has_eight_entries(self):
        labels = [label for label, _weight in paper_weights()]
        self.assertEqual(labels, [
            "L0", "Lloc", "Lk-1e-1", "Lk-1e-2", "Lk-1e-3", "Lk-1e-4",
            "Lmatch-b0", "Lmatch-b1",
        ])

    def test_solve_is_not_implemented_and_skips_dolfinx(self):
        self.assertNotIn("dolfinx", sys.modules)
        with self.assertRaises(NotImplementedError):
            solve({}, Path("."))
        self.assertNotIn("dolfinx", sys.modules)


class PostprocessTests(unittest.TestCase):
    def test_summary_keeps_one_sided_and_opening(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "steps.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=STEPS_COLUMNS)
                writer.writeheader()
                writer.writerow({
                    "step": "1", "time": "0.1", "n_iter": "12",
                    "pressure_l2": "1e-4",
                    "aperture_u_plus_l2": "0.02",
                    "aperture_opening_l2": "0.03",
                })
            summary = summarize_steps(path)
        self.assertEqual(summary["n_iter"], "12")
        self.assertEqual(summary["aperture_u_plus_l2"], "0.02")
        self.assertEqual(summary["aperture_opening_l2"], "0.03")


if __name__ == "__main__":
    unittest.main()
