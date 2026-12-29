"""Configuration loading, validation, and command-line overrides.

The solver reads JSON only. A case file overrides configs/base.json, and the command line overrides last.
Material parameters do not change with weight or coupling: those two items only choose the stabilization weight and the (u, p) solve.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "base.json"

CASES = {"v1", "v2", "v3", "v4", "v5"}
WEIGHTS = {"L0", "Lloc", "Lk", "Lmatch", "Lkappa", "Lstar"}
COUPLINGS = {"one_pass", "fixed_stress", "monolithic"}
LK_VALUES = (1e-1, 1e-2, 1e-3, 1e-4)
LKAPPA_VALUES = (1e-1, 1e-2, 1e-3, 1e-4)
LMATCH_B = (0, 1)
# Lkappa and Lstar change only the stabilization term of the pressure equation. The momentum equation is the same as L0 and Lloc.
SOLVER_ONLY_WEIGHTS = {"L0", "Lloc", "Lkappa", "Lstar"}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"The configuration root must be an object: {path}")
    return data


def _matches(value: float, choices: tuple[float, ...]) -> bool:
    return any(math.isclose(float(value), choice, rel_tol=0.0, abs_tol=1e-15) for choice in choices)


def validate_config(cfg: dict[str, Any]) -> None:
    """Reject inputs that do not match the comparison axes of the paper as early as possible."""
    case = cfg.get("case")
    if case not in CASES:
        raise ValueError(f"Unsupported case={case!r}; expected one of {sorted(CASES)}")
    weight = cfg["weight"]
    name = weight["name"]
    if name not in WEIGHTS:
        raise ValueError(f"Unsupported weight.name={name!r}")
    if name == "Lk":
        if weight.get("k") is None or not _matches(weight["k"], LK_VALUES):
            raise ValueError(f"Lk k must be one of {list(LK_VALUES)}")
    if name == "Lmatch":
        b = weight.get("b")
        if b is None or int(b) not in LMATCH_B:
            raise ValueError("Lmatch b must be 0 or 1")
    if name == "Lkappa":
        if weight.get("kappa") is None or not _matches(weight["kappa"], LKAPPA_VALUES):
            raise ValueError(f"Lkappa kappa must be one of {list(LKAPPA_VALUES)}")
    if name == "Lstar" and weight.get("kappa") is not None:
        raise ValueError("The Lstar floor is computed from the geometry and the moduli; kappa is not accepted")
    if name in {"Lkappa", "Lstar"} and case in {"v1", "v2"}:
        raise ValueError("Lkappa and Lstar are used only for the cracked cases V3-V5")
    coupling = cfg.get("coupling")
    if coupling == "fixed_strain":
        raise ValueError("fixed-strain is not implemented; coupling must be one_pass, fixed_stress, or monolithic")
    if coupling not in COUPLINGS:
        raise ValueError(f"Unsupported coupling={coupling!r}")
    if cfg["discretization"]["family"] != "P1":
        raise ValueError("The first version uses P1 for all three fields")
    if cfg["discretization"]["phase_field"]["intact"] != 1:
        raise ValueError("The phase-field convention is v=1 intact")
    material = cfg["material"]
    for key in ("E", "nu", "alpha_m"):
        if key not in material:
            raise ValueError(f"material.{key} is missing")
    if material.get("K_dr") != "lambda+mu":
        raise ValueError("Plane-strain K_dr is fixed at lambda+mu and is not mixed with the three-dimensional bulk modulus")


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = _read_json(DEFAULT_CONFIG)
    if path:
        cfg = deep_merge(cfg, _read_json(Path(path).resolve()))
    if overrides:
        cfg = deep_merge(cfg, overrides)
    validate_config(cfg)
    return cfg
