"""配置读取、校验与命令行覆盖。

求解器只读 JSON。算例文件覆盖 configs/base.json，命令行覆盖最后生效。
材料参数不随 weight 或 coupling 改变：这两项只决定稳定权重和 (u, p) 的解法。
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
# Lkappa 和 Lstar 只改压力方程的稳定项，动量方程与 L0、Lloc 相同。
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
        raise ValueError(f"配置根节点必须是对象: {path}")
    return data


def _matches(value: float, choices: tuple[float, ...]) -> bool:
    return any(math.isclose(float(value), choice, rel_tol=0.0, abs_tol=1e-15) for choice in choices)


def validate_config(cfg: dict[str, Any]) -> None:
    """尽早拒绝和论文对照轴不一致的输入。"""
    case = cfg.get("case")
    if case not in CASES:
        raise ValueError(f"不支持的 case={case!r}，应为 {sorted(CASES)}")
    weight = cfg["weight"]
    name = weight["name"]
    if name not in WEIGHTS:
        raise ValueError(f"不支持的 weight.name={name!r}")
    if name == "Lk":
        if weight.get("k") is None or not _matches(weight["k"], LK_VALUES):
            raise ValueError(f"Lk 的 k 必须是 {list(LK_VALUES)}")
    if name == "Lmatch":
        b = weight.get("b")
        if b is None or int(b) not in LMATCH_B:
            raise ValueError("Lmatch 的 b 必须是 0 或 1")
    if name == "Lkappa":
        if weight.get("kappa") is None or not _matches(weight["kappa"], LKAPPA_VALUES):
            raise ValueError(f"Lkappa 的 kappa 必须是 {list(LKAPPA_VALUES)}")
    if name == "Lstar" and weight.get("kappa") is not None:
        raise ValueError("Lstar 的下限由几何和模量算出，不接受 kappa")
    if name in {"Lkappa", "Lstar"} and case in {"v1", "v2"}:
        raise ValueError("Lkappa 和 Lstar 只用于有裂缝的 V3–V5")
    coupling = cfg.get("coupling")
    if coupling == "fixed_strain":
        raise ValueError("不实现 fixed-strain；coupling 只能是 one_pass、fixed_stress、monolithic")
    if coupling not in COUPLINGS:
        raise ValueError(f"不支持的 coupling={coupling!r}")
    if cfg["discretization"]["family"] != "P1":
        raise ValueError("第一版三个场都用 P1")
    if cfg["discretization"]["phase_field"]["intact"] != 1:
        raise ValueError("相场约定 v=1 为完好")
    material = cfg["material"]
    for key in ("E", "nu", "alpha_m"):
        if key not in material:
            raise ValueError(f"material.{key} 缺失")
    if material.get("K_dr") != "lambda+mu":
        raise ValueError("平面应变的 K_dr 固定为 lambda+mu，不与三维体积模量混用")


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = _read_json(DEFAULT_CONFIG)
    if path:
        cfg = deep_merge(cfg, _read_json(Path(path).resolve()))
    if overrides:
        cfg = deep_merge(cfg, overrides)
    validate_config(cfg)
    return cfg
