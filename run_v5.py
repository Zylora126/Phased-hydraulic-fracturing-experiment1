#!/usr/bin/env python3
"""V5 韧性主导 KGD。权重列表由 V4b 的结果决定，默认只做筛选。

V4b 合格：每一步都在迭代上限内收敛，且开度剖面的形状误差不超过 APERTURE_GATE。
L0 和 Lloc 也按同一标准判断，不单独保留。

筛选：合格的权重各算到 SCREEN_T_END（破裂前），每 10 次迭代打印一次残差。
扩展：加 --propagate 时合格的权重算到 PROPAGATION_T_END，越过约 0.8 s 的破裂。
加 --full 时不覆盖 t_end，按配置里的 10 s 走完 109 步。
网格是带状加密（约 3.1 万个单元），K_m=1e-18 m²。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from utils import RESULTS, Task, common_arguments, read_summary, run_tasks


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / "v5_kgd.json"

SCREEN_T_END = 0.5
SCREEN_LOG_EVERY = 10
PROPAGATION_T_END = 2.0
APERTURE_GATE = 0.1


def v4b_passing_weights() -> list[tuple[str, dict]]:
    """读取 results/v4b 下已完成的任务，按标签顺序返回合格的权重。"""
    passed = []
    for row in read_summary():
        if row.get("study") != "v4b" or row.get("status") != "completed":
            continue
        out = Path(row["output_dir"])
        metrics_file, config_file = out / "metrics.json", out / "effective_config.json"
        if not metrics_file.exists() or not config_file.exists():
            continue
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        shape = metrics.get("opening_shape_l2")
        if int(metrics.get("capped_steps", 1)) != 0 or shape is None or not float(shape) <= APERTURE_GATE:
            continue
        weight = json.loads(config_file.read_text(encoding="utf-8"))["weight"]
        label = out.name.rsplit("-", 1)[0]
        passed.append((label, weight))
    return sorted(passed, key=lambda item: item[0])


def build_tasks(weights: list[tuple[str, dict]] | None = None) -> list[Task]:
    """合格权重各算到破裂前。这是 python3 run_v5.py 的默认任务。"""
    weights = v4b_passing_weights() if weights is None else weights
    return [
        _task(
            f"screen-{label}",
            weight,
            {
                "time": {"t_end": SCREEN_T_END},
                "solver": {"log_every": SCREEN_LOG_EVERY},
            },
        )
        for label, weight in weights
    ]


def build_propagation_tasks(weights: list[tuple[str, dict]] | None = None) -> list[Task]:
    """合格权重越过破裂，算到 PROPAGATION_T_END。"""
    weights = v4b_passing_weights() if weights is None else weights
    return [
        _task(
            f"propagate-{label}",
            weight,
            {
                "time": {"t_end": PROPAGATION_T_END},
                "solver": {"log_every": SCREEN_LOG_EVERY},
            },
        )
        for label, weight in weights
    ]


def build_full_tasks(weights: list[tuple[str, dict]] | None = None) -> list[Task]:
    """合格权重按配置里的 10 s 走完。前 10 步 0.01 s，之后 0.1 s，共 109 步。"""
    weights = v4b_passing_weights() if weights is None else weights
    return [
        _task(f"full-{label}", weight, {"solver": {"log_every": SCREEN_LOG_EVERY}})
        for label, weight in weights
    ]


def _task(label: str, weight: dict, schedule: dict) -> Task:
    overrides = {
        "weight": weight,
        "coupling": "fixed_stress",
    }
    overrides.update(schedule)
    return Task("v5", CONFIG, overrides, label)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    horizon = parser.add_mutually_exclusive_group()
    horizon.add_argument(
        "--propagate",
        action="store_true",
        help=f"V4b 合格的权重算到 t={PROPAGATION_T_END:g} s；默认只算到破裂前",
    )
    horizon.add_argument(
        "--full",
        action="store_true",
        help="V4b 合格的权重按配置算到 t=10 s，共 109 步",
    )
    args = parser.parse_args()
    if args.full:
        tasks = build_full_tasks()
    elif args.propagate:
        tasks = build_propagation_tasks()
    else:
        tasks = build_tasks()
    if not tasks:
        print(f"{RESULTS / 'v4b'} 里没有合格的权重。先运行 python3 run_v4b.py。")
        return 1
    print("V4b 合格的权重：", ", ".join(task.label for task in tasks))
    rows = run_tasks(
        tasks, force=args.force, dry_run=args.dry_run,
        max_runs=args.max_runs, timeout_s=args.timeout)
    return int(any(row.get("status") in {"failed", "timeout"} for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
