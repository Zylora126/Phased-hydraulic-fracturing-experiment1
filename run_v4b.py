#!/usr/bin/env python3
"""V4b 注水版 Sneddon：同一次计算同时给出迭代次数和缝宽误差。

几何、材料、注入和带状网格都与 V5 相同，G_c 取很大，缝不扩展，算到破裂前。
求解轴：L0、Lloc、Lkappa 四档、Lstar，动量方程都相同，开度应当一致，只比迭代次数。
本构轴：Lk 的 k=1e-2 和 1e-3，残余刚度改变开度。
Lmatch 在 α_m=0 时缝面载荷为 0，V4 已经给出这一结论，这里不再跑。
"""
from __future__ import annotations

import argparse
from pathlib import Path

from solver.config import LKAPPA_VALUES
from utils import Task, common_arguments, run_tasks


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / "v4b_sneddon_injection.json"


def v4b_weights() -> list[tuple[str, dict]]:
    items = [
        ("L0", {"name": "L0", "k": None, "b": None}),
        ("Lloc", {"name": "Lloc", "k": None, "b": None}),
    ]
    items += [
        (f"Lkappa-{kappa:.0e}".replace("e-0", "e-"), {"name": "Lkappa", "k": None, "b": None, "kappa": kappa})
        for kappa in LKAPPA_VALUES
    ]
    items.append(("Lstar", {"name": "Lstar", "k": None, "b": None}))
    items += [
        ("Lk-1e-2", {"name": "Lk", "k": 1e-2, "b": None}),
        ("Lk-1e-3", {"name": "Lk", "k": 1e-3, "b": None}),
    ]
    return items


def build_tasks() -> list[Task]:
    return [
        Task("v4b", CONFIG, {"weight": weight, "coupling": "fixed_stress"}, label)
        for label, weight in v4b_weights()
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    args = parser.parse_args()
    rows = run_tasks(
        build_tasks(), force=args.force, dry_run=args.dry_run,
        max_runs=args.max_runs, timeout_s=args.timeout)
    return int(any(row.get("status") in {"failed", "timeout"} for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
