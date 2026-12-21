"""单次 (u, p, v) 求解。

实现时在本函数内部导入 dolfinx，保持配置测试和 --dry-run 不依赖 FEniCSx。
时间步内先在冻结的相场下把位移和压力迭代到收敛，再更新一次相场。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def solve(cfg: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    """返回写入 metrics.json 的标量。dolfinx 在各算例函数内部导入。"""
    case = cfg.get("case")
    if case == "v1":
        from .consolidation import solve_v1

        return solve_v1(cfg, output_dir)
    if case == "v2":
        from .mandel_solver import solve_v2

        return solve_v2(cfg, output_dir)
    if case == "v3":
        from .prefracture import solve_v3

        return solve_v3(cfg, output_dir)
    if case == "v4":
        from .sneddon import solve_v4

        return solve_v4(cfg, output_dir)
    if case == "v5":
        from .kgd import solve_v5

        return solve_v5(cfg, output_dir)
    raise NotImplementedError(
        "目前实现了 V1 固结、V2 Mandel、V3 预制缝、V4 Sneddon 和 V5 KGD。"
    )
