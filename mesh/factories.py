"""五个验证算例的网格工厂。

V1、V2、V3、V4 用 dolfinx 的矩形网格。V1 的柱长来自预印本，横向高度只用来施加
单轴约束。V2 是 Mandel 的四分之一试样。V3 用 ARMA 图 1 的 30 m×15 m。
V4 用 You–Yoshioka 2023 图 7 的 90 m×60 m。
V5 用第 4.4 节图 11 的半模型 45 m×120 m。缝都用相场表示，不切网格。
mesh.band 给出时，先建粗的结构网格，再把带内的边加密 levels 次（每次边长减半）。
"""
from __future__ import annotations

from typing import Any


def build_mesh(cfg: dict[str, Any]):
    """按 cfg['case'] 生成网格。dolfinx 在本函数内部导入。"""
    case = cfg.get("case")
    if case not in {"v1", "v2", "v3", "v4", "v5"}:
        source = cfg.get("geometry", {}).get("source", "文献")
        raise NotImplementedError(
            f"算例 {case} 的网格尚未实现；几何待从 {source} 抄入。"
        )
    geometry = cfg["geometry"]
    length, height = geometry.get("length"), geometry.get("height")
    if length is None or height is None:
        raise ValueError(f"{case} 需要 geometry.length 和 geometry.height。")
    mesh_cfg = cfg.get("mesh") or {}
    nx, ny = mesh_cfg.get("nx"), mesh_cfg.get("ny")
    if not nx or not ny:
        raise ValueError(f"{case} 需要 mesh.nx 和 mesh.ny。")

    import numpy as np
    from mpi4py import MPI
    from dolfinx import mesh

    msh = mesh.create_rectangle(
        MPI.COMM_WORLD,
        [np.array([0.0, 0.0]), np.array([float(length), float(height)])],
        [int(nx), int(ny)],
        cell_type=mesh.CellType.triangle,
    )
    band = mesh_cfg.get("band")
    if not band:
        return msh
    x_range, y_range = _band_box(band)
    coarse = min(float(length) / int(nx), float(height) / int(ny))
    for level in range(int(band["levels"])):
        # 外扩一个当前单元，过渡单元落在带外，带内的单元尺寸一致。
        margin = coarse / 2 ** level
        msh.topology.create_entities(1)
        edges = mesh.locate_entities(msh, 1, lambda x: (
            (x[0] >= x_range[0] - margin) & (x[0] <= x_range[1] + margin)
            & (x[1] >= y_range[0] - margin) & (x[1] <= y_range[1] + margin)))
        msh, _, _ = mesh.refine(msh, edges)
    return msh


def element_size(cfg: dict[str, Any]) -> float:
    """缝所在位置的单元边长。加密带内是粗网格边长除以 2^levels。"""
    geometry, mesh_cfg = cfg["geometry"], cfg["mesh"]
    coarse = min(float(geometry["length"]) / int(mesh_cfg["nx"]),
                 float(geometry["height"]) / int(mesh_cfg["ny"]))
    band = mesh_cfg.get("band")
    if not band:
        return coarse
    _band_box(band)
    return coarse / 2 ** int(band["levels"])


def _band_box(band: dict[str, Any]) -> tuple[tuple[float, float], tuple[float, float]]:
    x_range = tuple(float(value) for value in band["x"])
    y_range = tuple(float(value) for value in band["y"])
    if len(x_range) != 2 or len(y_range) != 2 or x_range[0] >= x_range[1] or y_range[0] >= y_range[1]:
        raise ValueError("mesh.band 的 x、y 必须是递增的两个数。")
    if int(band["levels"]) < 1:
        raise ValueError("mesh.band.levels 至少为 1。")
    return x_range, y_range
