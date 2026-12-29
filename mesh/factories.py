"""Mesh factories for the five verification cases.

V1, V2, V3, and V4 use dolfinx rectangle meshes. The V1 column length comes from the preprint, and the transverse height is used only to impose the uniaxial constraint. V2 is the Mandel quarter specimen. V3 uses the 30 m x 15 m domain of ARMA Figure 1.
V4 uses the 90 m x 60 m domain of You-Yoshioka 2023 Figure 7.
V5 uses the 45 m x 120 m half-model of Section 4.4, Figure 11. Cracks are represented by the phase field, and the mesh is not cut.
When mesh.band is given, a coarse structured mesh is built first, and edges inside the band are refined levels times (each edge length is halved).
"""
from __future__ import annotations

from typing import Any


def build_mesh(cfg: dict[str, Any]):
    """Build the mesh for cfg['case']. dolfinx is imported inside this function."""
    case = cfg.get("case")
    if case not in {"v1", "v2", "v3", "v4", "v5"}:
        source = cfg.get("geometry", {}).get("source", "the literature")
        raise NotImplementedError(
            f"The mesh for case {case} is not implemented; the geometry is still to be copied from {source}."
        )
    geometry = cfg["geometry"]
    length, height = geometry.get("length"), geometry.get("height")
    if length is None or height is None:
        raise ValueError(f"{case} needs geometry.length and geometry.height.")
    mesh_cfg = cfg.get("mesh") or {}
    nx, ny = mesh_cfg.get("nx"), mesh_cfg.get("ny")
    if not nx or not ny:
        raise ValueError(f"{case} needs mesh.nx and mesh.ny.")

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
        # Expand by one current element so that transition elements lie outside the band and the band has a uniform element size.
        margin = coarse / 2 ** level
        msh.topology.create_entities(1)
        edges = mesh.locate_entities(msh, 1, lambda x: (
            (x[0] >= x_range[0] - margin) & (x[0] <= x_range[1] + margin)
            & (x[1] >= y_range[0] - margin) & (x[1] <= y_range[1] + margin)))
        msh, _, _ = mesh.refine(msh, edges)
    return msh


def element_size(cfg: dict[str, Any]) -> float:
    """Element edge length at the crack. Inside the refined band it is the coarse edge length divided by 2^levels."""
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
        raise ValueError("mesh.band x and y must each be two increasing numbers.")
    if int(band["levels"]) < 1:
        raise ValueError("mesh.band.levels must be at least 1.")
    return x_range, y_range
