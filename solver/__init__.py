"""Poroelastic phase-field solver package. dolfinx is imported inside functions after core.solve dispatches."""

from .config import load_config

__all__ = ["load_config"]
