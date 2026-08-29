"""Reproducible Structural Graph research pipeline for trimesh2quad."""

from .core.io import ContractError, Mesh, load_triangle_obj

__all__ = ["Mesh", "ContractError", "load_triangle_obj"]
__version__ = "1.0.0"
