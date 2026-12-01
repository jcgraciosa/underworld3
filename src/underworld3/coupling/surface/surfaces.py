r"""Backend-neutral descriptions of the surface a surface-process code runs on.

Each backend builds its own mesh of the surface from one of these, so the same
model description runs on any backend.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class BoxSurface:
    r"""A rectangle in :math:`(x, y)`; the elevation is the absolute :math:`z` of the surface.

    Parameters
    ----------
    extent : (x0, x1, y0, y1)
    resolution : float
        Target node spacing.
    elevation : float or callable
        Initial elevation, or ``f(points) -> h`` with ``points`` of shape (n, 2).
    base_level : {"edges", "none"}
        ``"edges"``: nodes on the rectangle's edges are base level (water and
        sediment leave there, their elevation is fixed).
    """

    extent: tuple
    resolution: float
    elevation: Any = 0.0
    base_level: str = "edges"

    geometry = "box"
    radius = None

    def initial_elevation(self, points):
        """The initial elevation at ``points`` (shape (n, 2))."""
        points = np.asarray(points, dtype=float)
        if callable(self.elevation):
            return np.asarray(self.elevation(points), dtype=float).reshape(-1)
        return np.full(points.shape[0], float(self.elevation))


@dataclass
class SphereSurface:
    r"""A sphere of radius ``radius``; the elevation is the height above it.

    Parameters
    ----------
    radius : float
    resolution : float
        Target node spacing (arc length).
    elevation : float or callable
        Initial height, or ``f(points) -> h`` with Cartesian ``points`` of shape (n, 3) on the sphere.
    sea_level : float or None
        Nodes with height at or below it are base level; ``None`` for no sea.
    """

    radius: float
    resolution: float
    elevation: Any = 0.0
    sea_level: Any = 0.0

    geometry = "sphere"

    def initial_elevation(self, points):
        """The initial height at Cartesian ``points`` on the sphere (shape (n, 3))."""
        points = np.asarray(points, dtype=float)
        if callable(self.elevation):
            return np.asarray(self.elevation(points), dtype=float).reshape(-1)
        return np.full(points.shape[0], float(self.elevation))
