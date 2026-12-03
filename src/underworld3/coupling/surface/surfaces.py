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
    base_level : {"edges", "ends", "none"}
        ``"edges"``: nodes on the rectangle's edges are base level (water and
        sediment leave there, their elevation is fixed). ``"ends"``: only those
        on the edges :math:`x = x_0` and :math:`x = x_1`; the other two are
        closed. ``"none"``: every edge is closed.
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
class StripSurface:
    r"""The surface of a 2-D tectonic model :math:`(x, z)`: a narrow box, :math:`0 \le y \le` ``width``.

    Surface-process codes run on two-dimensional surfaces, so a 2-D model
    couples to a strip whose elevation depends on :math:`x` alone and receives
    it averaged across its width. A backend builds it as the box ``extent``.

    Parameters
    ----------
    x_range : (x0, x1)
    resolution : float
        Target node spacing.
    width : float, optional
        Width of the strip; default four times ``resolution``, a few nodes across.
    elevation : float or callable
        Initial elevation, or ``f(x) -> h`` with ``x`` of shape (n,).
    base_level : {"ends", "none"}
        ``"ends"``: water and sediment leave at the two ends, :math:`x = x_0`
        and :math:`x = x_1`, whose elevation is fixed. The long sides are
        closed either way.
    """

    x_range: tuple
    resolution: float
    width: Any = None
    elevation: Any = 0.0
    base_level: str = "ends"

    geometry = "box"
    radius = None

    def __post_init__(self):
        if self.base_level not in ("ends", "none"):
            raise ValueError(f"a strip's base_level is 'ends' or 'none', got {self.base_level!r}")

    @property
    def extent(self):
        """The box the strip is: ``(x0, x1, 0, width)``."""
        width = 4.0 * self.resolution if self.width is None else float(self.width)
        return (float(self.x_range[0]), float(self.x_range[1]), 0.0, width)

    def initial_elevation(self, points):
        """The initial elevation at ``points`` (shape (n, 2)), from their :math:`x`."""
        x = np.asarray(points, dtype=float)[:, 0]
        if callable(self.elevation):
            return np.asarray(self.elevation(x), dtype=float).reshape(-1)
        return np.full(x.shape[0], float(self.elevation))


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
