r"""Serial surface-process codes driven through NumPy arrays.

An engine runs in one process, on a planar triangulation, and knows nothing of
MPI or underworld3. :class:`~underworld3.coupling.surface.placement.RootSurface`
runs it on rank 0 of the tectonic model, or in another Python environment
through :mod:`~underworld3.coupling.surface.bridge`. This package therefore
imports only NumPy and SciPy, never underworld3.
"""

import abc

import numpy as np

from .geometry import lumped_area


class SurfaceEngine(abc.ABC):
    r"""A serial surface-process code on a planar triangulation.

    Parameters
    ----------
    points : ndarray, shape (n, 2)
    cells : ndarray of int, shape (k, 3)
    fixed : ndarray of bool, shape (n,)
        Base-level nodes: water and sediment leave there, their elevation is fixed.
    elevation : ndarray, shape (n,)

    Subclasses implement :meth:`run`.
    """

    advects = False

    def __init__(self, points, cells, fixed, elevation):
        self.points = np.ascontiguousarray(points, dtype=float)
        self.cells = np.ascontiguousarray(cells, dtype=np.int64)
        self.fixed = np.asarray(fixed, dtype=bool).copy()
        self.node_area = lumped_area(self.points, self.cells)
        self._h = np.array(elevation, dtype=float).reshape(-1)

    @property
    def elevation(self):
        return self._h.copy()

    def set_elevation(self, h):
        self._h[...] = np.asarray(h, dtype=float).reshape(-1)

    def output_fields(self):
        """What the engine records at its nodes, for the output: ``{name: values}``; nothing by default."""
        return {}

    @abc.abstractmethod
    def run(self, dt):
        """Run the surface processes over ``dt``; return ``{"eroded": volume, "deposited": volume}``."""
