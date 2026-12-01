r"""Serial surface-process codes driven through NumPy arrays.

An engine runs in one process, on a planar triangulation, and knows nothing of
MPI or underworld3. :class:`~underworld3.coupling.surface.placement.RootSurface`
runs it on rank 0 of the tectonic model, or in another Python environment
through :mod:`~underworld3.coupling.surface.bridge`. This package therefore
imports only NumPy and SciPy, never underworld3.
"""

import abc

import numpy as np


def elevation_datum(elevation, base):
    r"""The elevation a surface code holds its zero at: the mean of ``elevation[base]``.

    The mean (of every node if ``base`` selects none) is rounded to a multiple
    of the largest power of two not above the relief, so the datum is 0 for a
    surface already near 0 and :math:`h - \text{datum}` is exact for one far from it.

    Parameters
    ----------
    elevation : ndarray, shape (n,)
        Initial elevation.
    base : ndarray of bool, shape (n,)
        The base-level nodes.

    Returns
    -------
    float
    """
    elevation = np.asarray(elevation, dtype=float)
    mean = float(elevation[base].mean() if np.any(base) else elevation.mean())
    relief = float(np.ptp(elevation))
    if relief == 0.0:
        return mean
    quantum = 2.0 ** np.floor(np.log2(relief))
    return float(quantum * np.round(mean / quantum))


def triangle_areas(points, cells):
    """Area of each triangle of a planar triangulation."""
    p = points[cells]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    return 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])


def lumped_area(points, cells):
    r"""Lumped P1 nodal area :math:`A_i = \sum_{c \ni i} |c| / 3` (as uwsp's ``nodal_area``)."""
    share = triangle_areas(points, cells) / 3.0
    return sum(np.bincount(cells[:, k], weights=share, minlength=points.shape[0]) for k in range(3))


def box_triangulation(extent, resolution, jitter=0.2, seed=0, lattice="jittered"):
    r"""A Delaunay triangulation of a rectangle, with nodes on its edges.

    Parameters
    ----------
    extent : (x0, x1, y0, y1)
    resolution : float
        Target node spacing.
    jitter : float
        ``lattice="jittered"``: random displacement of interior nodes, as a
        fraction of the spacing, so that flow paths are not aligned with a lattice.
    seed : int
        ``lattice="jittered"``: seed of the jitter; the same arguments give the same mesh.
    lattice : {"jittered", "hex"}
        ``"jittered"``: a regular grid with jittered interior nodes (about a fifth
        of its triangles obtuse). ``"hex"``: staggered rows of near-equilateral
        triangles, with right-angled half cells along two sides and no obtuse
        triangle, so the Voronoi cells tile the rectangle, as a code that adds
        unsigned Voronoi partitions (goSPL) needs; no flow path is parallel to :math:`y`.

    Returns
    -------
    points : ndarray, shape (n, 2)
    cells : ndarray of int, shape (k, 3)
    fixed : ndarray of bool, shape (n,)
        Nodes on the edges of the rectangle (the base level).
    """
    from scipy.spatial import Delaunay

    if lattice == "hex":
        points, edge = _hex_lattice(extent, resolution)
        return points, Delaunay(points).simplices.astype(np.int64), edge
    if lattice != "jittered":
        raise ValueError(f"lattice must be 'jittered' or 'hex', got {lattice!r}")

    x0, x1, y0, y1 = extent
    nx = max(2, int(round((x1 - x0) / resolution)) + 1)
    ny = max(2, int(round((y1 - y0) / resolution)) + 1)
    x, y = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y0, y1, ny))
    points = np.column_stack((x.ravel(), y.ravel()))
    edge = (np.isclose(points[:, 0], x0) | np.isclose(points[:, 0], x1)
            | np.isclose(points[:, 1], y0) | np.isclose(points[:, 1], y1))
    spacing = np.array([(x1 - x0) / (nx - 1), (y1 - y0) / (ny - 1)])
    rng = np.random.default_rng(seed)
    points[~edge] += jitter * spacing * rng.uniform(-1.0, 1.0, size=(int((~edge).sum()), 2))
    cells = Delaunay(points).simplices.astype(np.int64)
    return points, cells, edge


def _hex_lattice(extent, resolution):
    """Nodes of :func:`box_triangulation`'s ``"hex"`` lattice and the mask of those on the edges."""
    x0, x1, y0, y1 = (float(value) for value in extent)
    nx = max(2, int(round((x1 - x0) / resolution)) + 1)
    even = np.linspace(x0, x1, nx)
    # alternate rows are shifted by half a spacing and closed by a node on each side
    odd = np.concatenate(([x0], 0.5 * (even[:-1] + even[1:]), [x1]))
    # rows of equilateral triangles lie sqrt(3)/2 spacings apart
    ny = max(2, int(round((y1 - y0) / (0.5 * np.sqrt(3.0) * (even[1] - even[0])))) + 1)
    rows, edges = [], []
    for j, y in enumerate(np.linspace(y0, y1, ny)):
        x = even if j % 2 == 0 else odd
        rows.append(np.column_stack((x, np.full(x.size, y))))
        on_edge = np.zeros(x.size, dtype=bool)
        on_edge[[0, -1]] = True
        on_edge[:] |= j in (0, ny - 1)
        edges.append(on_edge)
    return np.vstack(rows), np.concatenate(edges)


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

    @abc.abstractmethod
    def run(self, dt):
        """Run the surface processes over ``dt``; return ``{"eroded": volume, "deposited": volume}``."""
