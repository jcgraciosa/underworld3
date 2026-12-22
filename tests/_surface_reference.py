r"""Backend-independent references and small LEMs for the LEM tests.

Everything here is NumPy on the whole surface, so a test can recompute what a
backend should have done without using the backend's own flow routing.
"""

import numpy as np
from scipy.spatial import cKDTree

import underworld3 as uw
from underworld3.coupling.lem import RootLEM
from underworld3.coupling.lem.engines import LEMEngine
from underworld3.coupling.lem.engines.geometry import fibonacci_sphere


def dome(points):
    """A surface on (0, 2) x (0, 1): 0 on the edges, positive inside and without a pit, so water leaves at the edges."""
    x, y = points[:, 0], points[:, 1]
    return np.sin(0.5 * np.pi * x) * np.sin(np.pi * y) * (0.2 + 0.05 * x + 0.02 * y)


def gathered_surface(lem):
    r"""The whole surface on every rank: ``coords, h, area, fixed, cells``, nodes in the order of ``gather()``.

    ``coords`` are :math:`(x, y)` in a box and Cartesian on a sphere. The owned
    layout and the transfer layout share no numbering, so the nodes are matched
    by their coordinates; a match farther than round-off fails.
    """
    comm = uw.mpi.comm
    dim = 2 if lem.geometry == "box" else 3
    coords, h = lem.gather()
    coords = coords[:, :dim]
    owned = np.vstack(comm.allgather(np.asarray(lem.node_coordinates(), dtype=float)[:, :dim]))
    area = np.concatenate(comm.allgather(np.asarray(lem.node_area(), dtype=float)))
    fixed = np.concatenate(comm.allgather(np.asarray(lem.fixed_nodes(), dtype=bool)))
    tri_coords, cells = lem.triangulation()
    cells = np.asarray(cells, dtype=np.int64).reshape(-1, 3)
    cells = cells[(cells >= 0).all(axis=1)]
    corners = np.vstack(comm.allgather(np.asarray(tri_coords, dtype=float)[:, :dim][cells].reshape(-1, dim)))

    tree = cKDTree(coords)
    round_off = 1.0e-9 * np.ptp(coords, axis=0).max()
    gap, order = tree.query(owned)
    assert gap.max() < round_off, "gather() misses owned nodes"
    assert np.array_equal(np.sort(order), np.arange(h.size)), "a node is owned twice or not at all"
    gap, corner_node = tree.query(corners)
    assert gap.max() < round_off, "the triangulation has nodes that no rank owns"
    node_area = np.zeros(h.size)
    node_area[order] = area
    node_fixed = np.zeros(h.size, dtype=bool)
    node_fixed[order] = fixed
    cells = np.unique(np.sort(corner_node.reshape(-1, 3), axis=1), axis=0)
    return coords, h, node_area, node_fixed, cells


def raster_d8_edges(coords, dx, dy):
    """The node pairs of a raster that D8 routing joins: each node and its orthogonal and diagonal neighbours."""
    reach = np.hypot(dx, dy)
    # nearer than the next ring of nodes, two spacings away
    assert reach < 2.0 * min(dx, dy), "a raster this anisotropic has no D8 radius"
    return np.array(sorted(cKDTree(coords).query_pairs(1.01 * reach)), dtype=np.int64)


def steepest_descent(coords, h, cells, edges=None):
    """Receiver and slope of every node by steepest descent (a pit: itself, 0).

    Along the triangulation's edges, or along ``edges`` (node pairs) when given.
    """
    if edges is None:
        edges = np.unique(np.sort(np.vstack((cells[:, [0, 1]], cells[:, [1, 2]], cells[:, [2, 0]])), axis=1), axis=0)
    source = np.concatenate((edges[:, 0], edges[:, 1]))
    target = np.concatenate((edges[:, 1], edges[:, 0]))
    slope = (h[source] - h[target]) / np.linalg.norm(coords[source] - coords[target], axis=1)
    order = np.lexsort((-slope, source))
    steepest = order[np.unique(source[order], return_index=True)[1]]
    steepest = steepest[slope[steepest] > 0.0]
    receiver = np.arange(h.size)
    receiver[source[steepest]] = target[steepest]
    node_slope = np.zeros(h.size)
    node_slope[source[steepest]] = slope[steepest]
    return receiver, node_slope


def accumulated_discharge(h, receiver, area, fixed, rain=1.0):
    r""":math:`Q = \int_{\mathrm{up}} P\, dA` at every node, accumulated down ``receiver`` with the fixed nodes as sinks."""
    free = ~fixed
    discharge = rain * area
    for i in np.argsort(-h):
        if free[i] and receiver[i] != i:
            discharge[receiver[i]] += discharge[i]
    return discharge


def stream_power_rates(coords, h, area, fixed, cells, K, m=0.5, n=1.0, G=0.0, rain=1.0, d=0.0, edges=None):
    r"""Erosion and deposition rates of :class:`FluvialProcess`, at every node of ``h``.

    Steepest descent along the edges (:func:`steepest_descent`), :math:`Q`
    accumulated over ``area`` (:func:`accumulated_discharge`),
    :math:`E = K P^d Q^m S^n`, and Yuan et al. (2019)
    :math:`Q_{s,i} = (Q_{s,\mathrm{in},i} + E_i A_i) / (1 + G A_i / Q_i)`,
    :math:`D_i = G Q_{s,i} / Q_i`; neither on a fixed node.
    """
    receiver, slope = steepest_descent(coords, h, cells, edges)
    free = ~fixed
    downstream = np.argsort(-h)
    discharge = accumulated_discharge(h, receiver, area, fixed, rain)
    erosion = np.where(free, K * rain**d * discharge**m * slope**n, 0.0)
    deposition = np.zeros(h.size)
    sediment = erosion * area
    for i in downstream:
        if free[i]:
            sediment[i] /= 1.0 + G * area[i] / discharge[i]
            deposition[i] = G * sediment[i] / discharge[i]
            if receiver[i] != i:
                sediment[receiver[i]] += sediment[i]
    return erosion, deposition


def cap(points):
    """A bump of height 0.05 on the unit sphere, centred on +x."""
    e = np.asarray(points) / np.linalg.norm(points, axis=1)[:, None]
    return 0.05 * np.exp(-((e[:, 0] - 1.0) ** 2 + e[:, 1] ** 2 + e[:, 2] ** 2) / 0.3**2)


class _SphereEngine(LEMEngine):
    """No processes, on the convex hull of a Fibonacci lattice of the unit sphere."""

    def __init__(self, n):
        points, cells = fibonacci_sphere(n)
        super().__init__(points, cells, np.zeros(n, dtype=bool), cap(points))

    def run(self, dt):
        return {"eroded": 0.0, "deposited": 0.0}


class _RootSphere(RootLEM):
    geometry = "sphere"
    radius = 1.0

    # RootLEM's empty layout off rank 0 is planar (n, 2); a sphere's is Cartesian (n, 3)
    def node_coordinates(self):
        return self.engine.points if self.engine else np.zeros((0, 3))

    def triangulation(self):
        return (self.engine.points, self.engine.cells) if self.engine else \
            (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))


def root_sphere(n=2000):
    return _RootSphere(lambda: _SphereEngine(n), fixed_boundary=False)
