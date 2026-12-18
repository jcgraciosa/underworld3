r"""Parallel P1 interpolation on a surface triangulation.

:class:`SurfaceInterpolator` evaluates a nodal field of a surface model at
points held by any rank: the departure points of the semi-Lagrangian step, the
top nodes of the tectonic mesh, particles. The surface model supplies its
triangulation through :meth:`SurfaceModel.triangulation` in its own rank-local
layout: a partitioned mesh with ghost nodes (quagmire3, goSPL), or the whole mesh on
rank 0 and nothing elsewhere (serial codes).

The location is done once per set of points:

1. Every rank publishes a bounding box of its local cells.
2. Each point is sent to the ranks whose box contains it. The receiving rank
   finds the cell that contains it and returns a score, the smallest
   barycentric coordinate (non-negative inside the cell). The best score
   wins, ties going to the lowest rank.
3. A point that no rank contains is outside the surface, and takes the value
   at the nearest point of the surface: it is sent to every rank whose box
   can hold that point, each returns its distance to its own cells, and the
   nearest wins, ties going to the lowest rank.

So the answer does not depend on the partition.
:meth:`SurfaceInterpolator.apply` then costs one exchange. ``geometry="box"``
uses the first two coordinates :math:`(x, y)`; ``"sphere"`` uses the direction
of each point, so a point may be at any radius, and distances are chords
between directions.

Ported from ``uwsp.coupling.transfer`` (N. Lu), generalised from a Quagmire
graph to any triangulation.
"""

import itertools

import numpy as np
from scipy.spatial import cKDTree

import underworld3 as uw

# Barycentric scores are dimensionless, so these bounds are relative to the cell.
_INSIDE_SCORE = -1.0e-8       # a point with a smaller best score is outside the surface
_TIE_SCORE = 1.0e-12          # scores closer than this are a tie (the lower rank wins)
_TIE_DISTANCE = 1.0e-12       # distances closer than this fraction are a tie (the lower rank wins)
_ROUND_OFF = 1.0e-9           # boxes and search radii also grow by this fraction of the coordinate scale
_CANDIDATE_CELLS = 8          # nearest cell centroids tested per point before the full search
_CANDIDATE_EDGES = 4          # nearest boundary edges that bound the search for the nearest point


def unit_vectors(points):
    """Directions of ``points`` from the origin (rows of zeros stay zero)."""
    points = np.asarray(points, dtype=float)
    norm = np.linalg.norm(points, axis=1)
    norm[norm == 0.0] = 1.0
    return points / norm[:, None]


def _raise_on_every_rank(error, failed):
    """Raise ``error`` on this rank, and a RuntimeError on the others, if any rank had one (collective).

    A rank that raised alone would leave the others waiting in the next collective.
    """
    failures = uw.mpi.comm.allgather(None if error is None else f"{type(error).__name__}: {error}")
    if error is not None:
        raise error
    for rank, failure in enumerate(failures):
        if failure is not None:
            raise RuntimeError(f"{failed} on rank {rank}: {failure}")


def _pairs_within(tree, points, radius):
    """``(point, item)`` index pairs of the items of ``tree`` within ``radius`` of each point."""
    hits = tree.query_ball_point(points, radius)
    counts = np.fromiter(map(len, hits), dtype=np.int64, count=len(points))
    items = np.fromiter(itertools.chain.from_iterable(hits), dtype=np.int64, count=int(counts.sum()))
    return np.repeat(np.arange(len(points)), counts), items


def _first_per_point(point, *keys):
    """Index of the pair with the smallest ``keys`` (compared in order) for each point that has a pair."""
    order = np.lexsort(keys[::-1] + (point,))
    return order[np.unique(point[order], return_index=True)[1]]


def _barycentric_plane(p, a, b, c):
    """Barycentric coordinates of 2-D points ``p`` in triangles ``(a, b, c)``."""
    v0, v1, v2 = b - a, c - a, p - a
    d00 = np.einsum("ij,ij->i", v0, v0)
    d01 = np.einsum("ij,ij->i", v0, v1)
    d11 = np.einsum("ij,ij->i", v1, v1)
    d20 = np.einsum("ij,ij->i", v2, v0)
    d21 = np.einsum("ij,ij->i", v2, v1)
    denom = d00 * d11 - d01 * d01
    denom = np.where(denom != 0.0, denom, np.finfo(float).tiny)
    l1 = (d11 * d20 - d01 * d21) / denom
    l2 = (d00 * d21 - d01 * d20) / denom
    return np.column_stack((1.0 - l1 - l2, l1, l2))


def _barycentric_sphere(p, a, b, c):
    r"""Barycentric coordinates of the rays through unit vectors ``p`` in triangles ``(a, b, c)``.

    Solves :math:`\mathbf p = s(\lambda_0\mathbf a + \lambda_1\mathbf b + \lambda_2\mathbf c)`
    with :math:`\sum\lambda = 1` (the gnomonic projection onto the plane of the
    triangle). A triangle on the far side of the sphere gets a very low score.
    """
    m = np.stack((a, b, c), axis=2)
    lam = np.full((p.shape[0], 3), -np.inf)
    regular = np.abs(np.linalg.det(m)) > 0.0
    if np.any(regular):
        sol = np.linalg.solve(m[regular], p[regular][:, :, None])[:, :, 0]
        total = sol.sum(axis=1)
        facing = total > 0.0
        sol[facing] /= total[facing, None]
        sol[~facing] = -np.inf
        lam[regular] = sol
    return lam


def _nearest_on_segment(p, a, b):
    """Parameter :math:`t` of the point :math:`a + t(b - a)` nearest to ``p``, and the distance to it."""
    ab = b - a
    length2 = np.maximum(np.einsum("ij,ij->i", ab, ab), np.finfo(float).tiny)
    t = np.clip(np.einsum("ij,ij->i", p - a, ab) / length2, 0.0, 1.0)
    return t, np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def _nearest_on_arc(p, a, b):
    r"""Gnomonic parameter :math:`t` of the point of arc ``(a, b)`` nearest to ``p``, and the chord to it.

    The point is :math:`(1 - t)\mathbf a + t\mathbf b` projected onto the
    sphere. Writing the projection of ``p`` onto the plane of the arc as
    :math:`\alpha\mathbf a + \beta\mathbf b`, it is on the arc when
    :math:`\alpha, \beta \ge 0`; otherwise the nearer end is the nearest point.
    """
    n = np.cross(a, b)
    alpha = np.einsum("ij,ij->i", np.cross(p, b), n)
    beta = np.einsum("ij,ij->i", np.cross(a, p), n)
    on_arc = (alpha >= 0.0) & (beta >= 0.0) & (alpha + beta > 0.0)
    t = np.where(np.linalg.norm(p - a, axis=1) <= np.linalg.norm(p - b, axis=1), 0.0, 1.0)
    t[on_arc] = beta[on_arc] / (alpha[on_arc] + beta[on_arc])
    q = unit_vectors((1.0 - t)[:, None] * a + t[:, None] * b)
    return t, np.linalg.norm(p - q, axis=1)


class SurfaceLocator:
    """Point location in the rank-local cells of a surface triangulation.

    Parameters
    ----------
    coords : ndarray
        Local node coordinates: :math:`(x, y)` for ``"box"``, Cartesian
        :math:`(x, y, z)` for ``"sphere"``.
    cells : ndarray of int, shape (n_cells, 3)
        Local node indices of each triangle.
    geometry : {"box", "sphere"}
    """

    def __init__(self, coords, cells, geometry):
        self.geometry = geometry
        cells = np.asarray(cells, dtype=np.int64).reshape(-1, 3)
        self.cells = cells[(cells >= 0).all(axis=1)]
        coords = np.asarray(coords, dtype=float)
        self.coords = unit_vectors(coords) if geometry == "sphere" else coords[:, :2]
        self.tree = None
        self._edge_tree = None
        self.k = int(min(_CANDIDATE_CELLS, max(self.cells.shape[0], 1)))
        if not self.cells.shape[0]:
            return

        corners = self.coords[self.cells]
        centroids = corners.mean(axis=1)
        self.tree = cKDTree(centroids)
        edges = self.cells[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        lengths = np.linalg.norm(self.coords[edges[:, 1]] - self.coords[edges[:, 0]], axis=1)
        round_off = _ROUND_OFF * max(1.0, float(np.abs(corners).max()))
        bulge = np.zeros(len(self.cells))
        if geometry == "sphere":
            # a curved cell lies within 1 - cos(its longest edge angle) of its chords (unit radius)
            cosine = np.einsum("ij,ij->i", self.coords[edges[:, 0]], self.coords[edges[:, 1]])
            bulge = 1.0 - cosine.reshape(-1, 3).min(axis=1)
        # inside counts down to a score of _INSIDE_SCORE, a little beyond the cell
        tolerance = abs(_INSIDE_SCORE) * lengths.max()
        self._padding = bulge.max() + tolerance + round_off

        # every cell that can hold a point has its centroid within reach of it; the cells are
        # binned by reach so that a graded mesh's large cells do not widen the search for small ones
        reach = np.linalg.norm(corners - centroids[:, None], axis=2).max(axis=1)
        reach += bulge + tolerance + round_off
        level = np.floor(np.log2(reach))
        self._bins = [(np.flatnonzero(level == value), cKDTree(centroids[level == value]),
                       float(reach[level == value].max())) for value in np.unique(level)]
        self._reach = float(reach.max())

        # the nearest point of the cells to a point outside them is on an edge of only one cell
        ordered = np.sort(edges, axis=1)
        key = ordered[:, 0] * len(self.coords) + ordered[:, 1]
        _, first, count = np.unique(key, return_index=True, return_counts=True)
        self._edges = ordered[first[count == 1]]
        if len(self._edges):
            ends = self.coords[self._edges]
            self._edge_tree = cKDTree(ends.mean(axis=1))
            # an edge, straight or curved, lies within its length of its midpoint
            self._edge_reach = float(np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1).max()) + round_off

    def bounding_box(self):
        """``(lower, upper)`` corners of a box holding every local cell, concatenated; NaN without cells."""
        dim = self.coords.shape[1]
        if not self.cells.shape[0]:
            return np.full(2 * dim, np.nan)
        used = self.coords[np.unique(self.cells)]
        return np.concatenate((used.min(axis=0) - self._padding, used.max(axis=0) + self._padding))

    def locate(self, points):
        """Vertices, clipped barycentric weights and score of the best cell for each point."""
        n = points.shape[0]
        if n == 0 or self.tree is None:
            return np.zeros((n, 3), dtype=np.int64), np.zeros((n, 3)), np.full(n, -np.inf)
        barycentric = _barycentric_sphere if self.geometry == "sphere" else _barycentric_plane
        centroid_distance, near = self.tree.query(points, k=self.k)
        near = np.asarray(near).reshape(n, -1)
        score = np.full(n, -np.inf)
        best_lam = np.zeros((n, 3))
        best_cell = np.zeros(n, dtype=np.int64)
        for j in range(near.shape[1]):
            cell = near[:, j]
            lam = barycentric(points, *(self.coords[self.cells[cell, k]] for k in range(3)))
            s = lam.min(axis=1)
            better = s > score
            score[better] = s[better]
            best_lam[better] = lam[better]
            best_cell[better] = cell[better]

        # on a graded mesh the containing cell need not be among the nearest centroids
        nearest_centroid = np.asarray(centroid_distance).reshape(n, -1)[:, 0]
        missed = np.flatnonzero((score < _INSIDE_SCORE) & (nearest_centroid <= self._reach))
        for members, tree, reach in self._bins:
            if not missed.size:
                break
            point, cell = _pairs_within(tree, points[missed], reach)
            if not point.size:
                continue
            cell = members[cell]
            lam = barycentric(points[missed[point]], *(self.coords[self.cells[cell, k]] for k in range(3)))
            s = lam.min(axis=1)
            first = _first_per_point(point, -s, cell)
            better = s[first] > score[missed[point[first]]]
            first = first[better]
            index = missed[point[first]]
            score[index], best_lam[index], best_cell[index] = s[first], lam[first], cell[first]

        weights = np.clip(best_lam, 0.0, None)
        total = weights.sum(axis=1)
        weights[total <= 0.0] = 1.0 / 3.0
        total[total <= 0.0] = 1.0
        return self.cells[best_cell], weights / total[:, None], score

    def nearest(self, points):
        """Vertices and P1 weights of the point of the local cells nearest to each point, and the distance.

        The distance is zero for a point inside a cell, and infinite on a rank without cells.
        """
        verts, weights, score = self.locate(points)
        missed = score < _INSIDE_SCORE
        distance = np.where(missed, np.inf, 0.0)
        missed = np.flatnonzero(missed)
        if not missed.size or self._edge_tree is None:
            return verts, weights, distance
        p = points[missed]
        on_edge = _nearest_on_arc if self.geometry == "sphere" else _nearest_on_segment

        def to_edges(point, edge):
            return on_edge(p[point], self.coords[self._edges[edge, 0]], self.coords[self._edges[edge, 1]])

        # the nearest few edges bound the distance; an edge that can be nearer is within that plus its reach
        k = min(_CANDIDATE_EDGES, len(self._edges))
        _, near = self._edge_tree.query(p, k=k)
        point = np.repeat(np.arange(len(p)), k)
        _, d = to_edges(point, np.asarray(near).reshape(-1))
        bound = np.full(len(p), np.inf)
        np.minimum.at(bound, point, d)
        point, edge = _pairs_within(self._edge_tree, p, bound + self._edge_reach)
        t, d = to_edges(point, edge)
        first = _first_per_point(point, d, edge)
        index = missed[point[first]]
        verts[index] = self._edges[edge[first]][:, [0, 1, 0]]
        weights[index] = np.column_stack((1.0 - t[first], t[first], np.zeros(len(first))))
        distance[index] = d[first]
        return verts, weights, distance


def _ask(points, send_index, find):
    """Send ``points[send_index[r]]`` to each rank ``r``, which applies ``find`` to them (collective).

    Returns what this rank found for the points it received, by source rank,
    and the last item of what the other ranks found for this rank's points, by
    destination rank.
    """
    comm = uw.mpi.comm
    received = comm.alltoall([points[s] for s in send_index])
    found, error = None, None
    try:
        found = [find(np.asarray(p, dtype=float).reshape(-1, points.shape[1])) for p in received]
    except Exception as caught:
        error = caught
    _raise_on_every_rank(error, "the surface transfer failed")
    replies = comm.alltoall([result[-1] for result in found])
    return found, [np.asarray(reply) for reply in replies]


class SurfaceInterpolator:
    """Interpolate nodal values of a surface triangulation at this rank's ``points``.

    Collective: every rank constructs it and calls :meth:`apply` together, with
    any number of points (including none). A point outside the surface takes
    the value at the nearest point of the surface and is flagged in
    :attr:`outside`.

    Parameters
    ----------
    locator : SurfaceLocator
        The rank-local cells of the surface.
    points : ndarray, shape (n, 2 or 3)
        Query points of this rank.

    Raises
    ------
    ValueError
        On the rank with a query point that is not finite; the other ranks
        raise a RuntimeError.
    """

    def __init__(self, locator, points):
        comm = uw.mpi.comm
        self.locator = locator
        sphere = locator.geometry == "sphere"
        error = None
        try:
            points = np.asarray(points, dtype=float)
            if points.ndim != 2:
                points = points.reshape(-1, 3 if sphere else 2)
            finite = np.isfinite(points).all(axis=1)
            if not finite.all():
                raise ValueError(f"{int((~finite).sum())} of {len(points)} query points are not finite, "
                                 f"e.g. {points[~finite][0].tolist()}")
            points = np.ascontiguousarray(unit_vectors(points) if sphere else points[:, :2])
        except Exception as caught:
            error = caught
        _raise_on_every_rank(error, "the surface transfer failed")
        self.n = points.shape[0]

        if comm.size == 1:
            verts, weights, distance = locator.nearest(points)
            self._serial = (verts, weights)
            self.outside = distance > 0.0
            return
        self._serial = None

        boxes = np.array(comm.allgather(locator.bounding_box()))
        dim = points.shape[1]
        lo, hi = boxes[None, :, :dim], boxes[None, :, dim:]
        valid = ~np.isnan(boxes).any(axis=1)
        p = points[:, None]

        held = ((p >= lo) & (p <= hi)).all(axis=2) & valid
        sent = [np.flatnonzero(held[:, r]) for r in range(comm.size)]
        found, scores = _ask(points, sent, locator.locate)
        best_score = np.full(self.n, -np.inf)
        best_rank = np.full(self.n, -1, dtype=np.int64)
        for r in range(comm.size):        # ascending rank: a tie keeps the lower rank
            idx, s = sent[r], scores[r]
            better = s > best_score[idx] + _TIE_SCORE
            best_score[idx[better]] = s[better]
            best_rank[idx[better]] = r
        self.outside = best_score < _INSIDE_SCORE
        best_rank[self.outside] = -1

        # every rank has a vertex in its box: the nearest surface point is no farther than any box's far corner
        missed = np.flatnonzero(self.outside)
        q = p[missed]
        gap = np.linalg.norm(np.maximum(lo - q, 0.0) + np.maximum(q - hi, 0.0), axis=2)
        far = np.where(valid, np.linalg.norm(np.maximum(np.abs(q - lo), np.abs(q - hi)), axis=2), np.inf)
        reach = far.min(axis=1, initial=np.inf)
        candidate = valid & (gap <= reach[:, None] * (1.0 + _TIE_DISTANCE))
        sent_out = [missed[candidate[:, r]] for r in range(comm.size)]
        found_out, distances = _ask(points, sent_out, locator.nearest)
        best_distance = np.full(self.n, np.inf)
        nearest_rank = np.full(self.n, -1, dtype=np.int64)
        for r in range(comm.size):
            idx, d = sent_out[r], distances[r]
            better = d < best_distance[idx] * (1.0 - _TIE_DISTANCE)
            best_distance[idx[better]] = d[better]
            nearest_rank[idx[better]] = r

        keep = [np.concatenate((best_rank[sent[r]] == r, nearest_rank[sent_out[r]] == r))
                for r in range(comm.size)]
        chosen = comm.alltoall(keep)
        self._evaluate = []
        for r in range(comm.size):
            mine = np.asarray(chosen[r], dtype=bool)
            verts = np.concatenate((found[r][0], found_out[r][0]))
            weights = np.concatenate((found[r][1], found_out[r][1]))
            self._evaluate.append((verts[mine], weights[mine]))
        self._receive_index = [np.concatenate((sent[r], sent_out[r]))[keep[r]] for r in range(comm.size)]

    def apply(self, values):
        """Values at this rank's points; ``values`` are in the layout of the triangulation (collective)."""
        values = np.asarray(values, dtype=float)
        if self._serial is not None:
            verts, weights = self._serial
            return (values[verts] * weights).sum(axis=1) if self.n else np.zeros(0)
        local, error = None, None
        try:
            local = [(values[v] * w).sum(axis=1) if len(v) else np.zeros(0) for v, w in self._evaluate]
        except Exception as caught:
            error = caught
        _raise_on_every_rank(error, "the surface transfer failed")
        comm = uw.mpi.comm
        returned = comm.alltoall(local)
        result = np.zeros(self.n)
        for r in range(comm.size):
            if len(self._receive_index[r]):
                result[self._receive_index[r]] = returned[r]
        return result
