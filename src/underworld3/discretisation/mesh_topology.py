r"""The vertex graph of a mesh: its cells, edges and boundary vertices, and the
lumped area and nodal gradient on it.

The tables are read from the mesh's DMPlex with the compiled helpers of
:mod:`underworld3.utilities._plex_topology`. They come from uwsp's
``_topology`` module (Neng Lu), written for Quagmire's flow routing on
underworld3 meshes.
"""

import numpy as np
from petsc4py import PETSc

import underworld3 as uw
from underworld3.utilities._plex_topology import closure_points, fill_section, section_offsets
from underworld3.utilities.dm_labels import label_stratum_indices


class MeshTopology:
    r"""The vertex graph of a mesh, read from its DMPlex.

    Vertex ``i`` is the ``i``-th vertex of this rank's part of the mesh, ghosts
    included. Without overlap (``mesh.topology``) it is row ``i`` of
    ``mesh.X.coords`` and of the ``array`` of every degree-1 continuous
    :class:`~underworld3.discretisation.MeshVariable` on the mesh, so the
    tables index those arrays directly.

    The tables (:attr:`cells`, :attr:`edges`, :attr:`owned`,
    :meth:`boundary_vertices`) are this rank's. :attr:`lumped_area` and
    :meth:`gradient` are summed over the ranks: every local vertex, ghosts
    included, holds the value of the whole mesh. Lengths and areas are in model
    units, the units of the mesh's DM (non-dimensional when the model has
    reference quantities).

    With ``overlap=1`` the tables are built on a copy of the mesh that also
    holds the layer of cells beyond this rank's part, so each owned vertex sees
    all of its cells and edge neighbours, as flow routing needs. Vertex ``i``
    is then row ``mesh_vertex[i]`` of ``mesh.X.coords``.

    The topology is a snapshot: ``mesh.topology`` is rebuilt after the mesh is
    deformed or adapted, a ``MeshTopology`` made directly is not.

    Parameters
    ----------
    mesh : Mesh
    overlap : int, default=0
        Layers of cells beyond this rank's part of the mesh.

    Attributes
    ----------
    cells : numpy.ndarray of int, shape (n_cells, n_corners)
        The vertices of every cell, in closure order.
    edges : numpy.ndarray of int, shape (n_edges, 2)
        The end vertices of every edge: the natural-neighbour graph.
    owned : numpy.ndarray of bool, shape (n_vertices,)
        ``True`` on the vertices this rank owns; each vertex of the mesh is
        owned by exactly one rank.
    coords : numpy.ndarray, shape (n_vertices, cdim)
        Vertex coordinates in model units.
    mesh_vertex : numpy.ndarray of int, shape (n_vertices,)
        Row of ``mesh.X.coords`` of each vertex, -1 for a vertex of the overlap
        that is not on this rank's part of the mesh.
    dm : PETSc.DMPlex
        The DM the tables index, with one degree of freedom per vertex.

    Examples
    --------
    >>> mesh = uw.meshing.UnstructuredSimplexBox(cellSize=0.1)
    >>> T = uw.discretisation.MeshVariable("T", mesh, 1, degree=1)
    >>> T.array[:, 0, 0] = 2.0 * mesh.X.coords[:, 0]
    >>> mesh.topology.gradient(T.array[:, 0, 0])     # (2, 0) at every vertex
    """

    def __init__(self, mesh, overlap=0):
        self.mesh = mesh
        self.overlap = int(overlap)
        self._source_dm = mesh.dm
        self._source_version = mesh._mesh_version

        dm = mesh.dm.clone()
        migration = None
        if self.overlap > 0 and dm.comm.getSize() > 1:
            migration = dm.distributeOverlap(self.overlap)

        v_start, v_end = dm.getDepthStratum(0)
        section = PETSc.Section().create(comm=dm.comm)
        fill_section(section, dm, np.arange(v_start, v_end), 1)
        dm.setLocalSection(section)
        self.dm = dm

        # sized from the mesh, not from this rank's cells, so a rank without cells
        # gets an empty table of the same width as its peers
        corners = mesh.dim + 1 if mesh.isSimplex else 2 ** mesh.dim
        c_start, c_end = dm.getHeightStratum(0)
        e_start, e_end = dm.getDepthStratum(1)
        self.cells = (closure_points(dm, np.arange(c_start, c_end), 0) - v_start).reshape(-1, corners)
        self.edges = (closure_points(dm, np.arange(e_start, e_end), 0) - v_start).reshape(-1, 2)

        ghost = _point_sf_leaves(dm)
        self.owned = np.ones(v_end - v_start, dtype=bool)
        self.owned[ghost[(ghost >= v_start) & (ghost < v_end)] - v_start] = False
        # a cell of the overlap is a ghost too: only owned cells add to the sums over ranks
        self._owned_cells = np.ones(c_end - c_start, dtype=bool)
        self._owned_cells[ghost[(ghost >= c_start) & (ghost < c_end)] - c_start] = False

        cdim = dm.getCoordinateDim()
        offsets = section_offsets(dm.getCoordinateSection(), np.arange(v_start, v_end))
        self.coords = dm.getCoordinatesLocal().array[offsets[:, None] + np.arange(cdim)]

        if migration is None:
            self.mesh_vertex = np.arange(v_end - v_start)
        else:
            self.mesh_vertex = _source_vertices(mesh.dm, migration, v_start, v_end)

        self._lumped_area = None
        self._triangle_geometry = None

    def boundary_vertices(self, *boundaries):
        """The vertices on the named boundaries of the mesh, sorted.

        A vertex is on a boundary when it closes one of the boundary's faces or
        is itself in the boundary's label.

        Parameters
        ----------
        *boundaries : str
            Names in ``mesh.boundaries``, e.g. ``"Upper"`` or
            ``"All_Boundaries"`` (every exterior face).

        Returns
        -------
        numpy.ndarray of int
        """
        dm = self.dm
        v_start, v_end = dm.getDepthStratum(0)
        f_start, f_end = dm.getHeightStratum(1)
        names = [b.name for b in self.mesh.boundaries]

        points = []
        for name in boundaries:
            if name not in names:
                raise ValueError(f"{name!r} is not a boundary of this mesh; have {names}")
            # hasLabel, not getLabel: a missing label comes back as a wrapper that aborts on use (#1163)
            if dm.hasLabel(name):
                points.append(label_stratum_indices(dm.getLabel(name), self.mesh.boundaries[name].value))
        points = np.unique(np.concatenate(points)) if points else np.empty(0, dtype=np.int64)

        # A surface cut out of a volume mesh carries the volume's boundary labels on
        # its CELLS. Those are not boundaries of the surface, so only its faces count.
        is_vertex = (points >= v_start) & (points < v_end)
        faces = points[(points >= f_start) & (points < f_end) & ~is_vertex]
        vertices = points[is_vertex]
        if faces.size:
            closure = closure_points(dm, faces, 0).ravel()
            vertices = np.concatenate((vertices, closure[closure >= 0]))
        return np.unique(vertices - v_start)

    @property
    def lumped_area(self):
        r"""The row-sum lumped P1 mass of every vertex.

        .. math::

            A_i = \sum_{c \ni i} \frac{|c|}{n_c}

        with :math:`|c|` the area of cell :math:`c` and :math:`n_c` its number of
        vertices. The areas sum to the area of the mesh. For a surface in 3-D
        they are areas on the surface. Collective the first time it is read.

        Returns
        -------
        numpy.ndarray, shape (n_vertices,)
        """
        if self._lumped_area is None:
            self._lumped_area = self._assemble_lumped_area()
        return self._lumped_area

    @uw.collective_operation
    def _assemble_lumped_area(self):
        _, owner, tri_area, _ = self._triangles()
        cell_area = np.bincount(owner, weights=tri_area, minlength=self.cells.shape[0])
        share = np.where(self._owned_cells, cell_area / self.cells.shape[1], 0.0)
        partial = np.zeros(self.owned.shape[0])
        for k in range(self.cells.shape[1]):
            partial += np.bincount(self.cells[:, k], weights=share, minlength=partial.shape[0])
        return self._sum_over_ranks(partial)

    @uw.collective_operation
    def gradient(self, values):
        r"""The nodal gradient of a P1 field: the area-weighted mean of its cell gradients.

        .. math::

            \mathbf{g}_i = \frac{\sum_{c \ni i} |c|\, \nabla h|_c}{\sum_{c \ni i} |c|}

        the lumped-mass :math:`L_2` projection of :math:`\nabla h`. It is exact
        for a linear field. On a surface in 3-D it is the surface gradient.
        Quadrilaterals are split into two triangles. Collective.

        Parameters
        ----------
        values : array_like, shape (n_vertices,)
            The field at every vertex, ghosts included, e.g. ``T.array[:, 0, 0]``.

        Returns
        -------
        numpy.ndarray, shape (n_vertices, cdim)
            Per model unit of length.
        """
        values = np.asarray(values, dtype=float).reshape(-1)
        if values.shape[0] != self.owned.shape[0]:
            raise ValueError(f"values has {values.shape[0]} entries for {self.owned.shape[0]} vertices")

        tris, owner, tri_area, tri_grad = self._triangles()
        weight = np.where(self._owned_cells[owner], tri_area, 0.0)
        cell_gradient = np.einsum("tk,tkd->td", values[tris], tri_grad)

        n, cdim = self.owned.shape[0], self.coords.shape[1]
        total = np.zeros(n)
        weighted = np.zeros((n, cdim))
        for k in range(3):
            total += np.bincount(tris[:, k], weights=weight, minlength=n)
            for d in range(cdim):
                weighted[:, d] += np.bincount(tris[:, k], weights=weight * cell_gradient[:, d], minlength=n)

        total = self._sum_over_ranks(total)
        for d in range(cdim):
            weighted[:, d] = self._sum_over_ranks(weighted[:, d])
        return weighted / total[:, None]

    def _triangles(self):
        """Triangles, owning cell, area and P1 basis gradients (rank-local, cached)."""
        if self.mesh.dim != 2:
            raise ValueError(f"areas and gradients need a mesh of triangles or quadrilaterals, not dim={self.mesh.dim}")
        if self._triangle_geometry is None:
            tris, owner = _split_into_triangles(self.cells)
            tri_area, tri_grad = _triangle_geometry(self.coords, tris)
            self._triangle_geometry = (tris, owner, tri_area, tri_grad)
        return self._triangle_geometry

    def _sum_over_ranks(self, partial):
        """Each rank's contributions in, their sum out, at every local copy of a vertex."""
        return self.mesh._sum_local_dofs_across_ranks(self.dm, partial[:, None])[:, 0]


def _point_sf_leaves(dm):
    """The points this rank holds as ghosts: the leaves of the point star forest."""
    if dm.comm.getSize() == 1:
        return np.empty(0, dtype=np.int64)       # serial: the point SF has no graph
    _, leaves, remote = dm.getPointSF().getGraph()
    if leaves is None:                           # contiguous leaves are not stored
        leaves = np.arange(len(remote))
    return np.asarray(leaves, dtype=np.int64)


def _source_vertices(source, migration, v_start, v_end):
    """Row in ``source``'s vertices of each vertex of the overlapped DM, -1 where it has none.

    The migration SF names each point's owner. An owned vertex is this rank's
    own; a ghost is found again through ``source``'s point SF, which names the
    same owner.
    """
    s_start, s_end = source.getDepthStratum(0)
    rank = source.comm.getRank()

    held = {}
    _, s_leaves, s_remote = source.getPointSF().getGraph()
    s_leaves = np.arange(len(s_remote)) if s_leaves is None else np.asarray(s_leaves)
    for p, (r, i) in zip(s_leaves, np.asarray(s_remote).reshape(-1, 2)):
        if s_start <= p < s_end:
            held[(int(r), int(i))] = int(p) - s_start

    _, leaves, remote = migration.getGraph()
    leaves = np.arange(len(remote)) if leaves is None else np.asarray(leaves)
    rows = np.full(v_end - v_start, -1, dtype=np.int64)
    for p, (r, i) in zip(leaves, np.asarray(remote).reshape(-1, 2)):
        if v_start <= p < v_end:
            rows[p - v_start] = int(i) - s_start if r == rank else held.get((int(r), int(i)), -1)
    return rows


def _split_into_triangles(cells):
    """Triangles as they are; quadrilaterals, whose closure is a cycle, into two."""
    if cells.shape[1] == 3:
        return cells, np.arange(cells.shape[0])
    tris = np.vstack((cells[:, [0, 1, 2]], cells[:, [0, 2, 3]]))
    return tris, np.concatenate((np.arange(cells.shape[0]),) * 2)


def _triangle_geometry(coords, tris):
    r"""Areas and P1 basis gradients :math:`\nabla\lambda_k` of triangles in 2-D or 3-D.

    In 3-D the gradients are tangent to each triangle:
    :math:`\nabla\lambda_k = \hat{\mathbf{n}} \times (\mathbf{p}_{k+2} - \mathbf{p}_{k+1}) / 2|t|`.
    """
    cdim = coords.shape[1]
    p = coords[tris]
    if cdim == 2:
        p = np.concatenate((p, np.zeros(p.shape[:2] + (1,))), axis=2)
    normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    twice_area = np.linalg.norm(normal, axis=1)
    unit = normal / twice_area[:, None]
    grad = np.empty((tris.shape[0], 3, 3))
    for k in range(3):
        grad[:, k] = np.cross(unit, p[:, (k + 2) % 3] - p[:, (k + 1) % 3]) / twice_area[:, None]
    return 0.5 * twice_area, grad[:, :, :cdim]
