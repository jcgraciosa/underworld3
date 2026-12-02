r"""Triangle meshes through scattered points, in the plane and on a sphere.

The equivalents of Quagmire's ``create_DMPlex_from_points`` and
``create_DMPlex_from_spherical_points``, from uwsp's ``meshing`` module
(Neng Lu). The points are triangulated on rank 0, like a gmsh mesh is
generated there, and the mesh is distributed when it is built.
"""

from enum import Enum

import numpy as np
import sympy
from petsc4py import PETSc

import underworld3 as uw
import underworld3.timing as timing
from underworld3.coordinates import CoordinateSystemType
from underworld3.discretisation import Mesh
from underworld3.utilities._plex_topology import closure_points


@timing.routine_timer_decorator
def DelaunayMesh(x, y, on_boundary=None, boundary_name="Boundary", refinement=None,
                 qdegree=2, verbose=False):
    r"""The Delaunay triangulation of scattered points in the plane.

    Every point is a vertex of the mesh; the mesh covers their convex hull.

    Parameters
    ----------
    x, y : array_like, shape (n,)
        Point coordinates. Rank 0's are used.
    on_boundary : array_like of bool, shape (n,), optional
        The points of the boundary ``boundary_name``. Default: the points on
        the convex hull.
    boundary_name : str, default="Boundary"
        Its name in ``mesh.boundaries``. The boundary holds its points and the
        edges joining two of them, so refinement carries it onto their
        midpoints. ``All_Boundaries`` is the convex hull.
    refinement : int, optional
        Levels of uniform refinement.
    qdegree : int, default=2
    verbose : bool, default=False

    Returns
    -------
    Mesh
        ``dim = cdim = 2``. The vertices are not in the order of the points.

    Examples
    --------
    >>> rng = np.random.default_rng(1)
    >>> x, y = rng.random(500), rng.random(500)
    >>> mesh = uw.meshing.DelaunayMesh(x, y)
    """
    from scipy.spatial import Delaunay

    points = np.column_stack((np.asarray(x, float).ravel(), np.asarray(y, float).ravel()))
    on_boundary = _checked_mask(on_boundary, points.shape[0])
    cells = boundary = None
    if uw.mpi.rank == 0:
        triangulation = Delaunay(points)
        cells = triangulation.simplices
        boundary = np.unique(triangulation.convex_hull) if on_boundary is None else np.flatnonzero(on_boundary)

    plex = _plex_from_triangles(cells, points, boundary, boundary_name)
    return Mesh(plex, degree=1, qdegree=qdegree, boundaries=Enum("boundaries", {boundary_name: 1}),
                refinement=refinement, verbose=verbose)


@timing.routine_timer_decorator
def SphericalDelaunayMesh(lons, lats, radius=1.0, on_boundary=None, boundary_name="Boundary",
                          refinement=None, qdegree=2, verbose=False):
    r"""The spherical Delaunay triangulation of points given in longitude and latitude.

    A surface in 3-D (``dim=2``, ``cdim=3``) like :func:`SphericalManifold`,
    through every point. Points that surround the centre of the sphere (their
    convex hull contains it) give a closed sphere, triangulated by that hull.
    A regional set is projected stereographically from the point opposite its
    mean direction: the projection maps circles to circles, so its planar
    Delaunay triangulation is the spherical one, and it does not wrap round the
    empty part of the sphere.

    Parameters
    ----------
    lons, lats : array_like, shape (n,)
        Point positions in degrees. Rank 0's are used.
    radius : float, default=1.0
    on_boundary : array_like of bool, shape (n,), optional
        The points of the boundary ``boundary_name``. Default: the rim of a
        regional set; none on a closed sphere.
    boundary_name : str, default="Boundary"
        See :func:`DelaunayMesh`.
    refinement : int, optional
        Levels of uniform refinement; new vertices are moved onto the sphere.
    qdegree : int, default=2
    verbose : bool, default=False

    Returns
    -------
    Mesh

    Examples
    --------
    >>> xyz = uw.meshing.icosahedral_points(3)
    >>> lon = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    >>> lat = np.degrees(np.arcsin(xyz[:, 2]))
    >>> mesh = uw.meshing.SphericalDelaunayMesh(lon, lat, radius=6371.0)
    """
    lon, lat = np.radians(np.asarray(lons, float).ravel()), np.radians(np.asarray(lats, float).ravel())
    xyz = radius * np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))

    on_boundary = _checked_mask(on_boundary, xyz.shape[0])
    cells = boundary = None
    closed = False
    if uw.mpi.rank == 0:
        cells, rim = _spherical_delaunay(xyz)
        closed = rim is None
        if on_boundary is not None:
            boundary = np.flatnonzero(on_boundary)
        else:
            boundary = np.empty(0, dtype=np.int64) if closed else rim
        # outward normals throughout, as the hull and the projection each orient their own way
        p = xyz[cells]
        inward = (np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) * p.mean(axis=1)).sum(axis=1) < 0.0
        cells[inward] = cells[inward][:, ::-1]
    closed = uw.mpi.comm.bcast(closed, root=0)

    plex = _plex_from_triangles(cells, xyz, boundary, boundary_name)

    def onto_the_sphere(coords):
        coords *= (radius / np.linalg.norm(coords, axis=1))[:, None]
        return coords

    def refined_onto_the_sphere(dm):
        c = dm.getCoordinatesLocal()
        c.array[...] = onto_the_sphere(c.array.reshape(-1, 3)).reshape(-1)
        dm.setCoordinatesLocal(c)

    mesh = Mesh(plex, degree=1, qdegree=qdegree, coordinate_system_type=CoordinateSystemType.SPHERICAL,
                boundaries=Enum("boundaries", {boundary_name: 1}), refinement=refinement,
                refinement_callback=refined_onto_the_sphere, return_coords_to_bounds=onto_the_sphere,
                verbose=verbose)

    if closed:
        # the rigid rotations of a closed sphere, as SphericalManifold records them
        x, y, z = mesh.X
        mesh._nullspace_rotations = [sympy.Matrix([0, -z, y]), sympy.Matrix([z, 0, -x]),
                                     sympy.Matrix([-y, x, 0])]
    return mesh


def icosahedral_points(level, include_face_points=False, rotate=True):
    r"""The vertices of an icosahedron subdivided ``level`` times, on the unit sphere.

    Level :math:`k` has :math:`10 \cdot 4^k + 2` points; each subdivision
    splits every triangle into four at its edge midpoints, moved onto the
    sphere.

    Parameters
    ----------
    level : int
    include_face_points : bool, default=False
        Also the centre of every triangle of that level, on the sphere.
    rotate : bool, default=True
        Turn the points by a fixed, generic rotation. The symmetric icosahedron
        puts edges parallel to the z axis, where PETSc's cell geometry for a
        surface in 3-D, which orients edges in the first two coordinates, warns
        that a face direction "could not be fixed".

    Returns
    -------
    numpy.ndarray, shape (n, 3)
    """
    t = (1.0 + 5.0 ** 0.5) / 2.0
    vertices = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
                         [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    faces = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4],
                      [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
                      [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    vertices /= np.linalg.norm(vertices, axis=1)[:, None]

    for _ in range(int(level)):
        edges = np.sort(np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1)
        edges, edge_of = np.unique(edges, axis=0, return_inverse=True)
        midpoints = vertices[edges].mean(axis=1)
        midpoints /= np.linalg.norm(midpoints, axis=1)[:, None]
        m = vertices.shape[0] + edge_of.reshape(3, -1)          # midpoints of edges 01, 12, 20
        a, b, c = faces.T
        faces = np.vstack((np.c_[a, m[0], m[2]], np.c_[b, m[1], m[0]],
                           np.c_[c, m[2], m[1]], np.c_[m[0], m[1], m[2]]))
        vertices = np.vstack((vertices, midpoints))

    if include_face_points:
        centres = vertices[faces].mean(axis=1)
        vertices = np.vstack((vertices, centres / np.linalg.norm(centres, axis=1)[:, None]))

    if rotate:
        # 0.1 rad about (1, 2, 3)/sqrt(14): no symmetry axis of the icosahedron
        axis = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
        k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        rotation = np.eye(3) + np.sin(0.1) * k + (1.0 - np.cos(0.1)) * k @ k
        vertices = vertices @ rotation.T
    return vertices


def _checked_mask(on_boundary, n):
    """``on_boundary`` as a boolean array, checked on every rank so a refusal is raised on all."""
    if on_boundary is None:
        return None
    on_boundary = np.asarray(on_boundary, dtype=bool).ravel()
    if on_boundary.shape[0] != n:
        raise ValueError(f"on_boundary has {on_boundary.shape[0]} entries for {n} points")
    return on_boundary


def _spherical_delaunay(xyz):
    """Triangles of points on a sphere, and the rim of a regional set (None on a closed sphere)."""
    from scipy.spatial import ConvexHull, Delaunay

    unit = xyz / np.linalg.norm(xyz, axis=1)[:, None]
    hull = ConvexHull(unit)
    if (hull.equations[:, -1] < 0.0).all():          # the hull holds the centre
        return hull.simplices, None

    c = unit.mean(axis=0)
    c /= np.linalg.norm(c)
    a = np.cross(c, [0.0, 0.0, 1.0] if abs(c[2]) < 0.9 else [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(c, a)
    plane = np.column_stack((unit @ a, unit @ b)) / (1.0 + unit @ c)[:, None]
    triangulation = Delaunay(plane)
    return triangulation.simplices, np.unique(triangulation.convex_hull)


def _plex_from_triangles(cells, coords, boundary, boundary_name):
    """A DMPlex with every cell on rank 0, its vertices in the order of ``coords``.

    The label ``boundary_name`` holds the ``boundary`` vertices and every edge
    joining two of them.
    """
    cdim = coords.shape[1]
    if uw.mpi.rank != 0:
        cells = np.zeros((0, 3), dtype=PETSc.IntType)
        coords = np.zeros((0, cdim))
        boundary = np.zeros(0, dtype=np.int64)

    plex = PETSc.DMPlex().createFromCellList(
        2, np.ascontiguousarray(cells, dtype=PETSc.IntType), np.ascontiguousarray(coords, dtype=float),
        interpolate=True, comm=PETSc.COMM_WORLD)
    plex.setName("uw_mesh")

    v_start, v_end = plex.getDepthStratum(0)
    on_boundary = np.zeros(v_end - v_start, dtype=bool)
    on_boundary[np.asarray(boundary, dtype=np.int64)] = True
    e_start, e_end = plex.getDepthStratum(1)
    edges = np.arange(e_start, e_end)
    ends = closure_points(plex, edges, 0).reshape(-1, 2) - v_start
    edges = edges[on_boundary[ends].all(axis=1)]

    plex.createLabel(boundary_name)
    points = np.concatenate((v_start + np.flatnonzero(on_boundary), edges)).astype(PETSc.IntType)
    if points.size:
        plex.getLabel(boundary_name).setStratumIS(1, PETSc.IS().createGeneral(points, comm=PETSc.COMM_SELF))
    plex.markBoundaryFaces("All_Boundaries", 1001)
    return plex
