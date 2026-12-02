"""Meshes through scattered points (``uw.meshing.DelaunayMesh``, ``SphericalDelaunayMesh``).

Baselines: every point becomes a vertex; the Euler characteristic V - E + F is
1 for a disk and 2 for a closed sphere; the planar mesh covers the convex hull
of the points; the icosahedron has 12 vertices, 30 edges, 20 faces and the
area :math:`5\\sqrt{3}a^2`; one uniform refinement gives V + E vertices, 2E + 3F
edges and 4F faces. The assertions hold at any rank count.
"""

import numpy as np
import pytest
from scipy.spatial import ConvexHull

import underworld3 as uw

pytestmark = [pytest.mark.timeout(120), pytest.mark.level_1, pytest.mark.tier_b]


def _global_sum(value):
    return uw.mpi.comm.allreduce(value)


def _owned_counts(mesh):
    """Vertices, edges and faces of the whole mesh: each counted on the rank that owns it."""
    dm = mesh.dm
    ghost = set()
    if uw.mpi.size > 1:
        _, leaves, remote = dm.getPointSF().getGraph()
        ghost = set(np.arange(len(remote)) if leaves is None else np.asarray(leaves).tolist())
    counts = []
    for depth in range(3):
        start, end = dm.getDepthStratum(depth)
        counts.append(_global_sum(sum(1 for p in range(start, end) if p not in ghost)))
    return tuple(counts)


def _all_owned_coords(mesh, vertices=None):
    top = mesh.topology
    keep = top.owned.copy()
    if vertices is not None:
        chosen = np.zeros_like(keep)
        chosen[vertices] = True
        keep &= chosen
    rows = uw.mpi.comm.allgather(top.coords[keep])
    return np.concatenate(rows)


def _sorted_rows(a):
    return a[np.lexsort(a.T[::-1])]


def _lonlat(xyz):
    return np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])), np.degrees(np.arcsin(xyz[:, 2]))


@pytest.fixture(scope="module")
def points():
    rng = np.random.default_rng(1)
    return rng.random((300, 2))


def test_every_point_is_a_vertex_of_a_disk(points):
    mesh = uw.meshing.DelaunayMesh(points[:, 0], points[:, 1])
    vertices, edges, faces = _owned_counts(mesh)
    assert vertices == points.shape[0]
    assert vertices - edges + faces == 1
    assert np.array_equal(_sorted_rows(_all_owned_coords(mesh)), _sorted_rows(points))


def test_the_mesh_covers_the_convex_hull(points):
    mesh = uw.meshing.DelaunayMesh(points[:, 0], points[:, 1])
    top = mesh.topology
    assert _global_sum(top.lumped_area[top.owned].sum()) == pytest.approx(ConvexHull(points).volume, rel=1.0e-13)
    assert np.array_equal(top.boundary_vertices("Boundary"), top.boundary_vertices("All_Boundaries"))


def test_the_named_boundary_holds_the_chosen_points(points):
    chosen = points[:, 0] < 0.2
    mesh = uw.meshing.DelaunayMesh(points[:, 0], points[:, 1], on_boundary=chosen, boundary_name="West")
    held = _all_owned_coords(mesh, mesh.topology.boundary_vertices("West"))
    assert np.array_equal(_sorted_rows(held), _sorted_rows(points[chosen]))


def test_a_mask_of_the_wrong_length_is_refused(points):
    with pytest.raises(ValueError, match="entries for 300 points"):
        uw.meshing.DelaunayMesh(points[:, 0], points[:, 1], on_boundary=np.ones(5, dtype=bool))


def test_refinement_splits_every_triangle_in_four(points):
    coarse = uw.meshing.DelaunayMesh(points[:, 0], points[:, 1])
    fine = uw.meshing.DelaunayMesh(points[:, 0], points[:, 1], refinement=1)
    v, e, f = _owned_counts(coarse)
    assert _owned_counts(fine) == (v + e, 2 * e + 3 * f, 4 * f)
    top = fine.topology
    assert _global_sum(top.lumped_area[top.owned].sum()) == pytest.approx(ConvexHull(points).volume, rel=1.0e-13)


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_icosahedral_point_counts(level):
    xyz = uw.meshing.icosahedral_points(level)
    assert xyz.shape == (10 * 4 ** level + 2, 3)
    assert np.abs(np.linalg.norm(xyz, axis=1) - 1.0).max() < 1.0e-15
    with_faces = uw.meshing.icosahedral_points(level, include_face_points=True)
    assert with_faces.shape[0] == xyz.shape[0] + 20 * 4 ** level


def test_the_icosahedron():
    lon, lat = _lonlat(uw.meshing.icosahedral_points(0))
    radius = 2.0
    mesh = uw.meshing.SphericalDelaunayMesh(lon, lat, radius=radius)
    assert (mesh.dim, mesh.cdim) == (2, 3)
    assert _owned_counts(mesh) == (12, 30, 20)
    edge = radius * 4.0 / np.sqrt(10.0 + 2.0 * np.sqrt(5.0))      # circumradius R = a sqrt(10 + 2 sqrt 5) / 4
    top = mesh.topology
    assert _global_sum(top.lumped_area[top.owned].sum()) == pytest.approx(5.0 * np.sqrt(3.0) * edge ** 2, rel=1.0e-13)
    assert _global_sum(top.boundary_vertices("Boundary").size) == 0
    assert _global_sum(top.boundary_vertices("All_Boundaries").size) == 0
    assert len(mesh._nullspace_rotations) == 3


def test_refined_vertices_are_on_the_sphere():
    lon, lat = _lonlat(uw.meshing.icosahedral_points(0))
    mesh = uw.meshing.SphericalDelaunayMesh(lon, lat, radius=3.0, refinement=2)
    v, e, f = _owned_counts(mesh)
    assert (v, e, f) == (162, 480, 320)
    radius = np.linalg.norm(mesh.topology.coords, axis=1)
    assert np.abs(radius / 3.0 - 1.0).max(initial=0.0) < 1.0e-15


def test_a_regional_set_is_a_disk_on_the_sphere():
    lon, lat = _lonlat(uw.meshing.icosahedral_points(3))
    region = (lat > 10.0) & (lat < 60.0) & (lon > -30.0) & (lon < 40.0)
    mesh = uw.meshing.SphericalDelaunayMesh(lon[region], lat[region])
    vertices, edges, faces = _owned_counts(mesh)
    assert vertices == region.sum()
    assert vertices - edges + faces == 1
    top = mesh.topology
    assert _global_sum(top.boundary_vertices("Boundary").size) > 0
    assert np.array_equal(top.boundary_vertices("Boundary"), top.boundary_vertices("All_Boundaries"))
    assert not hasattr(mesh, "_nullspace_rotations") or not mesh._nullspace_rotations
