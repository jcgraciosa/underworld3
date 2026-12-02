"""The vertex graph of a mesh (``mesh.topology``) against closed forms, at any rank count.

The lumped areas tile the domain; the nodal gradient of a linear field is the
field's gradient (on a polyhedral surface, its area-weighted projection onto the
faces); the boundary vertices of a box are the vertices on its walls; with one
layer of overlap every owned vertex sees all of its edges. The assertions hold
in serial and under ``mpirun``, so the file runs in both.
"""

import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.timeout(120), pytest.mark.level_1, pytest.mark.tier_b]

WIDTH, HEIGHT = 2.0, 1.0


def _global_sum(value):
    return uw.mpi.comm.allreduce(value)


def _simplex_box():
    return uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0), maxCoords=(WIDTH, HEIGHT), cellSize=0.15)


def _quad_box():
    return uw.meshing.StructuredQuadBox(
        elementRes=(5, 3), minCoords=(0.0, 0.0), maxCoords=(WIDTH, HEIGHT))


@pytest.fixture(scope="module", params=["simplex", "quad"])
def box(request):
    return _simplex_box() if request.param == "simplex" else _quad_box()


@pytest.fixture(scope="module")
def sphere():
    return uw.meshing.SphericalManifold(radius=1.0, cellSize=0.3)


@pytest.mark.parametrize("overlap", [0, 1])
def test_lumped_areas_tile_the_box(box, overlap):
    top = box.topology if overlap == 0 else uw.discretisation.MeshTopology(box, overlap=overlap)
    total = _global_sum(top.lumped_area[top.owned].sum())
    assert total == pytest.approx(WIDTH * HEIGHT, rel=1.0e-13)


def test_lumped_areas_of_distorted_quads_are_their_shoelace_areas():
    """A parallelogram is halved by either diagonal, a general quadrilateral only by one:
    each vertex holds a quarter of the shoelace area of each of its cells."""
    mesh = _quad_box()
    x, y = np.asarray(mesh.X.coords).T
    bump = x * x * (WIDTH - x) * y * (HEIGHT - y)      # zero on the walls, not symmetric
    mesh.deform(np.column_stack((x + 0.8 * bump, y + 0.5 * bump)))
    top = uw.discretisation.MeshTopology(mesh, overlap=1)   # every cell of an owned vertex is here

    p = top.coords[top.cells]
    shoelace = 0.5 * np.abs(np.sum(p[:, :, 0] * np.roll(p[:, :, 1], -1, axis=1)
                                   - np.roll(p[:, :, 0], -1, axis=1) * p[:, :, 1], axis=1))
    expected = np.zeros(top.coords.shape[0])
    for k in range(4):
        np.add.at(expected, top.cells[:, k], shoelace / 4.0)
    owned = top.owned
    assert np.abs(top.lumped_area[owned] - expected[owned]).max() < 1.0e-14 * WIDTH * HEIGHT


def test_ghost_vertices_hold_the_owners_area(box):
    top = uw.discretisation.MeshTopology(box, overlap=1)
    area = top.lumped_area
    # every copy of a vertex holds the same total; a ghost of the overlap included
    reference = box.topology.lumped_area
    held = top.mesh_vertex >= 0
    assert np.allclose(area[held], reference[top.mesh_vertex[held]], rtol=1.0e-13, atol=0.0)


@pytest.mark.parametrize("overlap", [0, 1])
def test_gradient_of_a_linear_field_is_exact(box, overlap):
    top = box.topology if overlap == 0 else uw.discretisation.MeshTopology(box, overlap=overlap)
    slope = np.array([0.3, -0.7])
    gradient = top.gradient(top.coords @ slope + 5.0)
    assert np.abs(gradient - slope).max() < 1.0e-12 * np.abs(slope).max()


def test_tables_index_p1_variables(box):
    top = box.topology
    T = uw.discretisation.MeshVariable("T_topology", box, 1, degree=1)
    assert T.array.shape[0] == top.coords.shape[0]
    assert np.array_equal(np.asarray(T.coords_nd), top.coords)
    assert np.array_equal(np.asarray(box._coords).reshape(top.coords.shape), top.coords)
    assert top.cells.max(initial=-1) < top.coords.shape[0] and top.cells.min(initial=0) >= 0


def test_boundary_vertices_are_on_the_walls(box):
    top = box.topology
    x, y = top.coords[:, 0], top.coords[:, 1]
    on_wall = (x == 0.0) | (x == WIDTH) | (y == 0.0) | (y == HEIGHT)
    assert np.array_equal(top.boundary_vertices("All_Boundaries"), np.flatnonzero(on_wall))
    assert np.array_equal(top.boundary_vertices("Top"), np.flatnonzero(y == HEIGHT))
    assert np.array_equal(top.boundary_vertices("Left", "Right"),
                          np.flatnonzero((x == 0.0) | (x == WIDTH)))


def test_unknown_boundary_is_refused(box):
    with pytest.raises(ValueError, match="not a boundary"):
        box.topology.boundary_vertices("Nowhere")


def test_overlap_completes_every_owned_vertex(box):
    """Each edge counted once at each of its two ends: the degrees of the owned vertices sum to 2E."""
    plain = box.topology
    ghost_edges = set()
    if uw.mpi.size > 1:
        _, leaves, remote = box.dm.getPointSF().getGraph()
        ghost_edges = set(np.arange(len(remote)) if leaves is None else np.asarray(leaves).tolist())
    e_start, e_end = box.dm.getDepthStratum(1)
    owned_edges = sum(1 for e in range(e_start, e_end) if e not in ghost_edges)
    n_edges = _global_sum(owned_edges)

    top = uw.discretisation.MeshTopology(box, overlap=1)
    degree = np.bincount(top.edges.ravel(), minlength=top.owned.shape[0])
    assert _global_sum(int(degree[top.owned].sum())) == 2 * n_edges
    if uw.mpi.size == 1:
        assert np.array_equal(top.edges, plain.edges)


def test_overlap_maps_onto_the_mesh(box):
    top = uw.discretisation.MeshTopology(box, overlap=1)
    held = top.mesh_vertex >= 0
    assert np.array_equal(np.sort(top.mesh_vertex[held]), np.arange(box.topology.coords.shape[0]))
    assert held[top.owned].all()
    assert np.array_equal(top.coords[held], box.topology.coords[top.mesh_vertex[held]])
    assert _global_sum(int(top.owned.sum())) == _global_sum(int(box.topology.owned.sum()))


def _faces(top):
    p = top.coords[top.cells]
    normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    twice_area = np.linalg.norm(normal, axis=1)
    return 0.5 * twice_area, normal / twice_area[:, None]


def test_sphere_areas_tile_the_polyhedron(sphere):
    top = sphere.topology                     # no overlap: each face is on one rank
    face_area, _ = _faces(top)
    polyhedron = _global_sum(face_area.sum())
    assert _global_sum(top.lumped_area[top.owned].sum()) == pytest.approx(polyhedron, rel=1.0e-13)


def test_sphere_gradient_is_the_mean_face_projection(sphere):
    """The gradient of a.x on a face is a projected onto it; at a vertex, their area-weighted mean."""
    top = uw.discretisation.MeshTopology(sphere, overlap=1)   # every face of an owned vertex is here
    face_area, unit = _faces(top)
    a = np.array([0.3, -0.7, 0.2])
    projected = a[None, :] - (unit @ a)[:, None] * unit

    n = top.coords.shape[0]
    weight = np.zeros(n)
    expected = np.zeros((n, 3))
    for k in range(3):
        np.add.at(weight, top.cells[:, k], face_area)
        np.add.at(expected, top.cells[:, k], face_area[:, None] * projected)
    gradient = top.gradient(top.coords @ a)
    owned = top.owned
    assert np.abs(gradient[owned] - expected[owned] / weight[owned, None]).max() < 1.0e-12


def test_topology_follows_a_deformed_mesh():
    mesh = _simplex_box()
    before = mesh.topology
    assert mesh.topology is before
    mesh.deform(2.0 * np.asarray(mesh.X.coords))
    after = mesh.topology
    assert after is not before
    assert _global_sum(after.lumped_area[after.owned].sum()) == pytest.approx(4.0 * WIDTH * HEIGHT, rel=1.0e-13)


def test_a_rank_without_cells_takes_part():
    """Two cells: at three ranks or more some rank holds none, and the sums still complete."""
    mesh = uw.meshing.StructuredQuadBox(elementRes=(1, 2))
    top = mesh.topology
    assert top.cells.shape[1] == 4
    assert _global_sum(top.lumped_area[top.owned].sum()) == pytest.approx(1.0, rel=1.0e-13)
    gradient = top.gradient(top.coords @ np.array([1.0, 2.0]))
    assert np.abs(gradient - [1.0, 2.0]).max(initial=0.0) < 1.0e-12


def test_three_dimensional_mesh_has_tables_but_no_areas():
    mesh = uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0, 0.0), maxCoords=(1.0, 1.0, 1.0), cellSize=0.5)
    top = mesh.topology
    assert top.cells.shape[1] == 4 and top.edges.shape[1] == 2
    with pytest.raises(ValueError, match="triangles or quadrilaterals"):
        top.lumped_area
