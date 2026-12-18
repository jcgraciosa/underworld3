r"""``MeshSurface``: a surface model on an underworld3 surface mesh, on quagmire3's ``mesh_topology``.

On a rectangle of triangles and one of quadrilaterals, with no processes:

* the owned nodes tile the mesh: their areas sum to the rectangle's, and the
  base-level nodes are those on its edges;
* the transfer layout holds every local vertex, ghosts filled by their owners;
* ``elevation_at`` and ``move`` are exact for a linear elevation (P1).

The assertions also hold under ``mpirun``, where the ghosts are real.
"""

import numpy as np
import pytest

import underworld3 as uw
from underworld3.coupling.surface import MeshSurface

quagmire3 = pytest.importorskip("quagmire3")

pytestmark = [pytest.mark.level_2, pytest.mark.tier_c]

L, W = 2.0, 1.0


def _gmax(value):
    from mpi4py import MPI
    return uw.mpi.comm.allreduce(value, op=MPI.MAX)


def _local_max(values):
    values = np.asarray(values)
    return _gmax(float(values.max()) if values.size else 0.0)


def _linear(points):
    return 0.5 + 0.1 * points[:, 0] - 0.2 * points[:, 1]


class _Flat(MeshSurface):
    @property
    def topology(self):
        return quagmire3.mesh_topology(self.mesh)

    def _run_processes(self, dt):
        return {}


def _surface(kind):
    if kind == "triangles":
        mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(L, W), cellSize=0.1)
    else:
        mesh = uw.meshing.StructuredQuadBox(elementRes=(16, 8), minCoords=(0.0, 0.0), maxCoords=(L, W))
    h = uw.discretisation.MeshVariable(f"h_{kind}", mesh, 1, degree=1)
    surface = _Flat(h, datum=0.25, base_level=["Left", "Right", "Bottom", "Top"])
    surface.set_elevation(_linear(surface.node_coordinates()))
    return surface


@pytest.fixture(scope="module", params=["triangles", "quadrilaterals"])
def surface(request):
    return _surface(request.param)


def test_owned_nodes_tile_the_rectangle(surface):
    coords = surface.node_coordinates()
    assert uw.mpi.comm.allreduce(float(surface.node_area().sum())) == pytest.approx(L * W, rel=1.0e-12)
    on_edge = ((np.abs(coords[:, 0]) < 1.0e-12) | (np.abs(coords[:, 0] - L) < 1.0e-12)
               | (np.abs(coords[:, 1]) < 1.0e-12) | (np.abs(coords[:, 1] - W) < 1.0e-12))
    assert np.array_equal(surface.fixed_nodes(), on_edge)
    # each vertex of the mesh is owned by exactly one rank
    owned = np.vstack(uw.mpi.comm.allgather(coords))
    local = np.vstack(uw.mpi.comm.allgather(surface.topology.coords))
    assert np.unique(np.round(owned, 12), axis=0).shape[0] == owned.shape[0]
    assert np.unique(np.round(local, 12), axis=0).shape[0] == owned.shape[0]


def test_the_height_holds_the_elevation_less_the_datum(surface):
    coords = surface.node_coordinates()
    assert _local_max(np.abs(surface.elevation() - _linear(coords))) < 1.0e-14
    held = np.asarray(surface.height.array[:, 0, 0])[surface.topology.owned]
    assert _local_max(np.abs(held + 0.25 - _linear(coords))) < 1.0e-14


def test_transfer_layout_fills_the_ghosts(surface):
    coords, cells = surface.triangulation()
    assert cells.shape[1] == 3
    values = surface.to_triangulation(_linear(surface.node_coordinates()))
    assert values.shape[0] == coords.shape[0]
    assert _local_max(np.abs(values - _linear(coords))) < 1.0e-14


def test_elevation_at_is_exact_for_a_linear_surface(surface):
    rng = np.random.default_rng(uw.mpi.rank)
    points = rng.uniform((0.0, 0.0), (L, W), size=(50, 2))
    h, _ = surface.elevation_at(points)
    assert _local_max(np.abs(h - _linear(points))) < 1.0e-13


@pytest.mark.parametrize("kind", ["triangles", "quadrilaterals"])
def test_move_translates_a_linear_surface_and_keeps_the_base_level(kind):
    surface = _surface(kind)
    coords = surface.node_coordinates()
    fixed = surface.fixed_nodes()
    before = surface.elevation()
    v = np.tile((0.3, -0.1), (coords.shape[0], 1))
    surface.move(v, np.full(coords.shape[0], 0.01), dt=0.5)
    foot = coords - 0.5 * v
    expected = _linear(foot) + 0.005
    # a foot outside the rectangle takes the nearest elevation, not the linear one
    inside = ~fixed & np.all((foot >= 0.0) & (foot <= (L, W)), axis=1)
    h = surface.elevation()
    assert _local_max(np.abs(h[inside] - expected[inside])) < 1.0e-13
    assert np.array_equal(h[fixed], before[fixed])


def test_the_height_must_be_a_p1_scalar():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(L, W), cellSize=0.25)
    h2 = uw.discretisation.MeshVariable("h_p2", mesh, 1, degree=2)
    with pytest.raises(ValueError, match="degree-1 continuous scalar"):
        _Flat(h2)
