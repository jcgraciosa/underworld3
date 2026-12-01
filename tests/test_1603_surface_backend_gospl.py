r"""The goSPL backend of ``underworld3.coupling.surface``: goSPL's own partitioned mesh.

* input files (no goSPL needed): the hex lattice of the box, the mesh and YAML
  that :func:`build` hands to goSPL (elevations from the datum) in a box and on
  a sphere, and the refusals;
* pass-through: with no processes, ``erode`` returns :math:`\Delta h_{SP} = 0`
  and ``move`` uplifts the interior exactly and translates a bump;
* geometry: goSPL's Voronoi areas tile the box; the same box at any height
  erodes alike;
* budget: the fluvial volumes are goSPL's erosion rate ``Eb`` and the hillslope
  volume the rest of its cumulative record ``cumED``; both balance the change of
  the surface (``hGlobal``), with and without deposition (``G > 0``);
* the run directory: a fresh one by default, refused unless every rank sees it;
* rank invariance: the same coupled intervals on 1 and 2 ranks give the same
  surface, in a box, on a sphere and with a rain map. This file is also the
  worker of those tests: ``python -m mpi4py <this file> <case> <out.npz>``.

goSPL must be importable (the fork with the coupling patches, see its
``UW3_COUPLING.md``); the tests that run it skip otherwise.
"""

import builtins
import os
import subprocess
import sys
import warnings
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest

import underworld3 as uw
from underworld3.coupling.surface import BoxSurface, HillslopeDiffusion, SphereSurface, StreamPower
from underworld3.coupling.surface.backends import gospl as backend
from underworld3.coupling.surface.engines.geometry import box_triangulation, elevation_datum, triangle_areas

pytestmark = [pytest.mark.level_2, pytest.mark.tier_c]

_ok, _reason = backend.available()
needs_gospl = pytest.mark.skipif(not _ok, reason=_reason)
serial_only = pytest.mark.skipif(uw.mpi.size != 1, reason="Run in serial; it launches its own processes.")

EXTENT = (0.0, 2.0, 0.0, 1.0)
RECTANGLE = (EXTENT[1] - EXTENT[0]) * (EXTENT[3] - EXTENT[2])
BASE = 0.5


def _gsum(value):
    return uw.mpi.comm.allreduce(value)


def _gmax(values):
    from mpi4py import MPI
    values = np.asarray(values, dtype=float)
    return uw.mpi.comm.allreduce(float(values.max()) if values.size else -np.inf, op=MPI.MAX)


def _bump(points, x0=1.0, y0=0.5, width=0.15, amplitude=0.1):
    return amplitude * np.exp(-((points[:, 0] - x0) ** 2 + (points[:, 1] - y0) ** 2) / width**2)


def _sloping_bump(points):
    # a sloping base: no two nodes tie in height, so the routing is unique
    return BASE + _bump(points, x0=0.6) + 0.05 * points[:, 0] + 0.02 * points[:, 1]


def _on_edge(points):
    x0, x1, y0, y1 = EXTENT
    return (np.isclose(points[:, 0], x0) | np.isclose(points[:, 0], x1)
            | np.isclose(points[:, 1], y0) | np.isclose(points[:, 1], y1))


def _sphere_bump(points):
    e = points / np.linalg.norm(points, axis=1)[:, None]
    # the far side is below sea level (0), so the land drains to the sea
    return 0.05 * np.exp(-((e[:, 0] - 1.0) ** 2 + e[:, 1] ** 2 + e[:, 2] ** 2) / 0.3**2) - 0.01


def _sloping_sphere_bump(points):
    # tilted, so that no two nodes tie in height
    e = points / np.linalg.norm(points, axis=1)[:, None]
    return _sphere_bump(points) + 0.003 * e[:, 2] + 0.001 * e[:, 1]


def _cumulative_change(surface, before):
    """Volume of the change of goSPL's cumulative erosion/deposition record since ``before``."""
    return _gsum(float(np.sum((surface.model.cumED.getArray() - before) * surface.node_area())))


def _workdir(tmp_path):
    # every rank must name rank 0's directory
    return uw.mpi.comm.bcast(str(tmp_path), root=0)


@pytest.fixture
def built(tmp_path):
    """``build`` with the run directory in ``tmp_path``; the surfaces are closed afterwards."""
    surfaces = []

    def make(surface, **kwargs):
        model = backend.build(surface, workdir=_workdir(tmp_path) + f"/run{len(surfaces)}", **kwargs)
        surfaces.append(model)
        return model

    yield make
    for model in surfaces:
        model.close()


def _read_yaml(path):
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(Path(path).read_text())


@pytest.mark.level_1
@serial_only
def test_available_does_not_import_gospl():
    # a fresh interpreter: in this one another test may have imported goSPL already
    code = ("import sys\n"
            "from underworld3.coupling.surface.backends import gospl\n"
            "ok, reason = gospl.available()\n"
            "assert isinstance(ok, bool) and reason, (ok, reason)\n"
            "print(sorted(name for name in sys.modules if name.split('.')[0] == 'gospl'))\n")
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-3000:]
    assert run.stdout.strip().splitlines()[-1] == "[]"


@pytest.mark.level_1
def test_hex_lattice_tiles_the_rectangle():
    """No triangle of the hex lattice is obtuse, so unsigned Voronoi partitions add up to the rectangle."""
    resolution = 0.05
    points, cells, edge = box_triangulation(EXTENT, resolution, lattice="hex")
    x0, x1, y0, y1 = EXTENT
    exactly_on_edge = (points[:, 0] == x0) | (points[:, 0] == x1) | (points[:, 1] == y0) | (points[:, 1] == y1)
    assert np.array_equal(edge, exactly_on_edge)
    assert np.unique(cells).size == points.shape[0]

    p = points[cells]
    partition = np.zeros(cells.shape[0])
    for k in range(3):
        a, b, c = p[:, k], p[:, (k + 1) % 3], p[:, (k + 2) % 3]
        u, v = b - a, c - a
        cross = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
        # 2 |bc|^2 cot(A) / 8: the Voronoi partition of edge bc, shared by its two ends
        partition += np.abs(np.sum((c - b) ** 2, axis=1) * np.einsum("ij,ij->i", u, v) / cross) / 4.0
        assert np.all(np.einsum("ij,ij->i", u, v) > -1.0e-12 * np.einsum("ij,ij->i", u, u)), "an obtuse angle"
        lengths = np.linalg.norm(u, axis=1)
        assert lengths.max() < 1.2 * resolution and lengths.min() > 0.45 * resolution
    assert abs(triangle_areas(points, cells).sum() - RECTANGLE) < 1.0e-12 * RECTANGLE
    assert abs(partition.sum() - RECTANGLE) < 1.0e-12 * RECTANGLE
    # goSPL's neighbour tables hold 12 vertices
    degree = np.bincount(np.concatenate([cells[:, [0, 1]], cells[:, [1, 2]], cells[:, [2, 0]]]).min(axis=1),
                         minlength=points.shape[0])
    assert degree.max() <= 12


@pytest.mark.level_1
def test_write_inputs_box(tmp_path):
    surface = BoxSurface(EXTENT, 0.1, elevation=_sloping_bump)
    path, datum = backend.write_inputs(surface, tmp_path,
                                       rivers=StreamPower(K=2.0, m=0.4, n=1.0, d=0.5, G=0.3, receivers=3),
                                       hillslope=HillslopeDiffusion(0.02), rain=1.5, advect="upwind", dt=0.25)
    config = _read_yaml(path)
    domain = config["domain"]
    assert domain["npdata"] == [str(tmp_path.resolve() / "surface"), "v", "c", "z"]
    assert domain["flowdir"] == 3 and domain["bc"] == "ffff" and domain["advect"] == "upwind"
    assert domain["nodep"] is True and domain["seadepo"] is False and "fast" not in domain
    limiter = config["spl"].pop("limiter")
    assert config["spl"] == {"K": 2.0, "m": 0.4, "n": 1.0, "d": 0.5, "G": 0.3}
    assert config["diffusion"] == {"hillslopeKa": 0.02, "hillslopeKm": 0.02}
    assert config["climate"] == [{"start": 0.0, "uniform": 1.5}]
    assert config["time"]["dt"] == 0.25 and config["time"]["end"] > 1.0e15
    # no sea: far below the datum, above goSPL's flow sentinel (-1e6)
    assert config["sea"]["position"] == -1.0e5
    assert config["output"] == {"dir": str(tmp_path.resolve() / "output"), "makedir": False}

    mesh = np.load(tmp_path / "surface.npz")
    v, c, z = mesh["v"], mesh["c"], mesh["z"]
    assert v.shape[1] == 3 and np.all(v[:, 2] == 0.0) and c.dtype == np.int32
    assert np.unique(c).size == v.shape[0]
    assert v[:, 0].min() == 0.0 and v[:, 0].max() == 2.0 and v[:, 1].max() == 1.0
    # the datum is that of the base level (the edges); goSPL holds h - datum
    initial = _sloping_bump(v[:, :2])
    assert datum == elevation_datum(initial, _on_edge(v)) == 0.5
    assert np.array_equal(z, initial - datum)
    # goSPL's flat limiter scales with the relief, not with goSPL's 1 cm
    assert np.isclose(limiter, 1.0e-6 * np.ptp(z), rtol=1.0e-12, atol=0.0)


@pytest.mark.level_1
def test_write_inputs_without_processes_and_walls(tmp_path):
    path, datum = backend.write_inputs(BoxSurface(EXTENT, 0.2, elevation=lambda p: 3.0 + p[:, 0],
                                                  base_level="none"), tmp_path)
    config = _read_yaml(path)
    assert config["domain"]["bc"] == "wwww" and config["domain"]["fast"] is True
    assert config["spl"]["K"] == 0.0 and "diffusion" not in config
    # no base level: the datum is that of every node
    v = np.load(tmp_path / "surface.npz")["v"]
    assert datum == elevation_datum(3.0 + v[:, 0], np.zeros(v.shape[0], dtype=bool))
    path, _ = backend.write_inputs(BoxSurface(EXTENT, 0.2), tmp_path, rivers=StreamPower(K=1.0), spl_limiter=0.01)
    assert _read_yaml(path)["spl"]["limiter"] == 0.01


@pytest.mark.level_1
def test_write_inputs_sphere(tmp_path):
    radius = 2.0
    path, datum = backend.write_inputs(SphereSurface(radius, 0.3, elevation=_sphere_bump, sea_level=0.0), tmp_path,
                                       rain=lambda p: 1.0 + 0.5 * p[:, 2] / radius)
    config = _read_yaml(path)
    assert config["domain"]["radius"] == radius and "bc" not in config["domain"]
    assert config["climate"][0]["map"] == [str(tmp_path.resolve() / "surface"), "rain"]
    mesh = np.load(tmp_path / "surface.npz")
    v, c = mesh["v"], mesh["c"]
    assert np.abs(np.linalg.norm(v, axis=1) - radius).max() < 1.0e-12
    assert np.unique(c).size == v.shape[0]
    a, b, d = (v[c[:, k]] for k in range(3))
    assert np.all(np.einsum("ij,ij->i", np.cross(b - a, d - a), a + b + d) > 0.0)
    # a closed surface: Euler characteristic 2, and the polyhedron's area approaches the sphere's
    assert v.shape[0] - c.shape[0] // 2 == 2
    area = 0.5 * np.linalg.norm(np.cross(b - a, d - a), axis=1).sum()
    assert 0.97 < area / (4.0 * np.pi * radius**2) < 1.0
    assert np.allclose(mesh["rain"], 1.0 + 0.5 * v[:, 2] / radius)
    # the base level is the sea floor; a surface near 0 keeps 0 as its datum, and the sea at 0
    initial = _sphere_bump(v)
    assert datum == elevation_datum(initial, initial <= 0.0) == 0.0
    assert np.array_equal(mesh["z"], initial)
    assert config["sea"]["position"] == 0.0


@pytest.mark.level_1
def test_elevation_datum():
    """The base level's mean, rounded to a multiple of the largest power of two not above the relief."""
    base = np.array([True, True, False])
    # relief 0.2: multiples of 0.125
    assert elevation_datum(np.array([0.5, 0.56, 0.7]), base) == 0.5
    assert elevation_datum(np.array([0.5, 0.6, 0.7]), base) == 0.5
    assert elevation_datum(2.9e6 + np.array([0.5, 0.6, 0.7]), base) == 2.9e6 + 0.5
    # already near 0: stays at 0, so h - datum is h
    assert elevation_datum(np.array([-0.01, 0.0, 0.05]), base) == 0.0
    # no base-level node: every node; a flat surface: its height
    assert elevation_datum(np.array([1.0, 3.0, 8.0]), np.zeros(3, dtype=bool)) == 4.0
    assert elevation_datum(np.full(3, 2.9e6 + 0.3), base) == 2.9e6 + 0.3
    # h - datum is exact far from 0, so the elevation survives the round trip
    h = 2.9e6 + np.linspace(0.0, 0.2, 7) ** 2
    datum = elevation_datum(h, np.ones(7, dtype=bool))
    assert np.array_equal((h - datum) + datum, h)


@pytest.mark.level_1
def test_build_refuses_unsupported_combinations(tmp_path):
    box = BoxSurface(EXTENT, 0.1)
    with pytest.raises(TypeError):
        backend._check_processes(box, HillslopeDiffusion(1.0), None, "iioe2")
    with pytest.raises(ValueError):
        backend._check_processes(BoxSurface(EXTENT, 0.1, base_level="none"), StreamPower(K=1.0), None, "iioe2")
    with pytest.raises(ValueError):
        backend._check_processes(box, StreamPower(K=1.0, receivers=7), None, "iioe2")
    with pytest.raises(ValueError):
        backend._check_processes(box, None, None, "interp")
    with pytest.raises(ValueError):
        backend._check_processes(box, None, HillslopeDiffusion(-1.0), "iioe2")
    with pytest.raises(ValueError, match="placement"):
        backend.build(box, placement="remote")


@pytest.mark.level_1
def test_deposition_at_goSPL_cap_is_refused(tmp_path):
    """goSPL caps G A / Q at 0.99; at a headwater Q = P A, so the cap departs from the law once G >= 0.99 P."""
    box = BoxSurface(EXTENT, 0.2, elevation=_sloping_bump)
    with pytest.raises(ValueError, match="0.99"):
        backend.write_inputs(box, tmp_path, rivers=StreamPower(K=1.0, G=0.99), rain=1.0)
    with pytest.raises(ValueError, match="0.99"):
        backend.write_inputs(box, tmp_path, rivers=StreamPower(K=1.0, G=0.6), rain=lambda p: 0.5 + p[:, 0])
    backend.write_inputs(box, tmp_path, rivers=StreamPower(K=1.0, G=0.49), rain=lambda p: 0.5 + p[:, 0])


@pytest.mark.level_1
def test_run_directory_must_be_seen_by_every_rank(tmp_path):
    present = tmp_path / "present.yml"
    present.write_text("")
    backend._check_visible([str(present)])
    with pytest.raises(RuntimeError, match="every rank"):
        backend._check_visible([str(present), str(tmp_path / "absent.npz")])


@pytest.mark.level_1
def test_communicator_must_be_comm_world():
    from mpi4py import MPI

    backend._check_communicator(MPI.COMM_WORLD)
    duplicate = MPI.COMM_WORLD.Dup()
    backend._check_communicator(duplicate)
    duplicate.Free()
    if MPI.COMM_WORLD.size > 1:
        # the same size is not the same communicator: goSPL's ranks would not be underworld3's
        reversed_ranks = MPI.COMM_WORLD.Split(0, MPI.COMM_WORLD.size - MPI.COMM_WORLD.rank)
        with pytest.raises(RuntimeError, match="COMM_WORLD"):
            backend._check_communicator(reversed_ranks)
        reversed_ranks.Free()
        with pytest.raises(RuntimeError, match="COMM_WORLD"):
            backend._check_communicator(MPI.COMM_SELF)


@needs_gospl
def test_build_box(built):
    surface = built(BoxSurface(EXTENT, 0.05, elevation=_sloping_bump))
    assert surface.geometry == "box" and not surface.advects and surface.placement == "distributed"
    coords = surface.node_coordinates()
    assert coords.shape[1] == 2
    assert _gmax(np.abs(surface.elevation() - _sloping_bump(coords))) < 1.0e-14
    # goSPL's areas are its Voronoi cells, which tile the box when no triangle is obtuse
    assert abs(_gsum(float(surface.node_area().sum())) - RECTANGLE) < 1.0e-12 * RECTANGLE
    assert _gsum(int(np.sum(surface.fixed_nodes() != _on_edge(coords)))) == 0
    # the transfer layout carries the owned values to their ghosts
    local, cells = surface.triangulation()
    values = surface.to_triangulation(coords[:, 0] + 3.0 * coords[:, 1])
    assert np.allclose(values, local[:, 0] + 3.0 * local[:, 1], rtol=0.0, atol=1.0e-14)
    assert cells.shape[1] == 3 and cells.max() < local.shape[0]


@needs_gospl
def test_rain_map_reaches_gospl(built):
    surface = built(BoxSurface(EXTENT, 0.05, elevation=_sloping_bump), rivers=StreamPower(K=0.5, d=0.5),
                    rain=lambda p: 1.0 + 3.0 * p[:, 1])
    coords = surface.node_coordinates()
    assert _gmax(np.abs(surface.model.rainVal[surface._owned] - (1.0 + 3.0 * coords[:, 1]))) < 1.0e-14


@needs_gospl
def test_pass_through_uplifts_and_translates(built):
    surface = built(BoxSurface(EXTENT, 0.04, elevation=lambda p: BASE + _bump(p)))
    coords = surface.node_coordinates()
    n = coords.shape[0]
    fixed = surface.fixed_nodes()
    h0 = surface.elevation()

    dh = surface.erode(0.1)
    assert _gmax(np.abs(dh)) == 0.0

    U, dt = 0.2, 0.1
    surface.move(np.zeros((n, 2)), np.full(n, U), dt)
    h1 = surface.elevation()
    assert _gmax(np.abs(h1[~fixed] - h0[~fixed] - U * dt)) < 1.0e-14
    assert _gmax(np.abs(h1[fixed] - h0[fixed])) == 0.0


@needs_gospl
@pytest.mark.parametrize("native", [False, True], ids=["semi_lagrangian", "native"])
def test_advection_translates_the_bump(built, native):
    surface = built(BoxSurface(EXTENT, 0.04, elevation=lambda p: BASE + _bump(p)), native_advection=native)
    assert surface.advects == native
    coords = surface.node_coordinates()
    n = coords.shape[0]

    def centre(h):
        w = (h - BASE) * surface.node_area()
        return np.array([_gsum(float(np.sum(w * coords[:, k]))) for k in range(2)]) / _gsum(float(w.sum()))

    before = centre(surface.elevation())
    velocity = np.array([0.5, 0.25])
    for _ in range(4):
        surface.move(np.tile(velocity, (n, 1)), np.zeros(n), 0.05)
    shift = centre(surface.elevation()) - before
    assert np.linalg.norm(shift - 0.2 * velocity) < 0.1 * np.linalg.norm(0.2 * velocity)


@needs_gospl
def test_erosion_is_independent_of_the_elevation_datum(built):
    """The same box at z = 0, 9e5, 2.9e6 and -2e5 erodes alike, to the round-off of the offset itself."""
    changes = {}
    for offset in (0.0, 9.0e5, 2.9e6, -2.0e5):
        surface = built(BoxSurface(EXTENT, 0.1, elevation=lambda p, z=offset: z + _sloping_bump(p)),
                        rivers=StreamPower(K=0.5), hillslope=HillslopeDiffusion(1.0e-3))
        coords = surface.node_coordinates()
        round_off = 4.0 * np.finfo(float).eps * (abs(offset) + 1.0)
        assert _gmax(np.abs(surface.elevation() - (offset + _sloping_bump(coords)))) <= round_off
        dh = surface.erode(0.1)
        coords = np.concatenate(uw.mpi.comm.allgather(coords))
        order = np.lexsort(coords.T[::-1])
        changes[offset] = (coords[order], np.concatenate(uw.mpi.comm.allgather(dh))[order])
    coords, reference = changes[0.0]
    assert np.abs(reference).max() > 1.0e-3
    for offset, (offset_coords, dh) in changes.items():
        assert np.array_equal(offset_coords, coords)
        error = np.abs(dh - reference).max()
        assert error <= 64.0 * np.finfo(float).eps * (abs(offset) + 1.0), (offset, error)


@needs_gospl
def test_erosion_budget_box(built):
    surface = built(BoxSurface(EXTENT, 0.05, elevation=_sloping_bump), rivers=StreamPower(K=0.5))
    cumulative = surface.model.cumED.getArray().copy()
    dh = surface.erode(0.1)
    budget = surface.last_budget
    assert budget["accounting"] == "gross" and budget["filled"] == 0.0 and budget["hillslope_outflow"] == 0.0
    assert budget["eroded"] > 1.0e-4 and budget["deposited"] == 0.0
    # eroded is goSPL's erosion rate Eb, volume_change the change of hGlobal: two records that must agree
    assert abs(budget["residual"]) < 1.0e-12 * budget["eroded"]
    assert abs(_cumulative_change(surface, cumulative) - budget["volume_change"]) < 1.0e-12 * budget["eroded"]
    assert _gmax(np.abs(dh[surface.fixed_nodes()])) == 0.0


@needs_gospl
def test_deposition_and_hillslope_budget_box(built):
    """G > 0 (Yuan et al. 2019) with creep: goSPL's Eb and cumED balance the change of the surface."""
    def bump_on_a_plain(points):
        # rivers leave the bump onto a gentle plain, where a quarter of what they carry settles
        return BASE + _bump(points, x0=1.3) + 0.003 * points[:, 0] + 0.0012 * points[:, 1]

    surface = built(BoxSurface(EXTENT, 0.05, elevation=bump_on_a_plain), rivers=StreamPower(K=0.5, G=0.5),
                    hillslope=HillslopeDiffusion(1.0e-3))
    # the second interval starts from a non-zero cumED
    for _ in range(2):
        cumulative = surface.model.cumED.getArray().copy()
        surface.erode(0.1)
        budget = surface.last_budget
        assert budget["accounting"] == "net" and budget["filled"] == 0.0
        assert budget["eroded"] > 1.0e-4 and budget["deposited"] > 0.1 * budget["eroded"]
        assert budget["hillslope_outflow"] != 0.0
        assert abs(budget["residual"]) < 1.0e-12 * budget["eroded"]
        assert abs(_cumulative_change(surface, cumulative) - budget["volume_change"]) < 1.0e-12 * budget["eroded"]


@needs_gospl
def test_hillslope_moves_material_without_losing_it(built):
    # walls (no base level): nothing leaves the box, and goSPL's finite-volume fluxes are antisymmetric
    surface = built(BoxSurface(EXTENT, 0.05, elevation=lambda p: BASE + _bump(p, width=0.12), base_level="none"),
                    hillslope=HillslopeDiffusion(0.01))
    assert _gsum(int(surface.fixed_nodes().sum())) == 0
    dh = surface.erode(0.5)
    budget = surface.last_budget
    moved = _gsum(float(np.sum(np.abs(dh) * surface.node_area())))
    assert moved > 1.0e-3
    assert budget["eroded"] == 0.0 and budget["deposited"] == 0.0
    # goSPL's diffusion solve stops at a relative residual of 1e-8
    assert abs(budget["volume_change"]) < 1.0e-6 * moved
    assert abs(budget["hillslope_outflow"]) < 1.0e-6 * moved
    assert abs(budget["residual"]) < 1.0e-12 * moved


@needs_gospl
def test_sphere_build_and_erosion(built):
    radius = 1.0
    surface = built(SphereSurface(radius, 0.1, elevation=_sphere_bump, sea_level=0.0), rivers=StreamPower(K=0.5))
    assert surface.geometry == "sphere" and not surface.fixed_boundary
    coords = surface.node_coordinates()
    assert coords.shape[1] == 3
    assert _gmax(np.abs(np.linalg.norm(coords, axis=1) - radius)) < 1.0e-12
    assert _gmax(np.abs(surface.elevation() - _sphere_bump(coords))) < 1.0e-14
    assert 0.97 < _gsum(float(surface.node_area().sum())) / (4.0 * np.pi * radius**2) < 1.03
    sea = surface.elevation() <= 0.0
    assert _gsum(int(np.sum(surface.fixed_nodes() != sea))) == 0 and _gsum(int(sea.sum())) > 0
    surface.erode(0.1)
    budget = surface.last_budget
    assert budget["eroded"] > 0.0 and abs(budget["residual"]) < 1.0e-12 * budget["eroded"]


@needs_gospl
def test_building_another_surface_retires_the_first(built):
    """goSPL's Fortran module holds one mesh: the surface built first refuses to run once another is built."""
    first = built(BoxSurface(EXTENT, 0.1, elevation=_sloping_bump), rivers=StreamPower(K=0.5))
    second = built(BoxSurface(EXTENT, 0.1, elevation=_sloping_bump), rivers=StreamPower(K=0.5))
    with pytest.raises(RuntimeError, match="another goSPL surface"):
        first.erode(0.1)
    second.erode(0.1)
    assert second.last_budget["eroded"] > 0.0


@needs_gospl
def test_default_run_directory_is_fresh(tmp_path, monkeypatch):
    """Without a workdir, goSPL runs in a new directory under rank 0's working directory, removed by close()."""
    monkeypatch.chdir(tmp_path)
    cwd = Path(_workdir(tmp_path)).resolve()
    surface = backend.build(BoxSurface(EXTENT, 0.2))
    workdir = Path(surface.workdir)
    try:
        assert workdir.parent == cwd and workdir.is_dir()
        assert (workdir / "surface.yml").is_file()
    finally:
        surface.close()
    uw.mpi.comm.barrier()
    assert not workdir.exists()


@needs_gospl
def test_existing_output_is_announced(tmp_path):
    """goSPL deletes the run directory's output: an existing one is announced before it goes."""
    workdir = _workdir(tmp_path) + "/run"
    if uw.mpi.rank == 0:
        os.makedirs(workdir + "/output")
    uw.mpi.comm.barrier()
    with pytest.warns(UserWarning, match="output") if uw.mpi.rank == 0 else nullcontext():
        surface = backend.build(BoxSurface(EXTENT, 0.2), workdir=workdir)
    surface.close()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        backend.build(BoxSurface(EXTENT, 0.2), workdir=_workdir(tmp_path) + "/fresh").close()


def _run_case(name, workdir, intervals=3):
    """A few coupled intervals (move, then erode); returns the gathered ``(coords, h)``."""
    if name == "box":
        surface = backend.build(BoxSurface(EXTENT, 0.05, elevation=_sloping_bump), workdir=workdir,
                                rivers=StreamPower(K=0.5), hillslope=HillslopeDiffusion(1.0e-3))
    elif name == "rain_map":
        surface = backend.build(BoxSurface(EXTENT, 0.05, elevation=_sloping_bump), workdir=workdir,
                                rivers=StreamPower(K=0.5, d=0.5), rain=lambda p: 1.0 + 3.0 * p[:, 1])
    elif name == "sphere":
        surface = backend.build(SphereSurface(1.0, 0.08, elevation=_sloping_sphere_bump, sea_level=0.0),
                                workdir=workdir, rivers=StreamPower(K=0.5), hillslope=HillslopeDiffusion(1.0e-3))
    else:
        raise ValueError(name)
    coords = surface.node_coordinates()
    if name == "sphere":
        e = coords / np.linalg.norm(coords, axis=1)[:, None]
        v_h = np.cross([0.0, 0.0, 0.3], coords)
        uplift = 0.05 * np.exp(-((e[:, 0] - 0.8) ** 2 + (e[:, 1] - 0.3) ** 2 + e[:, 2] ** 2) / 0.2**2)
    else:
        v_h = np.column_stack((np.full(coords.shape[0], 0.2), np.full(coords.shape[0], -0.1)))
        uplift = 0.05 * np.exp(-((coords[:, 0] - 1.2) ** 2 + (coords[:, 1] - 0.5) ** 2) / 0.2**2)
    for _ in range(intervals):
        surface.move(v_h, uplift, 0.05)
        surface.erode(0.05)
    result = surface.gather()
    surface.close()
    return result


def _hidden_run_directory(workdir):
    """Rank 1 cannot see the run directory: True on every rank if each raised, none left inside goSPL."""
    real_open, real_isfile = builtins.open, os.path.isfile

    def hidden(path):
        return str(path).startswith(workdir)

    def blind_open(path, *args, **kwargs):
        if hidden(path):
            raise FileNotFoundError(path)
        return real_open(path, *args, **kwargs)

    if uw.mpi.rank == 1:
        builtins.open = blind_open
        os.path.isfile = lambda path: not hidden(path) and real_isfile(path)
    try:
        backend.build(BoxSurface(EXTENT, 0.2), workdir=workdir)
    except RuntimeError as error:
        return "every rank" in str(error)
    finally:
        builtins.open, os.path.isfile = real_open, real_isfile
    return False


def _run_parallel(case, ranks, out, silence=300):
    root = Path(__file__).resolve().parents[1]
    launcher = [] if ranks == 1 else [str(Path(sys.executable).with_name("mpiexec")), "-n", str(ranks)]
    command = [sys.executable, str(root / "scripts/mpi_supervisor.py"), "--silence", str(silence), "--",
               *launcher, sys.executable, "-m", "mpi4py", str(Path(__file__).resolve()), case, str(out)]
    log = out.with_suffix(".log")
    with log.open("w") as fh:
        result = subprocess.run(command, cwd=out.parent, stdout=fh, stderr=subprocess.STDOUT, timeout=1200)
    assert result.returncode == 0, log.read_text()[-4000:]
    return np.load(out)


needs_mpiexec = pytest.mark.skipif(not Path(sys.executable).with_name("mpiexec").exists(),
                                   reason="needs mpiexec beside the Python interpreter")


@needs_gospl
@needs_mpiexec
@serial_only
@pytest.mark.parametrize("case", ["box", "rain_map", "sphere"])
def test_rank_invariance(tmp_path, case):
    results = {ranks: _run_parallel(case, ranks, tmp_path / f"{case}_{ranks}.npz") for ranks in (1, 2)}
    serial, parallel = results[1], results[2]
    initial = _sloping_sphere_bump(serial["c"]) if case == "sphere" else _sloping_bump(serial["c"])
    assert np.abs(serial["h"] - initial).max() > 1.0e-3
    assert np.array_equal(serial["c"], parallel["c"])
    # goSPL's flow and diffusion solves converge to a relative tolerance, so ranks agree to it, not to round-off
    assert np.abs(serial["h"] - parallel["h"]).max() < 1.0e-6


@needs_gospl
@needs_mpiexec
@serial_only
def test_hidden_run_directory_raises_on_every_rank(tmp_path):
    """A rank that cannot see the run directory makes every rank raise, rather than leaving rank 0 in goSPL."""
    result = _run_parallel("hidden_run_directory", 2, tmp_path / "hidden.npz", silence=60)
    assert result["raised"].tolist() == [True, True]


if __name__ == "__main__":
    out = Path(sys.argv[2]).resolve()
    workdir = str(out.parent / (out.stem + "_run"))
    if sys.argv[1] == "hidden_run_directory":
        raised = uw.mpi.comm.gather(_hidden_run_directory(workdir), root=0)
        if uw.mpi.rank == 0:
            np.savez(out, raised=np.array(raised))
    else:
        coords, h = _run_case(sys.argv[1], workdir)
        if uw.mpi.rank == 0:
            np.savez(out, c=np.round(coords, 10), h=h)
