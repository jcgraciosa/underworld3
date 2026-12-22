r"""A 2-D tectonic model :math:`(x, z)` coupled to a strip (``LEMStrip``).

Every backend runs the strip as a narrow box whose base level is its two ends.
Starting from the steady state of uplift :math:`U` and creep :math:`\kappa`
between fixed ends, :math:`h = h_e + U x (L - x) / 2\kappa`, a 2-D model that
rises at :math:`U` keeps it: the strip stays uniform across its width, and the
tectonic model receives that profile. A coupling that dropped the uplift, or
let the long sides drain, would lose most of it within one decay time. Measured (2026-12-03), in
amplitudes (width spread, distance from the steady state): quagmire3 and FastScape
3e-3 and 4e-3; Landlab 3e-3 and 2e-2 (explicit creep split from the uplift); goSPL 2e-2.

With a serial test engine, which every installation has, the feedback
strategies work on a 2-D mesh: sticky air puts no rock above the strip and no
air below it, ALE puts the top of the mesh on it and moves it with the uplift,
and the output draws the strip in the model's plane, :math:`(x, h, y)`.
"""

import os
import shutil
import tempfile

import h5py
import numpy as np
import pytest

import underworld3 as uw
from underworld3.coupling.lem import (ALE, HillslopeDiffusion, LEM, LEMCoupler, LEMOutput, LEMStrip, LevelSet, RootLEM,
                                      StickyAir, available_backends)
from underworld3.coupling.lem.engines import LEMEngine, box_triangulation
from underworld3.coupling.lem.engines.geometry import base_level_nodes

pytestmark = [pytest.mark.level_2, pytest.mark.tier_c]

LENGTH, UPLIFT, KAPPA, BASE = 2.0, 0.01, 1.0, 0.5
AMPLITUDE = UPLIFT * LENGTH**2 / (8.0 * KAPPA)
#: one decay time of the profile, L^2 / (pi^2 kappa); the intervals are 1/20 of it
DECAY = LENGTH**2 / (np.pi**2 * KAPPA)
DT = DECAY / 20.0
_STATUS = available_backends()


def _steady(x):
    return BASE + UPLIFT * x * (LENGTH - x) / (2.0 * KAPPA)


def _rising(points):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    return np.column_stack((np.zeros(len(points)), np.full(len(points), UPLIFT)))


def _gmax(value):
    from mpi4py import MPI
    return uw.mpi.comm.allreduce(value, op=MPI.MAX)


def _local_max(values):
    values = np.asarray(values, dtype=float)
    return _gmax(float(values.max()) if values.size else 0.0)


def _tectonic(top=1.0):
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(LENGTH, top), cellSize=0.1)


def test_a_strip_is_a_narrow_box_with_its_base_level_at_the_ends():
    strip = LEMStrip((1.0, 3.0), 0.1, elevation=lambda x: x**2)
    assert strip.geometry == "box" and strip.extent == (1.0, 3.0, 0.0, pytest.approx(0.4))
    assert np.allclose(strip.initial_elevation(np.array([[2.0, 0.1], [3.0, 0.3]])), [4.0, 9.0])
    assert LEMStrip((0.0, 1.0), 0.1, width=0.25).extent[3] == 0.25
    with pytest.raises(ValueError, match="'ends' or 'none'"):
        LEMStrip((0.0, 1.0), 0.1, base_level="edges")


def test_a_2d_model_refuses_a_sphere():
    mesh = _tectonic()

    class Sphere:
        geometry = "sphere"

    with pytest.raises(ValueError, match="strip"):
        LEMCoupler(mesh, _rising, Sphere())


@pytest.mark.parametrize("backend", [pytest.param(name, marks=pytest.mark.skipif(not _STATUS[name][0],
                                                                                 reason=str(_STATUS[name][1])))
                                     for name in ("quagmire3", "fastscape", "gospl", "landlab")])
def test_a_rising_strip_keeps_the_steady_state_of_uplift_and_creep(backend):
    directory = None
    options = {}
    if backend == "gospl":
        directory = tempfile.mkdtemp(prefix=".lem_strip_", dir=os.getcwd()) if uw.mpi.rank == 0 else None
        options["workdir"] = os.path.join(uw.mpi.comm.bcast(directory, root=0), "gospl")
    lem = LEM.create(backend, LEMStrip((0.0, LENGTH), 0.1, elevation=_steady),
                     hillslope=HillslopeDiffusion(KAPPA), **options)
    try:
        fixed = np.asarray(lem.fixed_nodes())
        x = np.asarray(lem.node_coordinates())[:, 0]
        # the base level is the ends, all of them but the corners a backend may close
        ends = np.isclose(x, 0.0) | np.isclose(x, LENGTH)
        assert not np.any(fixed & ~ends)
        assert uw.mpi.comm.allreduce(int(fixed.sum())) >= 2 * 3

        mesh = _tectonic()
        level = uw.discretisation.MeshVariable("h_strip", mesh, 1, degree=1)
        coupler = LEMCoupler(mesh, _rising, lem, feedback=LevelSet(level))
        for _ in range(20):
            coupler.step(DT)

        samples = np.linspace(0.1, LENGTH - 0.1, 9)
        across = np.linspace(0.02, _surface_width(lem) - 0.02, 5)
        grid = np.column_stack((np.repeat(samples, across.size), np.tile(across, samples.size)))
        h, _ = lem.elevation_at(grid if uw.mpi.rank == 0 else np.zeros((0, 2)))
        if uw.mpi.rank == 0:
            h = h.reshape(samples.size, across.size)
        spread = _gmax(float(np.ptp(h, axis=1).max()) if uw.mpi.rank == 0 else 0.0)
        error = _gmax(float(np.abs(h.mean(axis=1) - _steady(samples)).max()) if uw.mpi.rank == 0 else 0.0)
        top = np.asarray(level.coords)
        on_top = np.isclose(top[:, 1], 1.0)
        received = _local_max(np.abs(np.asarray(level.array)[on_top, 0, 0] - _steady(top[on_top, 0])))
    finally:
        lem.close()
        if directory is not None:
            shutil.rmtree(directory, ignore_errors=True)
    uw.pprint(f"{backend}: across the width {spread / AMPLITUDE:.1e}, from the steady state "
              f"{error / AMPLITUDE:.1e}, received {received / AMPLITUDE:.1e} of the amplitude")
    assert spread < 0.05 * AMPLITUDE
    assert error < 0.05 * AMPLITUDE
    assert received < 0.05 * AMPLITUDE


def _surface_width(lem):
    y = np.asarray(lem.node_coordinates())[:, 1]
    return _gmax(float(y.max()) if y.size else 0.0)


class _Creep(LEMEngine):
    """No processes: the feedback checks need a surface that only the tectonics move."""

    def run(self, dt):
        return {"eroded": 0.0, "deposited": 0.0}


def _strip_engine(elevation=_steady, resolution=0.1, width=0.4):
    def build():
        extent = (0.0, LENGTH, 0.0, width)
        points, cells, _ = box_triangulation(extent, resolution)
        return _Creep(points, cells, base_level_nodes(points, extent, "ends"), elevation(points[:, 0]))

    return RootLEM(build)


def _hill(x):
    return BASE + 0.1 * np.sin(np.pi * x / LENGTH)


def test_sticky_air_puts_no_rock_above_the_strip_and_no_air_below_it():
    mesh = _tectonic(top=0.75)
    swarm = uw.swarm.Swarm(mesh)
    material = swarm.add_variable("material", 1, proxy_degree=1)
    swarm.populate(fill_param=3)
    material.array[:, 0, 0] = np.where(np.asarray(swarm.coords)[:, 1] <= BASE, 0.0, 1.0)
    coupler = LEMCoupler(mesh, _rising, _strip_engine(_hill),
                         feedback=StickyAir(swarm, material, air_index=1, sediment_index=2))
    coupler.step(DT)
    points = np.asarray(swarm.coords)
    labels = np.rint(np.asarray(material.array)[:, 0, 0])
    # off the ends, where the base level stays: the hill raised by U dt, to within its P1 interpolation
    inside = (points[:, 0] > 0.15) & (points[:, 0] < LENGTH - 0.15)
    h = _hill(points[:, 0]) + UPLIFT * DT
    high, low = points[:, 1] > h + 2.0e-3, points[:, 1] < h - 2.0e-3
    wrong = uw.mpi.comm.allreduce(int(np.sum(inside & high & (labels != 1)) + np.sum(inside & low & (labels == 1))))
    assert wrong == 0
    # the air under the hill became sediment
    assert uw.mpi.comm.allreduce(int(np.sum(labels == 2))) > 100


def _ramp(x):
    return BASE + 0.05 * x / LENGTH


def test_ale_puts_the_top_of_a_2d_mesh_on_the_strip_and_moves_it_with_the_uplift():
    mesh = _tectonic()
    # a strip linear in x: its P1 interpolant, and so the top of the mesh, is exact
    coupler = LEMCoupler(mesh, _rising, _strip_engine(_ramp), feedback=ALE())
    x = np.asarray(mesh.X.coords)
    top = np.isclose(x[:, 1], _ramp(x[:, 0]), rtol=0.0, atol=1.0e-12)
    assert uw.mpi.comm.allreduce(int(top.sum())) > 0
    assert _local_max(np.abs(x[x[:, 1] < 1.0e-12, 1])) == 0.0
    before = x[:, 1].copy()
    coupler.step(DT)
    x = np.asarray(mesh.X.coords)
    interior = top & (x[:, 0] > 0.15) & (x[:, 0] < LENGTH - 0.15)
    assert _local_max(np.abs(x[interior, 1] - before[interior] - UPLIFT * DT)) < 1.0e-12


def test_the_output_draws_the_strip_in_the_plane_of_the_model():
    directory = tempfile.mkdtemp(prefix=".lem_strip_", dir=os.getcwd()) if uw.mpi.rank == 0 else None
    directory = uw.mpi.comm.bcast(directory, root=0)
    coupler = LEMCoupler(_tectonic(), _rising, _strip_engine(width=0.3))
    coupler.step(DT)
    coupler.write_timestep("strip", 0, outputPath=directory)
    step = LEMOutput("strip", outputPath=directory).read(0)
    uw.mpi.comm.barrier()
    if uw.mpi.rank == 0:
        with h5py.File(os.path.join(directory, "strip.lem.00000.h5"), "r") as handle:
            vertices = handle["geometry/vertices"][...]
            elevation = handle["fields/elevation"][...]
            velocity = handle["fields/velocity"][...]
        shutil.rmtree(directory, ignore_errors=True)
        assert np.array_equal(vertices[:, 1], elevation)
        assert vertices[:, 2].min() == 0.0 and vertices[:, 2].max() == pytest.approx(0.3)
        assert np.allclose(velocity, [0.0, UPLIFT, 0.0], rtol=0.0, atol=1.0e-15)
        # read back in the strip's own frame, (x, y) with y across it
        assert np.array_equal(step.nodes, vertices[:, [0, 2]]) and np.array_equal(step.elevation, elevation)
