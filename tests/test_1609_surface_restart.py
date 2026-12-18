r"""A coupled run restarts from ``model.save_state(file=...)`` as if it had not stopped.

A sticky-air box with a prescribed velocity is coupled to quagmire3 and to goSPL,
two tectonic steps per interval. One run takes five steps. Another takes three,
saves the model and stops, mid-interval; a new process builds the same objects,
loads the file and takes the last two. Both end with the same surface, particle
materials and coupler record, on 1 and on 2 ranks: goSPL to round-off, quagmire3 to
1e-13 (2026-12-02; the test allows 1e-11), as its flow solves start from their last solution, which is
not saved. The coupler's output fields agree too.

An in-memory snapshot (``model.save_state()``) takes a step back. An ALE run
cannot be restored yet: underworld3 refuses a mesh that moved since an in-memory
snapshot, and a file does not restore where the nodes were, which the coupler
refuses on every rank.

This file is also the worker: ``python -m mpi4py <this file> <backend> <mode> <dir>``.
"""

import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

import underworld3 as uw
from underworld3.coupling.surface import (ALE, BoxSurface, HillslopeDiffusion, StickyAir, StreamPower,
                                          SurfaceCoupler, SurfaceProcess)
from underworld3.coupling.surface.backends import available_backends

pytestmark = [pytest.mark.level_2, pytest.mark.tier_c]

EXTENT = (0.0, 2.0, 0.0, 1.0)
TOP = 0.5
STEPS, SAVED_AFTER, DT = 5, 3, 0.05
TOLERANCE = {"quagmire3": 1.0e-11, "gospl": 1.0e-12}


def _elevation(points):
    return TOP + 0.02 * np.exp(-((points[:, 0] - 0.8) ** 2 + (points[:, 1] - 0.5) ** 2) / 0.1) \
        + 0.01 * points[:, 0] + 0.004 * points[:, 1]


def _velocity(points):
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    up = 0.2 * np.exp(-((points[:, 0] - 1.2) ** 2 + (points[:, 1] - 0.5) ** 2) / 0.1)
    return np.column_stack((np.full(len(points), 0.1), np.zeros(len(points)), up))


def _build_ale(top=TOP):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0, 0.0), maxCoords=(EXTENT[1], EXTENT[3], top),
                                             cellSize=0.25)
    surface = SurfaceProcess("quagmire3", BoxSurface(EXTENT, 0.1, elevation=_elevation), rivers=StreamPower(K=0.5))
    return SurfaceCoupler(mesh, _velocity, surface, every=2, feedback=ALE())


def _build(backend, workdir):
    mesh = uw.meshing.StructuredQuadBox(elementRes=(8, 4, 4), minCoords=(0.0, 0.0, 0.0),
                                        maxCoords=(EXTENT[1], EXTENT[3], 0.75))
    swarm = uw.swarm.Swarm(mesh)
    material = swarm.add_variable("material", 1, proxy_degree=1)
    swarm.populate(fill_param=2)
    z = np.asarray(swarm.coords)[:, 2]
    material.array[:, 0, 0] = np.where(z <= TOP, 0.0, 1.0)
    options = {"workdir": workdir} if backend == "gospl" else {}
    surface = SurfaceProcess(backend, BoxSurface(EXTENT, 0.1, elevation=_elevation),
                             rivers=StreamPower(K=0.5), hillslope=HillslopeDiffusion(1.0e-3), **options)
    coupler = SurfaceCoupler(mesh, _velocity, surface, every=2,
                             feedback=StickyAir(swarm, material, air_index=1, sediment_index=2))
    return coupler, material


def _record(coupler, material):
    coords, h = coupler.surface.gather()
    labels = np.rint(np.asarray(material.array)[:, 0, 0])
    counts = [uw.mpi.comm.allreduce(int(np.sum(labels == k))) for k in range(3)]
    return {"c": np.round(coords, 10), "h": h, "counts": np.array(counts),
            "time": coupler.time, "steps": coupler.steps,
            "record_times": np.array([r["time"] for r in coupler.history]),
            "eroded": np.array([r["eroded"] for r in coupler.history])}


def _work_ale(mode, directory):
    """Save an ALE run to a file, or load it: True on every rank if the load refused."""
    coupler = _build_ale()
    snapshot = str(Path(directory) / "ale.snap.h5")
    if mode == "stopped":
        coupler.step(DT)
        uw.get_default_model().save_state(file=snapshot)
        return
    try:
        uw.get_default_model().load_state(snapshot)
        refused = False
    except ValueError as error:
        refused = "cannot restart from a file" in str(error)
    refused = uw.mpi.comm.gather(refused, root=0)
    if uw.mpi.rank == 0:
        np.savez(Path(directory) / "ale.npz", refused=np.array(refused))


def _work(backend, mode, directory):
    if backend == "ale":
        return _work_ale(mode, directory)
    directory = Path(directory)
    coupler, material = _build(backend, str(directory / f"{mode}_run"))
    snapshot = str(directory / "coupled.snap.h5")
    if mode == "continued":
        uw.get_default_model().load_state(snapshot)
        steps = STEPS - SAVED_AFTER
    else:
        steps = SAVED_AFTER if mode == "stopped" else STEPS
    for _ in range(steps):
        coupler.step(DT)
    if mode == "stopped":
        uw.get_default_model().save_state(file=snapshot)
        return
    result = _record(coupler, material)
    coupler.write_timestep(mode, 0, outputPath=str(directory))
    if uw.mpi.rank == 0:
        np.savez(directory / f"{mode}.npz", **result)
    coupler.surface.close()


def _launch(backend, mode, ranks, directory):
    root = Path(__file__).resolve().parents[1]
    launcher = [] if ranks == 1 else [str(Path(sys.executable).with_name("mpiexec")), "-n", str(ranks)]
    command = [sys.executable, str(root / "scripts/mpi_supervisor.py"), "--silence", "300", "--",
               *launcher, sys.executable, "-m", "mpi4py", str(Path(__file__).resolve()),
               backend, mode, str(directory)]
    log = directory / f"{mode}.log"
    with log.open("w") as fh:
        result = subprocess.run(command, cwd=directory, stdout=fh, stderr=subprocess.STDOUT, timeout=1200)
    assert result.returncode == 0, log.read_text()[-4000:]


@pytest.mark.skipif(uw.mpi.size != 1, reason="Run in serial; it launches its own processes.")
@pytest.mark.skipif(not Path(sys.executable).with_name("mpiexec").exists(),
                    reason="needs mpiexec beside the Python interpreter")
@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("backend", ["quagmire3", "gospl"])
def test_a_restarted_run_ends_where_an_uninterrupted_one_does(backend, ranks, tmp_path):
    ok, reason = available_backends().get(backend, (False, f"{backend} is not a backend"))
    if not ok:
        pytest.skip(reason)
    for mode in ("uninterrupted", "stopped", "continued"):
        _launch(backend, mode, ranks, tmp_path)
    whole = np.load(tmp_path / "uninterrupted.npz")
    restarted = np.load(tmp_path / "continued.npz")

    assert np.array_equal(whole["c"], restarted["c"])
    assert np.abs(whole["h"] - _elevation(whole["c"])).max() > 1.0e-3
    assert np.abs(whole["h"] - restarted["h"]).max() < TOLERANCE[backend]
    assert np.array_equal(whole["counts"], restarted["counts"])
    assert whole["time"] == restarted["time"] and whole["steps"] == restarted["steps"]
    # the interval that the save cut in two is recorded once, at the same time
    assert np.array_equal(whole["record_times"], restarted["record_times"])
    assert np.allclose(whole["eroded"], restarted["eroded"], rtol=1.0e-10, atol=0.0)
    # the output's interval fields: the interval cut in two keeps its mean velocity, the sum its first interval
    for name in ("velocity", "erosion_deposition", "cumulative_erosion_deposition"):
        written = [_written(tmp_path / f"{mode}.surface.00000.h5", name) for mode in ("uninterrupted", "continued")]
        assert np.abs(written[0]).max() > 0.0
        assert np.abs(written[0] - written[1]).max() < TOLERANCE[backend]


def _written(path, name):
    with h5py.File(path, "r") as handle:
        return handle["fields"][name][...]


def _quagmire3_or_skip():
    ok, reason = available_backends()["quagmire3"]
    if not ok:
        pytest.skip(reason)


@pytest.mark.skipif(uw.mpi.size != 1, reason="Run in serial; it launches its own processes.")
@pytest.mark.skipif(not Path(sys.executable).with_name("mpiexec").exists(),
                    reason="needs mpiexec beside the Python interpreter")
def test_a_file_cannot_restart_an_ale_run_and_says_so_on_every_rank(tmp_path):
    _quagmire3_or_skip()
    for mode in ("stopped", "continued"):
        _launch("ale", mode, 2, tmp_path)
    assert np.load(tmp_path / "ale.npz")["refused"].tolist() == [True, True]


def test_an_in_memory_restore_takes_a_step_back():
    _quagmire3_or_skip()
    coupler, material = _build("quagmire3", None)
    model = uw.get_default_model()
    coupler.step(DT)
    token = model.save_state()
    for _ in range(2):
        coupler.step(DT)
    first = _record(coupler, material)
    model.load_state(token)
    assert coupler.steps == 1 and len(coupler.history) == 0
    for _ in range(2):
        coupler.step(DT)
    again = _record(coupler, material)
    assert np.abs(first["h"] - again["h"]).max() < TOLERANCE["quagmire3"]
    assert np.array_equal(first["counts"], again["counts"])
    assert np.array_equal(first["record_times"], again["record_times"])


if __name__ == "__main__":
    _work(*sys.argv[1:4])
