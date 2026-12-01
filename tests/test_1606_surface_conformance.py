r"""The contract every surface-process backend meets, checked on one small problem.

Every backend is built the same way, ``SurfaceProcess(name, BoxSurface(...), ...)``:
uwsp, fastscape and landlab (on rank 0, and through the bridge in another Python)
and goSPL. A backend that is not installed is skipped with the reason
:func:`~underworld3.coupling.surface.available_backends` gives. The checks are
collective and hold on any number of ranks.

1. pass-through: with no processes, ``move`` with a uniform horizontal velocity
   translates a bump and ``erode`` returns :math:`\Delta h = 0`;
2. uplift: ``move`` with a uniform uplift :math:`U` raises the free nodes by
   exactly :math:`U\,\Delta t`, and the base level (the edges) stays where it is;
3. budget: ``volume_change`` is :math:`\int \Delta h\, dA`, the budget has the
   keys every backend promises, is the same on every rank and explains the
   volume change (``deposited + filled - eroded - hillslope_outflow``); in one
   short step of detachment-limited rivers the volume change and ``eroded``
   are :math:`-\Delta t \int K Q^m S^n\, dA`, recomputed on the surface
   before the step;
4. transfer: ``elevation_at`` reproduces ``elevation()`` at the nodes and is the
   P1 interpolant of the surface triangulation elsewhere (exact for a linear :math:`h`);
5. steady state: under uniform uplift detachment-limited rivers reach
   :math:`S = (U/K)^{1/n} A^{-m/n}` (the errors are printed per backend and
   asserted loosely);
6. rank invariance: the same coupled intervals on 1 and 2 ranks give the same surface;
7. datum: the same problem shifted to z = 2.9e6 (a whole-mantle model in metres) erodes alike.

This file is also the worker of 6: ``python -m mpi4py <this file> <case> <out.npz>``.
"""

import itertools
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from _surface_reference import dome, gathered_surface, raster_d8_edges, steepest_descent, stream_power_rates
from mpi4py import MPI

import underworld3 as uw
from underworld3.coupling.surface import (BoxSurface, HillslopeDiffusion, StreamPower, SurfaceProcess,
                                          available_backends)

pytestmark = [pytest.mark.level_2, pytest.mark.tier_c]

#: case -> (backend, options of SurfaceProcess)
CASES = {
    "uwsp": ("uwsp", {}),
    "fastscape": ("fastscape", {}),
    "fastscape_remote": ("fastscape", {"placement": "remote", "python": sys.executable}),
    "gospl": ("gospl", {}),
    "landlab": ("landlab", {}),
    "landlab_remote": ("landlab", {"placement": "remote", "python": sys.executable}),
}

# Relative to the relief: round-off for a code on rank 0, the solver tolerance for a partitioned code
# (uwsp: as test_1602; goSPL stops its PETSc solves at rtol 1e-6).
RANK_TOLERANCE = {"uwsp": 1.0e-10, "fastscape": 1.0e-12, "fastscape_remote": 1.0e-12,
                  "gospl": 1.0e-5,
                  "landlab": 1.0e-12, "landlab_remote": 1.0e-12}

#: budget keys of every backend (``erode`` adds ``dt``, ``volume_change`` and ``residual``)
PROMISED_KEYS = {"dt", "volume_change", "residual", "eroded", "deposited", "hillslope_outflow", "filled",
                 "accounting"}

#: |eroded / law - 1| and |volume_change / law + 1| after one short step on ``dome``, with the law
#: recomputed by ``_surface_reference`` (measured values in test_detachment_limited_budget_balances)
LAW_TOLERANCE = {"uwsp": 1.0e-5, "fastscape": 1.0e-5, "fastscape_remote": 1.0e-5,
                 "gospl": 1.0e-3,
                 "landlab": 1.0e-5, "landlab_remote": 1.0e-5}

EXTENT = (0.0, 2.0, 0.0, 1.0)
RESOLUTION = 0.05
BASE = 0.5
AMPLITUDE = 0.1
WIDTH = 0.25
CENTRE = np.array([0.6, 0.5])

_STATUS = available_backends()


def _cases():
    params = []
    for case, (backend, _) in CASES.items():
        ok, reason = _STATUS[backend]
        params.append(pytest.param(case, id=case, marks=pytest.mark.skipif(not ok, reason=str(reason))))
    return params


def _routing_edges(case, coords):
    """The node pairs the reference routes along: the triangulation's edges (None), or D8 for Landlab's raster."""
    if CASES[case][0] != "landlab":
        return None
    return raster_d8_edges(coords, RESOLUTION, RESOLUTION)


def _gmax(value):
    return uw.mpi.comm.allreduce(value, op=MPI.MAX)


def _local_max(values):
    values = np.asarray(values, dtype=float)
    return _gmax(float(values.max()) if values.size else -np.inf)


def _allsum(value):
    return uw.mpi.comm.allreduce(value)


def _bump(points, centre=CENTRE):
    return BASE + AMPLITUDE * np.exp(-((points[:, 0] - centre[0]) ** 2 + (points[:, 1] - centre[1]) ** 2)
                                     / WIDTH**2)


def _sloping_bump(points):
    # a sloping base: no two nodes tie in height and no node is a pit, so every code routes alike
    return _bump(points) + 0.05 * points[:, 0] + 0.02 * points[:, 1]


def _linear(points):
    return BASE + 0.3 * points[:, 0] + 0.7 * points[:, 1]


def _on_edge(points):
    x0, x1, y0, y1 = EXTENT
    return (np.isclose(points[:, 0], x0) | np.isclose(points[:, 0], x1)
            | np.isclose(points[:, 1], y0) | np.isclose(points[:, 1], y1))


def _hashed_noise(points):
    """Noise in [0, 1) that is a function of position: every mesh and partition sees the same."""
    return np.abs(np.sin(12.9898 * points[:, 0] + 78.233 * points[:, 1]) * 43758.5453) % 1.0


_scratch = None
_builds = itertools.count()


def _options(case):
    backend, options = CASES[case]
    if backend == "gospl":
        # goSPL builds from files: a fresh run directory under rank 0's working directory, which every rank sees
        global _scratch
        if _scratch is None:
            path = tempfile.mkdtemp(prefix=".surface_conformance_", dir=os.getcwd()) if uw.mpi.rank == 0 else None
            _scratch = uw.mpi.comm.bcast(path, root=0)
        options = {**options, "workdir": os.path.join(_scratch, f"gospl_{next(_builds)}")}
    return backend, options


def teardown_module():
    if _scratch is not None and uw.mpi.rank == 0:
        shutil.rmtree(_scratch, ignore_errors=True)


def _build(case, surface, **processes):
    backend, options = _options(case)
    return SurfaceProcess(backend, surface, **processes, **options)


@contextmanager
def _closing(surface_model):
    try:
        yield surface_model
    finally:
        # only the backends holding a server process or PETSc objects have close()
        if hasattr(surface_model, "close"):
            surface_model.close()


def _p1_interpolant(coords, cells, values, points):
    """The P1 interpolant of nodal ``values`` at ``points``, from the cell that contains each point best."""
    a, b, c = (coords[cells[:, k]] for k in range(3))
    v0, v1 = b - a, c - a
    det = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    result = np.zeros(points.shape[0])
    for i, p in enumerate(points):
        w = p - a
        l1 = (w[:, 0] * v1[:, 1] - w[:, 1] * v1[:, 0]) / det
        l2 = (v0[:, 0] * w[:, 1] - v0[:, 1] * w[:, 0]) / det
        lam = np.column_stack((1.0 - l1 - l2, l1, l2))
        best = np.argmax(lam.min(axis=1))
        result[i] = lam[best] @ values[cells[best]]
    return result


def _build_without_processes(case, surface):
    """The backend with no processes, or with ``K = 0`` and ``kappa = 0`` if it refuses to have none."""
    try:
        return _build(case, surface)
    except (ValueError, NotImplementedError) as refusal:
        uw.pprint(f"{case}: refuses a surface with no processes ({refusal}); built with K = 0, kappa = 0")
        return _build(case, surface, rivers=StreamPower(K=0.0), hillslope=HillslopeDiffusion(0.0))


@pytest.mark.parametrize("case", _cases())
def test_pass_through_translates_and_erodes_nothing(case):
    r"""Three steps of a uniform velocity carry the bump by (0.3, 0.12); erode does nothing.

    Each step moves 2 cells, as a coupling interval may. Error over the amplitude,
    nodes over two cells from the edges (2026-11-25/27): uwsp 3.2 %, fastscape 3.0 %,
    goSPL 3.0 %, Landlab 1.9 %; goSPL's own finite-volume advection 25 %.
    """
    velocity, dt, steps = np.array([0.1, 0.04]), 1.0, 3
    with _closing(_build_without_processes(case, BoxSurface(EXTENT, RESOLUTION, elevation=_bump))) as surface:
        n = surface.elevation().size
        for _ in range(steps):
            surface.move(np.tile(velocity, (n, 1)), np.zeros(n), dt)
        coords = surface.node_coordinates()
        x0, x1, y0, y1 = EXTENT
        margin = 2.0 * RESOLUTION
        inside = ((coords[:, 0] > x0 + margin) & (coords[:, 0] < x1 - margin)
                  & (coords[:, 1] > y0 + margin) & (coords[:, 1] < y1 - margin))
        exact = _bump(coords, CENTRE + steps * dt * velocity)
        error = _local_max(np.abs(surface.elevation() - exact)[inside])
        uw.pprint(f"{case}: translated bump off by {error / AMPLITUDE:.2%} of the amplitude")
        assert error < 0.05 * AMPLITUDE, f"{case}: the translated bump is off by {error:.3e}"

        dh = surface.erode(dt)
        assert _local_max(np.abs(dh)) <= 0.0, f"{case}: erode with no processes changed h"
        assert surface.last_budget["volume_change"] == 0.0


@pytest.mark.parametrize("case", _cases())
def test_uplift_raises_free_nodes_and_keeps_base_level(case):
    uplift, dt = 0.02, 0.5
    with _closing(_build_without_processes(case, BoxSurface(EXTENT, RESOLUTION, elevation=_bump))) as surface:
        coords = surface.node_coordinates()
        fixed = surface.fixed_nodes()
        assert _allsum(int(np.sum(fixed != _on_edge(coords)))) == 0, f"{case}: the base level is not the edges"
        assert _allsum(int(fixed.sum())) > 0

        h0 = surface.elevation()
        n = h0.size
        surface.move(np.zeros((n, 2)), np.full(n, uplift), dt)
        change = surface.elevation() - h0
        # h + U dt is one rounding of h, so the change is U dt to within an ulp of h
        round_off = 2.0 * np.finfo(float).eps * _local_max(np.abs(h0))
        assert _local_max(np.abs(change[~fixed] - uplift * dt)) <= round_off, f"{case}: uplift is not U dt"
        assert _local_max(np.abs(change[fixed])) <= 0.0, f"{case}: uplift moved the base level"


@pytest.mark.parametrize("case", _cases())
def test_budget_is_the_volume_change_on_every_rank(case):
    dt = 0.05
    with _closing(_build(case, BoxSurface(EXTENT, RESOLUTION, elevation=_sloping_bump),
                         rivers=StreamPower(K=2.0), hillslope=HillslopeDiffusion(1.0e-2))) as surface:
        dh = surface.erode(dt)
        budget = surface.last_budget
        assert PROMISED_KEYS <= set(budget), f"{case}: the budget lacks {sorted(PROMISED_KEYS - set(budget))}"
        promised = [budget[key] for key in sorted(PROMISED_KEYS)]
        assert all(values == promised for values in uw.mpi.comm.allgather(promised)), \
            f"{case}: the ranks report different budgets"
        assert budget["dt"] == dt

        volume = _allsum(float(np.sum(dh * surface.node_area())))
        moved = _allsum(float(np.sum(np.abs(dh) * surface.node_area())))
        assert moved > 1.0e-4, f"{case}: nothing eroded"
        assert abs(budget["volume_change"] - volume) <= 1.0e-12 * moved
        assert _local_max(np.abs(dh[surface.fixed_nodes()])) <= 0.0, f"{case}: erode moved the base level"
        assert budget["accounting"] in ("gross", "net")
        assert min(budget["eroded"], budget["deposited"], budget["filled"]) >= 0.0
        assert abs(budget["residual"]) <= 1.0e-10 * moved, \
            f"{case}: the budget leaves {budget['residual']:.3e} of the volume change unexplained"


@pytest.mark.parametrize("case", _cases())
def test_detachment_limited_budget_balances(case):
    r"""One short step of rivers alone: the volume change and ``eroded`` are :math:`-\Delta t \int E\, dA`.

    :math:`E = K Q^m S^n` is recomputed on the gathered surface before the step
    (``_surface_reference``), routed along the backend's triangulation (D8 on
    Landlab's raster). A backend differs by the change of the rates within the
    step, :math:`O(\Delta t)`, and by its own receivers and areas. Measured
    eroded / law - 1 at dt = 1e-6 (2026-11-25/27): uwsp -2.2e-7, fastscape -5.1e-7,
    Landlab -5.7e-7, goSPL 1.2e-4 (its Voronoi areas). The volume change agrees
    with ``eroded`` to round-off.
    """
    K, dt = 2.0, 1.0e-6
    with _closing(_build(case, BoxSurface(EXTENT, RESOLUTION, elevation=dome), rivers=StreamPower(K=K))) as surface:
        coords, h, area, fixed, cells = gathered_surface(surface)
        erosion, _ = stream_power_rates(coords, h, area, fixed, cells, K, edges=_routing_edges(case, coords))
        law = dt * float(np.sum(erosion * area))
        surface.erode(dt)
        budget = surface.last_budget
    unexplained = budget["residual"]
    uw.pprint(f"{case}: eroded {budget['eroded'] / law - 1.0:.2e}, "
              f"volume change {-budget['volume_change'] / law - 1.0:.2e} off the law; "
              f"deposited {budget['deposited'] / law:.2e}, unexplained {unexplained / law:.2e} of it")
    assert abs(budget["eroded"] / law - 1.0) <= LAW_TOLERANCE[case], f"{case}: eroded is not the stream-power law"
    assert abs(budget["volume_change"] / law + 1.0) <= LAW_TOLERANCE[case], \
        f"{case}: the surface did not lose what the stream-power law erodes"
    assert abs(unexplained) <= 1.0e-10 * law, f"{case}: the budget leaves {unexplained:.3e} unexplained"


@pytest.mark.parametrize("case", _cases())
def test_erosion_is_independent_of_the_elevation_datum(case):
    """The same surface at z = 0, 9e5, 2.9e6 and -2e5 erodes alike, to the round-off of the offset."""
    changes = {}
    for offset in (0.0, 9.0e5, 2.9e6, -2.0e5):
        surface = BoxSurface(EXTENT, RESOLUTION, elevation=lambda p, z=offset: z + _sloping_bump(p))
        with _closing(_build(case, surface, rivers=StreamPower(K=2.0),
                             hillslope=HillslopeDiffusion(1.0e-2))) as surface_model:
            dh = surface_model.erode(0.05)
            coords = np.concatenate(uw.mpi.comm.allgather(surface_model.node_coordinates()))
            order = np.lexsort(coords.T[::-1])
            changes[offset] = np.concatenate(uw.mpi.comm.allgather(dh))[order]
    reference = changes[0.0]
    assert np.abs(reference).max() > 1.0e-3, f"{case}: nothing eroded"
    for offset, dh in changes.items():
        error = np.abs(dh - reference).max()
        uw.pprint(f"{case}: offset {offset:.1e} changes dh by {error:.2e}")
        assert error <= 64.0 * np.finfo(float).eps * (abs(offset) + 1.0), f"{case}: offset {offset}, {error:.3e}"


@pytest.mark.parametrize("case", _cases())
def test_elevation_at_is_the_p1_interpolant(case):
    rng = np.random.default_rng(17 + uw.mpi.rank)
    x0, x1, y0, y1 = EXTENT
    inset = 0.5 * RESOLUTION
    points = np.column_stack((rng.uniform(x0 + inset, x1 - inset, 200), rng.uniform(y0 + inset, y1 - inset, 200)))

    with _closing(_build_without_processes(case, BoxSurface(EXTENT, RESOLUTION, elevation=_linear))) as surface:
        h, interpolator = surface.elevation_at(points)
        assert _local_max(np.abs(h - _linear(points))) <= 1.0e-12 * BASE, f"{case}: a linear h is not exact"
        assert _allsum(int(np.sum(interpolator.outside))) == 0

    with _closing(_build_without_processes(case, BoxSurface(EXTENT, RESOLUTION, elevation=_bump))) as surface:
        h_nodes, _ = surface.elevation_at(surface.node_positions())
        assert _local_max(np.abs(h_nodes - surface.elevation())) <= 1.0e-12 * BASE, \
            f"{case}: elevation_at does not reproduce the nodes"
        coords, h_all, _, _, cells = gathered_surface(surface)
        h, _ = surface.elevation_at(points)
        assert _local_max(np.abs(h - _p1_interpolant(coords, cells, h_all, points))) <= 1.0e-12 * BASE, \
            f"{case}: elevation_at is not the P1 interpolant of the surface triangulation"


@pytest.mark.parametrize("case", _cases())
def test_detachment_limited_steady_state_slope_area(case):
    r"""Uniform uplift on a surface of 1e-3 noise, until ``h`` changes by less than 1e-4 U dt per interval.

    :math:`S` and :math:`A` are measured on the gathered surface: steepest descent
    along the triangulation's edges (D8 for Landlab's raster), with the backend's
    ``node_area`` accumulated down those receivers. The backends differ from this
    by their own receivers and areas; by the splitting (``move`` uplifts before
    ``erode``, so the nodes beside the base level see a steeper slope during the
    interval); and, for goSPL, by its flat limiter.

    Median, 90th percentile and max of |S/S_exact - 1| (2026-11-25/27):
    fastscape 7.6e-14, 3.3e-7, 0.31; goSPL 1.3e-9, 1.2e-8, 0.41; Landlab
    3.5e-8, 3.5e-6, 7.5e-5; uwsp 1.56e-3, 0.23, 0.93 (explicit sub-steps).
    """
    K, m, n, uplift, dt = 1.0, 0.5, 1.0, 1.0, 0.5
    max_intervals, settled = 200, 1.0e-4

    def noise(points):
        return np.where(_on_edge(points), 0.0, 1.0e-3 * _hashed_noise(points))

    with _closing(_build(case, BoxSurface(EXTENT, RESOLUTION, elevation=noise),
                         rivers=StreamPower(K=K, m=m, n=n))) as surface:
        count = surface.elevation().size
        for interval in range(1, max_intervals + 1):
            h0 = surface.elevation()
            surface.move(np.zeros((count, 2)), np.full(count, uplift), dt)
            surface.erode(dt)
            change = _local_max(np.abs(surface.elevation() - h0))
            if change <= settled * uplift * dt:
                break
        coords, h, area, fixed, cells = gathered_surface(surface)

    receiver, slope = steepest_descent(coords, h, cells, _routing_edges(case, coords))
    free = ~fixed
    pits = int(np.sum(free & (receiver == np.arange(h.size))))
    drainage = area.copy()
    for i in np.argsort(-h):
        if free[i] and receiver[i] != i:
            drainage[receiver[i]] += drainage[i]
    exact = (uplift / K) ** (1.0 / n) * drainage ** (-m / n)
    misfit = np.abs(slope[free] / exact[free] - 1.0)
    downhill = free & (slope > 0.0)
    concavity = -np.polyfit(np.log(drainage[downhill]), np.log(slope[downhill]), 1)[0]
    uw.pprint(f"{case}: {interval} intervals, last change {change / (uplift * dt):.1e} U dt, min h {h.min():.3g}, "
              f"{pits} pits; |S/S_exact - 1| median {np.median(misfit):.2e}, "
              f"90th percentile {np.percentile(misfit, 90):.2e}, max {misfit.max():.2e}; "
              f"concavity {concavity:.3f} (m/n = {m / n})")

    assert change <= settled * uplift * dt, \
        f"{case}: no steady state after {interval} intervals: h still changes by {change / (uplift * dt):.3f} U dt"
    assert pits == 0 and h.min() >= 0.0, f"{case}: {pits} pits at steady state, min h {h.min():.3g}"
    assert np.median(misfit) < 0.1, f"{case}: S departs from (U/K)^(1/n) A^(-m/n) by {np.median(misfit):.3f}"


def _coupled_intervals(case, intervals=3):
    """A few coupled intervals (move, then erode) of the shared problem; returns the gathered surface."""
    with _closing(_build(case, BoxSurface(EXTENT, RESOLUTION, elevation=_sloping_bump),
                         rivers=StreamPower(K=2.0), hillslope=HillslopeDiffusion(1.0e-2))) as surface:
        x = surface.node_coordinates()[:, 0]
        v_h = np.column_stack((0.05 + 0.0 * x, 0.02 * x))
        uplift = 0.05 * np.exp(-((x - 1.0) ** 2) / 0.1)
        for _ in range(intervals):
            surface.move(v_h, uplift, 0.2)
            surface.erode(0.2)
        return surface.gather()


def _run_on(ranks, case, out):
    root = Path(__file__).resolve().parents[1]
    launcher = [] if ranks == 1 else [str(Path(sys.executable).with_name("mpiexec")), "-n", str(ranks)]
    command = [sys.executable, str(root / "scripts/mpi_supervisor.py"), "--silence", "300", "--",
               *launcher, sys.executable, "-m", "mpi4py", str(Path(__file__).resolve()), case, str(out)]
    log = out.with_suffix(".log")
    with log.open("w") as fh:
        result = subprocess.run(command, cwd=out.parent, stdout=fh, stderr=subprocess.STDOUT, timeout=1800)
    assert result.returncode == 0, log.read_text()[-4000:]
    return np.load(out)


@pytest.mark.skipif(not Path(sys.executable).with_name("mpiexec").exists(),
                    reason="needs mpiexec beside the Python interpreter")
@pytest.mark.parametrize("case", _cases())
def test_rank_invariance(case, tmp_path):
    if uw.mpi.size != 1:
        pytest.skip("run in serial: it launches its own serial and parallel runs")
    serial, parallel = (_run_on(ranks, case, tmp_path / f"{case}_{ranks}.npz") for ranks in (1, 2))
    assert np.abs(serial["h"] - _sloping_bump(serial["c"])).max() > 1.0e-3
    assert np.array_equal(serial["c"], parallel["c"])
    difference = np.abs(serial["h"] - parallel["h"]).max()
    relief = np.ptp(serial["h"])
    uw.pprint(f"{case}: 1 and 2 ranks differ by {difference / relief:.2e} of the relief")
    assert difference <= RANK_TOLERANCE[case] * relief, \
        f"{case}: 1 and 2 ranks differ by {difference:.3e} ({difference / relief:.2e} of the relief)"


if __name__ == "__main__":
    coords, h = _coupled_intervals(sys.argv[1])
    if uw.mpi.rank == 0:
        np.savez(sys.argv[2], c=np.round(coords, 10), h=h)
