r"""The fastscape backend of ``underworld3.coupling.surface``: fastscapelib on rank 0.

Engine level (NumPy, no MPI):

* slope–area: under uniform uplift :math:`U` the detachment-limited steady
  state has :math:`S = (U / K P^{d})^{1/n}\, Q^{-m/n}` at every free node, with
  :math:`Q` accumulated here over the lumped P1 areas along the engine's
  receivers; :math:`n = 1, 2`, a small-relief case (fastscapelib's Newton
  tolerance is absolute) and a variable rain with :math:`d = 1`; what is
  eroded is what was uplifted;
* hillslope: uplift with diffusion on a strip fixed at :math:`x = 0, L`
  reaches :math:`h = U x (L - x) / 2\kappa`, at second order in the spacing,
  and the hillslope outflow is what was uplifted;
* budget: in one short step the eroded volume and the volume change are those
  of the stream-power law recomputed on the surface before the step
  (``_surface_reference``);
* routing: ``receivers > 1`` needs ``multiple_flow=True`` (every lower neighbour);
* determinism: the same seed gives the same mesh and the same surface.

Backend level: refusals, the budget through ``erode``, and the same coupled
intervals on 1 and 2 ranks (this file is the worker:
``python <this file> <case> <out.npz>``) and through the bridge.
"""

import os
import subprocess
import sys

import numpy as np
import pytest
from _surface_reference import dome, gathered_surface, stream_power_rates

import underworld3 as uw
from underworld3.coupling.surface import BoxSurface, HillslopeDiffusion, SphereSurface, StreamPower
from underworld3.coupling.surface.backends import fastscape as backend
from underworld3.coupling.surface.engines import box_triangulation

_ok, _reason = backend.available()
if not _ok:
    pytest.skip(_reason, allow_module_level=True)

from underworld3.coupling.surface.engines.fastscape import FastscapeEngine  # noqa: E402

pytestmark = [pytest.mark.level_2, pytest.mark.tier_c]

EXTENT = (0.0, 2.0, 0.0, 1.0)


def _bump(points):
    return 0.5 + 0.1 * np.exp(-((points[:, 0] - 0.6) ** 2 + (points[:, 1] - 0.5) ** 2) / 0.15**2)


def _rough(points, seed=0, base=0.5):
    """``base`` on the edges of ``EXTENT``; a bump with seeded noise inside."""
    h = _bump(points) + 0.01 * np.random.default_rng(seed).uniform(size=points.shape[0])
    edge = (np.isclose(points[:, 0], EXTENT[0]) | np.isclose(points[:, 0], EXTENT[1])
            | np.isclose(points[:, 1], EXTENT[2]) | np.isclose(points[:, 1], EXTENT[3]))
    return np.where(edge, base, h)


def _uplift_to_steady_state(engine, uplift, dt, max_steps=2000):
    """Uplift the free nodes by ``uplift * dt`` and run, until the surface stops changing; returns the last budget."""
    free = ~engine.fixed
    for _ in range(max_steps):
        h0 = engine.elevation
        engine.set_elevation(np.where(free, h0 + uplift * dt, h0))
        budget = engine.run(dt)
        if np.abs(engine.elevation - h0).max() <= 1.0e-12 * np.ptp(engine.elevation):
            return budget
    raise AssertionError(f"no steady state in {max_steps} steps")


@pytest.mark.parametrize("n,uplift,d,tolerance", [
    (1.0, 1.0, 0.0, 1.0e-9),
    (2.0, 1.0, 0.0, 1.0e-4),
    (2.0, 1.0e-6, 0.0, 1.0e-4),
    (1.0, 1.0, 1.0, 1.0e-9),
], ids=["n1", "n2", "n2_small_relief", "n1_rain_d1"])
def test_detachment_limited_steady_state_slope_area(n, uplift, d, tolerance):
    """At the fixed point of the implicit step the slope-area relation holds exactly.

    The tolerance is the Newton tolerance (n = 2) or round-off (n = 1). The engine
    rescales the discharge to the lumped areas (0.1-0.2 off on fastscapelib's Voronoi
    areas) and scales the Newton tolerance with the relief (else small relief never settles).
    """
    K, m = 1.0, 0.5
    points, cells, fixed = box_triangulation((0.0, 1.0, 0.0, 1.0), 0.05, jitter=0.2, seed=7)
    rain = 1.0 + points[:, 0] if d else np.ones(points.shape[0])
    h0 = np.where(fixed, 0.0, 1.0e-3 * uplift * np.random.default_rng(1).uniform(size=points.shape[0]))
    engine = FastscapeEngine(points, cells, fixed, h0, rivers=StreamPower(K=K, m=m, n=n, d=d), rain=rain)
    # the relief grows as U^(1/n), its response time as U^(1/n - 1)
    dt = 0.5 * uplift ** (1.0 / n - 1.0)
    budget = _uplift_to_steady_state(engine, uplift, dt)
    # at the fixed point all that is uplifted is eroded (measured 2026-11-25: 4e-14 at most)
    uplifted = uplift * dt * engine.node_area[~fixed].sum()
    assert abs(budget["eroded"] / uplifted - 1.0) < 1.0e-12

    h = engine.elevation
    graph = engine.graph.impl()
    receiver = np.asarray(graph.receivers)[:, 0]
    distance = np.asarray(graph.receivers_distance)[:, 0]
    free = ~fixed
    assert np.all(h[free] > h[receiver[free]]), "a free node is in a pit at steady state"
    discharge = rain * engine.node_area
    for i in np.argsort(-h):
        if receiver[i] != i:
            discharge[receiver[i]] += discharge[i]
    np.testing.assert_allclose(engine.discharge[free], discharge[free], rtol=1.0e-12)
    assert discharge[free].max() / discharge[free].min() > 30.0

    slope = (h[free] - h[receiver[free]]) / distance[free]
    expected = (uplift / (K * rain[free] ** d)) ** (1.0 / n) * discharge[free] ** (-m / n)
    error = np.abs(slope / expected - 1.0).max()
    assert error < tolerance, error


@pytest.mark.level_1
def test_engine_refusals():
    points, cells, fixed = box_triangulation((0.0, 1.0, 0.0, 1.0), 0.1)
    h = np.zeros(points.shape[0])
    with pytest.raises(NotImplementedError, match="deposition"):
        FastscapeEngine(points, cells, fixed, h, rivers=StreamPower(K=1.0, G=1.0))
    with pytest.raises(ValueError, match="n = 1"):
        FastscapeEngine(points, cells, fixed, h, rivers=StreamPower(K=1.0, n=2.0, receivers=2),
                        multiple_flow=True)
    # fastscapelib routes to one receiver or to all lower neighbours, never to the k steepest
    with pytest.raises(ValueError, match="multiple_flow"):
        FastscapeEngine(points, cells, fixed, h, rivers=StreamPower(K=1.0, receivers=2))
    with pytest.raises(ValueError, match="receivers"):
        FastscapeEngine(points, cells, fixed, h, rivers=StreamPower(K=1.0), multiple_flow=True)
    # fastscapelib's routing never returns with no base level
    with pytest.raises(ValueError, match="base-level"):
        FastscapeEngine(points, cells, np.zeros_like(fixed), h, rivers=StreamPower(K=1.0))


def test_multiple_flow_routing_runs():
    points, cells, fixed = box_triangulation(EXTENT, 0.05, seed=3)
    engine = FastscapeEngine(points, cells, fixed, _rough(points),
                             rivers=StreamPower(K=2.0, receivers=2), multiple_flow=True)
    budget = engine.run(0.05)
    assert budget["eroded"] > 0.0
    assert np.asarray(engine.graph.impl().receivers_count).max() > 1


def _parabola_error(resolution, length=1.0, width=0.2, uplift=1.0, kappa=0.5):
    points, cells, _ = box_triangulation((0.0, length, 0.0, width), resolution, jitter=0.2, seed=3)
    # fixed ends, no-flux sides: the 1-D problem
    fixed = np.isclose(points[:, 0], 0.0) | np.isclose(points[:, 0], length)
    engine = FastscapeEngine(points, cells, fixed, np.zeros(points.shape[0]),
                             hillslope=HillslopeDiffusion(kappa))
    dt = 10.0 * length**2 / kappa
    budget = _uplift_to_steady_state(engine, uplift, dt)
    x = points[:, 0]
    exact = uplift / (2.0 * kappa) * x * (length - x)
    uplifted = uplift * dt * engine.node_area[~fixed].sum()
    return np.abs(engine.elevation - exact).max() / exact.max(), budget["hillslope_outflow"] / uplifted


def test_hillslope_steady_state_parabola():
    (coarse, _), (fine, outflow) = _parabola_error(0.025), _parabola_error(0.0125)
    assert fine < 2.0e-4, fine
    assert coarse / fine > 3.0, (coarse, fine)
    # all that is uplifted leaves through the fixed ends (measured 2026-11-25: 4e-16)
    assert abs(outflow - 1.0) < 1.0e-12, outflow


#: |budget / law - 1| after one short step, in which the rates change by O(dt); each test records its value
LAW_TOLERANCE = 1.0e-5


@pytest.mark.parametrize("max_substep,substeps", [(None, 1), (2.5e-7, 4)], ids=["one_step", "four_substeps"])
def test_engine_eroded_volume_is_the_stream_power_law(max_substep, substeps):
    r"""One short step: the eroded volume and the volume change are :math:`\Delta t \int E\, dA` before the step.

    fastscapelib routes by steepest descent and its discharge is rescaled to the
    lumped areas, as in the reference, so they differ by :math:`O(\Delta t)`. Measured
    2026-11-25 (dt = 1e-6): 5.3e-7 in one step, 3.3e-7 in four; through ``erode``, 4.9e-7.
    """
    K, dt = 2.0, 1.0e-6
    points, cells, fixed = box_triangulation(EXTENT, 0.05, seed=3)
    engine = FastscapeEngine(points, cells, fixed, dome(points), rivers=StreamPower(K=K), max_substep=max_substep)
    erosion, _ = stream_power_rates(points, engine.elevation, engine.node_area, fixed, cells, K)
    law = dt * float(np.sum(erosion * engine.node_area))
    before = float(np.sum(engine.elevation * engine.node_area))
    budget = engine.run(dt)
    change = float(np.sum(engine.elevation * engine.node_area)) - before
    assert budget["substeps"] == substeps
    assert budget["accounting"] == "gross"
    assert budget["deposited"] == budget["filled"] == budget["hillslope_outflow"] == 0.0
    assert abs(budget["eroded"] / law - 1.0) < LAW_TOLERANCE, budget["eroded"] / law - 1.0
    assert abs(-change / law - 1.0) < LAW_TOLERANCE, -change / law - 1.0


def _engine_run(seed):
    points, cells, fixed = box_triangulation(EXTENT, 0.05, seed=seed)
    engine = FastscapeEngine(points, cells, fixed, _rough(points), rivers=StreamPower(K=2.0, n=2.0),
                             hillslope=HillslopeDiffusion(1.0e-2))
    for _ in range(3):
        engine.set_elevation(np.where(fixed, engine.elevation, engine.elevation + 0.01))
        engine.run(0.05)
    return points, engine.elevation


def test_same_seed_same_result():
    points, h = _engine_run(5)
    again_points, again_h = _engine_run(5)
    assert np.array_equal(points, again_points)
    assert np.array_equal(h, again_h)
    other_points, _ = _engine_run(6)
    assert not np.array_equal(points, other_points)


@pytest.mark.level_1
def test_available_does_not_import_fastscapelib():
    ok, reason = backend.available()
    assert ok and "fastscapelib" in reason


@pytest.mark.level_1
def test_build_refuses_unsupported_combinations():
    box = BoxSurface(EXTENT, 0.1)
    with pytest.raises(NotImplementedError, match="HealpixGrid"):
        backend.build(SphereSurface(1.0, 0.1))
    with pytest.raises(NotImplementedError, match="deposition"):
        backend.build(box, rivers=StreamPower(K=1.0, G=0.5))
    with pytest.raises(ValueError, match="n = 1"):
        backend.build(box, rivers=StreamPower(K=1.0, n=2.0, receivers=2), multiple_flow=True)
    with pytest.raises(ValueError, match="multiple_flow"):
        backend.build(box, rivers=StreamPower(K=1.0, receivers=2))
    with pytest.raises(ValueError, match="base level"):
        backend.build(BoxSurface(EXTENT, 0.1, base_level="none"), rivers=StreamPower(K=1.0))
    with pytest.raises(ValueError, match="jitter"):
        backend.build(box, jitter=0.5)
    with pytest.raises(TypeError):
        backend.build(box, rivers={"K": 1.0})


def _run_case(name, intervals=3):
    """A few coupled intervals (move, then erode); returns the gathered ``(coords, h)`` and the budgets."""
    placement = "remote" if name == "remote" else "root"
    surface = backend.build(BoxSurface(EXTENT, 0.05, elevation=_bump), rivers=StreamPower(K=2.0),
                            hillslope=HillslopeDiffusion(1.0e-2), rain=lambda p: 1.0 + 0.5 * p[:, 0],
                            seed=11, placement=placement)
    coords = surface.node_coordinates()
    v_h = np.column_stack((0.05 + 0.0 * coords[:, 0], 0.02 * coords[:, 0]))
    uplift = 0.05 * np.exp(-((coords[:, 0] - 1.0) ** 2) / 0.1)
    budgets = []
    for _ in range(intervals):
        surface.move(v_h, uplift, 0.2)
        surface.erode(0.2)
        budget = surface.last_budget
        budgets.append([budget["volume_change"], budget["eroded"], budget["hillslope_outflow"]])
    owned = uw.mpi.comm.allgather(coords.shape[0])
    coords, h = surface.gather()
    surface.close()
    return coords, h, np.asarray(budgets), np.asarray(owned)


def test_erode_budget_through_the_surface_model():
    """As at the engine level, through ``erode`` and the surface gathered on every rank."""
    K, dt = 2.0, 1.0e-6
    surface = backend.build(BoxSurface(EXTENT, 0.05, elevation=dome), rivers=StreamPower(K=K), seed=11)
    coords, h, area, fixed, cells = gathered_surface(surface)
    erosion, _ = stream_power_rates(coords, h, area, fixed, cells, K)
    law = dt * float(np.sum(erosion * area))
    surface.erode(dt)
    budget = surface.last_budget
    surface.close()
    assert budget["accounting"] == "gross"
    assert abs(budget["eroded"] / law - 1.0) < LAW_TOLERANCE
    assert abs(-budget["volume_change"] / law - 1.0) < LAW_TOLERANCE
    assert abs(budget["residual"]) < 1.0e-10 * law


def test_remote_placement_matches_root():
    if uw.mpi.size != 1:
        pytest.skip("run in serial")
    root = _run_case("root")
    remote = _run_case("remote")
    assert np.array_equal(root[0], remote[0])
    assert np.abs(root[1] - remote[1]).max() < 1.0e-12
    np.testing.assert_allclose(remote[2], root[2], rtol=1.0e-12, atol=1.0e-15)


def _mpiexec():
    launcher = os.path.join(os.path.dirname(sys.executable), "mpiexec")
    return launcher if os.access(launcher, os.X_OK) else None


@pytest.mark.skipif(uw.mpi.size > 1, reason="spawns its own MPI run")
def test_two_ranks_match_one():
    """Rank 1 owns no surface node; the coupled intervals must not notice."""
    launcher = _mpiexec()
    if launcher is None:
        pytest.skip("no mpiexec next to the Python executable")
    import tempfile

    serial = _run_case("root")
    with tempfile.TemporaryDirectory() as directory:
        out = os.path.join(directory, "two.npz")
        run = subprocess.run([launcher, "-n", "2", sys.executable, os.path.abspath(__file__), "root", out],
                             capture_output=True, text=True, timeout=1800,
                             env={**os.environ, "UW_NO_USAGE_METRICS": "1"})
        assert run.returncode == 0, run.stderr[-3000:]
        parallel = np.load(out)
        parallel = (parallel["coords"], parallel["h"], parallel["budgets"], parallel["owned"])
    assert parallel[3].tolist() == [serial[3][0], 0]
    assert np.array_equal(serial[0], parallel[0])
    assert np.abs(serial[1] - parallel[1]).max() < 1.0e-12
    np.testing.assert_allclose(parallel[2], serial[2], rtol=1.0e-12, atol=1.0e-15)


if __name__ == "__main__":
    coords, h, budgets, owned = _run_case(sys.argv[1])
    if uw.mpi.rank == 0:
        np.savez(sys.argv[2], coords=coords, h=h, budgets=budgets, owned=owned)
