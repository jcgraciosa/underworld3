r"""The landlab backend of ``underworld3.coupling.surface``: Landlab on rank 0.

Engine level (NumPy, no MPI); the references (``_surface_reference``) route by
D8 steepest descent and accumulate the discharge over Landlab's cell areas:

* raster: the lumped P1 area of a core node is the cell area :math:`\Delta x\,\Delta y`
  and the areas tile the box; the engine's elevation is Landlab's own array;
* slope–area: under uniform uplift :math:`U` the detachment-limited steady
  state has :math:`S = (U / K P^{d})^{1/n}\, Q^{-m/n}` at every core node,
  for :math:`n = 1, 2` and a variable rain with :math:`d = 1`; what is eroded
  is what was uplifted;
* hillslope: a sine mode of the box, an eigenvector of the five-point
  Laplacian with the perimeter fixed, keeps its shape and decays at its
  discrete eigenvalue;
* budget: in one short step the eroded (and deposited) volumes and the volume
  change are those of the stream-power law, with the deposition of Yuan et
  al. (2019), on the surface before the step.

Backend level: refusals, the budget through ``erode``, and the bridge. The
conformance suite (test_1306) runs the same backend on 1 and 2 ranks.
"""

import numpy as np
import pytest
from _surface_reference import (accumulated_discharge, dome, raster_d8_edges, steepest_descent,
                                stream_power_rates)

import underworld3 as uw
from underworld3.coupling.surface import BoxSurface, HillslopeDiffusion, SphereSurface, StreamPower
from underworld3.coupling.surface.backends import landlab as backend
from underworld3.coupling.surface.engines.geometry import raster_cells, raster_nodes

_ok, _reason = backend.available()
if not _ok:
    pytest.skip(_reason, allow_module_level=True)

from underworld3.coupling.surface.engines.landlab import LandlabEngine  # noqa: E402

pytestmark = [pytest.mark.level_2, pytest.mark.tier_c]

EXTENT = (0.0, 2.0, 0.0, 1.0)
RESOLUTION = 0.05

#: |budget / law - 1| after one short step, in which the rates change by O(dt); each test records its value
LAW_TOLERANCE = 1.0e-5

#: Landlab 2.11 sums the discharge into a C ``float`` (``_accumulate_bw`` in flow_accum/cfuncs.pyx), so
#: ``surface_water__discharge`` is off by up to 1.6e-7 (measured 2026-11-27 on a 21 x 21 raster)
DISCHARGE_PRECISION = 1.0e-6


def _engine(function, extent=EXTENT, resolution=RESOLUTION, **options):
    points, _ = raster_nodes(extent, resolution)
    return LandlabEngine(extent, resolution, function(points), **options)


def _noise(points, extent=EXTENT, amplitude=1.0e-3, seed=1):
    """``amplitude`` times seeded noise inside, 0 on the perimeter."""
    x0, x1, y0, y1 = extent
    edge = (np.isclose(points[:, 0], x0) | np.isclose(points[:, 0], x1)
            | np.isclose(points[:, 1], y0) | np.isclose(points[:, 1], y1))
    return np.where(edge, 0.0, amplitude * np.random.default_rng(seed).uniform(size=points.shape[0]))


def _reference(engine, h, K, m=0.5, n=1.0, G=0.0, rain=1.0, d=0.0):
    """``erosion, deposition, receiver, slope, discharge`` of the law, routed by D8 over Landlab's areas."""
    edges = raster_d8_edges(engine.points, engine.grid.dx, engine.grid.dy)
    receiver, slope = steepest_descent(engine.points, h, engine.cells, edges)
    discharge = accumulated_discharge(h, receiver, engine.node_area, engine.fixed, rain)
    erosion, deposition = stream_power_rates(engine.points, h, engine.node_area, engine.fixed, engine.cells, K, m, n,
                                             G=G, rain=rain, d=d, edges=edges)
    return erosion, deposition, receiver, slope, discharge


def _uplift_to_steady_state(engine, uplift, dt, settled=1.0e-12, max_steps=4000):
    """Uplift the free nodes by ``uplift * dt`` and run, until the surface stops changing; returns the last budget."""
    free = ~engine.fixed
    for _ in range(max_steps):
        h0 = engine.elevation
        engine.set_elevation(np.where(free, h0 + uplift * dt, h0))
        budget = engine.run(dt)
        if np.abs(engine.elevation - h0).max() <= settled * np.ptp(engine.elevation):
            return budget
    raise AssertionError(f"no steady state in {max_steps} steps")


@pytest.mark.level_1
def test_raster_areas_and_shared_elevation():
    engine = _engine(dome)
    dx, dy = engine.grid.dx, engine.grid.dy
    core = engine.grid.core_nodes
    np.testing.assert_allclose(engine.node_area[core], dx * dy, rtol=1.0e-12)
    np.testing.assert_allclose(engine.grid.cell_area_at_node[core], dx * dy, rtol=1.0e-12)
    assert abs(engine.node_area.sum() / 2.0 - 1.0) < 1.0e-12
    assert np.array_equal(engine.fixed, ~np.isin(np.arange(engine.points.shape[0]), core))
    # the triangulation covers each cell once, with positive orientation
    p = engine.points[raster_cells(engine.grid.shape)]
    signed = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])
    assert np.all(signed > 0.0) and abs(0.5 * signed.sum() / 2.0 - 1.0) < 1.0e-12
    engine.set_elevation(np.full(engine.points.shape[0], 3.0))
    assert np.all(engine.grid.at_node["topographic__elevation"] == 3.0)


@pytest.mark.parametrize("n,d,tolerance", [
    (1.0, 0.0, DISCHARGE_PRECISION),
    (2.0, 0.0, DISCHARGE_PRECISION),
    (1.0, 1.0, DISCHARGE_PRECISION),
], ids=["n1", "n2", "n1_rain_d1"])
def test_detachment_limited_steady_state_slope_area(n, d, tolerance):
    """At the fixed point of the implicit step the slope-area relation holds with Landlab's discharge.

    The tolerance is that discharge's precision. Measured 2026-11-27, max |S/S_exact - 1|:
    n1 5.8e-8, n2 8.8e-8, n1_rain_d1 8.1e-8; eroded / uplifted - 1 at most 1.8e-9.
    """
    K, m, uplift, extent = 1.0, 0.5, 1.0, (0.0, 1.0, 0.0, 1.0)
    points, _ = raster_nodes(extent, RESOLUTION)
    rain = 1.0 + points[:, 0] if d else np.ones(points.shape[0])
    engine = LandlabEngine(extent, RESOLUTION, _noise(points, extent), rivers=StreamPower(K=K, m=m, n=n, d=d),
                           rain=rain)
    dt = 0.5 * uplift ** (1.0 / n - 1.0)
    # n = 2: Landlab's single-precision powf leaves the surface flickering at 1.5e-8 of its relief
    budget = _uplift_to_steady_state(engine, uplift, dt, settled=1.0e-12 if n == 1.0 else 1.0e-7)
    free = ~engine.fixed
    uplifted = uplift * dt * engine.node_area[free].sum()
    # at the fixed point all that is uplifted is eroded
    assert abs(budget["eroded"] / uplifted - 1.0) < 1.0e-8, budget["eroded"] / uplifted - 1.0

    h = engine.elevation
    _, _, receiver, slope, discharge = _reference(engine, h, K, m, n, rain=rain, d=d)
    # receivers may differ where two neighbours tie (beside a corner), the steepest slope may not
    landlab_receiver = engine.grid.at_node["flow__receiver_node"]
    distance = np.linalg.norm(engine.points[free] - engine.points[landlab_receiver[free]], axis=1)
    landlab_slope = (h[free] - h[landlab_receiver[free]]) / distance
    np.testing.assert_allclose(landlab_slope, slope[free], rtol=1.0e-12)
    assert np.all(slope[free] > 0.0), "a core node is in a pit at steady state"
    # Landlab accumulates the discharge in single precision (DISCHARGE_PRECISION)
    np.testing.assert_allclose(engine.grid.at_node["surface_water__discharge"][free], discharge[free],
                               rtol=DISCHARGE_PRECISION)
    assert discharge[free].max() / discharge[free].min() > 30.0
    expected = (uplift / (K * rain[free] ** d)) ** (1.0 / n) * discharge[free] ** (-m / n)
    error = np.abs(slope[free] / expected - 1.0).max()
    assert error < tolerance, error


@pytest.mark.parametrize("G,max_substep,substeps", [(0.0, None, 1), (0.0, 2.5e-7, 4), (1.0, None, 1)],
                         ids=["one_step", "four_substeps", "deposition"])
def test_engine_budget_is_the_stream_power_law(G, max_substep, substeps):
    r"""One short step: the budget is :math:`\Delta t \int (E - D)\, dA` before the step, split by sign per node.

    ``FastscapeEroder`` is implicit, so it differs by :math:`O(\Delta t)`;
    ``ErosionDeposition`` takes one explicit step, off by Landlab's discharge
    precision. Measured 2026-11-27 (dt = 1e-6), eroded / law - 1: -5.7e-7 in one
    step, -3.6e-7 in four; with deposition -9.7e-9, and deposited / law - 1 2.0e-7.
    """
    K, dt = 2.0, 1.0e-6
    engine = _engine(dome, rivers=StreamPower(K=K, G=G), max_substep=max_substep)
    erosion, deposition, *_ = _reference(engine, engine.elevation, K, G=G)
    net = (deposition - erosion) * dt * engine.node_area
    eroded, deposited = -float(np.sum(np.minimum(net, 0.0))), float(np.sum(np.maximum(net, 0.0)))
    before = float(np.sum(engine.elevation * engine.node_area))
    budget = engine.run(dt)
    change = float(np.sum(engine.elevation * engine.node_area)) - before
    assert budget["substeps"] == substeps
    assert budget["accounting"] == ("net" if G else "gross")
    assert budget["filled"] == budget["hillslope_outflow"] == 0.0
    assert abs(budget["eroded"] / eroded - 1.0) < LAW_TOLERANCE, budget["eroded"] / eroded - 1.0
    assert abs(change / (deposited - eroded) - 1.0) < LAW_TOLERANCE
    if G:
        # the reference deposits 0.39 of what it erodes, mostly where it erodes more
        assert np.sum(deposition * engine.node_area) > 0.2 * np.sum(erosion * engine.node_area)
        assert abs(budget["deposited"] / deposited - 1.0) < LAW_TOLERANCE, budget["deposited"] / deposited - 1.0
    else:
        assert budget["deposited"] == 0.0


def test_deposition_over_a_long_step_keeps_every_slope():
    """The adaptive solver sub-steps a step far beyond the explicit limit; no core node ends below its receiver."""
    engine = _engine(dome, rivers=StreamPower(K=2.0, G=1.0))
    budget = engine.run(5.0)
    h = engine.elevation
    receiver = engine.grid.at_node["flow__receiver_node"]
    core = engine.grid.core_nodes
    assert np.all(h[core] >= h[receiver[core]])
    assert budget["eroded"] > 0.0


@pytest.mark.level_1
def test_engine_refusals():
    with pytest.raises(ValueError, match="receivers"):
        _engine(dome, rivers=StreamPower(K=1.0, receivers=2))
    with pytest.raises(ValueError, match="rain"):
        _engine(dome, rivers=StreamPower(K=1.0), rain=-1.0)
    with pytest.raises(ValueError, match="max_substep"):
        _engine(dome, max_substep=0.0)


def test_hillslope_sine_mode_decays_at_its_discrete_eigenvalue():
    r"""A sine mode of the raster keeps its shape and decays at its discrete eigenvalue.

    With the perimeter fixed, :math:`h_0 = \sin(\pi x / L) \sin(\pi y / W)` is an eigenvector of the
    five-point Laplacian, eigenvalue
    :math:`\lambda = \tfrac{4}{\Delta x^2}\sin^2\tfrac{\pi \Delta x}{2L} + \tfrac{4}{\Delta y^2}\sin^2\tfrac{\pi \Delta y}{2W}`.
    Each explicit sub-step multiplies it by :math:`1 - \kappa\lambda\delta`, so it keeps its shape to
    round-off and decays as :math:`e^{-\kappa\lambda t}` to forward-Euler accuracy.
    Measured 2026-11-27: shape 6.3e-16, decay exponent 3.8e-2 off.
    """
    kappa, length, width, resolution = 1.0, 1.0, 0.5, 0.1
    engine = _engine(lambda p: np.sin(np.pi * p[:, 0] / length) * np.sin(np.pi * p[:, 1] / width),
                     extent=(0.0, length, 0.0, width), resolution=resolution, hillslope=HillslopeDiffusion(kappa))
    dx, dy = engine.grid.dx, engine.grid.dy
    eigenvalue = (4.0 / dx**2 * np.sin(0.5 * np.pi * dx / length) ** 2
                  + 4.0 / dy**2 * np.sin(0.5 * np.pi * dy / width) ** 2)
    t = 1.0 / (kappa * eigenvalue)
    h0 = engine.elevation
    budget = engine.run(t)
    core = engine.grid.core_nodes
    ratio = engine.elevation[core] / h0[core]
    assert np.ptp(ratio) < 1.0e-12 * ratio.mean(), np.ptp(ratio)
    assert abs(np.log(ratio.mean()) / (-kappa * eigenvalue * t) - 1.0) < 0.1
    assert abs(budget["hillslope_outflow"] + float(np.sum((engine.elevation - h0) * engine.node_area))) < 1.0e-15


@pytest.mark.level_1
def test_available_does_not_import_landlab():
    ok, reason = backend.available()
    assert ok and "landlab" in reason


@pytest.mark.level_1
def test_build_refuses_unsupported_combinations():
    box = BoxSurface(EXTENT, 0.1)
    with pytest.raises(NotImplementedError, match="planar"):
        backend.build(SphereSurface(1.0, 0.1))
    with pytest.raises(ValueError, match="base_level"):
        backend.build(BoxSurface(EXTENT, 0.1, base_level="none"))
    with pytest.raises(ValueError, match="receivers"):
        backend.build(box, rivers=StreamPower(K=1.0, receivers=2))
    with pytest.raises(ValueError, match="non-negative"):
        backend.build(box, rivers=StreamPower(K=-1.0))
    with pytest.raises(TypeError):
        backend.build(box, rivers={"K": 1.0})


def test_erode_budget_through_the_surface_model():
    """As at the engine level, through ``erode``, with the law computed on an engine of the same surface."""
    K, dt = 2.0, 1.0e-6
    surface = backend.build(BoxSurface(EXTENT, RESOLUTION, elevation=dome), rivers=StreamPower(K=K))
    reference = _engine(dome, rivers=StreamPower(K=K))
    erosion, *_ = _reference(reference, reference.elevation, K)
    law = dt * float(np.sum(erosion * reference.node_area))
    surface.erode(dt)
    budget = surface.last_budget
    assert budget["accounting"] == "gross"
    assert abs(budget["eroded"] / law - 1.0) < LAW_TOLERANCE
    assert abs(-budget["volume_change"] / law - 1.0) < LAW_TOLERANCE
    assert abs(budget["residual"]) < 1.0e-10 * law


def _coupled_intervals(placement, intervals=3):
    surface = backend.build(BoxSurface(EXTENT, RESOLUTION, elevation=dome), rivers=StreamPower(K=2.0, G=0.5),
                            hillslope=HillslopeDiffusion(1.0e-2), rain=lambda p: 1.0 + 0.5 * p[:, 0],
                            placement=placement)
    coords = surface.node_coordinates()
    v_h = np.column_stack((0.05 + 0.0 * coords[:, 0], 0.02 * coords[:, 0]))
    uplift = 0.05 * np.exp(-((coords[:, 0] - 1.0) ** 2) / 0.1)
    budgets = []
    for _ in range(intervals):
        surface.move(v_h, uplift, 0.2)
        surface.erode(0.2)
        budget = surface.last_budget
        budgets.append([budget["volume_change"], budget["eroded"], budget["deposited"], budget["hillslope_outflow"]])
    coords, h = surface.gather()
    surface.close()
    return coords, h, np.asarray(budgets)


def test_remote_placement_matches_root():
    if uw.mpi.size != 1:
        pytest.skip("run in serial")
    root, remote = _coupled_intervals("root"), _coupled_intervals("remote")
    assert np.array_equal(root[0], remote[0])
    assert np.abs(root[1] - remote[1]).max() < 1.0e-12
    np.testing.assert_allclose(remote[2], root[2], rtol=1.0e-12, atol=1.0e-15)
