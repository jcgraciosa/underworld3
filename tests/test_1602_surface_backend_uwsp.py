r"""The uwsp backend of ``underworld3.coupling.surface``: Quagmire on a uw3 surface mesh.

* build: the surface mesh, the lumped areas, the initial elevation and the base
  level, in a box and on a sphere;
* pass-through: with no processes, ``move`` translates and uplifts the
  topography and ``erode`` returns :math:`\Delta h_{SP} = 0`;
* budget: in one short step, eroded, deposited and the volume change are those
  of the stream-power law recomputed on the surface before the step
  (``_surface_reference``); with pit filling the budget still explains the
  volume change;
* sub-steps: the same problem in years and in seconds takes the same sub-steps;
* steady state: uplift with hillslope diffusion and a fixed base level reaches
  the solution of :math:`\kappa \nabla^2 h = -U` on the rectangle, and creep
  carries off through the base level what is uplifted;
* rank invariance: the same coupled intervals on 1, 2 and 4 ranks give the
  same surface. This file is also the worker of that test:
  ``python -m mpi4py <this file> <case> <out.npz>``.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from _surface_reference import dome, gathered_surface, stream_power_rates

import underworld3 as uw
from underworld3.coupling.surface import BoxSurface, HillslopeDiffusion, SphereSurface, StreamPower
from underworld3.coupling.surface.backends import uwsp as backend

_ok, _reason = backend.available()
if not _ok:
    pytest.skip(_reason, allow_module_level=True)

pytestmark = [pytest.mark.level_2, pytest.mark.tier_c]

EXTENT = (0.0, 2.0, 0.0, 1.0)
BASE = 0.5


def _gmax(value):
    from mpi4py import MPI
    return uw.mpi.comm.allreduce(value, op=MPI.MAX)


def _local_max(values):
    values = np.asarray(values)
    return _gmax(float(values.max()) if values.size else 0.0)


def _bump(points, x0=0.6, y0=0.5, width=0.15, amplitude=0.1):
    return amplitude * np.exp(-((points[:, 0] - x0) ** 2 + (points[:, 1] - y0) ** 2) / width**2)


def _sloping_bump(points):
    # a sloping base: no two nodes tie in height, so the routing is unique
    return BASE + _bump(points) + 0.05 * points[:, 0] + 0.02 * points[:, 1]


def _rough(points):
    return BASE + 0.01 * np.sin(13.0 * points[:, 0]) * np.cos(11.0 * points[:, 1])


def _hill_in_metres(points):
    return (100.0 * np.exp(-((points[:, 0] - 6.0e3) ** 2 + (points[:, 1] - 5.0e3) ** 2) / 1.5e3**2)
            + 5.0e-3 * points[:, 0] + 2.0e-3 * points[:, 1])


def _sphere_bump(points):
    e = points / np.linalg.norm(points, axis=1)[:, None]
    # the far side is below sea level (0), so the land drains to the sea
    return 0.05 * np.exp(-((e[:, 0] - 1.0) ** 2 + e[:, 1] ** 2 + e[:, 2] ** 2) / 0.3**2) - 0.01


@pytest.mark.level_1
def test_available_does_not_import_uwsp():
    ok, reason = backend.available()
    assert ok and "uwsp" in reason


@pytest.mark.level_1
def test_build_box():
    surface = backend.build(BoxSurface(EXTENT, 0.05, elevation=_sloping_bump))
    assert surface.placement == "distributed" and surface.geometry == "box" and not surface.advects
    coords = surface.node_coordinates()
    # lumped P1 areas of a triangulated rectangle add up to its area exactly
    area = uw.mpi.comm.allreduce(float(surface.node_area().sum()))
    assert abs(area - 2.0) < 1.0e-12
    assert _local_max(np.abs(surface.elevation() - _sloping_bump(coords))) < 1.0e-14
    on_edge = (np.isclose(coords[:, 0], 0.0) | np.isclose(coords[:, 0], 2.0)
               | np.isclose(coords[:, 1], 0.0) | np.isclose(coords[:, 1], 1.0))
    assert uw.mpi.comm.allreduce(int(np.sum(surface.fixed_nodes() != on_edge))) == 0
    # the transfer layout carries the owned values (plus ghosts) and the cells around them
    tri_coords, cells = surface.triangulation()
    layout = surface.to_triangulation(surface.elevation())
    assert _local_max(np.abs(layout - _sloping_bump(tri_coords))) < 1.0e-14
    assert cells.shape[1] == 3 and cells.max() < tri_coords.shape[0]


@pytest.mark.level_1
def test_build_refuses_unsupported_combinations():
    with pytest.raises(ValueError, match="base level"):
        backend.build(BoxSurface(EXTENT, 0.1, base_level="none"), rivers=StreamPower(K=1.0))
    with pytest.raises(ValueError, match="base_level"):
        backend.build(BoxSurface(EXTENT, 0.1, base_level="left"))
    with pytest.raises(ValueError, match="receivers"):
        backend.build(BoxSurface(EXTENT, 0.1), rivers=StreamPower(K=1.0, receivers=0))
    with pytest.raises(TypeError, match="StreamPower"):
        backend.build(BoxSurface(EXTENT, 0.1), rivers=HillslopeDiffusion(kappa=1.0))
    with pytest.raises(ValueError, match="placement"):
        backend.build(BoxSurface(EXTENT, 0.1), placement="root")
    with pytest.raises(TypeError):
        backend.build(BoxSurface(EXTENT, 0.1), unknown_option=1)
    with pytest.raises(ValueError, match="fill_pits"):
        backend.build(BoxSurface(EXTENT, 0.1), fill_pits="lakes")


def test_pass_through_translates_and_uplifts():
    surface = backend.build(BoxSurface(EXTENT, 0.03, elevation=lambda p: BASE + _bump(p)))
    n = surface.elevation().size
    for _ in range(3):
        surface.move(np.tile([0.1, 0.0], (n, 1)), np.zeros(n), 1.0)
    coords = surface.node_coordinates()
    exact = BASE + _bump(coords, x0=0.9)
    # P1 semi-Lagrangian steps on a 0.03 mesh: < 5 % of the amplitude
    assert _local_max(np.abs(surface.elevation() - exact)) < 5.0e-3
    assert _local_max(surface.elevation() - BASE) > 0.09

    dh = surface.erode(1.0)
    assert _local_max(np.abs(dh)) == 0.0
    assert surface.last_budget["volume_change"] == 0.0

    # uplift alone: exactly U dt inside, nothing on the base level
    h0 = surface.elevation()
    surface.move(np.zeros((n, 2)), np.full(n, 0.02), 0.5)
    fixed = surface.fixed_nodes()
    change = surface.elevation() - h0
    assert _local_max(np.abs(change[~fixed] - 0.01)) < 1.0e-15
    assert _local_max(np.abs(change[fixed])) == 0.0


#: |budget / law - 1| after one short step, in which the rates change by O(dt); each test records its value
LAW_TOLERANCE = 1.0e-5


def _short_step_against_the_law(surface, K, G, dt):
    """Erode ``surface`` by one short step; return the budget and the law's ``(eroded, deposited)`` before it."""
    coords, h, area, fixed, cells = gathered_surface(surface)
    erosion, deposition = stream_power_rates(coords, h, area, fixed, cells, K, G=G)
    surface.erode(dt)
    return surface.last_budget, dt * float(np.sum(erosion * area)), dt * float(np.sum(deposition * area))


def test_stream_power_volumes_match_the_law_box():
    r"""One short step: eroded, deposited and the volume change are those of the law before the step.

    uwsp routes by steepest descent over lumped areas, as the reference, so they
    differ by the change of the rates within the step, :math:`O(\Delta t)`.
    Measured 2026-11-25 (dt = 1e-6): 1.6e-7 (eroded) and 1.9e-7 (deposited).
    """
    K, G, dt = 2.0, 0.5, 1.0e-6
    surface = backend.build(BoxSurface(EXTENT, 0.05, elevation=dome), rivers=StreamPower(K=K, G=G))
    budget, eroded, deposited = _short_step_against_the_law(surface, K, G, dt)
    uw.pprint(f"uwsp box: eroded {budget['eroded'] / eroded - 1.0:.2e}, "
              f"deposited {budget['deposited'] / deposited - 1.0:.2e} off the law")
    assert budget["substeps"] == 1 and budget["accounting"] == "gross"
    assert budget["filled"] == 0.0 and budget["hillslope_outflow"] == 0.0
    assert abs(budget["eroded"] / eroded - 1.0) < LAW_TOLERANCE
    assert abs(budget["deposited"] / deposited - 1.0) < LAW_TOLERANCE
    assert abs(budget["volume_change"] - (deposited - eroded)) < LAW_TOLERANCE * eroded
    assert abs(budget["residual"]) < 1.0e-10 * eroded


@pytest.mark.parametrize("fill_pits", ["routing", "surface"])
def test_erosion_budget_with_pits_box(fill_pits):
    """With pits, the budget explains the volume change: "routing" adds nothing, "surface" adds ``filled``."""
    surface = backend.build(BoxSurface(EXTENT, 0.05, elevation=_rough),
                            rivers=StreamPower(K=2.0, G=0.5), fill_pits=fill_pits)
    dh = surface.erode(0.05)
    budget = surface.last_budget
    assert budget["eroded"] > 0.0 and budget["deposited"] > 0.0 and budget["substeps"] >= 1
    assert _local_max(np.abs(dh[surface.fixed_nodes()])) == 0.0
    # "routing" conserves mass until a lake floor reaches its spill level (not in one 0.05 interval)
    assert (budget["filled"] > 0.0) == (fill_pits == "surface")
    moved = budget["eroded"] + budget["deposited"] + budget["filled"]
    assert abs(budget["residual"]) < 1.0e-12 * moved


def test_substeps_do_not_depend_on_the_unit_of_time(monkeypatch):
    """The same problem in years and in seconds takes the same sub-steps and makes the same change.

    Regression: uwsp's ``estimate_dt`` has an absolute rate floor (1e-6 m/yr), which in
    seconds set the sub-step: 1.3e6 sub-steps per 10 kyr instead of 20.
    """
    # a low cap fails at once instead of after 1e5 sub-steps
    monkeypatch.setattr(backend, "_MAX_SUBSTEPS", 100)
    runs = {}
    for unit, year in (("years", 1.0), ("seconds", 3.15576e7)):
        # E = K P^d Q^m S^n with m = 1/2: K / sqrt(year) and P / year give E / year
        surface = backend.build(BoxSurface((0.0, 2.0e4, 0.0, 1.0e4), 1.0e3, elevation=_hill_in_metres),
                                rivers=StreamPower(K=1.0e-4 / np.sqrt(year)), rain=1.0 / year,
                                fill_pits=False)
        dh = surface.erode(2.0e3 * year)
        runs[unit] = surface.last_budget["substeps"], dh
    (in_years, dh_years), (in_seconds, dh_seconds) = runs["years"], runs["seconds"]
    assert in_years > 1 and in_seconds == in_years, (in_years, in_seconds)
    # measured 2026-11-25: 5 sub-steps each, changes equal to 1.3e-15
    assert _local_max(np.abs(dh_seconds - dh_years)) <= 1.0e-12 * _local_max(np.abs(dh_years))


def _noisy_plateau(points):
    """Base level 0 on the edges, noise in [0, 1e-3) inside (a function of position, the same on any partition)."""
    on_edge = (np.isclose(points[:, 0], 0.0) | np.isclose(points[:, 0], 2.0)
               | np.isclose(points[:, 1], 0.0) | np.isclose(points[:, 1], 1.0))
    noise = np.abs(np.sin(12.9898 * points[:, 0] + 78.233 * points[:, 1]) * 43758.5453) % 1.0
    return np.where(on_edge, 0.0, 1.0e-3 * noise)


def test_routing_fill_never_digs_below_base_level():
    """Detachment-limited incision stops at a node's receiver, so nothing goes below the base level (0).

    Regression: the sub-step was sized on the unfilled surface and taken on the filled
    one, six times too long, and dug the nodes beside the edges 0.14 below base level.
    """
    surface = backend.build(BoxSurface(EXTENT, 0.05, elevation=_noisy_plateau),
                            rivers=StreamPower(K=1.0, m=0.5, n=1.0), fill_pits="routing")
    n = surface.elevation().size
    for _ in range(2):
        surface.move(np.zeros((n, 2)), np.full(n, 1.0), 0.5)
        surface.erode(0.5)
        assert _local_max(-surface.elevation()) <= 0.0


def _diffusion_conserves_volume(surface):
    """With no base level, hillslope diffusion only moves material: :math:`\\int h\\, dA` is unchanged."""
    assert uw.mpi.comm.allreduce(int(surface.fixed_nodes().sum())) == 0
    volume = surface.total_volume()
    dh = surface.erode(1.0)
    moved = uw.mpi.comm.allreduce(float(np.sum(np.abs(dh) * surface.node_area())))
    assert moved > 1.0e-4 * volume
    # natural boundary condition: the stiffness rows sum to zero, so 1^T M dh = 0 up to the solver tolerance
    assert abs(surface.last_budget["volume_change"]) < 1.0e-10 * moved


def test_diffusion_conserves_volume_box():
    surface = backend.build(BoxSurface(EXTENT, 0.05, elevation=lambda p: BASE + _bump(p), base_level="none"),
                            hillslope=HillslopeDiffusion(0.01))
    _diffusion_conserves_volume(surface)


def _poisson_rectangle(x, y, a, b, f, terms=41):
    """u with -lap(u) = f on [0, a] x [0, b], u = 0 on the boundary (double sine series)."""
    u = np.zeros_like(x)
    for n in range(1, terms, 2):
        for m in range(1, terms, 2):
            u += (16.0 * f / (np.pi**4 * n * m * ((n / a) ** 2 + (m / b) ** 2))
                  * np.sin(n * np.pi * x / a) * np.sin(m * np.pi * y / b))
    return u


def test_uplift_diffusion_steady_state():
    U, kappa = 0.01, 0.01
    surface = backend.build(BoxSurface(EXTENT, 0.08, elevation=BASE), hillslope=HillslopeDiffusion(kappa))
    n = surface.elevation().size
    for _ in range(80):                       # t = 80, about 10 decay times
        surface.move(np.zeros((n, 2)), np.full(n, U), 1.0)
        surface.erode(1.0)
    coords, h = surface.gather()
    exact = BASE + _poisson_rectangle(coords[:, 0], coords[:, 1], 2.0, 1.0, U / kappa)
    relief = exact.max() - BASE
    # Lie splitting of uplift and diffusion at dt / tau ~ 0.1
    assert np.abs(h - exact).max() < 0.05 * relief
    assert abs((h.max() - BASE) / relief - 1.0) < 0.05
    # creep carries off through the base level what move() uplifted, to within the decay left after
    # 10 decay times (measured 2026-11-25: 6.3e-5 short)
    budget = surface.last_budget
    uplifted = U * 1.0 * uw.mpi.comm.allreduce(float(surface.node_area()[~surface.fixed_nodes()].sum()))
    assert abs(budget["hillslope_outflow"] / uplifted - 1.0) < 2.0e-4
    assert abs(budget["residual"]) < 1.0e-10 * uplifted


def _run_case(name, intervals=3):
    """A few coupled intervals (move, then erode); returns the gathered ``(coords, h)``."""
    if name == "box":
        surface = backend.build(BoxSurface(EXTENT, 0.05, elevation=_sloping_bump),
                                rivers=StreamPower(K=2.0, G=0.5), hillslope=HillslopeDiffusion(1.0e-3),
                                fill_pits="routing")
        coords = surface.node_coordinates()
        v_h = np.column_stack((0.05 + 0.0 * coords[:, 0], 0.02 * coords[:, 0]))
        uplift = 0.05 * np.exp(-((coords[:, 0] - 1.0) ** 2) / 0.1)
        dt = 0.2
    elif name == "sphere":
        surface = backend.build(SphereSurface(1.0, 0.15, elevation=_sphere_bump, sea_level=0.0),
                                rivers=StreamPower(K=0.5, G=0.5), fill_pits="routing")
        coords = surface.node_coordinates()
        v_h = np.cross([0.0, 0.0, 0.3], coords)
        uplift = np.zeros(coords.shape[0])
        dt = 0.1
    else:
        raise ValueError(name)
    for _ in range(intervals):
        surface.move(v_h, uplift, dt)
        surface.erode(dt)
    return surface.gather()


def _run_parallel(case, ranks, out):
    root = Path(__file__).resolve().parents[1]
    launcher = [] if ranks == 1 else [str(Path(sys.executable).with_name("mpiexec")), "-n", str(ranks)]
    command = [sys.executable, str(root / "scripts/mpi_supervisor.py"), "--silence", "300", "--",
               *launcher, sys.executable, "-m", "mpi4py", str(Path(__file__).resolve()), case, str(out)]
    log = out.with_suffix(".log")
    with log.open("w") as fh:
        result = subprocess.run(command, cwd=out.parent, stdout=fh, stderr=subprocess.STDOUT, timeout=1200)
    assert result.returncode == 0, log.read_text()[-4000:]
    return np.load(out)


@pytest.mark.skipif(not Path(sys.executable).with_name("mpiexec").exists(),
                    reason="needs mpiexec beside the Python interpreter")
@pytest.mark.parametrize("case,tolerance", [("box", 1.0e-10), ("sphere", 1.0e-12)])
def test_rank_invariance(case, tolerance, tmp_path):
    if uw.mpi.size != 1:
        pytest.skip("Run in serial; it launches its own serial and parallel runs.")
    results = {ranks: _run_parallel(case, ranks, tmp_path / f"{case}_{ranks}.npz") for ranks in (1, 2, 4)}
    serial = results[1]
    initial = (_sloping_bump if case == "box" else _sphere_bump)(serial["c"])
    assert np.abs(serial["h"] - initial).max() > 1.0e-3
    for ranks in (2, 4):
        assert np.array_equal(serial["c"], results[ranks]["c"])
        assert np.abs(serial["h"] - results[ranks]["h"]).max() < tolerance


@pytest.mark.level_1
def test_build_sphere():
    radius = 1.0
    surface = backend.build(SphereSurface(radius, 0.15, elevation=_sphere_bump, sea_level=0.0))
    assert surface.geometry == "sphere" and surface.radius == radius and not surface.fixed_boundary
    coords = surface.node_coordinates()
    assert _local_max(np.abs(np.linalg.norm(coords, axis=1) - radius)) < 1.0e-12
    positions = surface.node_positions()
    assert _local_max(np.abs(np.linalg.norm(positions, axis=1) - radius - surface.elevation())) < 1.0e-12
    assert _local_max(np.abs(surface.elevation() - _sphere_bump(coords))) < 1.0e-14
    # the inscribed polyhedron: its area falls short of the sphere's by O(cell^2)
    area = uw.mpi.comm.allreduce(float(surface.node_area().sum()))
    assert 0.99 < area / (4.0 * np.pi * radius**2) < 1.0
    # the sea is the base level
    sea = surface.elevation() <= 0.0
    assert uw.mpi.comm.allreduce(int(np.sum(surface.fixed_nodes() != sea))) == 0
    assert uw.mpi.comm.allreduce(int(sea.sum())) > 0


def test_stream_power_volumes_match_the_law_sphere():
    """As on the box: the land erodes by the law, and the sea is the base level.

    Measured 2026-11-25 (dt = 1e-5): 1.1e-6 (eroded) and 7.5e-7 (deposited).
    """
    K, G, dt = 0.5, 0.5, 1.0e-5
    surface = backend.build(SphereSurface(1.0, 0.15, elevation=_sphere_bump, sea_level=0.0),
                            rivers=StreamPower(K=K, G=G), fill_pits=False)
    budget, eroded, deposited = _short_step_against_the_law(surface, K, G, dt)
    uw.pprint(f"uwsp sphere: eroded {budget['eroded'] / eroded - 1.0:.2e}, "
              f"deposited {budget['deposited'] / deposited - 1.0:.2e} off the law")
    assert budget["substeps"] == 1
    assert abs(budget["eroded"] / eroded - 1.0) < LAW_TOLERANCE
    assert abs(budget["deposited"] / deposited - 1.0) < LAW_TOLERANCE
    assert abs(budget["volume_change"] - (deposited - eroded)) < LAW_TOLERANCE * eroded
    assert abs(budget["residual"]) < 1.0e-10 * eroded


def test_diffusion_conserves_volume_sphere():
    surface = backend.build(SphereSurface(1.0, 0.15, elevation=lambda p: 1.0 + _sphere_bump(p), sea_level=None),
                            hillslope=HillslopeDiffusion(0.01))
    _diffusion_conserves_volume(surface)


if __name__ == "__main__":
    coords, h = _run_case(sys.argv[1])
    if uw.mpi.rank == 0:
        np.savez(sys.argv[2], c=np.round(coords, 10), h=h)
