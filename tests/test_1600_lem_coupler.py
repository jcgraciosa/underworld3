"""The surface-process coupler, independent of any surface-process code.

The LEM is a NumPy engine defined here (no processes, uniform
lowering, or implicit P1 diffusion) run on rank 0 through ``RootLEM``, so
every rank but rank 0 owns no surface nodes. Baselines:

* pass-through: with no surface processes a bump carried by a uniform
  horizontal velocity is the translated bump (to P1 interpolation error) and
  :math:`\\Delta h_{SP} = 0`, whatever form the velocity is given in;
* interval mean: the uplift over an interval is :math:`\\sum U_k\\,\\delta t_k`;
* LEM steps: :math:`n` steps of uplift then exact decay are the recursion
  :math:`h \\leftarrow (h + U\\delta)\\,e^{-k\\delta}`, :math:`\\delta = \\Delta t / n`, which
  converges to the coupled solution at first order; the steps cover the interval exactly;
* net flux: the area-mean uplift is removed exactly and the volume is kept;
* budget: the reported volume change equals the engine's eroded volume, and
  is zero for conservative diffusion; under ALE the mesh volume is the volume
  under the surface;
* ALE geometry: the top of the box is on the surface, the bottom stays,
  uplift moves the top by :math:`U\\,\\delta t`, columns keep their order;
* sticky air: no rock above the surface and no air below it;
* level set: the mesh field is the surface height (or the signed distance);
* parallel invariance: the same coupled runs on 1 and 2 ranks agree;
* frames: the same runs with and without reference quantities agree in model units;
* sampling: the velocity is sampled inside the mesh, under an ALE top too;
* departure points: rotation, against the closed-form error of each order.
"""

import os
import subprocess
import sys

import numpy as np
import pytest
import sympy

import underworld3 as uw
from underworld3.coupling.lem import ALE, FreeSurface, LEM, LEMBox, LEMCoupler, LevelSet, RootLEM, StickyAir
from underworld3.coupling.lem.engines import LEMEngine, box_triangulation
from underworld3.coupling.lem.engines.geometry import fibonacci_sphere
from underworld3.utilities.unit_aware_array import UnitAwareArray

pytestmark = pytest.mark.level_2

EXTENT = (0.0, 2.0, 0.0, 1.0)
TOP = 0.5


def bump(points, x0=0.6, y0=0.5, width=0.15, amplitude=0.1):
    points = np.asarray(points)
    return TOP + amplitude * np.exp(-((points[:, 0] - x0) ** 2 + (points[:, 1] - y0) ** 2) / width**2)


def _gmax(value):
    from mpi4py import MPI
    return uw.mpi.comm.allreduce(value, op=MPI.MAX)


def _local_max(values):
    values = np.asarray(values)
    return _gmax(float(values.max()) if values.size else -np.inf)


def _in_model_units(values):
    """Coordinates as model (non-dimensional) numbers, from metres in a model with reference quantities."""
    if getattr(values, "units", None) is None:
        return np.asarray(values, dtype=float)
    magnitude = np.asarray(getattr(values, "magnitude", values), dtype=float)
    return np.asarray(uw.non_dimensionalise(UnitAwareArray(magnitude, units=str(values.units))), dtype=float)


class _Engine(LEMEngine):
    """Uniform lowering of the free nodes at ``lowering``, then backward-Euler P1 diffusion."""

    def __init__(self, points, cells, fixed, elevation, lowering=0.0, kappa=0.0):
        super().__init__(points, cells, fixed, elevation)
        self.lowering = lowering
        self.kappa = kappa
        if kappa:
            self.stiffness = _p1_stiffness(self.points, self.cells)

    def run(self, dt):
        from scipy import sparse
        from scipy.sparse.linalg import spsolve

        free = ~self.fixed
        self._h[free] -= self.lowering * dt
        eroded = self.lowering * dt * float(np.sum(self.node_area[free]))
        if self.kappa:
            system = (sparse.diags(self.node_area) + dt * self.kappa * self.stiffness).tolil()
            rhs = self.node_area * self._h
            for i in np.flatnonzero(self.fixed):
                system.rows[i], system.data[i] = [i], [1.0]
                rhs[i] = self._h[i]
            self._h = spsolve(system.tocsr(), rhs)
        return {"eroded": eroded, "deposited": 0.0}


def _p1_stiffness(points, cells):
    from scipy import sparse

    p = points[cells]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    grads = []
    for k in range(3):
        edge = p[:, (k + 2) % 3] - p[:, (k + 1) % 3]
        grads.append(np.column_stack((-edge[:, 1], edge[:, 0])) / (2.0 * area[:, None]))
    rows = np.concatenate([cells[:, i] for i in range(3) for j in range(3)])
    cols = np.concatenate([cells[:, j] for i in range(3) for j in range(3)])
    vals = np.concatenate([area * np.einsum("ij,ij->i", grads[i], grads[j])
                           for i in range(3) for j in range(3)])
    n = points.shape[0]
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))


def root_lem(resolution=0.05, elevation=bump, base_level=True, fixed_boundary=True, **engine):
    def build():
        points, cells, edge = box_triangulation(EXTENT, resolution)
        fixed = edge if base_level else np.zeros_like(edge)
        return _Engine(points, cells, fixed, elevation(points), **engine)

    return RootLEM(build, fixed_boundary=fixed_boundary)


def tectonic_box(res=(8, 4, 3), top=TOP):
    return uw.meshing.StructuredQuadBox(elementRes=res, minCoords=(0.0, 0.0, 0.0),
                                        maxCoords=(EXTENT[1], EXTENT[3], top))


def simplex_box(top=TOP, cell_size=0.25):
    # a deformed hexahedral mesh with a variable hangs in mesh.deform at np 2 (remap_var_set -> global_evaluate)
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0, 0.0), maxCoords=(EXTENT[1], EXTENT[3], top),
                                             cellSize=cell_size)


def sticky_air_box(res=(8, 4, 6), top=0.75, fill_param=2):
    mesh = tectonic_box(res, top)
    swarm = uw.swarm.Swarm(mesh)
    material = swarm.add_variable("material", 1, proxy_degree=1)
    swarm.populate(fill_param=fill_param)
    z = np.asarray(swarm.coords)[:, 2]
    material.array[:, 0, 0] = np.where(z <= TOP, 0.0, 1.0)
    return mesh, swarm, material


def uniform(v):
    v = np.asarray(v, dtype=float)
    return lambda points: np.tile(v, (np.asarray(points).shape[0], 1))


def cap(points):
    """A bump of height 0.05 on the unit sphere, centred on +x."""
    e = np.asarray(points) / np.linalg.norm(points, axis=1)[:, None]
    return 0.05 * np.exp(-((e[:, 0] - 1.0) ** 2 + e[:, 1] ** 2 + e[:, 2] ** 2) / 0.3**2)


class _SphereEngine(LEMEngine):
    """No processes, on the convex hull of a Fibonacci lattice of the unit sphere."""

    def __init__(self, n):
        points, cells = fibonacci_sphere(n)
        super().__init__(points, cells, np.zeros(n, dtype=bool), cap(points))

    def run(self, dt):
        return {"eroded": 0.0, "deposited": 0.0}


class _RootSphere(RootLEM):
    geometry = "sphere"
    radius = 1.0

    # RootLEM's empty layout off rank 0 is planar (n, 2); a sphere's is Cartesian (n, 3)
    def node_coordinates(self):
        return self.engine.points if self.engine else np.zeros((0, 3))

    def triangulation(self):
        return (self.engine.points, self.engine.cells) if self.engine else \
            (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))


def root_sphere(n=2000):
    return _RootSphere(lambda: _SphereEngine(n), fixed_boundary=False)


@pytest.mark.tier_c
def test_unknown_backend_lists_the_backends():
    with pytest.raises(ValueError, match="(?s)not-a-code.*quagmire3.*fastscape"):
        LEM.create("not-a-code", LEMBox(EXTENT, resolution=0.1))


@pytest.mark.tier_c
def test_free_surface_feedback_is_not_available():
    with pytest.raises(NotImplementedError, match="FreeSurface"):
        FreeSurface(None)


@pytest.mark.tier_c
@pytest.mark.parametrize("form", ["callable", "mesh_variable", "expression"])
def test_A_pass_through_translates_the_bump(form):
    mesh = tectonic_box((4, 2, 2), top=0.75)
    x, y, z = mesh.X
    if form == "callable":
        velocity = uniform((0.1, 0.0, 0.0))
    elif form == "mesh_variable":
        velocity = uw.discretisation.MeshVariable("V", mesh, mesh.dim, degree=2)
        velocity.array[:, 0, :] = [0.1, 0.0, 0.0]
    else:
        velocity = sympy.Matrix([[0.1 * (sympy.sin(x) ** 2 + sympy.cos(x) ** 2), 0.0 * y, 0.0 * z]])
    lem = root_lem(0.03)
    coupler = LEMCoupler(mesh, velocity, lem, every=2)
    for _ in range(6):
        coupler.step(0.5)

    assert len(coupler.history) == 3
    assert all(record["max_abs_dh"] == 0.0 for record in coupler.history)
    coords, h = lem.gather()
    exact = bump(coords, x0=0.9)
    assert np.abs(h - exact).max() < 5.0e-3        # amplitude 0.1: under 5 % P1 interpolation error
    assert h.max() - TOP > 0.09                     # three semi-Lagrangian steps lose under 10 % of the peak


@pytest.mark.tier_c
def test_interval_uses_the_mean_velocity():
    clock = {"t": 0.0}

    def uplift(points):
        v = np.zeros((np.asarray(points).shape[0], 3))
        v[:, 2] = 0.01 * (1.0 + clock["t"])
        return v

    lem = root_lem(0.1, fixed_boundary=False)
    coupler = LEMCoupler(tectonic_box((2, 2, 2)), uplift, lem, every=3)
    _, h0 = lem.gather()
    expected = 0.0
    for k in range(3):
        coupler.step(0.25)
        expected += 0.01 * (1.0 + clock["t"]) * 0.25
        clock["t"] += 0.25
        if k < 2:
            assert np.array_equal(lem.gather()[1], h0)     # nothing moves inside an interval
    assert np.abs(lem.gather()[1] - h0 - expected).max() < 1.0e-14


class _Decay(LEMEngine):
    r"""Erosion in proportion to the height, solved exactly: :math:`h \leftarrow h\, e^{-k\,\delta t}`."""

    def __init__(self, points, cells, fixed, elevation, rate):
        super().__init__(points, cells, fixed, elevation)
        self.rate = rate

    def run(self, dt):
        kept = np.exp(-self.rate * dt)
        eroded = float(np.sum(self.node_area * self._h)) * (1.0 - kept)
        self._h *= kept
        return {"eroded": eroded, "deposited": 0.0}


def decay_lem(rate, height=1.0):
    def build():
        points, cells, edge = box_triangulation(EXTENT, 0.25)
        return _Decay(points, cells, np.zeros_like(edge), np.full(points.shape[0], height), rate)

    return RootLEM(build, fixed_boundary=False)


def _record_calls(lem):
    """Wrap ``lem.move`` and ``lem.erode`` to record each call's name and time step."""
    calls = []
    move, erode = lem.move, lem.erode

    def recorded_move(v_h, uplift, dt):
        calls.append(("move", dt))
        return move(v_h, uplift, dt)

    def recorded_erode(dt):
        calls.append(("erode", dt))
        return erode(dt)

    lem.move, lem.erode = recorded_move, recorded_erode
    return calls


@pytest.mark.tier_b
@pytest.mark.parametrize("option", ["lem_steps", "lem_dt"])
def test_lem_steps_alternate_uplift_and_erosion(option):
    U, k, T, h0 = 0.5, 2.0, 1.0, 1.0

    def run(n):
        lem = decay_lem(k, h0)
        steps = {"lem_steps": n} if option == "lem_steps" else {"lem_dt": T / n}
        coupler = LEMCoupler(tectonic_box((2, 2, 2)), uniform((0.0, 0.0, U)), lem, **steps)
        volume = lem.total_volume()
        coupler.step(T)
        return lem.gather()[1], coupler.history[-1], lem.total_volume() - volume

    errors = {}
    for n in (1, 10, 20, 40):
        h, record, change = run(n)
        delta, expected = T / n, h0
        for _ in range(n):
            expected = (expected + U * delta) * np.exp(-k * delta)
        assert np.abs(h - expected).max() < 1.0e-14
        assert record["lem_steps"] == n
        assert abs(record["dt"] - T) < 1.0e-15
        # the budget is the whole interval's: the surface processes' share of the change in volume
        area = (EXTENT[1] - EXTENT[0]) * (EXTENT[3] - EXTENT[2])
        assert abs(record["volume_change"] - (change - U * T * area)) < 1.0e-13
        assert abs(record["volume_change"] + record["eroded"]) < 1.0e-13
        errors[n] = np.abs(h - (U / k + (h0 - U / k) * np.exp(-k * T))).max()
    assert abs(np.log2(errors[20] / errors[40]) - 1.0) < 0.02      # first order in the LEM step


@pytest.mark.tier_b
@pytest.mark.parametrize("lem_dt,steps", [(0.1, 3), (0.25, 2)])
def test_lem_dt_covers_the_interval_in_equal_steps(lem_dt, steps):
    lem = decay_lem(0.0)
    calls = _record_calls(lem)
    coupler = LEMCoupler(tectonic_box((2, 2, 2)), uniform((0.0, 0.0, 0.0)), lem, every=2, lem_dt=lem_dt)
    coupler.step(0.1)
    coupler.step(0.2)
    # the interval, 0.30000000000000004, is three steps of 0.1 (not four) or two of 0.15
    assert [name for name, _ in calls] == ["move", "erode"] * steps
    assert [dt for name, dt in calls if name == "erode"] == [(0.1 + 0.2) / steps] * steps


@pytest.mark.tier_b
def test_lem_steps_under_ale_split_the_erosion_only():
    # ALE moves the surface with the flow after every tectonic step; the LEM steps divide the erosion
    lem = root_lem(0.04, lowering=0.01)
    coupler = LEMCoupler(simplex_box(), uniform((0.0, 0.0, 0.02)), lem, feedback=ALE(), every=2, lem_steps=3)
    calls = _record_calls(lem)
    coupler.step(0.5)
    coupler.step(0.5)
    assert [name for name, _ in calls] == ["move", "move", "erode", "erode", "erode"]
    assert [dt for name, dt in calls if name == "erode"] == [1.0 / 3] * 3
    assert coupler.history[-1]["lem_steps"] == 3


@pytest.mark.tier_b
@pytest.mark.parametrize("options", [{"lem_dt": 0.1, "lem_steps": 2}, {"lem_steps": 0}, {"lem_steps": 2.5},
                                     {"lem_dt": 0.0}, {"lem_dt": -1.0}])
def test_lem_step_options_are_checked(options):
    with pytest.raises(ValueError, match="lem_"):
        LEMCoupler(tectonic_box((2, 2, 2)), uniform((0.0, 0.0, 0.0)), root_lem(0.25), **options)


@pytest.mark.tier_c
def test_zero_net_flux_removes_the_mean_uplift():
    mesh = tectonic_box((2, 2, 2))
    lem = root_lem(0.1, fixed_boundary=False)
    _, h0 = lem.gather()
    coupler = LEMCoupler(mesh, uniform((0.0, 0.0, 0.01)), lem, zero_net_flux=True)
    info = coupler.step(1.0)
    assert abs(info["mean_uplift_removed"] - 0.01) < 1.0e-15
    assert np.abs(lem.gather()[1] - h0).max() < 1.0e-15

    # a non-uniform uplift keeps its shape but no longer changes the volume under the surface
    volume = lem.total_volume()
    coupler.velocity = lambda p: np.column_stack((0.0 * p[:, 0], 0.0 * p[:, 0], 0.01 * (1.0 + p[:, 0])))
    coupler.step(1.0)
    assert abs(lem.total_volume() - volume) < 1.0e-13 * volume


@pytest.mark.tier_c
def test_zero_net_flux_on_the_sphere():
    # a uniform radial velocity of a closed surface is a net flux: removed, the surface does not move
    lem = root_sphere(800)
    _, h0 = lem.gather()
    coupler = LEMCoupler(uw.meshing.SphericalShell(radiusOuter=1.0, radiusInner=0.6, cellSize=0.3),
                         lambda p: 0.01 * p / np.linalg.norm(p, axis=1)[:, None], lem,
                         zero_net_flux=True)
    info = coupler.step(1.0)
    assert abs(info["mean_uplift_removed"] - 0.01) < 1.0e-15
    assert np.abs(lem.gather()[1] - h0).max() < 1.0e-15


CENTRE = np.array([1.0, 0.5])
SLOPE = np.array([0.05, -0.03])


def _rotate_about_the_centre(points):
    """Solid-body rotation about the vertical through the centre of the box, angular speed 1."""
    p = np.asarray(points)
    v = np.zeros((p.shape[0], 3))
    v[:, 0] = -(p[:, 1] - CENTRE[1])
    v[:, 1] = p[:, 0] - CENTRE[0]
    return v


@pytest.mark.tier_c
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("dt", [0.2, 0.1])
def test_departure_points_of_a_rotation_in_the_box(order, dt):
    r"""One semi-Lagrangian step of a planar elevation turned through :math:`\alpha = \omega\,\Delta t`.

    P1 holds the plane and the rotation exactly, so the error is :math:`\nabla h\cdot\delta` with
    :math:`\delta` the error of the departure point. With :math:`z = (x - x_c) + i(y - y_c)`,
    :math:`\delta = z(1 - i\alpha) - z e^{-i\alpha} = z(\alpha^2/2 - i\alpha^3/6 + \dots)` at order 1
    and :math:`z(1 - i\alpha - \alpha^2/2) - z e^{-i\alpha} = z(-i\alpha^3/6 - \alpha^4/24 + \dots)` at
    order 2; the next term bounds what is left after the leading one.
    """
    lem = root_lem(0.05, elevation=lambda p: TOP + (np.asarray(p)[:, :2] - CENTRE) @ SLOPE,
                   base_level=False, fixed_boundary=False)
    lem.departure_order = order
    coupler = LEMCoupler(tectonic_box((2, 2, 2)), _rotate_about_the_centre, lem)
    coords, _ = lem.gather()
    coupler.step(dt)
    _, h = lem.gather()

    d = coords[:, :2] - CENTRE
    r = np.linalg.norm(d, axis=1)
    alpha = dt
    foot = np.column_stack((np.cos(alpha) * d[:, 0] + np.sin(alpha) * d[:, 1],
                            -np.sin(alpha) * d[:, 0] + np.cos(alpha) * d[:, 1]))
    error = h - (TOP + foot @ SLOPE)
    if order == 1:
        leading, rest = alpha**2 / 2.0 * (d @ SLOPE), alpha**3 / 6.0
    else:
        leading, rest = alpha**3 / 6.0 * (SLOPE[0] * d[:, 1] - SLOPE[1] * d[:, 0]), alpha**4 / 24.0
    near = r < 0.4                                 # departure points inside the surface mesh
    assert np.abs(error[near]).max() > 0.5 * np.abs(leading[near]).max()
    assert np.all(np.abs(error - leading)[near] <= 1.1 * rest * np.linalg.norm(SLOPE) * r[near])


SPIN_AXIS = np.array([0.0, np.sin(0.3), np.cos(0.3)])


def _spin(points):
    """Rigid rotation of the unit sphere about ``SPIN_AXIS``, angular speed 1, on the directions of ``points``."""
    p = np.asarray(points)
    return np.cross(SPIN_AXIS, p / np.linalg.norm(p, axis=1)[:, None])


def _turned(points, angle):
    """``points`` turned by ``angle`` about ``SPIN_AXIS`` (Rodrigues)."""
    return (points * np.cos(angle) + np.cross(SPIN_AXIS, points) * np.sin(angle)
            + np.outer(points @ SPIN_AXIS, SPIN_AXIS) * (1.0 - np.cos(angle)))


def _sphere_step_error(order, alpha, mesh):
    """Largest difference after one step from the start turned exactly, both through the surface's P1."""
    lem = root_sphere(2000)
    lem.departure_order = order
    h0, e = lem.elevation(), np.array(lem.node_coordinates(), copy=True)
    LEMCoupler(mesh, _spin, lem).step(alpha)
    reference = lem.interpolator(_turned(e, -alpha)).apply(lem.to_triangulation(h0))
    return _local_max(np.abs(lem.elevation() - reference))


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.tier_c
def test_departure_points_of_a_rigid_rotation_on_the_sphere(order):
    r"""Rigid rotation through :math:`\alpha` along great circles: the local error is :math:`O(\alpha^{p+1})`.

    The departure points of order :math:`p` miss the small circles by :math:`O(\alpha^{p+1})` (order 1:
    :math:`\tfrac12\alpha^2\sin\theta\cos\theta`), so halving :math:`\alpha` divides the error by
    :math:`2^{p+1}`. Measured 2026-11-25, 2000 nodes, order 1: ratios 3.89 and 3.91.
    """
    mesh = uw.meshing.SphericalShell(radiusOuter=1.0, radiusInner=0.6, cellSize=0.3)
    errors = [_sphere_step_error(order, alpha, mesh) for alpha in (0.2, 0.1, 0.05)]
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert errors[0] > 1.0e-5
    assert np.all(np.abs(rates - (order + 1)) < 0.2), rates


@pytest.mark.tier_c
def test_C_budget_reports_the_eroded_volume():
    lem = root_lem(0.05, lowering=0.01)
    coupler = LEMCoupler(tectonic_box((2, 2, 2)), uniform((0.0, 0.0, 0.0)), lem, every=2)
    volume = lem.total_volume()
    coupler.step(0.5)
    coupler.step(0.5)
    record = coupler.history[-1]
    assert record["eroded"] > 0.0
    assert abs(record["volume_change"] + record["eroded"]) < 1.0e-12 * record["eroded"]
    assert abs(lem.total_volume() - volume - record["volume_change"]) < 1.0e-12 * record["eroded"]


@pytest.mark.tier_c
def test_C_budget_conservative_diffusion_moves_no_volume():
    # no base level: lumped-mass implicit diffusion conserves the volume to round-off
    lem = root_lem(0.05, base_level=False, kappa=1.0e-2)
    coupler = LEMCoupler(tectonic_box((2, 2, 2)), uniform((0.0, 0.0, 0.0)), lem)
    volume = lem.total_volume()
    coupler.step(1.0)
    record = coupler.history[-1]
    assert record["max_abs_dh"] > 1.0e-2
    assert abs(record["volume_change"]) < 1.0e-12 * volume


@pytest.mark.tier_c
def test_C_ale_mesh_volume_is_the_volume_under_the_surface():
    lem = root_lem(0.05)
    coupler = LEMCoupler(tectonic_box((8, 4, 3)), uniform((0.0, 0.0, 0.0)), lem, feedback=ALE())
    # the bottom is z = 0, so both are the integral of h over the box (P1 on both meshes)
    assert abs(coupler.mesh_volume() / lem.total_volume() - 1.0) < 2.0e-3


@pytest.mark.tier_c
def test_E_ale_box_geometry_and_uplift():
    mesh = tectonic_box((10, 5, 4))
    x0 = np.array(np.asarray(mesh.X.coords), copy=True)
    top, bottom = np.isclose(x0[:, 2], TOP), np.isclose(x0[:, 2], 0.0)
    U, dt = 0.02, 0.5
    coupler = LEMCoupler(mesh, uniform((0.0, 0.0, U)), root_lem(0.04), feedback=ALE())
    x = np.asarray(mesh.X.coords)
    assert _local_max(np.abs(x[:, :2] - x0[:, :2])) < 1.0e-14
    assert _local_max(np.abs(x[top, 2] - bump(x[top]))) < 5.0e-3      # P1 surface of a 0.04 mesh
    assert _local_max(np.abs(x[bottom, 2])) < 1.0e-14

    z_before = x[:, 2].copy()
    coupler.step(dt)
    x = np.asarray(mesh.X.coords)
    interior = top & (x[:, 0] > 0.1) & (x[:, 0] < 1.9) & (x[:, 1] > 0.1) & (x[:, 1] < 0.9)
    assert _local_max(np.abs(x[interior, 2] - z_before[interior] - U * dt)) < 1.0e-12
    column = np.isclose(x0[:, 0], 1.0) & np.isclose(x0[:, 1], 0.6)
    z_column = x[column, 2][np.argsort(x0[column, 2])]
    assert _local_max(-np.diff(z_column) if z_column.size > 1 else [-1.0]) < 0.0


@pytest.mark.tier_c
def test_E_ale_shell_geometry():
    mesh = uw.meshing.SphericalShell(radiusOuter=1.0, radiusInner=0.6, cellSize=0.25)
    x0 = np.array(np.asarray(mesh.X.coords), copy=True)
    r0 = np.linalg.norm(x0, axis=1)
    LEMCoupler(mesh, uniform((0.0, 0.0, 0.0)), root_sphere(), feedback=ALE())
    x = np.asarray(mesh.X.coords)
    r = np.linalg.norm(x, axis=1)
    outer, inner = np.isclose(r0, 1.0), np.isclose(r0, 0.6)
    assert _local_max(np.abs(r[outer] - 1.0 - cap(x[outer]))) < 3.0e-3     # P1 surface, 2000 nodes
    assert _local_max(np.abs(r[inner] - 0.6)) < 1.0e-14
    # the nodes move along their radius only
    assert _local_max(np.abs(x0 / r0[:, None] - x / r[:, None])) < 1.0e-14


@pytest.mark.tier_b
def test_E_ale_attached_to_a_coupled_mesh_leaves_it_in_place():
    # a restart, or a second coupler: the top of the mesh is on the surface, not flat, when ALE attaches
    mesh = tectonic_box((8, 4, 3))
    x0 = np.array(np.asarray(mesh.X.coords), copy=True)
    lem = root_lem(0.02)
    LEMCoupler(mesh, uniform((0.0, 0.0, 0.0)), lem, feedback=ALE())
    x1 = np.array(np.asarray(mesh.X.coords), copy=True)
    assert _local_max(np.abs(x1 - x0)) > 1.0e-3   # the first ALE put the top on the surface
    LEMCoupler(mesh, uniform((0.0, 0.0, 0.0)), lem, feedback=ALE())
    assert _local_max(np.abs(np.asarray(mesh.X.coords) - x1)) < 1.0e-12


@pytest.mark.tier_b
def test_E_ale_refuses_a_surface_below_its_bottom():
    lem = root_lem(0.05, base_level=False, lowering=0.5)
    coupler = LEMCoupler(tectonic_box((4, 2, 3)), uniform((0.0, 0.0, 0.0)), lem,
                         feedback=ALE(bottom=0.25))
    # lowered by 0.5, the surface is between 0.0 and 0.1: under the bottom, the columns would invert
    with pytest.raises(ValueError, match="below the ALE bottom"):
        coupler.step(1.0)


@pytest.mark.tier_b
def test_ale_samples_the_velocity_inside_the_mesh():
    # the top of the mesh is piecewise linear between its nodes, so finer surface nodes can be above it
    mesh = simplex_box()
    lem = root_lem(0.02)
    v = uw.discretisation.MeshVariable("V_tet", mesh, mesh.dim, degree=2)
    coupler = LEMCoupler(mesh, v, lem, feedback=ALE(), sample_inset=1.0e-6)
    inset = 1.0e-6 * EXTENT[1]
    x = np.asarray(v.coords)
    v.array[:, 0, 0] = 0.0
    v.array[:, 0, 1] = 0.0
    v.array[:, 0, 2] = 1.0 + x[:, 2]                     # P2 holds it exactly

    points = coupler.sample_points()
    velocity = coupler.sample_velocity(points)
    _, outside = uw.function.global_evaluate(v.sym, points, check_extrapolated=True)
    assert uw.mpi.comm.allreduce(int(np.count_nonzero(outside))) == 0
    # evaluation within the inset of a face is good to about the inset
    assert _local_max(np.abs(velocity[:, 2] - 1.0 - points[:, 2])) < inset

    nodes = np.asarray(lem.node_positions())
    lowered = points[:, 2] < nodes[:, 2] - 1.5 * inset
    assert uw.mpi.comm.allreduce(int(np.count_nonzero(lowered))) > 0      # the case does put nodes above the top
    assert _local_max(points[:, 2] - nodes[:, 2] + inset) < 1.0e-14


@pytest.mark.tier_b
def test_ale_samples_under_the_bilinear_top_of_a_hexahedral_mesh():
    from scipy.interpolate import RegularGridInterpolator

    res = (8, 4, 3)
    mesh = tectonic_box(res)
    x0 = np.array(np.asarray(mesh.X.coords), copy=True)
    lem = root_lem(0.02)
    coupler = LEMCoupler(mesh, uniform((0.0, 0.0, 0.0)), lem, feedback=ALE(), sample_inset=1.0e-6)
    inset = 1.0e-6 * EXTENT[1]

    # the top faces are bilinear between the vertices ALE put on the surface
    top = np.isclose(x0[:, 2], TOP)
    vertices = np.vstack(uw.mpi.comm.allgather(np.asarray(mesh.X.coords)[top]))
    gx, gy = np.linspace(EXTENT[0], EXTENT[1], res[0] + 1), np.linspace(EXTENT[2], EXTENT[3], res[1] + 1)
    heights = np.zeros((gx.size, gy.size))
    heights[np.abs(vertices[:, 0, None] - gx).argmin(axis=1), np.abs(vertices[:, 1, None] - gy).argmin(axis=1)] = \
        vertices[:, 2]
    twist = np.abs(heights[:-1, :-1] - heights[1:, :-1] + heights[1:, 1:] - heights[:-1, 1:]).max() / 4.0

    points = coupler.sample_points()
    nodes = np.asarray(lem.node_positions())
    under = np.minimum(nodes[:, 2], RegularGridInterpolator((gx, gy), heights)(points[:, :2])) - inset
    assert uw.mpi.comm.allreduce(int(np.count_nonzero(points[:, 2] < nodes[:, 2] - 1.5 * inset))) > 0
    assert _local_max(points[:, 2] - under) < 1.0e-14
    assert _local_max(under - points[:, 2]) <= twist


def _misplaced(points, material, coupler, height=lambda p: p[:, 2]):
    h, interpolator = coupler.surface_height(points)
    air = np.rint(np.asarray(material.array)[:, 0, 0]).astype(int) == 1
    above = height(points) > h
    inside = ~interpolator.outside
    return uw.mpi.comm.allreduce(int(np.sum(inside & (above != air))))


@pytest.mark.tier_c
def test_sticky_air_swaps_rock_and_air_at_the_surface():
    mesh, swarm, material = sticky_air_box()
    lem = root_lem(0.04, lowering=0.05)
    coupler = LEMCoupler(mesh, uniform((0.0, 0.0, 0.0)), lem,
                         feedback=StickyAir(swarm, material, air_index=1, sediment_index=2))
    points = np.asarray(swarm.coords)
    assert _misplaced(points, material, coupler) == 0
    sediment = uw.mpi.comm.allreduce(int(np.sum(np.rint(np.asarray(material.array)[:, 0, 0]) == 2)))
    assert sediment > 0                                     # the bump above the rock is filled

    info = coupler.step(1.0)                                # the surface is lowered by 0.05
    assert info["particles_eroded"] > 0 and info["particles_deposited"] == 0
    assert coupler.history[-1]["particles_eroded"] == info["particles_eroded"]
    assert _misplaced(points, material, coupler) == 0


@pytest.mark.tier_c
def test_sticky_air_and_level_set_on_a_shell():
    mesh = uw.meshing.SphericalShell(radiusOuter=1.2, radiusInner=0.7, cellSize=0.3)
    swarm = uw.swarm.Swarm(mesh)
    material = swarm.add_variable("material", 1, proxy_degree=1)
    swarm.populate(fill_param=2)
    points = np.asarray(swarm.coords)
    material.array[:, 0, 0] = np.where(np.linalg.norm(points, axis=1) <= 1.0, 0.0, 1.0)
    field = uw.discretisation.MeshVariable("phi", mesh, 1, degree=1)
    coupler = LEMCoupler(mesh, uniform((0.0, 0.0, 0.0)), root_sphere(),
                         feedback=[StickyAir(swarm, material, air_index=1, sediment_index=2),
                                   LevelSet(field, signed=True)])
    assert _misplaced(points, material, coupler, lambda p: np.linalg.norm(p, axis=1) - 1.0) == 0
    coords = np.asarray(field.coords)
    expected = np.linalg.norm(coords, axis=1) - 1.0 - cap(coords)
    assert _local_max(np.abs(np.asarray(field.array)[:, 0, 0] - expected)) < 3.0e-3


@pytest.mark.tier_c
@pytest.mark.parametrize("signed", [False, True])
def test_level_set_writes_the_surface(signed):
    mesh = tectonic_box((8, 4, 3))
    field = uw.discretisation.MeshVariable(f"h_{int(signed)}", mesh, 1, degree=1)
    LEMCoupler(mesh, uniform((0.0, 0.0, 0.0)), root_lem(0.04), feedback=LevelSet(field, signed))
    coords = np.asarray(field.coords)
    expected = coords[:, 2] - bump(coords) if signed else bump(coords)
    assert _local_max(np.abs(np.asarray(field.array)[:, 0, 0] - expected)) < 5.0e-3     # P1 surface of a 0.04 mesh


@pytest.mark.tier_b
def test_level_set_reads_the_mesh_after_ale_moved_it():
    # listed first, the level set must still see this step's nodes: zero on the top, which ALE put on the surface
    mesh = simplex_box()
    field = uw.discretisation.MeshVariable("phi_ale", mesh, 1, degree=1)
    top = np.isclose(np.asarray(field.coords)[:, 2], TOP)
    coupler = LEMCoupler(mesh, uniform((0.0, 0.0, 0.02)), root_lem(0.04),
                         feedback=[LevelSet(field, signed=True), ALE()])
    assert _local_max(np.abs(np.asarray(field.array)[top, 0, 0])) < 1.0e-12
    coupler.step(0.5)
    assert _local_max(np.abs(np.asarray(field.array)[top, 0, 0])) < 1.0e-12


@pytest.mark.tier_b
def test_feedback_records_itself_in_the_run_transcript(monkeypatch):
    events = []

    def record(model, kind, name, **detail):
        events.append((kind, name, detail))

    monkeypatch.setattr(type(uw.get_default_model()), "_record_step_event", record, raising=False)
    mesh = simplex_box(top=0.75)
    swarm = uw.swarm.Swarm(mesh)
    material = swarm.add_variable("material", 1, proxy_degree=1)
    swarm.populate(fill_param=2)
    material.array[:, 0, 0] = np.where(np.asarray(swarm.coords)[:, 2] <= TOP, 0.0, 1.0)
    field = uw.discretisation.MeshVariable("h_record", mesh, 1, degree=1)
    coupler = LEMCoupler(mesh, uniform((0.0, 0.0, 0.0)), root_lem(0.1, lowering=0.05),
                         feedback=[StickyAir(swarm, material, air_index=1, sediment_index=2),
                                   LevelSet(field), ALE(bottom=0.0)], sync_initial=False)
    coupler.step(1.0)
    feedback = [(name, detail) for kind, name, detail in events if kind == "surface_feedback"]
    assert [name for name, _ in feedback] == ["ALE", "StickyAir", "LevelSet"]
    assert all(detail["adjoint"]["supported"] is False and detail["adjoint"]["reason"] for _, detail in feedback)
    assert feedback[1][1]["particles_eroded"] > 0


def _run_case(case):
    """A coupled run; returns the gathered surface (``coords``, ``h``) and the case's diagnostics."""
    if case == "sticky_air":
        mesh, swarm, material = sticky_air_box(res=(6, 3, 4))
        v = uw.discretisation.MeshVariable("V", mesh, mesh.dim, degree=2)
        x = np.asarray(v.coords)
        v.array[:, 0, 0] = 0.05 + 0.02 * x[:, 1]
        v.array[:, 0, 1] = 0.02 * x[:, 0]
        v.array[:, 0, 2] = 0.01 * np.sin(np.pi * x[:, 0] / 2.0)
        lem = root_lem(0.05, lowering=0.002, kappa=1.0e-3)
        coupler = LEMCoupler(mesh, v, lem, every=2,
                             feedback=StickyAir(swarm, material, air_index=1, sediment_index=2))
        for _ in range(6):
            coupler.step(0.2)
        extra = [coupler.history[-1]["particles_eroded"], coupler.history[-1]["particles_deposited"]]
    elif case == "ale":
        mesh = tectonic_box((6, 3, 3))
        lem = root_lem(0.05, kappa=1.0e-3)
        coupler = LEMCoupler(mesh, lambda p: np.column_stack(
            (0.05 + 0.0 * p[:, 0], 0.0 * p[:, 0], 0.01 * np.cos(np.pi * p[:, 1]))),
            lem, every=2, feedback=ALE())
        for _ in range(4):
            coupler.step(0.25)
        extra = [coupler.mesh_volume()]
    elif case in ("frames", "frames_units"):
        return _frames_case(units=case == "frames_units")
    elif case == "rank_failure":
        return _rank_failure_case()
    else:
        raise ValueError(case)
    coords, h = lem.gather()
    return {"coords": coords, "h": h, "extra": np.asarray(extra, dtype=float)}


def _frames_case(units):
    """The coupler's boundary with the tectonic model, with or without reference quantities.

    Every diagnostic is in model units, so the two runs must agree. With units, the
    time step is given with units too: 5 Myr is 0.25 for a length scale of 1000 km and
    a velocity of 5 cm/yr.
    """
    if units:
        uw.get_default_model().set_reference_quantities(domain_depth=uw.quantity(1000, "km"),
                                                        plate_velocity=uw.quantity(5, "cm/year"))
    dt = uw.quantity(5, "Myr") if units else 0.25

    def velocity_field(mesh):
        v = uw.discretisation.MeshVariable("V", mesh, mesh.dim, degree=2)
        x = _in_model_units(v.coords)
        v.array[:, 0, 0] = 0.05 + 0.02 * x[:, 1]
        v.array[:, 0, 1] = 0.02 * x[:, 0]
        v.array[:, 0, 2] = 0.01 * np.sin(np.pi * x[:, 0] / 2.0)
        return v

    mesh = tectonic_box((6, 3, 3), top=0.75)
    field = uw.discretisation.MeshVariable("phi", mesh, 1, degree=1)
    lem = root_lem(0.05, kappa=1.0e-3)
    coupler = LEMCoupler(mesh, velocity_field(mesh), lem, every=2, feedback=LevelSet(field, signed=True))
    for _ in range(4):
        coupler.step(dt)
    points = coupler.sample_points()
    extra = [points, coupler.sample_velocity(points), np.asarray(field.array)]

    # ALE: what the first move hands mesh.deform, from the flat mesh onto the surface
    mesh = tectonic_box((6, 3, 3))
    moves, deform = [], mesh.deform
    mesh.deform = lambda new, **options: (moves.append(_in_model_units(new)), deform(new, **options))[1]
    LEMCoupler(mesh, uniform((0.0, 0.0, 0.0)), root_lem(0.05), feedback=ALE())
    extra.append(moves[0])

    mesh = tectonic_box((6, 3, 6), top=0.75)
    swarm = uw.swarm.Swarm(mesh)
    material = swarm.add_variable("material", 1, proxy_degree=1)
    swarm.populate(fill_param=2)
    material.array[:, 0, 0] = np.where(_in_model_units(swarm.coords)[:, 2] <= TOP, 0.0, 1.0)
    info = LEMCoupler(mesh, uniform((0.0, 0.0, 0.0)), root_lem(0.05, lowering=0.05),
                      feedback=StickyAir(swarm, material, air_index=1, sediment_index=2)).step(dt)
    extra += [[info["particles_eroded"], info["particles_deposited"]], np.asarray(material.array)]

    # ALE steps, where this build's mesh.deform keeps a mesh with variables in model coordinates
    probe = tectonic_box((2, 2, 2))
    uw.discretisation.MeshVariable("probe", probe, 1, degree=1)
    x = _in_model_units(probe.X.coords)
    probe.deform(UnitAwareArray(x, units="dimensionless"))
    deform_keeps_model_coordinates = bool(np.allclose(_in_model_units(probe.X.coords), x))
    ale = []
    if deform_keeps_model_coordinates:
        mesh = tectonic_box((6, 3, 3))
        ale_field = uw.discretisation.MeshVariable("phi_ale", mesh, 1, degree=1)
        ale_surface = root_lem(0.05, kappa=1.0e-3)
        coupler = LEMCoupler(mesh, velocity_field(mesh), ale_surface, every=2,
                             feedback=[ALE(), LevelSet(ale_field, signed=True)])
        for _ in range(4):
            coupler.step(dt)
        ale = [ale_surface.gather()[1], _in_model_units(mesh.X.coords), np.asarray(ale_field.array)]

    coords, h = lem.gather()
    flat = lambda parts: np.concatenate([np.ravel(np.asarray(part, dtype=float)) for part in parts] or [[]])
    return {"coords": coords, "h": h, "extra": flat(extra), "ale": flat(ale),
            "deform_keeps_model_coordinates": deform_keeps_model_coordinates}


def _rank_failure_case():
    """A velocity that fails on rank 0 only (the rank with the surface nodes): what each rank raises."""
    def velocity(points):
        if len(points):
            raise ValueError("no velocity here")
        return np.zeros((0, 3))

    coupler = LEMCoupler(tectonic_box((2, 2, 2)), velocity, root_lem(0.25))
    try:
        coupler.step(1.0)
        raised = "nothing"
    except Exception as error:
        raised = type(error).__name__
    return {"raised": np.array(uw.mpi.comm.allgather(raised))}


def _mpiexec():
    launcher = os.path.join(os.path.dirname(sys.executable), "mpiexec")
    return launcher if os.access(launcher, os.X_OK) else None


@pytest.mark.tier_c
@pytest.mark.skipif(uw.mpi.size > 1, reason="spawns its own MPI runs")
@pytest.mark.parametrize("case", ["sticky_air", "ale"])
def test_parallel_invariance(case, tmp_path):
    launcher = _mpiexec()
    if launcher is None:
        pytest.skip("no mpiexec next to the Python executable")
    results = {}
    for ranks in (1, 2):
        out = tmp_path / f"{case}_{ranks}.npz"
        run = subprocess.run([launcher, "-n", str(ranks), sys.executable, os.path.abspath(__file__),
                              case, str(out)], capture_output=True, text=True, timeout=1800,
                             env={**os.environ, "UW_NO_USAGE_METRICS": "1"})
        assert run.returncode == 0, run.stderr[-3000:]
        results[ranks] = np.load(out)
    assert np.array_equal(results[1]["coords"], results[2]["coords"])
    # the velocity is sampled and the surface located the same way on any number of ranks
    assert np.abs(results[1]["h"] - results[2]["h"]).max() < 1.0e-12
    np.testing.assert_allclose(results[2]["extra"], results[1]["extra"], rtol=1.0e-12, atol=0.0)


@pytest.mark.tier_b
@pytest.mark.skipif(uw.mpi.size > 1, reason="spawns its own MPI runs")
def test_a_velocity_that_fails_on_one_rank_fails_on_every_rank(tmp_path):
    launcher = _mpiexec()
    if launcher is None:
        pytest.skip("no mpiexec next to the Python executable")
    out = tmp_path / "rank_failure.npz"
    supervisor = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "scripts", "mpi_supervisor.py")
    # the supervisor ends a run that falls silent (a rank left waiting in a collective) with code 124
    run = subprocess.run([sys.executable, supervisor, "--silence", "300", "--", launcher, "-n", "2",
                          sys.executable, os.path.abspath(__file__), "rank_failure", str(out)],
                         capture_output=True, text=True, timeout=600, cwd=tmp_path,
                         env={**os.environ, "UW_NO_USAGE_METRICS": "1"})
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    assert list(np.load(out)["raised"]) == ["ValueError", "RuntimeError"]


@pytest.fixture(scope="module")
def frames_runs(tmp_path_factory):
    """The frames case without and with reference quantities, each in its own process (the model is global)."""
    results = {}
    for case in ("frames", "frames_units"):
        out = tmp_path_factory.mktemp(case) / "out.npz"
        run = subprocess.run([sys.executable, os.path.abspath(__file__), case, str(out)], capture_output=True,
                             text=True, timeout=1800, env={**os.environ, "UW_NO_USAGE_METRICS": "1"})
        assert run.returncode == 0, run.stderr[-3000:]
        results[case] = dict(np.load(out))
    return results


@pytest.mark.tier_b
@pytest.mark.skipif(uw.mpi.size > 1, reason="spawns its own runs")
def test_frames_with_reference_quantities(frames_runs):
    # mesh, swarm and variable coordinates are in metres under reference quantities; the LEM is not
    plain, units = frames_runs["frames"], frames_runs["frames_units"]
    assert np.array_equal(plain["coords"], units["coords"])
    assert np.abs(plain["h"] - units["h"]).max() < 1.0e-12
    assert plain["extra"].shape == units["extra"].shape
    assert np.abs(plain["extra"] - units["extra"]).max() < 1.0e-12


@pytest.mark.tier_c
@pytest.mark.skipif(uw.mpi.size > 1, reason="spawns its own runs")
def test_ale_steps_with_reference_quantities(frames_runs):
    plain, units = frames_runs["frames"], frames_runs["frames_units"]
    if not units["deform_keeps_model_coordinates"]:
        pytest.xfail("this underworld3 build's mesh.deform rescales a mesh with variables in a model with "
                     "reference quantities (remesh_with_field_transfer reads mesh.X.coords, in metres)")
    assert plain["ale"].size > 0 and plain["ale"].shape == units["ale"].shape
    assert np.abs(plain["ale"] - units["ale"]).max() < 1.0e-12


if __name__ == "__main__":
    result = _run_case(sys.argv[1])
    if uw.mpi.rank == 0:
        np.savez(sys.argv[2], **result)
