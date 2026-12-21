r"""Staggered coupling of an underworld3 tectonic model with a landscape evolution model (LEM).

One coupling interval is ``every`` tectonic steps of total length :math:`\Delta t`:

1. after each tectonic step the velocity is sampled just under the surface
   nodes (:meth:`LEMCoupler.sample_points`) and the displacement is
   accumulated, so the interval uses the mean velocity
   :math:`\bar{\mathbf v} = \sum \mathbf v\,\delta t / \Delta t`;
2. the LEM moves its topography with :math:`\bar{\mathbf v}` over
   :math:`\delta = \Delta t / n`: tangential advection and uplift
   :math:`\bar{\mathbf v}\cdot\hat{\mathbf n}\,\delta`;
3. it runs its surface processes over :math:`\delta`, which change the
   topography by :math:`\Delta h_{SP}`; steps 2 and 3 repeat :math:`n` times,
   so uplift and erosion alternate (``lem_dt`` or ``lem_steps``; by default
   :math:`n = 1`, all the uplift first);
4. the tectonic model receives the new surface through :class:`Feedback`
   strategies: :class:`StickyAir` (swap particle materials), :class:`LevelSet`
   (write the surface onto a mesh field) or :class:`ALE` (move the mesh onto
   the surface). :class:`FreeSurface` is not available yet.

Under :class:`ALE` the mesh moves with the surface, so step 2 runs after every
tectonic step; the surface processes still run every ``every`` steps, in
:math:`n` steps of :math:`\delta`.

A coupler is saved and restored with the rest of the model
(``model.save_state`` / ``model.load_state``), LEM included: build
the same objects in the same order, then load. The restore runs at any point of
an interval. An ALE run cannot be restored yet: underworld3 refuses a mesh that
moved since an in-memory snapshot, and a file restores the variables of the
deformed mesh but not where its nodes were.

:meth:`LEMCoupler.write_timestep` writes the surface beside the tectonic
model's ``mesh.write_timestep`` output, with the same name and index.

A 2-D tectonic model :math:`(x, z)` couples to a strip, a narrow box surface
(:class:`~.domains.LEMStrip`): the velocity :math:`(v_x, v_z)` at a node of
the strip is :math:`(v_x, 0, v_z)`, and the tectonic model receives the strip
averaged across its width, as underworld2 coupled Badlands.

The LEM owns the topography; the tectonic model only receives it.
Every method is collective, and the results do not depend on the number of
ranks or on how the surface nodes are distributed over them.

The LEM works in model (non-dimensional) coordinates. With reference
quantities the coupler converts at its boundary: coordinates in metres and a
velocity or ``dt`` with units are non-dimensionalised, a level set is written
as a model length, and the mesh is moved with model coordinates marked
dimensionless (#1081). A callable velocity takes and returns model values.

Ported from ``uwsp.coupling.coupler.TectonicSurfaceCoupler``.
"""

import json
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import ClassVar, Optional

import numpy as np

import underworld3 as uw
from underworld3.checkpoint import SnapshottableState
from underworld3.utilities._api_tools import uw_object
from underworld3.utilities.boundary_flux import _boundary_stratum_is
from underworld3.utilities.unit_aware_array import UnitAwareArray

from .transfer import LEMInterpolator, LEMLocator, _raise_on_every_rank, unit_vectors

# Relative slack on interval / lem_dt: an interval of a whole number of LEM steps up to round-off
# (0.1 + 0.2 = 0.30000000000000004 for three steps of 0.1) is not split into one step more.
_STEP_SLACK = 1.0e-12


def _allreduce(value, op="sum"):
    from mpi4py import MPI
    return uw.mpi.comm.allreduce(value, op={"sum": MPI.SUM, "min": MPI.MIN, "max": MPI.MAX}[op])


@contextmanager
def _on_every_rank(failed):
    """Run a rank-local block (no collectives in it); if it raised on any rank, raise on every rank.

    A user's velocity, a remote engine or an empty array can fail on one rank only,
    which would leave the others waiting in the next collective.
    """
    error = None
    try:
        yield
    except Exception as caught:
        error = caught
    _raise_on_every_rank(error, failed)


def _model_values(values):
    """``values`` in model (non-dimensional) units; values without units already are."""
    units = getattr(values, "units", None)
    if units is None:
        return np.asarray(values, dtype=float)
    if not isinstance(values, UnitAwareArray):
        # a pint Quantity (swarm.coords): non_dimensionalise takes a UnitAwareArray
        values = UnitAwareArray(np.asarray(values.magnitude, dtype=float), units=str(units))
    return np.asarray(uw.non_dimensionalise(values), dtype=float)


def _model_time(value):
    """A time in model units: a quantity is non-dimensionalised, a number is one already."""
    return float(uw.non_dimensionalise(value)) if getattr(value, "units", None) is not None else float(value)


def _add_budget(total, budget):
    """Add the budget of one LEM step to ``total``: volumes, counts and ``dt`` add up, labels are kept."""
    for key, value in budget.items():
        if key in total and isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
            total[key] += value
        else:
            total[key] = value


def _mesh_coords(mesh):
    """The mesh's node coordinates in model units, a copy."""
    # the DM's own model coordinates: through mesh.X.coords (metres) they come back off by an ulp,
    # which ALE would write into the mesh and the field transfer amplify (test_1600, reference quantities)
    return np.array(mesh._coords, copy=True)


def _level(points, geometry):
    """Height (box: the last coordinate, :math:`z`) or radius (sphere) of ``points``."""
    return points[:, -1].copy() if geometry == "box" else np.linalg.norm(points, axis=1)


class TMSurface:
    r"""The top boundary of the tectonic mesh, for its level above any point (collective).

    The facets of the boundary, found by its label, form a surface triangulation
    (:class:`~.transfer.LEMLocator`) on the horizontal positions (box) or
    directions (sphere) of their vertices, which the mesh keeps as it moves.
    A quadrilateral facet is bilinear; its level is the lower of its two
    triangulations, so that a point under that level is under the facet.

    Attributes
    ----------
    rows : ndarray of int
        Rows of this rank's mesh coordinates that are vertices of the top.
    """

    def __init__(self, mesh, boundary, geometry):
        self.geometry = geometry
        dm = mesh.dm
        v0, v1 = dm.getDepthStratum(0)
        f0, f1 = dm.getHeightStratum(1)
        section = dm.getCoordinateSection()
        stratum = _boundary_stratum_is(dm, mesh, boundary)
        facets = []
        for point in (stratum.getIndices() if stratum else []):
            if f0 <= point < f1:
                closure = dm.getTransitiveClosure(point)[0]
                facets.append([section.getOffset(p) // mesh.cdim for p in closure if v0 <= p < v1])
        # a rank may hold none of the top, but every rank builds the same number of locators
        corners = _allreduce(len(facets[0]) if facets else 0, "max")
        if corners not in (3, 4):
            raise ValueError(f"the boundary {boundary!r} of the mesh has no triangular or quadrilateral facets "
                             "to carry the surface")
        facets = np.array(facets, dtype=np.int64).reshape(-1, corners)
        self.rows = np.unique(facets)
        local = np.searchsorted(self.rows, facets)
        splits = [local] if corners == 3 else [local[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3),
                                                local[:, [0, 1, 3, 1, 2, 3]].reshape(-1, 3)]
        vertices = _mesh_coords(mesh)[self.rows]
        self._directions = unit_vectors(vertices)
        self._locators = [LEMLocator(vertices, cells, geometry) for cells in splits]

    def vertex_levels(self, coords):
        """Levels of the top's vertices in the mesh coordinates ``coords``."""
        return _level(coords[self.rows], self.geometry)

    def interpolators(self, points):
        """Interpolators of the top at this rank's ``points``, whose horizontal positions do not change."""
        return [LEMInterpolator(locator, points) for locator in self._locators]

    def level(self, interpolators, vertex_levels):
        r"""Level of the top above the points of ``interpolators``, its vertices at ``vertex_levels``.

        On the sphere, the weights :math:`\lambda` of a point locate its ray in a
        facet of unit vectors :math:`\hat{\mathbf a}_k`; the ray meets the facet
        through :math:`r_k\hat{\mathbf a}_k` at radius
        :math:`|\sum\lambda_k\hat{\mathbf a}_k| / \sum\lambda_k r_k^{-1}`.
        """
        if self.geometry == "box":
            return np.min([i.apply(vertex_levels) for i in interpolators], axis=0)
        return np.min([np.linalg.norm(np.column_stack([i.apply(self._directions[:, k]) for k in range(3)]), axis=1)
                       / i.apply(1.0 / vertex_levels) for i in interpolators], axis=0)


class TMSurfaceLine:
    r"""The top boundary of a 2-D tectonic mesh, for its level above any :math:`x` (collective).

    The vertices of the boundary keep their :math:`x` as the mesh moves; the
    level between two of them is linear. Every rank holds the :math:`x` of all
    of them, so a level needs one gather of the vertices' levels.

    Attributes
    ----------
    rows : ndarray of int
        Rows of this rank's mesh coordinates that are vertices of the top.
    """

    def __init__(self, mesh, boundary):
        dm = mesh.dm
        v0, v1 = dm.getDepthStratum(0)
        f0, f1 = dm.getHeightStratum(1)
        section = dm.getCoordinateSection()
        stratum = _boundary_stratum_is(dm, mesh, boundary)
        rows = []
        for point in (stratum.getIndices() if stratum else []):
            if f0 <= point < f1:
                closure = dm.getTransitiveClosure(point)[0]
                rows += [section.getOffset(p) // mesh.cdim for p in closure if v0 <= p < v1]
        if _allreduce(len(rows)) == 0:
            raise ValueError(f"the boundary {boundary!r} of the mesh has no edges to carry the surface")
        self.rows = np.unique(np.asarray(rows, dtype=np.int64))
        x = np.concatenate(uw.mpi.comm.allgather(_mesh_coords(mesh)[self.rows, 0]))
        # a vertex on two ranks has the same x on both
        self._x, self._first = np.unique(x, return_index=True)

    def vertex_levels(self, coords):
        """Levels :math:`z` of the top's vertices in the mesh coordinates ``coords``."""
        return coords[self.rows, -1]

    def interpolators(self, points):
        """What :meth:`level` needs of this rank's ``points``: their :math:`x`."""
        return np.asarray(points, dtype=float)[:, 0].copy()

    def level(self, x, vertex_levels):
        """Level of the top above ``x``, its vertices at ``vertex_levels``."""
        levels = np.concatenate(uw.mpi.comm.allgather(np.asarray(vertex_levels, dtype=float)))[self._first]
        return np.interp(x, self._x, levels)


class _WidthAverage:
    r"""Values of a strip at points :math:`(x, z)` of a 2-D model, averaged across its width (collective).

    The strip is sampled above each point's :math:`x` on ``lines`` of constant
    :math:`y`, the midpoints of equal bands across it. A point is outside where
    a sample is.
    """

    def __init__(self, lem, points, lines):
        x = np.asarray(points, dtype=float).reshape(-1, 2)[:, 0]
        self._count = len(lines)
        self._samples = lem.interpolator(np.column_stack((np.repeat(x, self._count),
                                                          np.tile(lines, x.size))))
        self.outside = np.asarray(self._samples.outside, dtype=bool).reshape(-1, self._count).any(axis=1)

    def apply(self, values):
        return self._samples.apply(values).reshape(-1, self._count).mean(axis=1)


@dataclass
class LEMCouplerState(SnapshottableState):
    """This rank's part of a coupler and of its LEM, for a restart."""

    _per_rank: ClassVar[bool] = True
    time: float = 0.0
    steps: int = 0
    history: list = field(default_factory=list)
    elapsed: float = 0.0
    count: int = 0
    displacement: Optional[np.ndarray] = None
    lem: Optional[dict] = None
    interval_velocity: Optional[np.ndarray] = None
    interval_change: Optional[np.ndarray] = None
    total_change: Optional[np.ndarray] = None


def _copy(values):
    return None if values is None else np.array(values, copy=True)


def _rows(values, columns=None):
    """A restored array, one row per owned node; ``None`` stays ``None``."""
    if values is None:
        return None
    values = np.asarray(values, dtype=float)
    return values.reshape(-1, columns) if columns else values.reshape(-1)


def _plain(value):
    """``value`` with numpy scalars made Python numbers, so that it is JSON."""
    return json.loads(json.dumps(value, default=lambda x: x.item() if hasattr(x, "item") else str(x)))


class LEMCoupler(uw_object):
    r"""Couple an underworld3 tectonic mesh with an LEM.

    Call :meth:`step` once after every tectonic step.

    Parameters
    ----------
    mesh : underworld3.discretisation.Mesh
        The tectonic mesh: a box (``lem.geometry == "box"``), 3-D or 2-D
        :math:`(x, z)` under a strip, or a spherical shell (``"sphere"``).
    velocity : MeshVariable, sympy vector or callable
        The tectonic velocity. A MeshVariable or expression is sampled with
        :func:`underworld3.function.global_evaluate`; a callable
        ``f(points) -> (n, dim)`` (prescribed kinematics) is called on every
        rank, possibly with no points.
    lem : LEM
        The LEM, e.g. from :meth:`~.protocol.LEM.create`.
    feedback : Feedback, sequence of Feedback, or None
        How the tectonic model receives the surface; ``None`` couples one way
        (the surface follows the tectonics and nothing comes back).
    every : int
        Tectonic steps per coupling interval.
    lem_dt : float or quantity, optional
        The longest LEM step: an interval :math:`\Delta t` is split into
        :math:`n = \lceil \Delta t / \delta t_{LEM} \rceil` equal steps, which
        cover it exactly.
    lem_steps : int, optional
        The number of LEM steps per interval, instead of ``lem_dt``.
    sample_inset : float
        The velocity is sampled this fraction of the size of the mesh below
        the surface, or below the top of the mesh where that is lower, so that
        the points are inside the mesh.
    zero_net_flux : bool
        Remove the area-mean normal velocity at the surface nodes. A closed,
        incompressible interior has no net flux, but a coarse Stokes solution
        can, which would lift or sink the whole surface. The rate removed is
        reported as ``mean_uplift_removed``. Only the LEM's velocity is
        corrected: under :class:`StickyAir` the particles still move with the
        net flux, and the swaps that put them back on the LEM surface relabel
        the difference as air or sediment each interval. A finer Stokes mesh
        or :class:`ALE` removes the cause.
    sync_initial : bool
        Apply the feedback once at construction, so that the tectonic model
        starts from the LEM's topography.
    top_boundary : str, optional
        The boundary of the mesh under the surface: ``"Top"`` in a box and
        ``"Upper"`` on a shell by default.

    A 2-D mesh receives the strip averaged across its width, sampled on lines
    along the strip about one node spacing apart.

    Each LEM step moves the surface with the interval's mean velocity over
    :math:`\Delta t / n`, then runs the surface processes over :math:`\Delta t / n`,
    so uplift and erosion alternate. With one step, the default, all the
    uplift comes first. Under :class:`ALE` the surface follows the flow after
    every tectonic step, and the LEM steps divide the surface processes only.

    Attributes
    ----------
    history : list of dict
        One record per coupling interval: the LEM's budget summed over its
        steps (``volume_change`` is :math:`\int \Delta h_{SP}\, dA`), ``time``,
        ``step``, ``lem_steps``, ``max_abs_dh`` and what the feedback reported.

    See Also
    --------
    write_timestep : the surface beside the tectonic model's output.
    """

    def __init__(self, mesh, velocity, lem, feedback=None, every=1, lem_dt=None, lem_steps=None,
                 sample_inset=1.0e-6, zero_net_flux=False, sync_initial=True, top_boundary=None):
        if mesh.cdim not in (2, 3):
            raise ValueError(f"the LEM coupler needs a 2-D or 3-D tectonic mesh, got cdim = {mesh.cdim}")
        if mesh.cdim == 2 and lem.geometry != "box":
            raise ValueError("a 2-D tectonic model couples to a strip (a box such as LEMStrip), "
                             f"not to a {lem.geometry}")
        if int(every) < 1:
            raise ValueError(f"every must be a positive number of steps, got {every!r}")
        if lem_dt is not None and lem_steps is not None:
            raise ValueError("give lem_dt or lem_steps, not both")
        if lem_steps is not None and (int(lem_steps) != lem_steps or lem_steps < 1):
            raise ValueError(f"lem_steps must be a positive whole number, got {lem_steps!r}")
        if lem_dt is not None and not _model_time(lem_dt) > 0.0:
            raise ValueError(f"lem_dt must be positive, got {lem_dt!r}")
        if feedback is None:
            feedback = ()
        elif isinstance(feedback, Feedback):
            feedback = (feedback,)
        for strategy in feedback:
            if not isinstance(strategy, Feedback):
                raise TypeError(f"feedback must be Feedback strategies, got {type(strategy).__name__}")
        # a strategy that moves the mesh goes first: the others read the nodes where it put them
        self.feedback = tuple(sorted(feedback, key=lambda strategy: not strategy.moves_mesh))
        super().__init__()

        self.mesh = mesh
        self.velocity = velocity
        self.lem = lem
        self.geometry = lem.geometry
        self.every = int(every)
        self.lem_dt = None if lem_dt is None else _model_time(lem_dt)
        self.lem_steps = None if lem_steps is None else int(lem_steps)
        self.zero_net_flux = bool(zero_net_flux)
        self.time = 0.0
        self.steps = 0
        self.history = []
        # at the owned surface nodes, for the output: the last interval's mean velocity and change, and the sum
        self._interval_velocity = None
        self._interval_change = None
        self._total_change = None

        coords = _mesh_coords(mesh)
        size = _allreduce(float(np.abs(coords).max()) if coords.size else 0.0, "max")
        self._inset = sample_inset * max(size, 1.0e-300)
        self._follows_flow = any(strategy.follows_flow for strategy in self.feedback)
        self._reset_interval()
        label = top_boundary or ("Top" if self.geometry == "box" else "Upper")
        self._top = TMSurface(mesh, label, self.geometry) if mesh.cdim == 3 else TMSurfaceLine(mesh, label)
        self._lines = self._strip_lines() if mesh.cdim == 2 else None
        with _on_every_rank("reading the surface nodes failed"):
            nodes = self.lem.node_positions()
        # the surface nodes keep their horizontal positions (directions): one interpolator for the run
        self._top_at_nodes = self._top.interpolators(nodes)

        for strategy in self.feedback:
            strategy.attach(self)
        if sync_initial:
            self.update_feedback()
        uw.get_default_model()._register_state_bearer(self)

    @property
    def state(self):
        """What a restart needs of this rank (no communication): see ``model.save_state``."""
        state = self.lem.checkpoint_state()
        if state is None:
            warnings.warn(f"{type(self.lem).__name__} cannot be restarted: its state is not saved",
                          RuntimeWarning, stacklevel=2)
        return LEMCouplerState(
            time=self.time, steps=self.steps, history=_plain(self.history), elapsed=self._elapsed,
            count=self._count, lem=state, displacement=_copy(self._displacement),
            interval_velocity=_copy(self._interval_velocity), interval_change=_copy(self._interval_change),
            total_change=_copy(self._total_change))

    @state.setter
    def state(self, value):
        # collective: the snapshot restores every rank's state-bearers in the same order
        if value.lem is None:
            raise ValueError(f"the snapshot holds no state of the {type(self.lem).__name__} LEM")
        self.lem.restore_state(value.lem)
        self.time = float(value.time)
        self.steps = int(value.steps)
        self.history = [dict(record) for record in value.history]
        self._elapsed = float(value.elapsed)
        self._count = int(value.count)
        self._displacement = _rows(value.displacement, 3)
        self._interval_velocity = _rows(value.interval_velocity, 3)
        self._interval_change = _rows(value.interval_change)
        self._total_change = _rows(value.total_change)
        for strategy in self.feedback:
            strategy._check_restored()

    def _strip_lines(self):
        """:math:`y` of the lines a 2-D model samples the strip on: midpoints of bands about a node spacing wide."""
        with _on_every_rank("reading the surface nodes failed"):
            y = np.asarray(self.lem.node_coordinates(), dtype=float).reshape(-1, 2)[:, 1]
            area = float(np.sum(self.lem.node_area()))
        y0 = _allreduce(float(y.min()) if y.size else np.inf, "min")
        y1 = _allreduce(float(y.max()) if y.size else -np.inf, "max")
        spacing = np.sqrt(_allreduce(area) / max(_allreduce(y.size), 1))
        bands = max(2, int(np.ceil((y1 - y0) / spacing)))
        return y0 + (np.arange(bands) + 0.5) * (y1 - y0) / bands

    def _reset_interval(self):
        self._displacement = None
        self._elapsed = 0.0
        self._count = 0

    def sample_points(self):
        """The owned surface nodes as points of the tectonic model, moved into the mesh (collective).

        A node moves ``sample_inset`` down the normal from itself, or from the
        top of the mesh beneath it where that is lower: under :class:`ALE` the
        top is piecewise linear between the mesh's nodes, and a surface node
        between them can be above it, where the velocity would be extrapolated.
        """
        with _on_every_rank("reading the surface nodes failed"):
            points = np.array(self.lem.node_positions(), dtype=float).reshape(-1, 3)
        top = self._top.level(self._top_at_nodes, self._top.vertex_levels(_mesh_coords(self.mesh)))
        if self.geometry == "box":
            points[:, 2] = np.minimum(points[:, 2], top) - self._inset
            return points if self.mesh.cdim == 3 else points[:, [0, 2]]
        radius = np.minimum(np.linalg.norm(points, axis=1), top) - self._inset
        return unit_vectors(points) * radius[:, None]

    def sample_velocity(self, points=None):
        """The tectonic velocity, in model units, at this rank's ``points`` (default: :meth:`sample_points`).

        Collective. Returns three components: a 2-D model's :math:`(v_x, v_z)` as :math:`(v_x, 0, v_z)`.
        """
        if points is None:
            points = self.sample_points()
        dim = self.mesh.cdim
        points = np.asarray(points, dtype=float).reshape(-1, dim)
        velocity = self.velocity
        if callable(velocity) and not hasattr(velocity, "sym") and not hasattr(velocity, "free_symbols"):
            with _on_every_rank("the velocity failed"):
                v = _model_values(velocity(points)).reshape(points.shape[0], dim)
        else:
            v = uw.function.global_evaluate(getattr(velocity, "sym", velocity), points)
            with _on_every_rank("the velocity failed"):
                v = _model_values(v).reshape(points.shape[0], dim)
        if dim == 2:
            v = np.column_stack((v[:, 0], np.zeros(v.shape[0]), v[:, 1]))
        return v

    def _remove_net_flux(self, v):
        with _on_every_rank("removing the net flux failed"):
            _, up = self.lem.split_velocity(v)
            area = np.asarray(self.lem.node_area(), dtype=float)
            if self.geometry == "sphere":
                normal = self.lem.unit_vectors()
            else:
                normal = np.zeros_like(v)
                normal[:, 2] = 1.0
        mean = _allreduce(float(np.sum(up * area))) / max(_allreduce(float(np.sum(area))), 1.0e-300)
        return v - mean * normal, mean

    def step(self, dt):
        """Advance the coupling by one tectonic step of length ``dt`` (collective).

        ``dt`` is model time, or a time with units, which is non-dimensionalised.

        Returns
        -------
        dict
            ``time``, ``step``, ``coupled`` (whether the surface processes ran)
            and, when they did, the interval's record (see :attr:`history`).
        """
        dt = _model_time(dt)
        lem = self.lem
        v = self.sample_velocity()
        self.time += dt
        self.steps += 1
        info = {"time": self.time, "step": self.steps, "coupled": False}
        if self.zero_net_flux:
            v, removed = self._remove_net_flux(v)
            info["mean_uplift_removed"] = removed

        self._elapsed += dt
        self._count += 1
        self._displacement = v * dt if self._displacement is None else self._displacement + v * dt
        if self._follows_flow:
            lem.move(*lem.split_velocity(v), dt)

        coupled = self._count >= self.every
        if coupled:
            mean = self._displacement / self._elapsed
            steps = self._lem_step_count(self._elapsed)
            delta = self._elapsed / steps
            tectonic = None if self._follows_flow else lem.split_velocity(mean)
            dh, budget = 0.0, {}
            for _ in range(steps):
                if tectonic is not None:
                    lem.move(*tectonic, delta)
                dh = dh + lem.erode(delta)
                _add_budget(budget, getattr(lem, "last_budget", {}))
            self._interval_velocity, self._interval_change = mean, dh
            self._total_change = dh if self._total_change is None else self._total_change + dh
            info.update(self._record(dh, budget, steps))
            self._reset_interval()
        if coupled or self._follows_flow:
            changes = self.update_feedback(dt)
            info.update(changes)
            if coupled:
                self.history[-1].update(changes)
        return info

    def _lem_step_count(self, interval):
        """The number of LEM steps in an interval of length ``interval``."""
        if self.lem_steps is not None:
            return self.lem_steps
        if self.lem_dt is None:
            return 1
        return max(1, int(np.ceil(interval / self.lem_dt * (1.0 - _STEP_SLACK))))

    def _record(self, dh, budget, steps):
        record = dict(budget)
        record.update({"coupled": True, "time": self.time, "step": self.steps, "lem_steps": steps,
                       "max_abs_dh": _allreduce(float(np.abs(dh).max()) if np.size(dh) else 0.0, "max")})
        self.history.append(record)
        return record

    def update_feedback(self, dt=None):
        """Pass the current surface to the tectonic model through every feedback (collective).

        ``dt`` is the tectonic step the surface moved over (``None`` for a
        purely geometric update, as at construction).
        """
        changes = {}
        for strategy in self.feedback:
            changes.update(strategy.update(dt) or {})
        return changes

    def write_timestep(self, filename, index, outputPath=""):
        """Write the LEM beside the tectonic model's output (collective).

        Call it with the ``filename``, ``index`` and ``outputPath`` given to
        ``mesh.write_timestep``: the surface, draped at its elevation, and its
        fields go to ``<filename>.lem.<index>.h5`` and ``.xdmf``, which
        ParaView opens beside the mesh's files (see :mod:`.output`).
        """
        from .output import write_lem
        write_lem(self, filename, index, outputPath)

    def surface_height(self, points, interpolator=None):
        """Elevation of the surface at this rank's tectonic ``points`` (collective). Returns ``(h, interpolator)``.

        Under a 2-D model, the elevation of the strip averaged across its width.
        """
        if self.mesh.cdim == 3:
            return self.lem.elevation_at(points, interpolator=interpolator)
        if interpolator is None:
            interpolator = self.surface_interpolator(points)
        return interpolator.apply(self.lem.to_triangulation(self.lem.elevation())), interpolator

    def surface_interpolator(self, points):
        """A reusable interpolator of the surface at this rank's tectonic ``points`` (collective)."""
        if self.mesh.cdim == 3:
            return self.lem.interpolator(points)
        return _WidthAverage(self.lem, points, self._lines)

    def mesh_volume(self):
        """Volume of the tectonic mesh (collective): with :class:`ALE`, the volume under the surface."""
        if not self.mesh.vars:
            # PETSc integrates only over a mesh that has a field
            self._volume_field = uw.discretisation.MeshVariable("_coupler_one", self.mesh, 1, degree=1)
        return float(uw.maths.Integral(self.mesh, 1.0).evaluate())


class Feedback:
    """How the tectonic model receives the surface: the base of the feedback strategies.

    A strategy is attached to one :class:`LEMCoupler`, which calls
    :meth:`update` on every rank after the LEM has changed: the
    strategies that move the mesh first, then the others in the order given.

    Attributes
    ----------
    follows_flow : bool
        The strategy needs the surface to follow the tectonic flow after every
        step (it moves the mesh with it), not only at the end of an interval.
    moves_mesh : bool
        The strategy moves the nodes of the mesh.
    """

    follows_flow = False
    moves_mesh = False
    coupler = None

    def attach(self, coupler):
        """Bind to ``coupler`` (collective); called by the coupler at construction."""
        if self.coupler is not None and self.coupler is not coupler:
            raise ValueError(f"this {type(self).__name__} is already attached to another coupler")
        self.coupler = coupler

    def _vertical(self, points):
        """Position of ``points`` along the surface normal: :math:`z`, or the height above the sphere."""
        if self.coupler.geometry == "box":
            return points[:, -1].copy()
        return np.linalg.norm(points, axis=1) - self.coupler.lem.radius

    def _record(self, **detail):
        """Note this update in the step of the run transcript in progress (a no-op outside ``model.step``)."""
        try:
            uw.get_default_model()._record_step_event(
                "surface_feedback", type(self).__name__, part=f"LEMCoupler.{type(self).__name__}",
                adjoint={"supported": False, "reason": "the surface-process coupling is not differentiated"},
                **detail)
        except Exception:
            # sanctioned (Charter S4): the transcript only records the run; a failed record must not fail the step
            pass

    def update(self, dt=None):
        """Pass the current surface to the tectonic model (collective); return diagnostics as a dict."""
        raise NotImplementedError

    def _check_restored(self):
        """Refuse a restore that left the tectonic model out of step with the surface (collective)."""


class StickyAir(Feedback):
    """Rock above the surface becomes air (erosion), air below it becomes sediment (deposition).

    The mesh does not move: the surface is carried by the materials of a swarm,
    as in UWGeodynamics. Particles outside the surface's footprint are left as
    they are.

    Parameters
    ----------
    swarm : underworld3.swarm.Swarm
    material : SwarmVariable
        The material index of each particle.
    air_index : int or sequence of int
        The indices that count as air; the first is given to eroded rock.
    sediment_index : int
        The index given to deposited sediment.
    """

    def __init__(self, swarm, material, air_index, sediment_index):
        self.swarm = swarm
        self.material = material
        self.air_index = [int(a) for a in np.atleast_1d(air_index)]
        if not self.air_index:
            raise ValueError("StickyAir needs at least one air index")
        self.sediment_index = int(sediment_index)

    def update(self, dt=None):
        with _on_every_rank("StickyAir failed"):
            points = _model_values(self.swarm.coords).reshape(-1, self.coupler.mesh.cdim)
        h, interpolator = self.coupler.surface_height(points)
        with _on_every_rank("StickyAir failed"):
            material = np.array(np.asarray(self.material.array, dtype=float)[:, 0, 0])
            air = np.isin(np.rint(material).astype(int), self.air_index)
            above = self._vertical(points) > h
            inside = ~np.asarray(interpolator.outside, dtype=bool)
            eroded = inside & ~air & above
            deposited = inside & air & ~above
            material[eroded] = self.air_index[0]
            material[deposited] = self.sediment_index
        # written on every rank: the write can update the swarm's mesh proxies, which is collective
        self.material.array[:, 0, 0] = material
        changes = {"particles_eroded": _allreduce(int(eroded.sum())),
                   "particles_deposited": _allreduce(int(deposited.sum()))}
        self._record(**changes)
        return changes


class LevelSet(Feedback):
    r"""Write the surface onto a scalar mesh variable at its nodes.

    Each node gets the elevation of the surface above (box) or beyond (sphere)
    it, :math:`h`, or with ``signed=True`` its signed distance to the surface
    along the normal, :math:`\phi = z - h` (box) or :math:`\phi = r - R - h`
    (sphere), negative in the rock. Either is a smooth description of the
    surface that does not depend on particle noise, e.g. for a density
    :math:`\rho = \rho_{rock}\,(1 - \tanh(\phi / w)) / 2`. Both are model
    lengths; a variable with units of length reads them in its units.

    Parameters
    ----------
    variable : MeshVariable
        A scalar variable of the tectonic mesh.
    signed : bool
    """

    def __init__(self, variable, signed=False):
        self.variable = variable
        self.signed = bool(signed)
        self._coords = None
        self._interpolator = None

    def update(self, dt=None):
        with _on_every_rank("LevelSet failed"):
            coords = _model_values(self.variable.coords).reshape(-1, self.coupler.mesh.cdim)
            moved = self._coords is None or self._coords.shape != coords.shape \
                or not np.array_equal(self._coords, coords)
        # the interpolator is collective: rebuild it on every rank if any rank's nodes moved
        if _allreduce(int(moved), "max"):
            self._coords = coords.copy()
            self._interpolator = None
        h, self._interpolator = self.coupler.surface_height(coords, self._interpolator)
        with _on_every_rank("LevelSet failed"):
            values = self._vertical(coords) - h if self.signed else h
            # a variable with units refuses a plain array as ambiguous: these are model lengths
            if getattr(self.variable, "units", None) is not None:
                values = UnitAwareArray(values, units="dimensionless")
        self.variable.array[:, 0, 0] = values
        self._record(signed=self.signed)
        return {}


class ALE(Feedback):
    r"""Move the top of the tectonic mesh onto the surface and stretch the nodes below it.

    The vertices of the top boundary go onto the surface above (box) or beyond
    (sphere) them. Every other node keeps its horizontal position (direction) and
    its fraction of the height between ``bottom`` and the top, as when the strategy
    was attached (flat, or already on a surface after a restart), so columns keep
    their order. The surface follows the flow after every tectonic step, and the
    mesh moves with :meth:`~underworld3.discretisation.Mesh.deform`, which gives
    semi-Lagrangian histories their mesh-velocity correction. Nodes at or below
    ``bottom`` stay; a surface at or below it is refused, as the columns would invert.

    Parameters
    ----------
    bottom : float, optional
        The fixed bottom: a height :math:`z` (box) or a radius (sphere), in
        model units. Default: the bottom of the mesh.
    """

    follows_flow = True
    moves_mesh = True

    def __init__(self, bottom=None):
        self.bottom = bottom

    def attach(self, coupler):
        super().attach(coupler)
        top = coupler._top
        self._x0 = _mesh_coords(coupler.mesh)
        level = _level(self._x0, coupler.geometry)
        if self.bottom is None:
            self.bottom = _allreduce(float(level.min()) if level.size else np.inf, "min")
        self.bottom = float(self.bottom)
        vertex_levels = top.vertex_levels(self._x0)
        lowest = _allreduce(float(vertex_levels.min()) if vertex_levels.size else np.inf, "min")
        if not lowest > self.bottom:
            raise ValueError(f"ALE bottom {self.bottom} is not below the top of the mesh (lowest at {lowest})")
        # the horizontal positions (directions) never change: interpolators for the run
        self._top_at_nodes = top.interpolators(self._x0)
        self._s = (level - self.bottom) / (top.level(self._top_at_nodes, vertex_levels) - self.bottom)
        self._s[top.rows] = 1.0
        self._level0 = level
        self._surface_at_top = coupler.surface_interpolator(self._x0[top.rows])

    def update(self, dt=None):
        coupler, top = self.coupler, self.coupler._top
        h, _ = coupler.surface_height(self._x0[top.rows], self._surface_at_top)
        surface = h if coupler.geometry == "box" else coupler.lem.radius + h
        lowest = _allreduce(float(surface.min()) if surface.size else np.inf, "min")
        if not lowest > self.bottom:
            raise ValueError(f"the surface is at {lowest}, at or below the ALE bottom {self.bottom}: the columns "
                             "of the mesh would invert")
        level = np.where(self._s > 0.0,
                         self.bottom + self._s * (top.level(self._top_at_nodes, surface) - self.bottom),
                         self._level0)
        level[top.rows] = surface
        if coupler.geometry == "box":
            new = self._x0.copy()
            new[:, -1] = level
        else:
            new = unit_vectors(self._x0) * level[:, None]
        coupler.mesh.deform(UnitAwareArray(new, units="dimensionless"), dt=dt)
        self._applied = True
        self._record(lowest_surface=lowest)
        return {}

    def _check_restored(self):
        if not getattr(self, "_applied", False):
            return
        coupler, top = self.coupler, self.coupler._top
        h, _ = coupler.surface_height(self._x0[top.rows], self._surface_at_top)
        surface = h if coupler.geometry == "box" else coupler.lem.radius + h
        level = top.vertex_levels(_mesh_coords(coupler.mesh))
        off = _allreduce(float(np.abs(level - surface).max()) if level.size else 0.0, "max")
        scale = _allreduce(float(np.abs(surface).max()) if surface.size else 0.0, "max")
        if off > 1.0e-9 * max(scale, 1.0e-300):
            raise ValueError("the top of the mesh is not on the restored surface: a snapshot file restores the "
                             "variables of an ALE mesh but not where its nodes were, so an ALE run cannot "
                             "restart from a file yet")


class FreeSurface(Feedback):
    r"""Feedback onto an :class:`underworld3.systems.FreeSurface` (not available yet).

    Under a ``FreeSurface`` the top of the mesh is the surface and uw3 evolves it,
    so per interval the LEM would only add its own change:

    1. set the LEM's elevation to the uw3 surface, and move it with the
       tangential velocity only;
    2. run the surface processes: :math:`\Delta h_{SP}`;
    3. between two ``advance()`` calls, carry :math:`\Delta h_{SP}` into the mesh
       with ``mesh.deform(..., dt=dt)`` and add the mesh velocity it implies to the
       one ``FreeSurface`` tracks.

    This needs from uw3: a public read of the surface (not mean-removed); an
    ``add_surface_increment(dh, dt)`` that accumulates the mesh velocity; a decision
    on the datum (``FreeSurface`` keeps the mean height fixed, while
    :math:`\int \Delta h_{SP}\,dA \ne 0`); and a composition update at the moved surface.

    Parameters
    ----------
    free_surface : underworld3.systems.FreeSurface
    """

    follows_flow = True
    moves_mesh = True

    def __init__(self, free_surface):
        raise NotImplementedError(
            "surface processes on an underworld3 FreeSurface are not available yet: uw3 has no public "
            "way to add an external surface change between FreeSurface.advance() calls (see the "
            "docstring of underworld3.coupling.lem.FreeSurface); use ALE or StickyAir")
