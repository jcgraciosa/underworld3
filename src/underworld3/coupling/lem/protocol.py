r"""The interface every LEM backend presents to :class:`LEMCoupler`.

A backend holds the topography :math:`h` on its own surface mesh and, over a
coupling interval :math:`\Delta t`, is asked to

1. **move** it with the tectonic velocity: tangential advection with
   :math:`\mathbf v_h` and uplift :math:`h \leftarrow h + v_n\,\Delta t`;
2. **erode** it: run its surface processes over :math:`\Delta t` and report
   :math:`\Delta h_{SP}`, the change they made (no tectonics in it);
3. report :math:`h` at arbitrary points of the tectonic model.

Arrays passed in and out of the public methods hold this rank's *owned* nodes.
Every public method is collective: all ranks call it, with whatever number of
owned nodes they have (possibly none, for a code that runs on rank 0).

Conventions: in a ``"box"`` the elevation is the absolute :math:`z` of the
surface and the surface mesh lies in :math:`(x, y)`; on a ``"sphere"`` the
elevation is the height above ``radius`` and the surface mesh is a sphere of
that radius.
"""

import abc
import importlib

import numpy as np
from mpi4py import MPI

import underworld3 as uw

from . import backends
from .transfer import LEMInterpolator, LEMLocator, _raise_on_every_rank, unit_vectors


def _allsum(value):
    return uw.mpi.comm.allreduce(value)


def _allmax(value):
    return uw.mpi.comm.allreduce(value, op=MPI.MAX)


def _require_distributed(code, placement):
    if placement != "distributed":
        raise ValueError(f"{code} is partitioned over the ranks: its placement is 'distributed', not {placement!r}")


def _backend_table():
    lines = [f"  {name:10s} {'available' if ok else 'not available: ' + str(reason)}"
             for name, (ok, reason) in backends.available_backends().items()]
    return "LEM backends:\n" + "\n".join(lines)


class LEM(abc.ABC):
    r"""A landscape evolution model (LEM) coupled to an underworld3 tectonic mesh.

    :meth:`create` builds one by the name of the code that runs it. Subclasses
    (backends) provide the nodes, the triangulation, the elevation and the
    processes; this class provides the coupling operations built on them:
    :meth:`node_positions`, :meth:`move`, :meth:`erode` and :meth:`elevation_at`.

    .. code-block:: python

        from underworld3.coupling.lem import LEM, FluvialProcess, HillslopeDiffusion, LEMBox

        lem = LEM.create("fastscape", LEMBox((0.0, 2.0, 0.0, 1.0), resolution=0.02),
                         rivers=FluvialProcess(K=1.0e-3), hillslope=HillslopeDiffusion(kappa=1.0e-3))

    Attributes
    ----------
    geometry : {"box", "sphere"}
    radius : float or None
        Reference radius of a spherical surface.
    advects : bool
        True if the backend advects its topography itself (:meth:`_advect`);
        otherwise :meth:`move` does a semi-Lagrangian step on its triangulation.
    placement : {"distributed", "root", "remote"}
        Where the code runs: partitioned over the ranks of the tectonic model,
        serially on rank 0, or in a separate process reached through a bridge.
    fixed_boundary : bool
        Keep the elevation of the base-level nodes (:meth:`fixed_nodes`) fixed.
    departure_order : {1, 2}
        Semi-Lagrangian departure points from the velocity at the node (1) or
        at the mid-point of the trajectory (2).
    """

    geometry = "box"
    radius = None
    advects = False
    placement = "distributed"
    fixed_boundary = True
    departure_order = 2

    @staticmethod
    def create(backend, domain, rivers=None, hillslope=None, rain=1.0, **options):
        r"""An LEM on ``domain``, run by ``backend`` (collective).

        The same description runs on any backend that has the processes asked for.

        Parameters
        ----------
        backend : str
            ``"quagmire3"``, ``"gospl"``, ``"fastscape"`` or ``"landlab"`` (any case);
            :func:`~.backends.available_backends` says which are installed.
        domain : LEMBox, LEMSphere or LEMStrip
            The surface and its initial elevation.
        rivers : FluvialProcess, optional
            Fluvial incision (and deposition), :math:`E = K P^{d} Q^{m} S^{n}`.
        hillslope : HillslopeDiffusion, optional
            Hillslope creep, :math:`\partial_t h = \kappa \nabla^2 h`.
        rain : float or callable
            Rain rate :math:`P`, or ``rain(points) -> P`` at the surface nodes,
            ``points`` as for the domain's ``elevation`` (shape (n, 2) in a box,
            Cartesian (n, 3) on a sphere).
        **options
            Passed to the backend; each backend refuses the options it does not have.

        Returns
        -------
        LEM

        Raises
        ------
        ValueError
            ``backend`` is not a known backend.
        ImportError
            The backend's code is not installed; the message lists every backend
            and whether it is available.
        """
        name = str(backend).lower()
        if name not in backends.BACKENDS:
            raise ValueError(f"unknown LEM backend {backend!r}\n{_backend_table()}")
        try:
            module = importlib.import_module(f".{backends.BACKENDS[name]}", backends.__name__)
            # a remote engine's code lives in the other Python, so this one need not have it
            ok, reason = (True, "") if options.get("placement") == "remote" else module.available()
        except ImportError as error:
            ok, reason = False, str(error)
        # building is collective: every rank must refuse, or none
        if not uw.mpi.comm.allreduce(bool(ok), op=MPI.LAND):
            raise ImportError(f"LEM backend {name!r} is not available: {reason}\n{_backend_table()}")
        return module.build(domain, rivers=rivers, hillslope=hillslope, rain=rain, **options)

    @abc.abstractmethod
    def node_coordinates(self):
        r"""Owned node coordinates on the surface mesh: :math:`(x, y)` in a box, Cartesian on the sphere."""

    @abc.abstractmethod
    def elevation(self):
        """Owned nodal elevations."""

    @abc.abstractmethod
    def _store_elevation(self, h):
        """Replace the owned elevations (collective) and refresh the backend's derived state."""

    @abc.abstractmethod
    def node_area(self):
        """Owned lumped nodal areas."""

    @abc.abstractmethod
    def fixed_nodes(self):
        """Boolean mask of the owned base-level nodes (outflow boundary or sea)."""

    @abc.abstractmethod
    def triangulation(self):
        """``(coords, cells)`` of this rank's part of the surface mesh, in the transfer layout.

        The transfer layout may differ from the owned layout: it can include
        ghost nodes (partitioned codes) or the whole mesh on one rank.
        """

    @abc.abstractmethod
    def to_triangulation(self, values):
        """Owned nodal values -> values in the transfer layout (collective)."""

    @abc.abstractmethod
    def _run_processes(self, dt):
        """Run the surface processes over ``dt`` (collective); return the budget as a dict."""

    def _advect(self, v_h, dt):
        """Native advection, for backends with ``advects = True``."""
        raise NotImplementedError(f"{type(self).__name__} does not advect its own topography")

    def close(self):
        """Release the backend's processes and PETSc objects (collective); nothing to release by default."""

    def output_fields(self):
        """What the backend records at the owned nodes, for the output: ``{name: values}`` (collective).

        Values are in model units, one per node (or one row). Nothing by default.
        """
        return {}

    def checkpoint_state(self):
        """This rank's part of the model's state, for a restart: a dict of numbers and arrays.

        Read without communication, as a snapshot reads it on each rank alone.
        ``None`` (the default) when the backend cannot be restarted.
        """
        return None

    def restore_state(self, state):
        """Put back a :meth:`checkpoint_state` of this rank (collective)."""
        raise NotImplementedError(f"{type(self).__name__} cannot be restarted")

    def node_positions(self):
        r"""Owned nodes as points of the tectonic model: :math:`(x, y, h)`, or :math:`(R + h)\hat{\mathbf r}`."""
        coords = np.asarray(self.node_coordinates(), dtype=float)
        h = self.elevation()
        if self.geometry == "sphere":
            return unit_vectors(coords) * (self.radius + h)[:, None]
        return np.column_stack((coords[:, 0], coords[:, 1], h))

    def set_elevation(self, h):
        """Set the owned elevations (collective)."""
        self._store_elevation(np.asarray(h, dtype=float).reshape(-1))

    def unit_vectors(self):
        """Outward directions of the owned nodes (sphere only)."""
        return unit_vectors(self.node_coordinates())

    def split_velocity(self, v):
        """Tangential velocity and normal (uplift) rate from velocities at the owned nodes."""
        v = np.asarray(v, dtype=float)
        if self.geometry == "sphere":
            e = self.unit_vectors()
            up = np.einsum("ij,ij->i", v, e)
            return v - up[:, None] * e, up
        return v[:, :2].copy(), v[:, 2].copy()

    def interpolator(self, points):
        """A reusable :class:`LEMInterpolator` of the surface at this rank's ``points`` (collective)."""
        if getattr(self, "_locator", None) is None:
            error = None
            try:
                coords, cells = self.triangulation()
                self._locator = LEMLocator(coords, cells, self.geometry)
            except Exception as caught:
                error = caught
            _raise_on_every_rank(error, "locating the surface's cells failed")
        return LEMInterpolator(self._locator, points)

    def elevation_at(self, points, interpolator=None):
        """Elevation at this rank's ``points`` (collective). Returns ``(h, interpolator)``."""
        if interpolator is None:
            interpolator = self.interpolator(points)
        return interpolator.apply(self.to_triangulation(self.elevation())), interpolator

    def departure_points(self, v_h, dt):
        """Where the material at each owned node was ``dt`` ago (on a great circle on the sphere)."""
        coords = np.asarray(self.node_coordinates(), dtype=float)
        v_h = np.asarray(v_h, dtype=float)
        if self.geometry == "box":
            return coords[:, :2] - v_h[:, :2] * dt
        e = unit_vectors(coords)
        speed = np.linalg.norm(v_h, axis=1)
        moving = speed > 0.0
        direction = np.zeros_like(e)
        direction[moving] = v_h[moving] / speed[moving, None]
        angle = speed * dt / self.radius
        return e * np.cos(angle)[:, None] - direction * np.sin(angle)[:, None]

    def _midpoint_velocity(self, v_h, dt):
        """Velocity at the mid-point of each backward trajectory (second-order departure points)."""
        half = self.interpolator(self.departure_points(v_h, 0.5 * dt))
        v_mid = np.column_stack([half.apply(self.to_triangulation(v_h[:, k]))
                                 for k in range(v_h.shape[1])])
        if self.geometry == "sphere":
            e = self.unit_vectors()
            # P1 on the flat cell shrinks vectors by |sum(lambda_i e_i)| < 1; undo it to keep order 2
            chord = np.column_stack([half.apply(self.to_triangulation(e[:, k])) for k in range(3)])
            v_mid = v_mid / np.maximum(np.linalg.norm(chord, axis=1), 1.0e-300)[:, None]
            v_mid = v_mid - np.einsum("ij,ij->i", v_mid, e)[:, None] * e
        return v_mid

    def move(self, v_h, uplift, dt):
        r"""The tectonic part of an interval: advect with ``v_h`` over ``dt``, then add ``uplift * dt``.

        Base-level nodes keep their elevation when ``fixed_boundary`` is set.
        """
        h_before = self.elevation()
        n = h_before.size
        error = None
        try:
            # every rank needs the same number of components, also with no owned nodes
            v_h = np.asarray(v_h, dtype=float).reshape(n, 3 if self.geometry == "sphere" else 2)
            uplift = np.asarray(uplift, dtype=float).reshape(n)
        except Exception as caught:
            error = caught
        _raise_on_every_rank(error, "moving the surface failed")
        h = h_before.copy()
        if _allmax(float(np.abs(v_h).max()) if n else 0.0) > 0.0:
            if self.advects:
                self._advect(v_h, dt)
                h = self.elevation()
            else:
                velocity = self._midpoint_velocity(v_h, dt) if self.departure_order == 2 else v_h
                foot = self.interpolator(self.departure_points(velocity, dt))
                h = foot.apply(self.to_triangulation(h_before))
        h = h + uplift * dt
        if self.fixed_boundary:
            fixed = self.fixed_nodes()
            h[fixed] = h_before[fixed]
        self._store_elevation(h)

    def erode(self, dt):
        r"""Run the surface processes over ``dt``; return :math:`\Delta h_{SP}` at the owned nodes.

        The budget of the interval is kept in ``last_budget``. Backends report
        volumes over the interval: ``eroded`` (fluvial incision), ``deposited``
        (fluvial deposition) and ``filled`` (added by pit or lake filling), all
        non-negative; ``hillslope_outflow``, the net volume hillslope creep
        moves out through base-level nodes, signed (negative when a base level
        standing above its neighbours feeds them); and ``accounting``:
        ``"gross"`` if each term is a process volume, ``"net"`` if only
        per-node net change is known.
        This method adds ``volume_change`` :math:`= \int \Delta h_{SP}\, dA` and
        ``residual`` :math:`=` ``volume_change`` :math:`-` (``deposited`` :math:`+`
        ``filled`` :math:`-` ``eroded`` :math:`-` ``hillslope_outflow``).
        """
        h_before = self.elevation()
        budget = dict(self._run_processes(dt))
        dh = self.elevation() - h_before
        budget["dt"] = dt
        budget["volume_change"] = _allsum(float(np.sum(dh * self.node_area())))
        terms = ("eroded", "deposited", "hillslope_outflow", "filled")
        if any(key in budget for key in terms):
            budget["residual"] = budget["volume_change"] - (
                budget.get("deposited", 0.0) + budget.get("filled", 0.0)
                - budget.get("eroded", 0.0) - budget.get("hillslope_outflow", 0.0))
        self.last_budget = budget
        self.time = getattr(self, "time", 0.0) + dt
        return dh

    def total_volume(self):
        r""":math:`\int h\, dA` over the surface (collective)."""
        return _allsum(float(np.sum(self.elevation() * self.node_area())))

    def gather(self):
        """``(coordinates, elevation)`` of every node on every rank, sorted by coordinates (collective)."""
        coords = np.asarray(self.node_coordinates(), dtype=float)
        h = self.elevation()
        coords = np.vstack(uw.mpi.comm.allgather(coords))
        h = np.concatenate(uw.mpi.comm.allgather(h))
        order = np.lexsort(np.round(coords, 9).T[::-1])
        return coords[order], h[order]


class MeshLEM(LEM):
    r"""An LEM whose topography is a P1 variable on an underworld3 surface mesh.

    The surface mesh is partitioned over the ranks ("distributed" placement).
    The nodes are the vertices of :attr:`topology`: owned nodes are those this
    rank owns, and the transfer layout is every vertex of this rank's part of
    the mesh, ghosts included, which are also the rows of the variable's
    ``array``. Subclasses provide the vertex graph (:attr:`topology`) and the
    processes (:meth:`_run_processes`).

    Parameters
    ----------
    height : underworld3.discretisation.MeshVariable
        A degree-1 continuous scalar holding :math:`h - \text{datum}`.
    datum : float
        The elevation ``height``'s zero stands for.
    base_level : sequence of str
        Boundaries of the surface mesh whose nodes are base level
        (:meth:`fixed_nodes`).
    """

    placement = "distributed"

    def __init__(self, height, datum=0.0, base_level=()):
        if height.degree != 1 or height.num_components != 1 or not height.continuous:
            raise ValueError(f"the height must be a degree-1 continuous scalar, got {height.name!r}")
        self.height = height
        self.mesh = height.mesh
        self.datum = float(datum)
        self.base_level_boundaries = tuple(base_level)
        self._ghost_vectors = None
        # Collective, so read here, where every rank is; and once: a surface cut from the
        # tectonic mesh moves with it under ALE, while volumes are per area of the surface as built.
        topology = self.topology
        self._area = np.array(topology.lumped_area[topology.owned])

    @property
    @abc.abstractmethod
    def topology(self):
        """The vertex graph of the surface mesh, without overlap (collective).

        It has ``coords``, ``owned``, ``cells``, ``lumped_area``, ``dm`` and
        ``boundary_vertices(*labels)``, as quagmire3's ``mesh_topology(mesh)``.
        """

    def node_coordinates(self):
        topology = self.topology
        coords = topology.coords[topology.owned]
        # the top of a 3-D box cut from its mesh has nodes (x, y, z)
        return coords[:, :2] if self.geometry == "box" else coords

    def elevation(self):
        return self._height() + self.datum

    def _height(self):
        r""":math:`h - \text{datum}` at the owned nodes: volume changes from it lose no digits to the datum."""
        return np.asarray(self.height.array[:, 0, 0])[self.topology.owned]

    def _local_height(self):
        r""":math:`h - \text{datum}` at every local node, ghosts included."""
        return np.array(self.height.array[:, 0, 0])

    def _store_elevation(self, h):
        values = self._local_height()
        values[self.topology.owned] = h - self.datum
        self._write_height(values)

    def _write_height(self, values):
        r"""Write :math:`h - \text{datum}` at every local node (collective); owners overwrite their ghosts."""
        self.height.array[:, 0, 0] = values

    def node_area(self):
        return self._area.copy()

    def fixed_nodes(self):
        topology = self.topology
        fixed = np.zeros(topology.owned.size, dtype=bool)
        if self.base_level_boundaries:
            fixed[topology.boundary_vertices(*self.base_level_boundaries)] = True
        return fixed[topology.owned]

    def triangulation(self):
        topology = self.topology
        cells = topology.cells
        if cells.shape[1] == 4:
            # a quadrilateral's closure is a cycle
            cells = np.vstack((cells[:, [0, 1, 2]], cells[:, [0, 2, 3]]))
        return topology.coords, cells

    def to_triangulation(self, values):
        topology = self.topology
        if self._ghost_vectors is None or self._ghost_vectors[0] is not topology:
            self.close()
            self._ghost_vectors = (topology, topology.dm.createLocalVector(), topology.dm.createGlobalVector())
        _, local, owned = self._ghost_vectors
        full = np.zeros(topology.owned.size)
        full[topology.owned] = values
        local.setArray(full)
        topology.dm.localToGlobal(local, owned, addv=False)
        topology.dm.globalToLocal(owned, local, addv=False)
        return local.getArray().copy()

    def checkpoint_state(self):
        return {"height": self._local_height(), "time": float(getattr(self, "time", 0.0))}

    def restore_state(self, state):
        self._write_height(np.asarray(state["height"], dtype=float))
        self.time = float(state["time"])

    def close(self):
        if self._ghost_vectors is not None:
            for vector in self._ghost_vectors[1:]:
                vector.destroy()
            self._ghost_vectors = None
