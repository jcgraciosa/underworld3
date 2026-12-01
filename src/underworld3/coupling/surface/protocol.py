r"""The interface every surface-process backend presents to :class:`SurfaceCoupler`.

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

import numpy as np

import underworld3 as uw

from .transfer import SurfaceInterpolator, SurfaceLocator, _raise_on_every_rank, unit_vectors


def _allsum(value):
    return uw.mpi.comm.allreduce(value)


def _allmax(value):
    from mpi4py import MPI
    return uw.mpi.comm.allreduce(value, op=MPI.MAX)


def _require_distributed(code, placement):
    if placement != "distributed":
        raise ValueError(f"{code} is partitioned over the ranks: its placement is 'distributed', not {placement!r}")


class SurfaceModel(abc.ABC):
    r"""A surface-process model coupled to an underworld3 tectonic mesh.

    Subclasses (backends) provide the nodes, the triangulation, the elevation
    and the processes; this class provides the coupling operations built on
    them: :meth:`node_positions`, :meth:`move`, :meth:`erode` and
    :meth:`elevation_at`.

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
        """A reusable :class:`SurfaceInterpolator` of the surface at this rank's ``points`` (collective)."""
        if getattr(self, "_locator", None) is None:
            error = None
            try:
                coords, cells = self.triangulation()
                self._locator = SurfaceLocator(coords, cells, self.geometry)
            except Exception as caught:
                error = caught
            _raise_on_every_rank(error, "locating the surface's cells failed")
        return SurfaceInterpolator(self._locator, points)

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
