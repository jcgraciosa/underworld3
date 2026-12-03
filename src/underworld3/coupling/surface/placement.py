r"""A serial surface engine coupled to every rank of a tectonic model.

:class:`RootSurface` runs a :class:`~.engines.SurfaceEngine` on rank 0. Rank 0
owns all surface nodes and the other ranks own none, so the velocity is sampled
at points held by rank 0 and the transfer to the tectonic mesh sends every
query to rank 0. The engine can also be a
:class:`~.bridge.EngineClient`: then it runs in another Python environment and
rank 0 talks to it through a socket (``placement="remote"``).
"""

import sys

import numpy as np

import underworld3 as uw

from .bridge import EngineClient
from .engines import load_engine
from .protocol import SurfaceModel
from .transfer import _raise_on_every_rank


class RootSurface(SurfaceModel):
    """A serial surface engine on rank 0 (or behind a bridge), as a :class:`SurfaceModel`.

    Every call to the engine is made on rank 0; if it raises there, every rank
    raises (a RuntimeError off rank 0), so no rank is left waiting for rank 0.
    An engine may declare its ``geometry`` and ``radius``; by default it is a
    ``"box"``.

    Parameters
    ----------
    build_engine : callable
        Called on rank 0 only; returns the engine (or a bridge client to it).
    placement : {"root", "remote"}
    fixed_boundary : bool
        Keep the engine's base-level nodes at their elevation during :meth:`move`.

    See Also
    --------
    from_engine : the engine by name, in this process or in another Python.
    """

    geometry = "box"

    def __init__(self, build_engine, placement="root", fixed_boundary=True):
        if placement not in ("root", "remote"):
            raise ValueError(f"RootSurface runs on rank 0 ('root') or behind a bridge ('remote'), "
                             f"not {placement!r}")
        self.placement = placement
        self.fixed_boundary = fixed_boundary
        self.engine, error = None, None
        if uw.mpi.rank == 0:
            try:
                self.engine = build_engine()
            except Exception as caught:
                error = caught
        _raise_on_every_rank(error, "the surface engine failed to start")
        layout = self._on_root(
            lambda engine: (bool(engine.advects), getattr(engine, "geometry", self.geometry),
                            getattr(engine, "radius", self.radius)), None)
        self.advects, self.geometry, self.radius = uw.mpi.comm.bcast(layout, root=0)
        if self.geometry not in ("box", "sphere") or (self.geometry == "sphere" and self.radius is None):
            raise ValueError(f"the surface engine declares geometry {self.geometry!r} with radius "
                             f"{self.radius!r}: RootSurface needs a 'box', or a 'sphere' with a radius")

    @classmethod
    def from_engine(cls, engine, engine_arguments, placement="root", python=None,
                    fixed_boundary=True, timeout=None):
        r"""A :class:`RootSurface` running the engine ``engine``, here or in another Python.

        Parameters
        ----------
        engine : str
            A registered engine (:data:`~.engines.ENGINES`) or ``"path/to/file.py:ClassName"``.
        engine_arguments : callable
            Called on rank 0 only; returns the engine's constructor arguments as a dict.
        placement : {"root", "remote"}
            Run the engine in this process (rank 0), or in a server process
            started with ``python`` (:class:`~.bridge.EngineClient`).
        python : str or list of str, optional
            The Python executable (or command) of the remote engine; by default this one.
        fixed_boundary : bool
            As for :class:`RootSurface`.
        timeout : float, optional
            Seconds to wait for each reply of a remote engine.

        Examples
        --------
        >>> def arguments():
        ...     points, cells, fixed = box_triangulation((0, 1e5, 0, 5e4), 2e3)
        ...     return dict(points=points, cells=cells, fixed=fixed, elevation=np.zeros(len(points)),
        ...                 rivers=StreamPower(K=1e-5))
        >>> surface = RootSurface.from_engine("fastscape", arguments, placement="remote",
        ...                                   python="/opt/fastscape-env/bin/python")
        """
        if placement == "remote":
            # None must leave EngineClient's own reply timeout in place, or a stalled server goes unnoticed
            client_options = {} if timeout is None else {"timeout": timeout}

            def build_engine():
                return EngineClient(engine, engine_arguments(), python=python or sys.executable,
                                    **client_options)
        else:
            def build_engine():
                return load_engine(engine)(**engine_arguments())
        return cls(build_engine, placement=placement, fixed_boundary=fixed_boundary)

    def _on_root(self, call, default):
        """``call(engine)`` on rank 0 and ``default`` elsewhere (collective)."""
        result, error = default, None
        if self.engine is not None:
            try:
                result = call(self.engine)
            except Exception as caught:
                error = caught
        _raise_on_every_rank(error, "the surface engine failed")
        return result

    def _empty_points(self):
        # ranks without the engine still need the right number of columns for gathers and locators
        return np.zeros((0, 3 if self.geometry == "sphere" else 2))

    def node_coordinates(self):
        return self.engine.points if self.engine else self._empty_points()

    def elevation(self):
        return self._on_root(lambda engine: engine.elevation, np.zeros(0))

    def _store_elevation(self, h):
        self._on_root(lambda engine: engine.set_elevation(h), None)

    def node_area(self):
        return self.engine.node_area if self.engine else np.zeros(0)

    def fixed_nodes(self):
        return self.engine.fixed if self.engine else np.zeros(0, dtype=bool)

    def triangulation(self):
        if self.engine:
            return self.engine.points, self.engine.cells
        return self._empty_points(), np.zeros((0, 3), dtype=np.int64)

    def to_triangulation(self, values):
        # rank 0 owns every node and holds every cell: the two layouts are the same
        return np.asarray(values, dtype=float)

    def _advect(self, v_h, dt):
        self._on_root(lambda engine: engine.advect(v_h, dt), None)

    def output_fields(self):
        # an engine named by path need not subclass SurfaceEngine, so output_fields() is optional
        return self._on_root(lambda engine: engine.output_fields() if hasattr(engine, "output_fields") else {}, {})

    def _run_processes(self, dt):
        return uw.mpi.comm.bcast(self._on_root(lambda engine: engine.run(dt), None), root=0)

    def close(self):
        """Stop a remote engine (no effect on a local one)."""
        # an engine named by path need not subclass SurfaceEngine, so close() is optional
        if self.engine and hasattr(self.engine, "close"):
            self.engine.close()
