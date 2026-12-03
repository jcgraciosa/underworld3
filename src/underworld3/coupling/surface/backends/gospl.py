r"""goSPL (Salles et al.) as a distributed surface-process backend.

goSPL partitions its own DMPlex of the surface (ParMETIS, prefix ``gospl_``)
over ``COMM_WORLD``, which must therefore be underworld3's communicator, and
runs on every rank ("distributed" placement). :func:`build` writes its mesh
(``.npz``) and input (``.yml``) into a run directory that every rank must see.

Owned nodes are the vertices goSPL gives this rank, in the order of its global
vectors (``hGlobal``); the transfer layout adds one layer of ghosts. By default
:meth:`move` uses the coupler's semi-Lagrangian step. ``native_advection=True``
uses goSPL's finite-volume schemes, which also carry its cumulative erosion,
soil and stratigraphy, but diffuse and lag a bump even at half a cell per step.

The processes map onto goSPL's input as follows.

* :class:`~..processes.StreamPower`: ``spl: K, m, n, d, G`` and
  ``domain: flowdir`` = ``receivers`` (1 to 6). goSPL's pit and marine
  deposition are off, so sediment not deposited by ``G`` leaves the surface.
  goSPL caps :math:`G\,A_i/Q_i` at 0.99; at a headwater :math:`Q_i = P A_i`,
  so :func:`build` refuses :math:`G \ge 0.99 \min P`. goSPL scales the
  incision by :math:`\delta/(\delta + \ell)`, :math:`\delta` the drop to the
  receiver, so as not to cut flats; :math:`\ell` (0.01 m in goSPL) is set to
  ``1e-6`` of the initial relief, so it does not depend on the units.
* :class:`~..processes.HillslopeDiffusion`: ``diffusion: hillslopeKa`` and
  ``hillslopeKm`` = ``kappa``.
* the rain: ``climate: uniform``, or a map for a function of the nodes.

A box is the hex lattice of :func:`~..engines.geometry.box_triangulation`, with
fixed base-level edges (``bc: 'ffff'``), fixed ends and walls along :math:`y`
(``'wfwf'``, ``base_level="ends"``), or walls (``'wwww'``, ``base_level="none"``). It has no obtuse triangle, so goSPL's Voronoi areas
tile the box, as the budgets need. A sphere is the convex hull of a Fibonacci
lattice, with ``sea_level`` as goSPL's sea level.

goSPL holds :math:`h - \text{datum}`, the datum being the
:func:`~..engines.geometry.elevation_datum` of the base level when the surface is
built, so goSPL's absolute sentinels and tolerances act alike at any height
(:math:`z \approx 2.9\times 10^6` erodes as :math:`z \approx 0`). The coupler
only sees the absolute elevation.

The budget comes from goSPL's own records: ``eroded`` and ``deposited`` from
its fluvial rate ``Eb`` (net per node when ``G > 0``: ``accounting = "net"``),
and ``hillslope_outflow`` from the rest of its cumulative record ``cumED``.

This needs the goSPL fork with the coupling patches (see its ``UW3_COUPLING.md``).
goSPL keeps the mesh in its Fortran module, so a process holds one live goSPL
surface: building another retires the previous one. By default the run
directory is new, and :meth:`GosplSurface.close` removes it. goSPL is GPL-3.0
and is not a dependency of underworld3.
"""

import importlib.machinery
import importlib.util
import numbers
import os
import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np

import underworld3 as uw

from ..engines.geometry import base_level_nodes, box_triangulation, elevation_datum, sphere_triangulation
from ..processes import HillslopeDiffusion, StreamPower
from ..protocol import SurfaceModel, _allmax, _allsum, _require_distributed

# goSPL tabulates its forcing up to the YAML end time; the coupler drives the clock, so it only bounds the run.
_END_TIME = 1.0e20
# Sea level of a surface without a sea, from the datum: far below the surface, above goSPL's sentinels (<= -1e6)
_NO_SEA = -1.0e5
# goSPL caps its deposition coefficient G A / Q here (SPL._getEroDepRate)
_DEPOSITION_CAP = 0.99
_ADVECTION_SCHEMES = ("upwind", "iioe1", "iioe2")
# goSPL's finite-volume advection lags beyond this many cells per step, so a native interval is sub-stepped
_NATIVE_CELLS_PER_STEP = 0.5
# Flat-limiter scale relative to the initial relief: small enough to leave the stream-power law intact
_LIMITER_PER_RELIEF = 1.0e-6
_MAX_RECEIVERS = 6
# goSPL's edge conditions [North, East, South, West] of each base level of a box: f fixed, w wall
_EDGE_CONDITIONS = {"edges": "ffff", "ends": "wfwf", "none": "wwww"}

#: the GosplSurface whose mesh goSPL's Fortran module holds
_live = None


def available():
    """``(ok, reason)``: whether goSPL and its compiled extension are installed (goSPL is not imported)."""
    spec = importlib.util.find_spec("gospl")
    if spec is None:
        return False, "goSPL is not importable: build the fork into a directory on PYTHONPATH"
    if spec.origin is None:
        locations = list(spec.submodule_search_locations or [])
        return False, (f"'gospl' resolves to a source directory without the package ({locations}): "
                       "run from another working directory")
    package = Path(spec.origin).parent
    if not any(package.glob(f"_fortran*{suffix}") for suffix in importlib.machinery.EXTENSION_SUFFIXES):
        return False, f"goSPL at {package} has no compiled _fortran extension"
    return True, f"goSPL from {package}"


class GosplSurface(SurfaceModel):
    r"""A goSPL ``Model`` as a :class:`SurfaceModel`.

    Parameters
    ----------
    model : gospl.model.Model
        Built with no ``tectonics`` events: :meth:`move` applies the tectonics.
    geometry : {"box", "sphere"}
    radius : float, optional
        Radius of a spherical surface.
    sea_level : float, optional
        On a sphere, the nodes at or below it are base level.
    fixed_boundary : bool
        Keep the base-level nodes at their elevation during :meth:`move`.
    native_advection : bool
        Advect with goSPL's finite-volume scheme (sub-stepped to at most half
        the shortest edge per step) instead of the coupler's semi-Lagrangian
        step; see the module notes on its diffusion.
    datum : float
        The elevation goSPL's zero stands for (see :func:`write_inputs`).
    workdir : str or Path, optional
        The run directory.
    temporary : bool
        :meth:`close` removes ``workdir``.
    """

    placement = "distributed"

    def __init__(self, model, geometry="box", radius=None, sea_level=None, fixed_boundary=True,
                 native_advection=False, datum=0.0, workdir=None, temporary=False):
        global _live
        from mpi4py import MPI

        self.model = model
        self.datum = float(datum)
        self.workdir = workdir
        self._temporary = bool(temporary)
        self.geometry = geometry
        self.radius = radius
        self.sea_level = sea_level
        self.fixed_boundary = bool(fixed_boundary)
        self.advects = bool(native_advection)
        self._owned = np.asarray(model.glIDs)
        self._edges = np.isin(self._owned, model.outletIDs) if geometry == "box" else None
        self._owned_vector = model.hGlobal.duplicate()
        self._local_vector = model.hLocal.duplicate()
        cells = np.asarray(model.lcells, dtype=np.int64)
        corners = model.lcoords[cells]
        edges = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2)
        self._shortest_edge = uw.mpi.comm.allreduce(float(edges.min()) if edges.size else np.inf, op=MPI.MIN)
        _live = self

    def node_coordinates(self):
        coords = self.model.lcoords[self._owned]
        return coords[:, :2].copy() if self.geometry == "box" else coords.copy()

    def elevation(self):
        return self.model.hGlobal.getArray() + self.datum

    def _store_elevation(self, h):
        self.model.hGlobal.setArray(np.asarray(h, dtype=float) - self.datum)
        self.model.dm.globalToLocal(self.model.hGlobal, self.model.hLocal)

    def node_area(self):
        return self.model.larea[self._owned].copy()

    def fixed_nodes(self):
        if self.geometry == "box":
            return self._edges.copy()
        if self.sea_level is None:
            return np.zeros(self._owned.size, dtype=bool)
        return self.elevation() <= self.sea_level

    def triangulation(self):
        coords = self.model.lcoords[:, :2] if self.geometry == "box" else self.model.lcoords
        return coords.copy(), np.asarray(self.model.lcells, dtype=np.int64)

    def to_triangulation(self, values):
        self._owned_vector.setArray(np.asarray(values, dtype=float))
        self.model.dm.globalToLocal(self._owned_vector, self._local_vector)
        return self._local_vector.getArray().copy()

    def output_fields(self):
        """goSPL's records: its flow accumulation (the discharge) and fluvial rate (deposition positive)."""
        model = self.model
        if model.fast:
            # no processes: goSPL routes no water
            return {}
        return {"discharge": model.FAG.getArray().copy(), "erosion_deposition_rate": model.Eb.getArray().copy()}

    def checkpoint_state(self):
        model = self.model
        # tNow and dt: goSPL refuses a step past its YAML end and rebuilds the operators of a new dt
        return {"h": model.hGlobal.getArray().copy(), "cumED": model.cumED.getArray().copy(),
                "tNow": float(model.tNow), "dt": float(model.dt), "time": float(getattr(self, "time", 0.0))}

    def restore_state(self, state):
        self._check_live()
        model = self.model
        model.hGlobal.setArray(np.asarray(state["h"], dtype=float))
        model.dm.globalToLocal(model.hGlobal, model.hLocal)
        model.cumED.setArray(np.asarray(state["cumED"], dtype=float))
        model.dm.globalToLocal(model.cumED, model.cumEDLocal)
        model.tNow = float(state["tNow"])
        model.dt = float(state["dt"])
        self.time = float(state["time"])

    def _run_processes(self, dt):
        self._check_live()
        model = self.model
        cumulative = model.cumED.getArray().copy()
        model.advance(dt)
        # goSPL's records of the step: Eb, the fluvial rate (deposition positive), and cumED, every process
        recorded = model.cumED.getArray() - cumulative
        fluvial = np.zeros_like(recorded) if model.fast else model.Eb.getArray() * dt
        creeps = model.Cda > 0.0 or model.Cdm > 0.0
        hillslope = recorded - fluvial if creeps else np.zeros_like(recorded)
        area = self.node_area()
        return {"eroded": _allsum(float(np.sum(np.maximum(-fluvial, 0.0) * area))),
                "deposited": _allsum(float(np.sum(np.maximum(fluvial, 0.0) * area))),
                "hillslope_outflow": _allsum(float(-np.sum(hillslope * area))),
                "filled": 0.0,
                "accounting": "net" if model.fDepa > 0.0 else "gross"}

    def _advect(self, v_h, dt):
        self._check_live()
        v = np.asarray(v_h, dtype=float)
        if self.geometry == "box":
            v = np.column_stack((v[:, 0], v[:, 1], np.zeros(v.shape[0])))
        speed = _allmax(float(np.linalg.norm(v, axis=1).max()) if v.size else 0.0)
        substeps = max(1, int(np.ceil(speed * dt / (_NATIVE_CELLS_PER_STEP * self._shortest_edge))))
        self.model.setTectonics(velocity=v)
        for _ in range(substeps):
            self.model.advect(dt / substeps)
        # the steps of erode() must not advect again
        self.model.setTectonics()

    def _check_live(self):
        if _live is not self:
            raise RuntimeError("another goSPL surface was built in this process since this one; "
                               "goSPL holds one mesh per process")

    def close(self):
        """Free goSPL's PETSc objects (collective); the surface cannot be used afterwards."""
        global _live
        self._owned_vector.destroy()
        self._local_vector.destroy()
        self.model.destroy()
        if _live is self:
            _live = None
        if self._temporary:
            # every rank is done with the files once goSPL's objects are destroyed
            uw.mpi.comm.barrier()
            if uw.mpi.rank == 0:
                # close() must not fail on rank 0 alone: a directory that resists is left behind
                shutil.rmtree(self.workdir, ignore_errors=True)


def _yaml_float(value):
    """A float that YAML 1.1 and 1.2 both read as a float (a dot and a signed exponent)."""
    text = repr(float(value))
    if not np.isfinite(float(value)):
        raise ValueError(f"goSPL input values must be finite, got {value}")
    mantissa, _, exponent = text.partition("e")
    if "." not in mantissa:
        mantissa += ".0"
    return mantissa + ("e" + exponent if exponent else "")


def _yaml_string(text):
    return "'" + str(text).replace("'", "''") + "'"


def _rain_entry(rain, points, mesh):
    """The ``climate`` event of ``rain``, and the values of a rain map (or None)."""
    if isinstance(rain, numbers.Real):
        if rain < 0.0:
            raise ValueError(f"rain must be non-negative, got {rain}")
        return f"uniform: {_yaml_float(rain)}", None
    if callable(rain):
        values = np.asarray(rain(points), dtype=float).reshape(-1)
        if values.size != points.shape[0] or np.any(values < 0.0):
            raise ValueError("rain(points) must give one non-negative value per node")
        return f"map: [{_yaml_string(mesh)}, 'rain']", values
    raise TypeError(f"rain must be a number or a function of the node coordinates, got {type(rain).__name__}")


def write_inputs(surface, workdir, rivers=None, hillslope=None, rain=1.0, advect="iioe2", dt=1.0,
                 spl_limiter=None):
    r"""Write goSPL's mesh and input for ``surface`` into ``workdir`` (serial; no goSPL needed).

    Parameters
    ----------
    surface : BoxSurface or SphereSurface
    workdir : str or Path
        Run directory, created if needed; the output goes to ``workdir/output``.
    rivers : StreamPower, optional
    hillslope : HillslopeDiffusion, optional
    rain : float or callable
        Rain rate, or ``rain(points) -> P`` (points as in ``surface.initial_elevation``).
    advect : {"upwind", "iioe1", "iioe2"}
        goSPL's advection scheme.
    dt : float
        goSPL's initial time step (each interval passes its own).
    spl_limiter : float, optional
        Elevation scale of goSPL's flat limiter (``spl: limiter``); default
        ``1e-6`` of the initial relief.

    Returns
    -------
    path : Path
        The YAML input file.
    datum : float
        The elevation goSPL's zero stands for: the mesh holds
        :math:`h - \text{datum}`, with the datum the
        :func:`~..engines.geometry.elevation_datum` of the base-level nodes
        (the edges of a box, the sea floor of a sphere).
    """
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    mesh = workdir / "surface"

    if surface.geometry == "box":
        points, cells, _ = box_triangulation(surface.extent, surface.resolution, lattice="hex")
        elevation = surface.initial_elevation(points)
        coords = np.column_stack((points, np.zeros(points.shape[0])))
        base = base_level_nodes(points, surface.extent, surface.base_level)
    else:
        coords, cells = sphere_triangulation(surface.radius, surface.resolution)
        points = coords
        elevation = surface.initial_elevation(coords)
        base = (elevation <= surface.sea_level if surface.sea_level is not None
                else np.zeros(elevation.size, dtype=bool))
    if np.unique(cells).size != coords.shape[0]:
        raise RuntimeError("the surface triangulation leaves nodes out of every cell")
    datum = elevation_datum(elevation, base)
    relative = elevation - datum
    if surface.geometry == "sphere" and surface.sea_level is not None:
        sea_level = float(surface.sea_level) - datum
    else:
        sea_level = _NO_SEA
        if relative.min() <= sea_level:
            raise ValueError(f"goSPL's sea of a surface without a sea lies {-_NO_SEA:g} below the datum "
                             f"({datum:g}); this surface reaches {-relative.min():g} below it")
    climate, rain_map = _rain_entry(rain, points, mesh)
    driest = float(rain) if rain_map is None else float(rain_map.min())
    if rivers is not None and rivers.G > 0.0 and rivers.G >= _DEPOSITION_CAP * driest:
        raise ValueError(f"goSPL caps G A / Q at {_DEPOSITION_CAP}, and Q = P A at a headwater: "
                         f"StreamPower.G = {rivers.G:g} must stay below {_DEPOSITION_CAP} times the "
                         f"lowest rain rate ({driest:g}) for goSPL's deposition to follow the law")

    arrays = {"v": coords, "c": cells.astype(np.int32), "z": relative}
    if rain_map is not None:
        arrays["rain"] = rain_map
    np.savez(f"{mesh}.npz", **arrays)

    domain = [f"npdata: [{_yaml_string(mesh)}, 'v', 'c', 'z']",
              f"flowdir: {int(rivers.receivers) if rivers is not None else 1}",
              "seadepo: False",
              "nodep: True",
              f"advect: {_yaml_string(advect)}"]
    if surface.geometry == "box":
        domain.append(f"bc: {_yaml_string(_EDGE_CONDITIONS[surface.base_level])}")
    else:
        domain.append(f"radius: {_yaml_float(surface.radius)}")
    if rivers is None and hillslope is None:
        # no processes: goSPL skips its flow routing too
        domain.append("fast: True")

    if spl_limiter is None:
        relief = float(np.ptp(relative))
        # a flat start has no scale of its own: any small positive value leaves the law intact
        spl_limiter = _LIMITER_PER_RELIEF * relief if relief > 0.0 else _LIMITER_PER_RELIEF
    if not spl_limiter > 0.0:
        raise ValueError(f"spl_limiter must be positive, got {spl_limiter}")
    spl = {"K": 0.0, "m": 0.5, "n": 1.0, "d": 0.0, "G": 0.0}
    if rivers is not None:
        spl = {"K": rivers.K, "m": rivers.m, "n": rivers.n, "d": rivers.d, "G": rivers.G}
    spl["limiter"] = spl_limiter

    lines = ["name: underworld3 surface coupling", "", "domain:"]
    lines += [f"    {entry}" for entry in domain]
    lines += ["", "time:", f"    start: {_yaml_float(0.0)}", f"    end: {_yaml_float(_END_TIME)}",
              f"    tout: {_yaml_float(_END_TIME)}", f"    dt: {_yaml_float(dt)}", "", "spl:"]
    lines += [f"    {key}: {_yaml_float(value)}" for key, value in spl.items()]
    if hillslope is not None:
        lines += ["", "diffusion:", f"    hillslopeKa: {_yaml_float(hillslope.kappa)}",
                  f"    hillslopeKm: {_yaml_float(hillslope.kappa)}"]
    lines += ["", "sea:", f"    position: {_yaml_float(sea_level)}",
              "", "climate:", f"    - start: {_yaml_float(0.0)}", f"      {climate}",
              "", "output:", f"    dir: {_yaml_string(workdir / 'output')}", "    makedir: False", ""]
    path = workdir / "surface.yml"
    path.write_text("\n".join(lines))
    return path, datum


def _check_processes(surface, rivers, hillslope, advect):
    if surface.geometry not in ("box", "sphere"):
        raise TypeError(f"goSPL runs on a BoxSurface or a SphereSurface, got {type(surface).__name__}")
    if rivers is not None and not isinstance(rivers, StreamPower):
        raise TypeError(f"goSPL's fluvial process is StreamPower, got {type(rivers).__name__}")
    if hillslope is not None and not isinstance(hillslope, HillslopeDiffusion):
        raise TypeError(f"goSPL's hillslope process is HillslopeDiffusion, got {type(hillslope).__name__}")
    if advect not in _ADVECTION_SCHEMES:
        raise ValueError(f"goSPL's advection scheme must be one of {_ADVECTION_SCHEMES}, got {advect!r}")
    if surface.geometry == "box" and surface.base_level not in _EDGE_CONDITIONS:
        raise ValueError(f"goSPL: a box's base_level must be 'edges', 'ends' or 'none', got {surface.base_level!r}")
    if rivers is not None:
        if surface.geometry == "box" and surface.base_level == "none":
            raise ValueError("goSPL: rivers need a base level for water and sediment to leave the box "
                             "(base_level='edges' or 'ends')")
        if int(rivers.receivers) != rivers.receivers or not 1 <= rivers.receivers <= _MAX_RECEIVERS:
            raise ValueError(f"goSPL: StreamPower.receivers must be an integer from 1 to {_MAX_RECEIVERS}, "
                             f"got {rivers.receivers!r}")
        if rivers.K < 0.0 or rivers.G < 0.0:
            raise ValueError("StreamPower.K and StreamPower.G must be non-negative")
    if hillslope is not None and hillslope.kappa < 0.0:
        raise ValueError(f"HillslopeDiffusion.kappa must be non-negative, got {hillslope.kappa}")


def _check_communicator(comm):
    """Refuse a communicator that is not ``COMM_WORLD`` (goSPL partitions over ``COMM_WORLD``)."""
    from mpi4py import MPI

    if MPI.Comm.Compare(comm, MPI.COMM_WORLD) not in (MPI.IDENT, MPI.CONGRUENT):
        raise RuntimeError("goSPL partitions its mesh over COMM_WORLD: underworld3 must run on COMM_WORLD "
                           "(the same ranks, in the same order)")


def _check_visible(paths):
    """Raise on every rank unless every rank sees the files ``paths`` (collective)."""
    blind = uw.mpi.comm.allgather(not all(os.path.isfile(path) for path in paths))
    if any(blind):
        ranks = [rank for rank, missing in enumerate(blind) if missing]
        raise RuntimeError(f"goSPL's input {[str(path) for path in paths]} cannot be read on rank(s) {ranks}: "
                           "every rank reads it, so the run directory (workdir) must be on a filesystem "
                           "every rank sees")


def build(surface, rivers=None, hillslope=None, rain=1.0, workdir=None, advect="iioe2",
          dt=1.0, fixed_boundary=None, native_advection=False, spl_limiter=None, verbose=False,
          placement="distributed"):
    r"""goSPL on ``surface``, partitioned over every rank (collective).

    Parameters
    ----------
    surface : BoxSurface or SphereSurface
    rivers : StreamPower, optional
        ``G`` below 0.99 times the lowest rain rate (goSPL's deposition cap).
    hillslope : HillslopeDiffusion, optional
    rain : float or callable
        Rain rate :math:`P`, or ``rain(points) -> P`` at the nodes.
    workdir : str or Path, optional
        Run directory for goSPL's input files and output, relative to rank 0's
        working directory; it must be visible to every rank. goSPL replaces
        its ``output`` (announced with a warning if it exists). By default a
        new directory under rank 0's working directory, removed by
        :meth:`GosplSurface.close`.
    advect : {"upwind", "iioe1", "iioe2"}
        goSPL's advection scheme, with ``native_advection``.
    dt : float
        goSPL's initial time step; every interval passes its own.
    fixed_boundary : bool, optional
        Default: True in a box (the edges), False on a sphere, where the
        base-level nodes are the sea floor and move with the tectonics.
    native_advection : bool
        See :class:`GosplSurface`.
    spl_limiter : float, optional
        Elevation scale of goSPL's flat limiter; default ``1e-6`` of the
        initial relief.
    verbose : bool
        goSPL's own progress messages.
    placement : {"distributed"}
        The only placement of goSPL; accepted so every backend takes it.

    Returns
    -------
    GosplSurface
    """
    _require_distributed("goSPL", placement)
    comm = uw.mpi.comm
    _check_communicator(comm)
    _check_processes(surface, rivers, hillslope, advect)

    inputs = error = None
    if comm.rank == 0:
        try:
            if workdir is None:
                run_directory = tempfile.mkdtemp(prefix="gospl_surface_", dir=os.getcwd())
            else:
                run_directory = os.path.abspath(workdir)
                if os.path.exists(os.path.join(run_directory, "output")):
                    warnings.warn(f"goSPL deletes {os.path.join(run_directory, 'output')} and writes its "
                                  "output there", stacklevel=2)
            path, datum = write_inputs(surface, run_directory, rivers, hillslope, rain, advect, dt, spl_limiter)
            inputs = (run_directory, str(path), str(path.with_name("surface.npz")), datum)
        except Exception as exc:  # re-raised on every rank below, so no rank waits for rank 0
            error = exc
    inputs, error = comm.bcast((inputs, error), root=0)
    if error is not None:
        raise error
    run_directory, path, mesh, datum = inputs
    # a rank that cannot read the input would fail alone inside Model() and leave the others waiting
    _check_visible([path, mesh])

    from gospl.model import Model

    if not hasattr(Model, "advance") or not hasattr(Model, "setTectonics"):
        raise ImportError("this goSPL lacks the coupling patches (Model.advance, setTectonics, advect): "
                          "install the fork described in its UW3_COUPLING.md")
    model = Model(path, verbose=verbose, showlog=False, abort_on_error=False)
    if fixed_boundary is None:
        fixed_boundary = surface.geometry == "box"
    sea_level = surface.sea_level if surface.geometry == "sphere" else None
    return GosplSurface(model, geometry=surface.geometry, radius=surface.radius, sea_level=sea_level,
                        fixed_boundary=fixed_boundary, native_advection=native_advection, datum=datum,
                        workdir=run_directory, temporary=workdir is None)
