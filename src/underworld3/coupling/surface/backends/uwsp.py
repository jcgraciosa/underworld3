r"""uwsp (Quagmire flow routing on underworld3) as a surface-process backend.

uwsp runs on an underworld3 surface mesh, partitioned by underworld3 over the
ranks of the tectonic model ("distributed" placement): each rank routes water
and sediment over its part of the surface. The nodes, their areas and the
transfer layout are the surface mesh's own (:class:`~..protocol.MeshSurface`),
so only uwsp's public API is used.

The processes map onto uwsp as follows.

* :class:`~..processes.StreamPower` is
  :class:`uwsp.ErosionDepositionPrecipitation`,
  :math:`E = K P^d Q^m S^n` with the deposition of Yuan et al. (2019) for
  :math:`G > 0`; ``receivers`` is Quagmire's ``downhill_neighbours``.
* :class:`~..processes.HillslopeDiffusion` is :class:`underworld3.systems.Diffusion`
  acting on ``Quagmire.topography``, with the base level as a Dirichlet condition.

A box is an :func:`underworld3.meshing.UnstructuredSimplexBox` whose edges are
the outflow boundary (uwsp's ``All_Boundaries`` convention), or only its
``Left`` and ``Right`` edges with ``base_level="ends"``; a sphere is an
:func:`underworld3.meshing.SphericalManifold` with the sea level as Quagmire's
``base_level``.

Quagmire holds :math:`h - \text{datum}`, with the :func:`~..engines.geometry.elevation_datum`
of the base level: the diffusion solve's tolerance is relative to the topography, so
its error would otherwise grow with the height of the surface.
"""

import importlib.util
import numbers

import numpy as np
import sympy

import underworld3 as uw

from ..engines.geometry import round_datum
from ..processes import HillslopeDiffusion, StreamPower
from ..protocol import MeshSurface, _allmax, _allsum, _require_distributed

# A sub-step is this fraction of the erosion model's stability estimate (uwsp's choice).
_SAFETY = 0.5
# Rate floor of estimate_dt, as a fraction of relief / interval: uwsp's own (1e-6) is absolute,
# in metres per year, and in seconds it alone set the sub-step.
_RATE_FLOOR = 1.0e-6
_FILL_PASSES = 50
_MAX_SUBSTEPS = 100000
_FILL_MODES = (False, "routing", "surface")
# Quagmire's outflow boundaries for each base level of a box (UnstructuredSimplexBox labels); None: its default
_OUTFLOW = {"edges": None, "ends": ["Left", "Right"], "none": []}


def available():
    """``(ok, reason)``: whether uwsp can be imported here (it is not imported)."""
    spec = importlib.util.find_spec("uwsp")
    if spec is None:
        return False, "uwsp is not importable: put the uwsp repository on PYTHONPATH"
    return True, f"uwsp from {spec.origin}"


class UwspSurface(MeshSurface):
    r"""A :class:`uwsp.Quagmire` surface: a :class:`MeshSurface` on its ``topography``.

    Parameters
    ----------
    sp : uwsp.Quagmire
        The surface: a 2-D mesh in :math:`(x, y)` for ``geometry="box"``, a
        sphere of radius ``radius`` for ``"sphere"``. Its ``topography`` is the
        elevation (see :mod:`..protocol` for the conventions).
    erosion : uwsp.ErosionDepositionPrecipitation, optional
        The fluvial model on ``sp``, with zero uplift (:meth:`move` applies it).
    kappa : float
        Hillslope diffusivity; 0 for none.
    geometry : {"box", "sphere"}
    radius : float, optional
        Radius of a spherical surface.
    fixed_boundary : bool
        Keep the base-level nodes at their elevation: no uplift, advection or
        diffusion there.
    fill_pits : {"routing", "surface", False}
        How closed depressions are treated when ``erosion`` is set.

        * ``"routing"``: the rivers flow over the swamp-filled surface, but the
          topography changes only by erosion and deposition, so mass is
          conserved; a lake floor rises by deposition, and is not trimmed if
          that takes it past the water level.
        * ``"surface"``: the topography itself is filled at the start of the
          interval and after every sub-step; the volume added is reported as
          ``filled`` in the budget.
        * ``False``: no filling; explicit stream power then keeps deepening pits.
    max_substep : float, optional
        Upper bound of the sub-steps, which are also limited to half of the
        erosion model's stability estimate (re-evaluated every sub-step). The
        estimate ignores rates that would change :math:`h` by less than 1e-6 of
        the relief over the interval, so it does not depend on the units.
    diffusion_tolerance : float
        Solver tolerance of the hillslope diffusion; tight, so that the result
        depends on the number of ranks only through round-off.
    order : {1, 2}
        Departure points of the semi-Lagrangian advection (``departure_order``).
    datum : float
        The elevation ``sp.topography``'s zero stands for (see the module notes).
    outflow : sequence of str, optional
        The boundaries through which water leaves, as given to ``sp``
        (``outflow_boundaries``); default as Quagmire's: the ``Outflow``
        boundary of a mesh built from points, otherwise every external boundary.
    """

    def __init__(self, sp, erosion=None, kappa=0.0, geometry="box", radius=None,
                 fixed_boundary=True, fill_pits="routing", max_substep=None,
                 diffusion_tolerance=1.0e-10, order=2, datum=0.0, outflow=None):
        if geometry not in ("box", "sphere"):
            raise ValueError(f"geometry must be 'box' or 'sphere', got {geometry!r}")
        if geometry == "sphere" and radius is None:
            raise ValueError("a spherical surface needs its radius")
        if fill_pits is True:
            fill_pits = "surface"
        if fill_pits not in _FILL_MODES and fill_pits is not None:
            raise ValueError(f"fill_pits must be 'routing', 'surface' or False, got {fill_pits!r}")
        if order not in (1, 2):
            raise ValueError(f"order must be 1 or 2, got {order!r}")
        uplift = getattr(erosion, "uplift", 0.0)
        if not (np.isscalar(uplift) and uplift == 0.0):
            raise ValueError("the erosion model's uplift must be 0: move() applies the uplift")

        outflow = _outflow_labels(sp.mesh, outflow)
        super().__init__(sp.topography, datum=datum, base_level=outflow)
        self.sp = sp
        self.erosion = erosion
        self.geometry = geometry
        self.radius = radius
        self.fixed_boundary = bool(fixed_boundary)
        self.fill_pits = fill_pits or False
        self.max_substep = max_substep
        self.departure_order = order

        self.hillslope = None
        self._h_base = None
        self._min_rate = 0.0
        if kappa > 0.0:
            self.hillslope = uw.systems.Diffusion(sp.mesh, sp.topography, theta=sympy.Rational(1, 2))
            self.hillslope.constitutive_model = uw.constitutive_models.DiffusionModel
            self.hillslope.constitutive_model.Parameters.diffusivity = sympy.nsimplify(kappa, rational=True)
            self.hillslope.tolerance = diffusion_tolerance
            if self.fixed_boundary and outflow:
                self._h_base = uw.discretisation.MeshVariable("h_base", sp.mesh, 1, degree=1)
                for label in outflow:
                    self.hillslope.add_dirichlet_bc([self._h_base.sym[0]], label)

    def fixed_nodes(self):
        return self._local_fixed()[self.topology.owned]

    def _local_fixed(self):
        """Quagmire's base-level nodes, ghosts included: the outflow boundary and, with a base level, the sea."""
        return np.asarray(self.sp.mask.array[:, 0, 0]) < 0.5

    def _run_processes(self, dt):
        r"""Sub-steps of stream power, then hillslope creep, over ``dt``.

        The budget is ``gross``: ``eroded`` and ``deposited`` add up the rates
        of every sub-step (a node can lose and gain in one), ``hillslope_outflow``
        is what creep carries through the base level, ``filled`` what pit filling adds.
        """
        sp = self.sp
        budget = {"substeps": 0, "eroded": 0.0, "deposited": 0.0, "hillslope_outflow": 0.0,
                  "filled": 0.0, "accounting": "gross"}
        if self.erosion is None and self.hillslope is None:
            return budget
        h0 = self._local_height()
        self._min_rate = _RATE_FLOOR * self._relief() / dt
        fixed = self._local_fixed() if self.fixed_boundary else np.zeros(h0.size, dtype=bool)
        if self._h_base is not None:
            self._h_base.array[:, 0, 0] = h0
        filling = self.erosion is not None and self.fill_pits == "surface"
        if filling:
            budget["filled"] += self._fill_surface(h0, fixed)

        elapsed = 0.0
        while elapsed < dt * (1.0 - 1.0e-12):
            if self.erosion is not None:
                step, eroded, deposited = self._erode_substep(dt - elapsed)
                budget["eroded"] += eroded
                budget["deposited"] += deposited
            else:
                step = min(dt - elapsed, self._stable_step())
            if self.hillslope is not None:
                # creep conserves volume except through the Dirichlet base level
                before = self._local_volume()
                sp.diffuse(self.hillslope, step)
                budget["hillslope_outflow"] += before - self._local_volume()
            self._restore_base_level(h0, fixed)
            if filling:
                budget["filled"] += self._fill_surface(h0, fixed)
            elapsed += step
            budget["substeps"] += 1
            if budget["substeps"] > _MAX_SUBSTEPS:
                raise RuntimeError(f"uwsp: more than {_MAX_SUBSTEPS} sub-steps in an interval of {dt}")
        for key in ("eroded", "deposited", "hillslope_outflow"):
            budget[key] = _allsum(budget[key])
        return budget

    def output_fields(self):
        """uwsp's discharge and the erosion and deposition rates of the last sub-step."""
        if self.erosion is None:
            return {}
        return {"discharge": self._owned_values(self.erosion.discharge),
                "erosion_rate": self._owned_values(self.erosion.erosion_rate),
                "deposition_rate": self._owned_values(self.erosion.deposition_rate)}

    def _owned_values(self, variable):
        return np.asarray(variable.array[:, 0, 0])[self.topology.owned]

    def _local_volume(self):
        return float(np.sum(self._height() * self.node_area()))

    def _relief(self):
        """Elevation range over the whole surface (collective)."""
        h = self._height()
        top = _allmax(float(h.max()) if h.size else -np.inf)
        bottom = -_allmax(float(-h.min()) if h.size else -np.inf)
        return top - bottom

    def _write_height(self, values, rebuild=True):
        """:meth:`MeshSurface._write_height`; ``rebuild`` also refreshes the flow routing (collective)."""
        if rebuild:
            with self.sp.deform_topography():
                super()._write_height(values)
        else:
            super()._write_height(values)

    def _stable_step(self):
        limit = np.inf
        # no relief, no rates: estimate_dt would divide by zero
        if self.erosion is not None and self._min_rate > 0.0:
            estimate = _SAFETY * float(self.erosion.estimate_dt(min_rate=self._min_rate))
            if np.isfinite(estimate) and estimate > 0.0:
                limit = estimate
        if self.max_substep is not None:
            limit = min(limit, float(self.max_substep))
        return limit

    def _fill_pits(self):
        sp = self.sp
        ref = sp.base_level if sp.base_level is not None else -1.0e300
        # swamp fill only: uwsp's patch fill smooths over a node cloud cut at partition
        # seams, so its result would depend on the number of ranks
        for _ in range(_FILL_PASSES):
            if sp.identify_global_low_points(ref_height=ref) == 0:
                break
            sp.low_points_swamp_fill(ref_height=ref)

    def _fill_surface(self, h0, fixed):
        """Fill the topography's closed depressions, but not the base level; returns the volume added (collective)."""
        h_before = self._height()
        self._fill_pits()
        # the swamp fill can raise base-level nodes, which must keep their elevation
        self._restore_base_level(h0, fixed)
        return _allsum(float(np.sum((self._height() - h_before) * self.node_area())))

    def _restore_base_level(self, h0, fixed):
        """Put the ``fixed`` local nodes back at ``h0`` if anything moved them (collective)."""
        h = self._local_height()
        if _allmax(int(np.any(h[fixed] != h0[fixed]))):
            h[fixed] = h0[fixed]
            self._write_height(h, rebuild=self.erosion is not None)

    def _erode_substep(self, remaining):
        """One mid-point step of stream power, at most ``remaining`` long.

        Returns the step and this rank's ``(eroded, deposited)`` volumes.
        """
        routing = self.fill_pits == "routing"
        if routing:
            h_true = self._local_height()
            self._fill_pits()
            h_filled = self._local_height()
        # estimated on the surface the rivers run over: filling joins the pits' small
        # catchments into large ones, whose discharge needs a much shorter step
        step = min(remaining, self._stable_step())
        self.erosion.solve(timestep=step)
        # the rates are those of the mid-point evaluation, which made the step
        area = self.node_area()
        eroded = step * float(np.sum(self._owned_values(self.erosion.erosion_rate) * area))
        deposited = step * float(np.sum(self._owned_values(self.erosion.deposition_rate) * area))
        if routing:
            self._write_height(h_true + (self._local_height() - h_filled))
        return step, eroded, deposited


def _surface_mesh(surface, cell_size):
    if surface.geometry == "box":
        x0, x1, y0, y1 = surface.extent
        return uw.meshing.UnstructuredSimplexBox(minCoords=(x0, y0), maxCoords=(x1, y1),
                                                 cellSize=cell_size, regular=False)
    return uw.meshing.SphericalManifold(radius=surface.radius, cellSize=cell_size)


def _outflow_labels(mesh, outflow):
    """The boundaries through which water leaves, as Quagmire chooses them (collective)."""
    if outflow is not None:
        return list(outflow)
    names = [b.name for b in mesh.boundaries]
    if "Outflow" in names:
        return ["Outflow"]
    if "All_Boundaries" in names and _allsum(int(mesh.topology.boundary_vertices("All_Boundaries").size)) > 0:
        return ["All_Boundaries"]
    return []


def _datum(mesh, elevation, outflow, base_level):
    """:func:`~..engines.geometry.elevation_datum`, reduced over the ranks (collective)."""
    topology = mesh.topology
    h = np.asarray(elevation)[topology.owned]
    base = np.zeros(topology.owned.size, dtype=bool)
    if outflow:
        base[topology.boundary_vertices(*outflow)] = True
    base = base[topology.owned]
    if base_level is not None:
        base |= h <= base_level
    if _allsum(int(base.sum())) == 0:
        base = np.ones(h.size, dtype=bool)
    mean = _allsum(float(h[base].sum())) / _allsum(int(base.sum()))
    relief = _allmax(float(h.max()) if h.size else -np.inf) + _allmax(float(-h.min()) if h.size else -np.inf)
    return round_datum(mean, relief)


def _rain_values(rain, sp):
    """The rain rate as a number, or as values at the local dofs of ``sp``'s P1 variables."""
    if isinstance(rain, numbers.Real):
        if rain < 0.0:
            raise ValueError(f"rain must be non-negative, got {rain}")
        return float(rain)
    if callable(rain):
        return np.asarray(rain(np.asarray(sp.topography.coords_nd)), dtype=float).reshape(-1)
    raise TypeError(f"rain must be a number or a function of the node coordinates, got {type(rain).__name__}")


def build(surface, rivers=None, hillslope=None, rain=1.0, cell_size=None, fill_pits="routing",
          max_substep=None, order=2, diffusion_tolerance=1.0e-10, fixed_boundary=None, placement="distributed"):
    r"""uwsp on ``surface``, partitioned over every rank (collective).

    Parameters
    ----------
    surface : BoxSurface or SphereSurface
    rivers : StreamPower, optional
    hillslope : HillslopeDiffusion, optional
    rain : float or callable
        Rain rate :math:`P`, or ``rain(points) -> P`` at the nodes (points as in
        ``surface.initial_elevation``).
    cell_size : float, optional
        Cell size of the surface mesh; default ``surface.resolution``.
    fill_pits, max_substep, order, diffusion_tolerance
        See :class:`UwspSurface`.
    fixed_boundary : bool, optional
        Default: True in a box (the edges), False on a sphere, where the
        base-level nodes are the sea floor and move with the tectonics.
    placement : {"distributed"}
        The only placement of uwsp; accepted so every backend takes it.

    Returns
    -------
    UwspSurface
    """
    from uwsp import ErosionDepositionPrecipitation, Quagmire

    _require_distributed("uwsp", placement)
    if surface.geometry not in ("box", "sphere"):
        raise TypeError(f"uwsp runs on a BoxSurface or a SphereSurface, got {type(surface).__name__}")
    if rivers is not None and not isinstance(rivers, StreamPower):
        raise TypeError(f"uwsp's fluvial process is StreamPower, got {type(rivers).__name__}")
    if hillslope is not None and not isinstance(hillslope, HillslopeDiffusion):
        raise TypeError(f"uwsp's hillslope process is HillslopeDiffusion, got {type(hillslope).__name__}")

    if surface.geometry == "box":
        if surface.base_level not in _OUTFLOW:
            raise ValueError(f"uwsp: a box's base_level must be 'edges', 'ends' or 'none', got {surface.base_level!r}")
        has_base_level = surface.base_level != "none"
        outflow = _OUTFLOW[surface.base_level]
        base_level = None
    else:
        has_base_level = surface.sea_level is not None
        outflow = None
        base_level = None if surface.sea_level is None else float(surface.sea_level)

    if rivers is not None:
        if not has_base_level:
            raise ValueError("uwsp: rivers need a base level for water and sediment to leave the surface "
                             "(a box with base_level='edges' or 'ends', or a sphere with a sea_level)")
        if int(rivers.receivers) != rivers.receivers or rivers.receivers < 1:
            raise ValueError(f"StreamPower.receivers must be a positive integer, got {rivers.receivers!r}")
        if rivers.K < 0.0 or rivers.G < 0.0:
            raise ValueError("StreamPower.K and StreamPower.G must be non-negative")
    if hillslope is not None and hillslope.kappa < 0.0:
        raise ValueError(f"HillslopeDiffusion.kappa must be non-negative, got {hillslope.kappa}")
    if fixed_boundary is None:
        fixed_boundary = surface.geometry == "box"

    mesh = _surface_mesh(surface, surface.resolution if cell_size is None else cell_size)
    sp = Quagmire(mesh, downhill_neighbours=rivers.receivers if rivers is not None else 1,
                  outflow_boundaries=outflow)
    outflow = _outflow_labels(mesh, outflow)
    elevation = surface.initial_elevation(np.asarray(sp.topography.coords_nd))
    datum = _datum(mesh, elevation, outflow, base_level)
    sp.base_level = None if base_level is None else base_level - datum
    sp.set_topography(elevation - datum)

    erosion = None
    if rivers is not None:
        erosion = ErosionDepositionPrecipitation(sp, precipitation=_rain_values(rain, sp), m=rivers.m,
                                                 n=rivers.n, d=rivers.d, erodibility=rivers.K,
                                                 G=rivers.G, uplift=0.0)
    return UwspSurface(sp, erosion, kappa=hillslope.kappa if hillslope is not None else 0.0,
                       geometry=surface.geometry, radius=surface.radius,
                       fixed_boundary=fixed_boundary, fill_pits=fill_pits, max_substep=max_substep,
                       diffusion_tolerance=diffusion_tolerance, order=order, datum=datum, outflow=outflow)
