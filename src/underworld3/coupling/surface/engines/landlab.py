r"""Landlab (Hobley et al. 2017; Barnhart et al. 2020) as a serial surface engine.

Landlab runs on a ``RasterModelGrid`` of the box: a regular grid whose
perimeter nodes are the base level (Landlab's fixed-value boundary) and whose
other nodes are core nodes. The coupler sees the raster as a triangulation,
each cell split along one diagonal; its lumped P1 area at a core node is
Landlab's cell area :math:`\Delta x\,\Delta y`, so the budgets and Landlab's
discharge integrate over the same areas.

* Routing: ``FlowAccumulator`` with D8 steepest descent. Water crosses a
  depression to its outlet (``DepressionFinderAndRouter``) without the surface
  being changed, and nothing is eroded under the lake.
* Rivers with ``G = 0``: ``FastscapeEroder``, the implicit step of Braun &
  Willett (2013), stable at any :math:`\Delta t`.
* Rivers with ``G > 0``: ``ErosionDeposition`` (Davy & Lague 2009) with the
  settling velocity :math:`v_s = G`. Its sediment flux
  :math:`Q_s = (Q_{s,\mathrm{in}} + E A) / (1 + G A / Q)` and deposition
  :math:`D = G Q_s / Q` are those of Yuan et al. (2019). Its adaptive solver
  sub-steps the explicit update so that no slope to a receiver reverses.
* Hillslope creep: ``LinearDiffuser``, explicit, sub-stepped by Landlab for stability.

The discharge is :math:`Q = \int_{\mathrm{up}} P\, dA` (Landlab's
``surface_water__discharge`` with the rain as its runoff rate) and the
erodibility :math:`K P^{d}` is passed per node, so the law is that of
:class:`~underworld3.coupling.surface.processes.StreamPower`. Landlab 2.11
sums the discharge into a C ``float`` (``_accumulate_bw``), so :math:`Q`,
and the rates, are good to about :math:`10^{-7}`.
"""

import numpy as np

from .base import SurfaceEngine

# ErosionDeposition's dt_min is an absolute time (0.001): unscaled, it overshoots any shorter step
_MIN_SUBSTEP_FRACTION = 1.0e-4


def raster_nodes(extent, resolution):
    """The nodes Landlab runs on, in Landlab's order (rows of constant :math:`y`, from the lower left).

    Parameters
    ----------
    extent : (x0, x1, y0, y1)
    resolution : float
        Target node spacing; each direction is divided at the spacing nearest it.

    Returns
    -------
    points : ndarray, shape (rows * columns, 2)
    shape : (rows, columns)
    """
    x0, x1, y0, y1 = (float(value) for value in extent)
    # three nodes each way leave at least one core node inside the base level
    columns = max(3, int(round((x1 - x0) / resolution)) + 1)
    rows = max(3, int(round((y1 - y0) / resolution)) + 1)
    x, y = np.meshgrid(np.linspace(x0, x1, columns), np.linspace(y0, y1, rows))
    return np.column_stack((x.ravel(), y.ravel())), (rows, columns)


def raster_cells(shape):
    """Each cell of the raster split into two triangles along the diagonal from its lower-left node."""
    rows, columns = shape
    lower_left = (np.arange(rows - 1)[:, None] * columns + np.arange(columns - 1)[None, :]).ravel()
    lower_right, upper_right, upper_left = lower_left + 1, lower_left + columns + 1, lower_left + columns
    return np.vstack((np.column_stack((lower_left, lower_right, upper_right)),
                      np.column_stack((lower_left, upper_right, upper_left)))).astype(np.int64)


class LandlabEngine(SurfaceEngine):
    r"""Stream power and hillslope creep with Landlab on a raster of the box.

    Parameters
    ----------
    extent : (x0, x1, y0, y1)
    resolution : float
        Target node spacing, see :func:`raster_nodes`.
    elevation : float or ndarray, shape (n,)
        Initial elevation at the nodes of :func:`raster_nodes`.
    rivers : StreamPower or dict, optional
        ``K, m, n, d, G, receivers``; ``receivers`` must be 1 (D8 routes to one neighbour).
    hillslope : HillslopeDiffusion or dict, optional
        ``kappa``.
    rain : float or ndarray, shape (n,)
        Rain rate :math:`P` at the nodes.
    max_substep : float, optional
        Largest step between two flow routings. The eroders are stable at any
        step, so this bounds accuracy (the network lagging the topography).

    Attributes
    ----------
    grid : landlab.RasterModelGrid
        Landlab's grid; its ``topographic__elevation`` is this engine's elevation.
    """

    def __init__(self, extent, resolution, elevation=0.0, rivers=None, hillslope=None, rain=1.0,
                 max_substep=None):
        try:
            from landlab import RasterModelGrid
            from landlab.components import ErosionDeposition, FastscapeEroder, FlowAccumulator, LinearDiffuser
        except ImportError as error:
            raise ImportError("the 'landlab' surface backend needs Landlab (pip install landlab)") from error

        points, shape = raster_nodes(extent, resolution)
        rows, columns = shape
        row, column = np.divmod(np.arange(points.shape[0]), columns)
        perimeter = (row == 0) | (row == rows - 1) | (column == 0) | (column == columns - 1)
        elevation = np.broadcast_to(np.asarray(elevation, dtype=float), (points.shape[0],))
        super().__init__(points, raster_cells(shape), perimeter, elevation)

        rivers = _as_dict(rivers)
        hillslope = _as_dict(hillslope)
        self.rain = np.broadcast_to(np.asarray(rain, dtype=float), self._h.shape).copy()
        if np.any(self.rain < 0.0):
            raise ValueError("the rain rate must be non-negative")
        if max_substep is not None and not max_substep > 0.0:
            raise ValueError(f"max_substep must be positive, got {max_substep!r}")
        self.max_substep = max_substep

        spacing = (points[1, 0] - points[0, 0], points[columns, 1] - points[0, 1])
        # a RasterModelGrid's perimeter nodes are fixed-value boundary nodes: the base level
        self.grid = RasterModelGrid(shape, xy_spacing=spacing, xy_of_lower_left=(points[0, 0], points[0, 1]))
        # one array shared with Landlab: set_elevation and Landlab's components both write to it
        self._h = self.grid.add_field("topographic__elevation", self._h, at="node")

        self._router = None
        self._fluvial_component = None
        self._rivers, self._rivers_step = None, None
        self.accounting = "gross"
        if rivers:
            if int(rivers.get("receivers", 1)) != 1:
                raise ValueError("Landlab's D8 routing sends the water to one neighbour: "
                                 "StreamPower.receivers must be 1")
            self._router = FlowAccumulator(self.grid, flow_director="D8",
                                           depression_finder="DepressionFinderAndRouter",
                                           runoff_rate=self.rain)
            # the depression finder creates the lake mask the eroders read, on its first run
            self._router.run_one_step()
            erodibility = float(rivers["K"]) * self.rain ** float(rivers.get("d", 0.0))
            m, n, G = float(rivers.get("m", 0.5)), float(rivers.get("n", 1.0)), float(rivers.get("G", 0.0))
            if G > 0.0:
                self.accounting = "net"

                def fluvial_component(step):
                    return ErosionDeposition(self.grid, K=erodibility, v_s=G, m_sp=m, n_sp=n, sp_crit=0.0,
                                             F_f=0.0, discharge_field="surface_water__discharge",
                                             solver="adaptive", dt_min=_MIN_SUBSTEP_FRACTION * step)
            else:
                eroder = FastscapeEroder(self.grid, K_sp=erodibility, m_sp=m, n_sp=n,
                                         discharge_field="surface_water__discharge", erode_flooded_nodes=False)

                def fluvial_component(step):
                    return eroder
            self._fluvial_component = fluvial_component

        self._diffuser = None
        if hillslope and hillslope["kappa"] > 0.0:
            self._diffuser = LinearDiffuser(self.grid, linear_diffusivity=float(hillslope["kappa"]))

    def run(self, dt):
        r"""Run over ``dt``; returns the budget.

        Without deposition the budget is ``gross``: the volume each sub-step
        eroded. With deposition it is ``net``: per node and sub-step, a fall is
        eroded and a rise deposited. Nothing is filled.
        """
        substeps = 1 if not self.max_substep else max(1, int(np.ceil(dt / self.max_substep)))
        step = dt / substeps
        eroded = deposited = outflow = 0.0
        for _ in range(substeps):
            if self._router is not None:
                if step != self._rivers_step:
                    self._rivers, self._rivers_step = self._fluvial_component(step), step
                self._router.run_one_step()
                before = self._h.copy()
                self._rivers.run_one_step(step)
                change = (self._h - before) * self.node_area
                eroded -= float(np.sum(np.minimum(change, 0.0)))
                deposited += float(np.sum(np.maximum(change, 0.0)))
            if self._diffuser is not None:
                before = self._h.copy()
                self._diffuser.run_one_step(step)
                outflow -= float(np.sum((self._h - before) * self.node_area))
        return {"eroded": eroded, "deposited": deposited, "hillslope_outflow": outflow, "filled": 0.0,
                "accounting": self.accounting, "substeps": substeps}


def _as_dict(spec):
    """A process description (dataclass, dict or None) as a dict."""
    if spec is None:
        return {}
    return dict(spec) if isinstance(spec, dict) else dict(vars(spec))
