r"""fastscapelib (Bovy & Braun) as a serial surface engine.

fastscapelib 0.3 provides the flow routing on an unstructured ``TriMesh`` and an
implicit stream-power eroder (Braun & Willett 2013), so a step is stable at any
:math:`\Delta t`. It has no horizontal advection (the coupler does it), no
deposition and no diffusion on a ``TriMesh``; hillslope creep is the implicit
P1 finite-element diffusion below.

The water discharge is :math:`Q = \int_{\mathrm{up}} P\, dA`, accumulated by
fastscapelib over the lumped P1 node areas (those of the budgets and of the
coupler), and the erodibility :math:`K P^{d}` is passed per node, so the law is
that of :class:`~underworld3.coupling.surface.processes.StreamPower` with ``G = 0``.
"""

import numpy as np

from .base import SurfaceEngine
from .geometry import triangle_areas

# fastscapelib's Newton tolerance (n != 1) is absolute, in elevation units: it is set to
# this fraction of the relief, so that a non-dimensional model converges as one in metres.
_NEWTON_RTOL = 1.0e-6


def _check_routing(receivers, n, multiple_flow):
    """Refuse a ``StreamPower`` routing that fastscapelib does not have.

    fastscapelib routes to the steepest neighbour, or to every lower neighbour;
    it cannot share the water among the ``k`` steepest, as quagmire3 and goSPL do.
    """
    if int(receivers) != receivers or receivers < 1:
        raise ValueError(f"StreamPower.receivers must be a positive integer, got {receivers!r}")
    if multiple_flow and receivers == 1:
        raise ValueError("multiple_flow=True shares the water among several receivers: "
                         "it needs StreamPower.receivers > 1")
    if receivers > 1 and not multiple_flow:
        raise ValueError(f"fastscapelib cannot route to the {receivers} steepest neighbours: it routes to one, "
                         "or to every lower neighbour with multiple_flow=True")
    if multiple_flow and n != 1.0:
        raise ValueError("fastscapelib allows multiple-flow routing only with n = 1")


class _TriangleDiffusion:
    r"""Backward-Euler P1 diffusion :math:`(\mathbf M + \Delta t\,\kappa\,\mathbf K)\,h^{+} = \mathbf M h`.

    :math:`\mathbf M` is the lumped mass and :math:`\mathbf K` the P1 stiffness
    (cotangent) matrix; the fixed nodes keep their value (Dirichlet).
    """

    def __init__(self, points, cells, fixed, kappa, mass):
        from scipy import sparse

        area = triangle_areas(points, cells)
        p = points[cells]
        rows, cols, vals = [], [], []
        # gradient of the barycentric function of vertex k: the opposite edge rotated by 90 deg / 2A
        grads = []
        for k in range(3):
            edge = p[:, (k + 2) % 3] - p[:, (k + 1) % 3]
            grads.append(np.column_stack((-edge[:, 1], edge[:, 0])) / (2.0 * area[:, None]))
        for i in range(3):
            for j in range(3):
                rows.append(cells[:, i])
                cols.append(cells[:, j])
                vals.append(area * np.einsum("ij,ij->i", grads[i], grads[j]))
        n = points.shape[0]
        self.stiffness = sparse.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        self.mass = mass
        self.kappa = kappa
        self.fixed = fixed
        self._solve = {}

    def step(self, h, dt):
        from scipy import sparse
        from scipy.sparse.linalg import factorized

        if dt not in self._solve:
            free = (~self.fixed).astype(float)
            system = sparse.diags(self.mass) + dt * self.kappa * self.stiffness
            system = sparse.diags(free) @ system + sparse.diags(self.fixed.astype(float))
            self._solve = {dt: factorized(system.tocsc())}
        rhs = np.where(self.fixed, h, self.mass * h)
        return self._solve[dt](rhs)


class FastscapeEngine(SurfaceEngine):
    r"""Stream power (and hillslope creep) with fastscapelib on a ``TriMesh``.

    Parameters
    ----------
    points, cells, fixed, elevation
        The triangulation, see :class:`~.base.SurfaceEngine`. Rivers need at
        least one fixed node: they leave the surface there.
    rivers : StreamPower or dict
        ``K, m, n, d, G, receivers``. ``G`` must be 0; ``receivers`` is 1
        unless ``multiple_flow`` is set.
    hillslope : HillslopeDiffusion or dict, optional
        ``kappa``.
    rain : float or ndarray
        Rain rate :math:`P` at the nodes.
    max_substep : float, optional
        Largest internal step. The eroder is implicit, so this bounds accuracy
        (e.g. the flow network lagging the topography), not stability.
    multiple_flow : bool
        Share each node's water among all its lower neighbours, slope-weighted
        (fastscapelib's ``MultiFlowRouter``), whatever ``receivers > 1`` is;
        ``n = 1`` only.

    Attributes
    ----------
    discharge : ndarray
        :math:`Q` of the last sub-step.
    """

    def __init__(self, points, cells, fixed, elevation, rivers=None, hillslope=None, rain=1.0,
                 max_substep=None, multiple_flow=False):
        super().__init__(points, cells, fixed, elevation)
        try:
            import fastscapelib as fs
        except ImportError as error:
            raise ImportError("the 'fastscape' surface backend needs fastscapelib >= 0.3 "
                              "(pip install fastscapelib)") from error

        rivers = _as_dict(rivers)
        hillslope = _as_dict(hillslope)
        self.rain = np.broadcast_to(np.asarray(rain, dtype=float), self._h.shape).copy()
        if np.any(self.rain < 0.0):
            raise ValueError("the rain rate must be non-negative")
        if max_substep is not None and not max_substep > 0.0:
            raise ValueError(f"max_substep must be positive, got {max_substep!r}")
        self.max_substep = max_substep
        self.discharge = np.zeros_like(self._h)

        self.graph = None
        self._spl = None
        if rivers:
            if rivers.get("G", 0.0) > 0.0:
                raise NotImplementedError("fastscapelib 0.3 has no deposition: StreamPower(G > 0) is not "
                                          "available with the 'fastscape' backend; use 'quagmire3' or 'gospl'")
            self._m = float(rivers.get("m", 0.5))
            self._n = float(rivers.get("n", 1.0))
            _check_routing(rivers.get("receivers", 1), self._n, multiple_flow)
            if not self.fixed.any():
                # with no base level fastscapelib's routing never returns
                raise ValueError("rivers need at least one fixed (base-level) node")

            # an array, not a dict: an empty dict would make fastscapelib fix every hull node
            status = np.where(self.fixed, fs.NodeStatus.FIXED_VALUE.value,
                              fs.NodeStatus.CORE.value).astype(np.uint8)
            self.grid = fs.TriMesh(self.points, self.cells.astype(np.uint64), status)
            if multiple_flow:
                operators = [fs.PFloodSinkResolver(), fs.MultiFlowRouter(1.0)]
            else:
                operators = [fs.SingleFlowRouter(), fs.MSTSinkResolver()]
            self.graph = fs.FlowGraph(self.grid, operators)

            # accumulate() integrates its source over fastscapelib's Voronoi areas, which differ
            # from the lumped areas by tens of percent on a jittered mesh; rescale the source.
            voronoi = np.asarray(self.grid.nodes_areas(), dtype=float)
            if np.any(voronoi[~self.fixed] <= 0.0):
                raise ValueError("fastscapelib gives a non-positive area to a free node: "
                                 "the triangulation is not Delaunay")
            scale = np.divide(self.node_area, voronoi, out=np.zeros_like(voronoi), where=voronoi > 0.0)
            self._source = self.rain * scale
            self._k_coef = float(rivers["K"]) * self.rain ** float(rivers.get("d", 0.0))
            self._fs = fs
            if self._n == 1.0:
                self._spl = self._eroder(1.0e-3)

        self.diffusion = None
        if hillslope and hillslope["kappa"] > 0.0:
            self.diffusion = _TriangleDiffusion(self.points, self.cells, self.fixed,
                                                float(hillslope["kappa"]), self.node_area)

    def output_fields(self):
        """fastscapelib's discharge of the last sub-step."""
        return {"discharge": self.discharge.copy()} if self.graph is not None else {}

    def _eroder(self, tolerance):
        return self._fs.SPLEroder(self.graph, k_coef=self._k_coef, area_exp=self._m,
                                  slope_exp=self._n, tolerance=tolerance)

    def run(self, dt):
        """Run over ``dt``; the budget is ``gross``, every sub-step's erosion added up (no deposition, no filling)."""
        substeps = 1 if not self.max_substep else max(1, int(np.ceil(dt / self.max_substep)))
        step = dt / substeps
        eroded = np.zeros_like(self._h)
        outflow = 0.0
        spl = self._spl
        if self.graph is not None and spl is None:
            # the tolerance is read-only in fastscapelib: a new eroder for this interval's relief
            relief = float(np.ptp(self._h))
            spl = self._eroder(max(_NEWTON_RTOL * relief, np.finfo(float).tiny))
        for _ in range(substeps):
            if self.graph is not None:
                self.graph.update_routes(self._h)
                self.graph.accumulate(self.discharge, self._source)
                erosion = spl.erode(self._h, self.discharge, step)
                self._h -= erosion
                eroded += erosion
            if self.diffusion is not None:
                h = self.diffusion.step(self._h, step)
                outflow -= float(np.sum((h - self._h) * self.node_area))
                self._h = h
        return {"eroded": float(np.sum(eroded * self.node_area)), "deposited": 0.0,
                "hillslope_outflow": outflow, "filled": 0.0, "accounting": "gross", "substeps": substeps}


def _as_dict(spec):
    """A process description (dataclass, dict or None) as a dict."""
    if spec is None:
        return {}
    return dict(spec) if isinstance(spec, dict) else dict(vars(spec))
