r"""Landlab as a surface-process backend, run serially on rank 0.

The surface is a raster of the box (:func:`~..engines.geometry.raster_nodes`)
held by rank 0 (:class:`~..placement.RootSurface`), and
:class:`~..engines.landlab.LandlabEngine` runs Landlab on it, in this process
(``placement="root"``) or in another Python environment through the bridge
(``placement="remote"``). Landlab is serial: rank 0 runs it while the other
ranks wait.

* :class:`~..processes.StreamPower` routes by D8 steepest descent
  (``receivers = 1``). With ``G = 0`` it is Landlab's implicit
  ``FastscapeEroder``; with ``G > 0``, its ``ErosionDeposition`` with the
  deposition of Yuan et al. (2019).
* :class:`~..processes.HillslopeDiffusion` is Landlab's ``LinearDiffuser``.

The perimeter of the raster is the base level (``base_level="edges"``), or
its two ends in :math:`x` (``"ends"``, as a strip has). Landlab (MIT) is imported only by the engine, when
the model is built.
"""

import importlib.util
import numbers

import numpy as np

from ..engines.geometry import raster_nodes
from ..placement import RootSurface
from ..processes import HillslopeDiffusion, StreamPower


def available():
    """``(ok, reason)``: whether Landlab can be imported here (it is not imported)."""
    spec = importlib.util.find_spec("landlab")
    if spec is None:
        return False, "landlab is not importable (pip install landlab)"
    return True, f"landlab from {spec.origin}"


def _check(surface, rivers, hillslope, rain):
    if surface.geometry == "sphere":
        raise NotImplementedError("the 'landlab' backend runs on a BoxSurface: Landlab's grids are planar")
    if surface.geometry != "box":
        raise TypeError(f"landlab runs on a BoxSurface, got {type(surface).__name__}")
    if surface.base_level not in ("edges", "ends"):
        raise ValueError("landlab: the perimeter of a raster is its boundary, so the base level must be "
                         f"its edges or its ends (base_level='edges' or 'ends'), got {surface.base_level!r}")
    if rivers is not None:
        if not isinstance(rivers, StreamPower):
            raise TypeError(f"landlab's fluvial process is StreamPower, got {type(rivers).__name__}")
        if rivers.receivers != 1:
            raise ValueError("Landlab's D8 routing sends the water to one neighbour: "
                             "StreamPower.receivers must be 1")
        if rivers.K < 0.0 or rivers.G < 0.0:
            raise ValueError(f"StreamPower.K and G must be non-negative, got K = {rivers.K}, G = {rivers.G}")
    if hillslope is not None:
        if not isinstance(hillslope, HillslopeDiffusion):
            raise TypeError(f"landlab's hillslope process is HillslopeDiffusion, got {type(hillslope).__name__}")
        if hillslope.kappa < 0.0:
            raise ValueError(f"HillslopeDiffusion.kappa must be non-negative, got {hillslope.kappa}")
    if isinstance(rain, numbers.Real):
        if rain < 0.0:
            raise ValueError(f"rain must be non-negative, got {rain}")
    elif not callable(rain):
        raise TypeError(f"rain must be a number or a function of the node coordinates, got {type(rain).__name__}")


def build(surface, rivers=None, hillslope=None, rain=1.0, max_substep=None, placement="root", python=None,
          timeout=None, fixed_boundary=True):
    r"""Landlab on ``surface``, run on rank 0 (collective).

    Parameters
    ----------
    surface : BoxSurface
        With ``base_level="edges"`` or ``"ends"``; a ``SphereSurface`` raises :class:`NotImplementedError`.
    rivers : StreamPower, optional
        ``receivers`` must be 1.
    hillslope : HillslopeDiffusion, optional
    rain : float or callable
        Rain rate :math:`P`, or ``rain(points) -> P`` at the nodes (``points`` of shape (n, 2)).
    max_substep : float, optional
        Largest step between two flow routings (accuracy, not stability).
    placement : {"root", "remote"}
        Run Landlab in this process on rank 0, or in a server process
        started with ``python`` (an environment where Landlab installs).
    python : str or list of str, optional
        The remote Python executable (or command); by default this one.
    timeout : float, optional
        Seconds to wait for each reply of a remote engine.
    fixed_boundary : bool
        Keep the base-level nodes at their elevation during ``move``.

    Returns
    -------
    RootSurface
    """
    _check(surface, rivers, hillslope, rain)

    def arguments():
        points, _ = raster_nodes(surface.extent, surface.resolution)
        values = rain(points) if callable(rain) else rain
        return dict(extent=tuple(float(value) for value in surface.extent), resolution=float(surface.resolution),
                    elevation=surface.initial_elevation(points), rivers=rivers, hillslope=hillslope,
                    rain=np.broadcast_to(np.asarray(values, dtype=float), (points.shape[0],)).copy(),
                    max_substep=max_substep, base_level=surface.base_level)

    return RootSurface.from_engine("landlab", arguments, placement=placement, python=python,
                                   fixed_boundary=fixed_boundary, timeout=timeout)
