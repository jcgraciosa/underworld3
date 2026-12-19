r"""fastscapelib as a surface-process backend, run serially on rank 0.

The surface is a Delaunay triangulation of a jittered grid
(:func:`~..engines.geometry.box_triangulation`) held by rank 0
(:class:`~..placement.RootLEM`), and
:class:`~..engines.fastscape.FastscapeEngine` runs fastscapelib on it, in this
process (``placement="root"``) or in another Python environment through the
bridge (``placement="remote"``).

* :class:`~..processes.FluvialProcess` is fastscapelib's implicit ``SPLEroder``
  with ``G = 0`` (fastscapelib has no deposition). fastscapelib routes to the
  steepest neighbour (``receivers = 1``) or, with ``multiple_flow=True``, to
  every lower neighbour, slope-weighted (``receivers > 1``, ``n = 1`` only);
  it has no routing to the ``k`` steepest.
* :class:`~..processes.HillslopeDiffusion` is the engine's backward-Euler P1
  diffusion, with the base level as a Dirichlet condition.

fastscapelib (GPL-3.0) is imported only by the engine, when the model is built.
"""

import importlib.util
import numbers

import numpy as np

from ..engines.geometry import base_level_nodes, box_triangulation
from ..engines.fastscape import _check_routing
from ..placement import RootLEM
from ..processes import FluvialProcess, HillslopeDiffusion


def available():
    """``(ok, reason)``: whether fastscapelib can be imported here (it is not imported)."""
    spec = importlib.util.find_spec("fastscapelib")
    if spec is None:
        return False, "fastscapelib is not importable (pip install 'fastscapelib>=0.3')"
    return True, f"fastscapelib from {spec.origin}"


def _check(domain, rivers, hillslope, rain, jitter, multiple_flow):
    if domain.geometry == "sphere":
        raise NotImplementedError(
            "the 'fastscape' backend runs on an LEMBox: RootLEM holds a planar triangulation. "
            "A sphere would be fastscapelib's HealpixGrid, which this backend does not use yet")
    if domain.geometry != "box":
        raise TypeError(f"fastscape runs on an LEMBox, got {type(domain).__name__}")
    if domain.base_level not in ("edges", "ends", "none"):
        raise ValueError(f"a box's base_level must be 'edges', 'ends' or 'none', got {domain.base_level!r}")
    if rivers is not None:
        if not isinstance(rivers, FluvialProcess):
            raise TypeError(f"fastscape's fluvial process is FluvialProcess, got {type(rivers).__name__}")
        if rivers.G > 0.0:
            raise NotImplementedError("fastscapelib 0.3 has no deposition: FluvialProcess(G > 0) is not "
                                      "available with the 'fastscape' backend; use 'quagmire3' or 'gospl'")
        _check_routing(rivers.receivers, rivers.n, multiple_flow)
        if rivers.K < 0.0:
            raise ValueError(f"FluvialProcess.K must be non-negative, got {rivers.K}")
        if domain.base_level == "none":
            raise ValueError("fastscape: rivers need a base level to leave the surface "
                             "(base_level='edges' or 'ends')")
    if hillslope is not None:
        if not isinstance(hillslope, HillslopeDiffusion):
            raise TypeError(f"fastscape's hillslope process is HillslopeDiffusion, got {type(hillslope).__name__}")
        if hillslope.kappa < 0.0:
            raise ValueError(f"HillslopeDiffusion.kappa must be non-negative, got {hillslope.kappa}")
    if isinstance(rain, numbers.Real):
        if rain < 0.0:
            raise ValueError(f"rain must be non-negative, got {rain}")
    elif not callable(rain):
        raise TypeError(f"rain must be a number or a function of the node coordinates, got {type(rain).__name__}")
    if not 0.0 <= jitter < 0.5:
        # half a spacing or more and two nodes can meet
        raise ValueError(f"jitter must be in [0, 0.5), got {jitter}")


def build(domain, rivers=None, hillslope=None, rain=1.0, max_substep=None, jitter=0.2, seed=0,
          placement="root", python=None, timeout=None, fixed_boundary=True, multiple_flow=False):
    r"""fastscapelib on ``domain``, run on rank 0 (collective).

    Parameters
    ----------
    domain : LEMBox
        A ``LEMSphere`` raises :class:`NotImplementedError`.
    rivers : FluvialProcess, optional
        ``G`` must be 0; ``receivers`` is 1 unless ``multiple_flow`` is set.
    hillslope : HillslopeDiffusion, optional
    rain : float or callable
        Rain rate :math:`P`, or ``rain(points) -> P`` at the nodes (``points`` of shape (n, 2)).
    max_substep : float, optional
        Largest internal step of the engine (accuracy, not stability: the eroder is implicit).
    jitter, seed
        Of the triangulation, see :func:`~..engines.geometry.box_triangulation`;
        the same seed gives the same mesh.
    placement : {"root", "remote"}
        Run fastscapelib in this process on rank 0, or in a server process
        started with ``python`` (an environment where fastscapelib installs).
    python : str or list of str, optional
        The remote Python executable (or command); by default this one.
    timeout : float, optional
        Seconds to wait for each reply of a remote engine.
    fixed_boundary : bool
        Keep the base-level nodes at their elevation during ``move``.
    multiple_flow : bool
        Route each node's water to all its lower neighbours, slope-weighted,
        for ``FluvialProcess(receivers > 1, n = 1)``.

    Returns
    -------
    RootLEM
    """
    _check(domain, rivers, hillslope, rain, jitter, multiple_flow)

    def arguments():
        points, cells, _ = box_triangulation(domain.extent, domain.resolution, jitter=jitter, seed=seed)
        fixed = base_level_nodes(points, domain.extent, domain.base_level)
        values = rain(points) if callable(rain) else rain
        return dict(points=points, cells=cells, fixed=fixed, elevation=domain.initial_elevation(points),
                    rivers=rivers, hillslope=hillslope,
                    rain=np.broadcast_to(np.asarray(values, dtype=float), (points.shape[0],)).copy(),
                    max_substep=max_substep, multiple_flow=multiple_flow)

    return RootLEM.from_engine("fastscape", arguments, placement=placement, python=python,
                               fixed_boundary=fixed_boundary, timeout=timeout)
