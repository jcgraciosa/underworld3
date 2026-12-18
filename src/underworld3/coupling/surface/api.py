r"""Build a surface-process model by the name of the code that runs it.

.. code-block:: python

    from underworld3.coupling.surface import (SurfaceProcess, BoxSurface, StreamPower,
                                              HillslopeDiffusion)

    surface = SurfaceProcess("fastscape", BoxSurface((0.0, 2.0, 0.0, 1.0), resolution=0.02),
                             rivers=StreamPower(K=1.0e-3), hillslope=HillslopeDiffusion(kappa=1.0e-3))

The same description runs on any backend that has the processes asked for.
"""

import importlib

from mpi4py import MPI

import underworld3 as uw

from . import backends


def _backend_table():
    lines = [f"  {name:10s} {'available' if ok else 'not available: ' + str(reason)}"
             for name, (ok, reason) in backends.available_backends().items()]
    return "surface-process backends:\n" + "\n".join(lines)


def SurfaceProcess(backend, surface, rivers=None, hillslope=None, rain=1.0, **options):
    r"""A surface-process model on ``surface``, run by ``backend`` (collective).

    Parameters
    ----------
    backend : str
        ``"quagmire3"``, ``"gospl"``, ``"fastscape"`` or ``"landlab"`` (any case);
        :func:`~.backends.available_backends` says which are installed.
    surface : BoxSurface or SphereSurface
        The surface and its initial elevation.
    rivers : StreamPower, optional
        Fluvial incision (and deposition), :math:`E = K P^{d} Q^{m} S^{n}`.
    hillslope : HillslopeDiffusion, optional
        Hillslope creep, :math:`\partial_t h = \kappa \nabla^2 h`.
    rain : float or callable
        Rain rate :math:`P`, or ``rain(points) -> P`` at the surface nodes,
        ``points`` as for the surface's ``elevation`` (shape (n, 2) in a box,
        Cartesian (n, 3) on a sphere).
    **options
        Passed to the backend; each backend refuses the options it does not have.

    Returns
    -------
    SurfaceModel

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
        raise ValueError(f"unknown surface-process backend {backend!r}\n{_backend_table()}")
    try:
        module = importlib.import_module(f".{backends.BACKENDS[name]}", backends.__name__)
        # a remote engine's code lives in the other Python, so this one need not have it
        ok, reason = (True, "") if options.get("placement") == "remote" else module.available()
    except ImportError as error:
        ok, reason = False, str(error)
    # building is collective: every rank must refuse, or none
    if not uw.mpi.comm.allreduce(bool(ok), op=MPI.LAND):
        raise ImportError(f"surface-process backend {name!r} is not available: {reason}\n{_backend_table()}")
    return module.build(surface, rivers=rivers, hillslope=hillslope, rain=rain, **options)
