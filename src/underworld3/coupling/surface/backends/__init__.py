r"""Surface-process backends, imported only when asked for.

Each module here exposes

* ``build(surface, rivers=None, hillslope=None, rain=1.0, **options)`` — collective;
  returns a :class:`~underworld3.coupling.surface.protocol.SurfaceModel` on ``surface``
  (a :class:`~underworld3.coupling.surface.surfaces.BoxSurface` or ``SphereSurface``);
* ``available()`` — ``(ok, reason)``, without importing the surface-process code.

No surface-process code is a dependency of underworld3, and none is imported
until its backend is built.
"""

import importlib

#: backend name -> module in this package
BACKENDS = {
    "quagmire3": "quagmire3",
    "gospl": "gospl",
    "fastscape": "fastscape",
    "landlab": "landlab",
}


def _module(name):
    if name not in BACKENDS:
        raise ValueError(f"unknown surface-process backend {name!r}; known: {sorted(BACKENDS)}")
    return importlib.import_module(f".{BACKENDS[name]}", __name__)


def load_backend(name):
    """The ``build`` function of backend ``name``."""
    return _module(name).build


def available_backends():
    """``{name: (ok, reason)}`` for every registered backend."""
    status = {}
    for name in BACKENDS:
        try:
            status[name] = _module(name).available()
        except ImportError as error:
            status[name] = (False, str(error))
    return status
