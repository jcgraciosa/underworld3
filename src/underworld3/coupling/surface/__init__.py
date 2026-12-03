r"""Surface-process codes coupled to an underworld3 tectonic model.

* :func:`SurfaceProcess` builds a surface model with a named backend
  (:mod:`.backends`) from a :class:`BoxSurface` or :class:`SphereSurface` and
  the processes :class:`StreamPower` and :class:`HillslopeDiffusion`, or from a
  :class:`StripSurface` for a 2-D tectonic model;
* :class:`SurfaceModel` is the protocol every backend presents, and
  :class:`MeshSurface` its base for a code that runs on an underworld3 surface mesh;
* :class:`SurfaceCoupler` couples it to a tectonic mesh, with the feedback
  strategies :class:`StickyAir`, :class:`LevelSet` and :class:`ALE`.

Names are imported on first use, so ``import underworld3`` loads none of this.
"""

import importlib

#: public name -> module of this package that defines it
_EXPORTS = {
    "StreamPower": "processes",
    "HillslopeDiffusion": "processes",
    "BoxSurface": "surfaces",
    "SphereSurface": "surfaces",
    "StripSurface": "surfaces",
    "SurfaceModel": "protocol",
    "MeshSurface": "protocol",
    "SurfaceLocator": "transfer",
    "SurfaceInterpolator": "transfer",
    "RootSurface": "placement",
    "available_backends": "backends",
    "load_backend": "backends",
    "SurfaceProcess": "api",
    "SurfaceCoupler": "coupler",
    "Feedback": "coupler",
    "StickyAir": "coupler",
    "LevelSet": "coupler",
    "ALE": "coupler",
    "FreeSurface": "coupler",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
