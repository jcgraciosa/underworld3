r"""Landscape evolution models (LEMs) coupled to an underworld3 tectonic model.

* :meth:`LEM.create` builds an LEM with a named backend (:mod:`.backends`)
  from a :class:`LEMBox` or :class:`LEMSphere` and the processes
  :class:`FluvialProcess` and :class:`HillslopeDiffusion`, or from a
  :class:`LEMStrip` for a 2-D tectonic model;
* :class:`LEM` is the protocol every backend presents, and :class:`MeshLEM`
  its base for a code that runs on an underworld3 surface mesh;
* :class:`LEMCoupler` couples it to a tectonic mesh, with the feedback
  strategies :class:`StickyAir`, :class:`LevelSet` and :class:`ALE`, and
  writes the LEM beside the tectonic model's output, which
  :class:`LEMOutput` reads back for any backend.

Names are imported on first use, so ``import underworld3`` loads none of this.
"""

import importlib

#: public name -> module of this package that defines it
_EXPORTS = {
    "FluvialProcess": "processes",
    "HillslopeDiffusion": "processes",
    "LEMBox": "domains",
    "LEMSphere": "domains",
    "LEMStrip": "domains",
    "LEM": "protocol",
    "MeshLEM": "protocol",
    "LEMLocator": "transfer",
    "LEMInterpolator": "transfer",
    "RootLEM": "placement",
    "available_backends": "backends",
    "load_backend": "backends",
    "LEMCoupler": "coupler",
    "Feedback": "coupler",
    "StickyAir": "coupler",
    "LevelSet": "coupler",
    "ALE": "coupler",
    "FreeSurface": "coupler",
    "LEMOutput": "output",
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
