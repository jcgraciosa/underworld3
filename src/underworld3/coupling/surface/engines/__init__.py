"""Serial surface engines (NumPy-only; also loaded outside underworld3 by the bridge)."""

import importlib
import importlib.util

from .base import SurfaceEngine
from .geometry import box_triangulation, lumped_area

#: name -> (module in this package, class)
ENGINES = {
    "fastscape": ("fastscape", "FastscapeEngine"),
    "landlab": ("landlab", "LandlabEngine"),
}


def load_engine(name):
    """The engine class for a registered ``name``, or for ``"path/to/file.py:ClassName"``."""
    if name in ENGINES:
        module, cls = ENGINES[name]
        return getattr(importlib.import_module(f".{module}", __name__), cls)
    path, _, cls = name.rpartition(":")
    if not path.endswith(".py"):
        raise ValueError(f"unknown surface engine {name!r}; known: {sorted(ENGINES)} "
                         "or 'path/to/file.py:ClassName'")
    spec = importlib.util.spec_from_file_location(f"_surface_engine_{abs(hash(path))}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, cls)
