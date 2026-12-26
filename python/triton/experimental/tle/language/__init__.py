# flagtree tle
from importlib import import_module

from .core import load
from .tile import (
    tensor_view_type,
    tensor_view,
    make_partition_view,
    make_strided_view,
    make_gather_scatter_view,
    tile_load,
    tile_store,
)

from . import gpu, raw

__all__ = [
    "load",
    "dsa",
    "tensor_view_type",
    "tensor_view",
    "tile_load",
    "tile_store",
    "make_partition_view",
    "make_strided_view",
    "make_gather_scatter_view",
]


def __getattr__(name):
    if name in ("extract_tile", "cumsum"):
        # Keep the optional Ascend plugin lazy on other builds.
        module = import_module(f"{__name__}.dsa." + ("core" if name == "extract_tile" else "numerics"))
        value = getattr(module, name)
        globals()[name] = value
        return value
    if name == "dsa":
        module = import_module(f"{__name__}.dsa")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
