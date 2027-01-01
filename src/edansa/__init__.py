"""EDANSA package namespace.

The training modules remain available as package attributes, but are loaded
only when requested.  This keeps lightweight tools such as ``edansa.motion``
usable without importing the PyTorch and experiment stack.
"""

from importlib import import_module

_LAZY_MODULES = {
    "metrics", "taxoutils", "preparedataset", "io", "inference", "audio",
    "clippingutils", "dataimport", "datasets", "modelarchs", "plots",
    "runargs", "runutils", "utils", "wandbutils", "weather", "motion",
}


def __getattr__(name):
    if name in _LAZY_MODULES:
        module = import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | _LAZY_MODULES)


__all__ = sorted(_LAZY_MODULES)
