"""Load only the dependencies of the requested preparation stage."""
from importlib import import_module

__all__ = ["run_data_prepare", "offpolicy", "re_weighted"]


def __getattr__(name):
    modules = {
        "run_data_prepare": ".prepare",
        "offpolicy": ".sampling",
        "re_weighted": ".weight",
    }
    if name not in modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(modules[name], __name__), name)
    globals()[name] = value
    return value
