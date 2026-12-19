"""Model registry with automatic discovery of ``optical_comm.models.<name>.model``.

A new model package registers itself with ``@register_model("name", Config)``
in its ``model.py``; no shared file needs editing.
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import pkgutil
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

from optical_comm.models.base import Equalizer

_SKIP_PACKAGES = frozenset({"components"})
_REGISTRY: dict[str, tuple[type[Equalizer], type[Any]]] = {}
_DISCOVERED = False

M = TypeVar("M", bound=type[Equalizer])


def register_model(name: str, config_cls: type[Any]) -> Callable[[M], M]:
    if not dataclasses.is_dataclass(config_cls):
        raise TypeError("config_cls must be a dataclass")

    def decorator(cls: M) -> M:
        if not issubclass(cls, Equalizer):
            raise TypeError(f"{cls!r} must subclass Equalizer")
        existing = _REGISTRY.get(name)
        if existing is not None and existing[0] is not cls:
            raise ValueError(f"model name {name!r} already registered by {existing[0]!r}")
        _REGISTRY[name] = (cls, config_cls)
        cls.registry_name = name  # type: ignore[attr-defined]
        return cls

    return decorator


def _discover() -> None:
    global _DISCOVERED
    if _DISCOVERED:
        return
    import optical_comm.models as package

    for info in pkgutil.iter_modules(package.__path__):
        if not info.ispkg or info.name in _SKIP_PACKAGES or info.name.startswith("_"):
            continue
        module_name = f"{package.__name__}.{info.name}.model"
        if importlib.util.find_spec(module_name) is not None:
            importlib.import_module(module_name)
    _DISCOVERED = True


def available_models() -> list[str]:
    _discover()
    return sorted(_REGISTRY)


def model_config_class(name: str) -> type[Any]:
    _discover()
    try:
        return _REGISTRY[name][1]
    except KeyError as exc:
        raise KeyError(f"unknown model {name!r}; available: {sorted(_REGISTRY)}") from exc


def build_config(name: str, overrides: Mapping[str, Any] | None = None) -> Any:
    """Instantiate the model's config dataclass, rejecting unknown keys."""
    cfg_cls = model_config_class(name)
    values = dict(overrides or {})
    known = {f.name for f in dataclasses.fields(cfg_cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown {name} config keys: {sorted(unknown)}")
    return cfg_cls(**values)


def build_model(name: str, config: Any | Mapping[str, Any] | None = None) -> Equalizer:
    _discover()
    cls, cfg_cls = _REGISTRY[name] if name in _REGISTRY else (None, None)
    if cls is None:
        raise KeyError(f"unknown model {name!r}; available: {sorted(_REGISTRY)}")
    if config is None or isinstance(config, Mapping):
        config = build_config(name, config)
    elif not isinstance(config, cfg_cls):
        raise TypeError(f"config for {name} must be {cfg_cls.__name__}")
    return cls(config)
