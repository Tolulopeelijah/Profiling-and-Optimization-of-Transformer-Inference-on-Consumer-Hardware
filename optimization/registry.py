"""
Strategy registry.
------------------
A decorator-based registry so optimization strategies self-register on import.
The engine, CLI, and exporters discover strategies through this module rather
than importing each one by name — adding a strategy never requires editing them.

Usage:
    from optimization.registry import register
    from optimization.strategies.base import BaseStrategy

    @register
    class MyStrategy(BaseStrategy):
        name = "my_strategy"
        ...

Discovery:
    from optimization.registry import get_strategy, all_strategies, strategy_names
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from optimization.strategies.base import BaseStrategy

_REGISTRY: "dict[str, BaseStrategy]" = {}


def register(strategy_cls):
    """Class decorator: instantiate and register a BaseStrategy subclass."""
    instance = strategy_cls()
    if not getattr(instance, "name", ""):
        raise ValueError(f"{strategy_cls.__name__} must define a non-empty `name`.")
    if instance.name in _REGISTRY:
        raise ValueError(f"Duplicate strategy name: {instance.name!r}")
    _REGISTRY[instance.name] = instance
    return strategy_cls


def get_strategy(name: str) -> "BaseStrategy":
    _ensure_loaded()
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"Unknown strategy: {name!r}. Available: {sorted(_REGISTRY)}"
        ) from None


def all_strategies() -> "dict[str, BaseStrategy]":
    _ensure_loaded()
    return dict(_REGISTRY)


def strategy_names() -> list[str]:
    _ensure_loaded()
    return sorted(_REGISTRY)


_LOADED = False


def _ensure_loaded() -> None:
    """Import the strategies package once so every @register decorator runs."""
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    import optimization.strategies  # noqa: F401  (triggers registration)
