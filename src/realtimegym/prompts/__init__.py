"""
Prompts module for RealtimeGym.

This module contains game-specific prompt templates and state-to-description
conversion logic. Each game has:
- A YAML file in this package with prompt templates (data)
- A Python module here with the conversion logic (code)

Available game modules:
- overcooked: Cooperative cooking game prompts
- freeway: Traffic avoidance game prompts
- snake: Snake game prompts
"""

from importlib import import_module
from types import ModuleType

__all__ = ["overcooked", "freeway", "snake"]


def __getattr__(name: str) -> ModuleType:
    """Import a game's prompts without requiring unrelated rendering assets."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(f"{__name__}.{name}")
    globals()[name] = module
    return module
