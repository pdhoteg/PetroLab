"""Calculation modules. Each takes plain arrays and returns arrays or dicts,
so it can be used with or without a Well."""
from . import archie, pay, porosity, survey, vsh, water

__all__ = ["archie", "pay", "porosity", "survey", "vsh", "water"]
