"""PetroLab: petrophysics workflows on one shared well."""
from .well import ALIASES, Curve, Well
from . import modules

__version__ = "0.1.0"
__all__ = ["ALIASES", "Curve", "Well", "modules"]
