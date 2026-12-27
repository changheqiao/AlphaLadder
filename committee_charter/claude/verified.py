"""The verified level, for a launcher that takes a seat profile by its module."""
from functools import partial

from . import PROBE, installed as _installed, tools

installed = partial(_installed, "verified")
