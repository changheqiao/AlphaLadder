"""The verified level, for a launcher that takes a seat profile by its module."""
from functools import partial

from . import chartered
from .chartered import PROBE, tools

installed = partial(chartered.installed, "verified")
