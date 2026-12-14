"""Compatibility import for :mod:`frozen_scba.units`."""
import sys

from frozen_scba import units

sys.modules[__name__] = units
