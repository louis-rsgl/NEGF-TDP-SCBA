"""Compatibility import for :mod:`frozen_scba.stationary`."""
import sys

from frozen_scba import stationary

sys.modules[__name__] = stationary
