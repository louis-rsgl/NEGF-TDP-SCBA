"""Compatibility import for :mod:`frozen_scba.minimal_poles`."""
import sys

from frozen_scba import minimal_poles

sys.modules[__name__] = minimal_poles
