"""Compatibility import for :mod:`frozen_scba.distribution`."""
import sys

from frozen_scba import distribution

sys.modules[__name__] = distribution
