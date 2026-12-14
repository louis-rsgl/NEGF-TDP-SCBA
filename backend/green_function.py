"""Compatibility import for :mod:`frozen_scba.green_function`."""
import sys

from frozen_scba import green_function

sys.modules[__name__] = green_function
