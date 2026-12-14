"""Compatibility import for :mod:`frozen_scba.square_pulse`."""
import sys

from frozen_scba import square_pulse

sys.modules[__name__] = square_pulse
