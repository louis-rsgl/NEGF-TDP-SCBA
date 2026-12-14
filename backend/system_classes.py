"""Compatibility import for :mod:`frozen_scba.system`."""
import sys

from frozen_scba import system

sys.modules[__name__] = system
