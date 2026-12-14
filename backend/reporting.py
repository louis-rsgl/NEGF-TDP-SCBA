"""Compatibility import for :mod:`frozen_scba.reporting`."""
import sys

from frozen_scba import reporting

sys.modules[__name__] = reporting
