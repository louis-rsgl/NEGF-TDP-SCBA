"""Compatibility import for :mod:`frozen_scba.observables`."""
import sys

from frozen_scba import observables

sys.modules[__name__] = observables
