"""Compatibility import for :mod:`frozen_scba.provenance`."""
import sys

from frozen_scba import provenance

sys.modules[__name__] = provenance
