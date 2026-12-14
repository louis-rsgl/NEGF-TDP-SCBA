"""Stationary SCBA and frozen electron–phonon pulse transients."""

from .config import RunSettings, load_config, resolve_config
from .observables import TransientResult
from .pole_current import current_all_poles
from .system import LeadParams, System

__all__ = [
    "LeadParams", "RunSettings", "System", "TransientResult",
    "calculate", "load_config", "resolve_config",
]


def calculate(settings: RunSettings) -> TransientResult:
    """Solve the stationary reference, fit its poles and compute the transient."""
    return current_all_poles(
        settings.system, settings.time_end, settings.time_points,
        settings.current_energy_points, square_method=settings.square_method,
        eta_treatment=settings.eta_treatment,
    )
