"""Resolved stationary tail errors and explicit unobserved-tail accounting.

This module does not assume that the physical spectrum vanishes beyond a
stationary grid. A caller must provide an independently justified upper bound
on its omitted absolute weight before a full-line error can be accepted.
"""
from dataclasses import dataclass
import numpy as np

from frozen_scba.lesser_poles import pole_probes, tail_integral_bound


@dataclass(frozen=True)
class ResolvedTailReference:
    energy: np.ndarray
    spectrum: np.ndarray
    stationary_window_converged: bool
    overlap_max_abs_tolerance: float
    outside_abs_weight_bound: float | None = None
    outside_bound_provenance: str | None = None


def _values(fit,energy,chunk=1024):
    energy=np.asarray(energy,float)
    return np.concatenate([fit.spectrum(energy[i:i+chunk]).real for i in range(0,len(energy),chunk)])


def tail_accuracy_metrics(fit, core_energy, core_spectrum, reference, tolerance, *,
                          pointwise_abs_tol=None,pointwise_rel_tol=None):
    """Estimate resolved tail error and conservatively account for remainder.

    Integral is over the reference grid's two portions outside the core,
    with interpolation of the reference and independent pole-scale probes.
    ``full_error_bound`` additionally uses a bound on the fit outside the
    reference grid and the caller-supplied bound on the true stationary tail.
    Discretization and stationary-grid agreement remain numerical estimates.
    """
    core=np.asarray(core_energy,float);target=np.asarray(core_spectrum,float)
    x=np.asarray(reference.energy,float);y=np.asarray(reference.spectrum,float)
    if (core.ndim!=1 or x.ndim!=1 or len(core)<2 or len(x)<2 or target.shape!=core.shape or y.shape!=x.shape
            or not np.all(np.isfinite(core)) or not np.all(np.isfinite(target))
            or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y))
            or np.any(np.diff(core)<=0) or np.any(np.diff(x)<=0)
            or x[0]>=core[0] or x[-1]<=core[-1]
            or not isinstance(reference.stationary_window_converged,(bool,np.bool_))
            or not np.isfinite(tolerance) or tolerance<=0
            or not np.isfinite(reference.overlap_max_abs_tolerance) or reference.overlap_max_abs_tolerance<0):
        raise ValueError('Invalid core or extended stationary tail reference')
    outside=reference.outside_abs_weight_bound
    if outside is not None and (not np.isfinite(outside) or outside<0 or not reference.outside_bound_provenance):
        raise ValueError('An omitted-tail bound requires a finite nonnegative value and provenance')
    overlap_delta=abs(np.interp(core,x,y)-target)
    overlap_max=float(overlap_delta.max())
    overlap_l1=float(np.trapezoid(overlap_delta,core)/(2*np.pi))
    # Probe both the interpolation cells and every pole-scale feature.
    features=pole_probes(fit.poles,validation=True)
    mid=(x[:-1]+x[1:])/2
    if (pointwise_abs_tol is None)!=(pointwise_rel_tol is None):
        raise ValueError('Both pointwise tolerances must be supplied together')
    if pointwise_abs_tol is not None and (not np.isfinite(pointwise_abs_tol) or pointwise_abs_tol<=0
            or not np.isfinite(pointwise_rel_tol) or pointwise_rel_tol<0):
        raise ValueError('Invalid pointwise tolerances')
    segments=[];minimum=np.inf;tail_sign=True;max_scaled=0.
    for left,right in ((x[0],core[0]),(core[-1],x[-1])):
        z=np.unique(np.r_[left,right,x[(x>left)&(x<right)],mid[(mid>left)&(mid<right)],
                          features[(features>left)&(features<right)]])
        fitted=_values(fit,z);expected=np.interp(z,x,y)
        residual=abs(fitted-expected);minimum=min(minimum,float(fitted.min()))
        band=0. if pointwise_abs_tol is None else pointwise_abs_tol+pointwise_rel_tol*abs(expected)
        tail_sign=tail_sign and bool(np.all(fitted>=-band))
        if pointwise_abs_tol is not None:max_scaled=max(max_scaled,float(np.max(residual/band)))
        segments.append(float(np.trapezoid(residual,z)/(2*np.pi)))
    fit_remainder=0. if len(fit.poles)==0 else float(tail_integral_bound(fit,x[0],x[-1],tolerance))
    resolved=sum(segments)
    total=None if outside is None else float(resolved+fit_remainder+outside)
    converged=bool(reference.stationary_window_converged)
    agreement=bool(overlap_max<=reference.overlap_max_abs_tolerance)
    return dict(tail_policy='resolved_reference',reference_window=[float(x[0]),float(x[-1])],
        core_window=[float(core[0]),float(core[-1])],reference_window_converged=converged,
        reference_overlap_max_abs=overlap_max,reference_overlap_integrated_abs=overlap_l1,
        reference_overlap_valid=agreement,resolved_tail_error_left=segments[0],
        resolved_tail_error_right=segments[1],resolved_tail_abs_error=resolved,
        resolved_tail_minimum=minimum,resolved_tail_sign_valid=tail_sign,
        resolved_tail_max_scaled_error=(None if pointwise_abs_tol is None else max_scaled),
        resolved_tail_pointwise_valid=(None if pointwise_abs_tol is None else bool(max_scaled<=1.)),
        global_positivity_certified=False,
        fit_outside_reference_abs_bound=fit_remainder,physical_outside_reference_abs_bound=outside,
        outside_bound_provenance=reference.outside_bound_provenance,tail_error_bound=total,
        tail_valid=bool(converged and agreement and total is not None and total<=tolerance),
        tail_error_note='Resolved integral and overlap are numerical estimates; the omitted stationary tail bound is supplied by the caller.')
