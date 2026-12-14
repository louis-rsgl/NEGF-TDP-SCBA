"""Validated paired-pole fit of the frozen phonon lesser self-energy."""
from dataclasses import dataclass
import hashlib
import time
import warnings

import numpy as np
from scipy.integrate import quad, IntegrationWarning


class LesserFitError(RuntimeError):
    pass


def pole_probes(poles, *, validation=False):
    """Resolve narrow rational features between the original grid nodes."""
    lower=np.asarray(poles)[np.asarray(poles).imag<0]
    offsets=np.array([-8,-4,-2,-1,-.5,-.25,0,.25,.5,1,2,4,8])
    if validation:
        offsets=np.r_[offsets,[-3,-1.5,-.75,-.125,.125,.75,1.5,3]]
    return (lower.real[:,None]+abs(lower.imag[:,None])*offsets).ravel()


def paired_symmetry_valid(poles, weights, tolerance=1e-10):
    """Check that each lower pole and weight has an upper conjugate partner."""
    from scipy.optimize import linear_sum_assignment
    poles = np.asarray(poles, complex).reshape(-1)
    weights = np.asarray(weights, complex).reshape(-1)
    if len(poles) != len(weights) or not np.all(np.isfinite(poles)) or not np.all(np.isfinite(weights)):
        return False
    lower = np.flatnonzero(poles.imag < 0)
    upper = np.flatnonzero(poles.imag > 0)
    if len(lower) != len(upper) or len(lower) + len(upper) != len(poles):
        return False
    if not len(lower):
        return True
    p, a = poles[lower].conjugate(), weights[lower].conjugate()
    p2, a2 = poles[upper], weights[upper]
    pdiff = abs(p[:,None]-p2)/(1+np.maximum(abs(p[:,None]),abs(p2)))
    adiff = abs(a[:,None]-a2)/(1+np.maximum(abs(a[:,None]),abs(a2)))
    cost = np.maximum(pdiff, adiff)
    i, j = linear_sum_assignment(cost)
    return bool(np.all(cost[i,j] <= tolerance))


@dataclass(frozen=True)
class LesserPoleCache:
    poles: np.ndarray
    weights: np.ndarray  # real spectrum F=-i Sigma_ep_less, including both partners
    max_abs_error: float = 0.
    max_scaled_error: float = 0.
    spectral_weight_error: float = 0.
    tail_abs_integral: float | None = 0.
    integrated_abs_error: float = 0.
    tail_policy: str = 'legacy_outside_weight'
    tail_error_bound: float | None = None
    fit_method: str = 'minipole_rf'

    def spectrum(self, energies):
        z = np.asarray(energies, complex)
        if len(self.poles)==0:
            return np.zeros_like(z)
        # Fits have zero 1/z moment. Evaluate that cancellation algebraically
        # in the far tails instead of subtracting much larger 1/z terms.
        far = abs(z)>2*max(1.,float(np.max(abs(self.poles))))
        flat=z.reshape(-1); mask=far.reshape(-1)
        result=np.empty_like(flat)
        result[~mask]=np.sum(self.weights/(flat[~mask,None]-self.poles),axis=-1)
        result[mask]=np.sum(self.weights*self.poles/
            (flat[mask,None]*(flat[mask,None]-self.poles)),axis=-1)
        return result.reshape(z.shape)


def positive_spectrum_from_factor(poles, amplitudes):
    """Build F(z)=H(z) H#(z) from a stable simple-pole factor H.

    H(z)=sum a_j/(z-p_j), Im(p_j)<0, and H#(z)=conj(H(conj(z))).
    On the real axis this is exactly |H(E)|**2. The partial fractions
    have simple conjugate pole pairs and a vanishing 1/E moment, so they
    can be used by the existing contour contraction. Positivity is a
    property of the factor, not a grid-only sign test.
    """
    p = np.asarray(poles, complex).reshape(-1)
    a = np.asarray(amplitudes, complex).reshape(-1)
    if (len(p) == 0 or len(p) != len(a) or not np.all(np.isfinite(p))
            or not np.all(np.isfinite(a)) or np.any(p.imag >= 0)):
        raise ValueError('Factor needs finite amplitudes and lower-half-plane poles')
    separation = abs(p[:, None] - p[None, :])
    np.fill_diagonal(separation, np.inf)
    scale = np.maximum(1., np.maximum(abs(p[:, None]), abs(p[None, :])))
    if np.any(separation < 1e-12 * scale):
        raise ValueError('Repeated or unresolved factor poles require a higher-order representation')
    residues = a * np.sum(a.conjugate()[None, :] / (p[:, None] - p.conjugate()[None, :]), axis=1)
    poles = np.r_[p, p.conjugate()]
    weights = np.r_[residues, residues.conjugate()]
    if not np.all(np.isfinite(weights)):
        raise ValueError('Non-finite spectral-factor residues')
    return LesserPoleCache(poles, weights, fit_method='positive_spectral_factor')


def fit_real_spectrum(function, *, tolerance, moment_limit, mapping_scale, pole_order=None,
                      return_metadata=False):
    from mini_pole import MiniPoleRf
    class LinearGridMiniPoleRf(MiniPoleRf):
        """Same MPM/ESPRIT, with converged moments of the actual interpolant.

        QUADPACK's generic oscillatory integrator can miss the known grid
        corners. Integrating each interpolation cell avoids that noise and
        never allocates an energy-by-energy matrix.
        """
        def cal_hk_inf(self, functions, k_max=999, sing_vals=None):
            angles = np.sort(2*np.arctan2(self.wp_max,function.grid))
            left,right = angles[:-1],angles[1:]
            previous = None
            for order in (8,16,32,64,128):
                nodes,weights = np.polynomial.legendre.leggauss(order)
                theta = ((left[:,None]+right[:,None])/2
                         +(right-left)[:,None]/2*nodes).ravel()
                qweight = ((right-left)[:,None]/(4*np.pi)*weights).ravel()
                values = function(self.wp_max/np.tan(theta/2))*qweight
                step = np.exp(1j*theta)
                phase = step.copy()
                moments = np.empty(k_max,complex)
                for k in range(k_max):
                    moments[k] = np.dot(values,phase)
                    phase *= step
                if previous is not None and np.max(abs(moments-previous)) <= .1*self.err:
                    self.h_k = moments[:,None]
                    return
                previous = moments
            raise LesserFitError('Piecewise-linear MiniPole moments did not converge')
    implementation = LinearGridMiniPoleRf if hasattr(function,'grid') else MiniPoleRf
    if pole_order is not None and (int(pole_order) != pole_order or pole_order < 1):
        raise ValueError('pole_order must be a positive integer')
    fit = implementation([function], func_type='real', interval_type='infinite',
                     wp_max=mapping_scale, err=tolerance, k_max=moment_limit,
                     M=pole_order, compute_const=False)
    poles = np.asarray(fit.pole_location, complex).reshape(-1)
    weights = np.asarray(fit.pole_weight, complex).reshape(-1)
    if len(poles) == 0 or np.any(poles.imag >= 0) or not np.all(np.isfinite(weights)):
        raise LesserFitError('MiniPole returned no valid lower-half-plane lesser poles')
    # Infinite-interval real mode reconstructs 2 Re(sum a/(E-p)).
    result = (np.r_[poles, poles.conjugate()], np.r_[weights, weights.conjugate()])
    if return_metadata:
        gamma = np.asarray(fit.p_f.gamma)
        inside = abs(gamma) < 1.
        mapped_weights = (fit.p_f.omega[inside]
                          * fit.con_map.dz(gamma[inside]).reshape(-1, 1))
        negligible = int(np.count_nonzero(np.max(abs(mapped_weights), axis=1) <= tolerance))
        return (*result, dict(requested_order=pole_order,
                              effective_esprit_rank=int(fit.p_f.M),
                              retained_lower_poles=len(poles),
                              rejected_outside_unit_disk=int(np.count_nonzero(~inside)),
                              discarded_negligible_weights=negligible))
    return result


def refine_lesser_residues(sys, frozen, poles, *, outside_window_zero=True,
                           max_training_points=None, core_window=None):
    """Refit fixed poles; optionally train only on resolved stationary data.

    The historical default includes zero-valued probes outside the stationary
    window. Tail-aware diagnostic callers can omit that unsupported assumption
    and cap the regular-grid samples while retaining the core and pole probes.
    """
    from scipy.linalg import null_space
    target = (-1j * frozen.Sigma_ep_less).real
    function = lambda x: np.interp(x, frozen.w, target, left=0., right=0.)
    p = np.asarray(poles)[np.asarray(poles).imag < 0]
    if len(p) == 0:
        raise LesserFitError('At least one lower pole is needed for constrained refinement')
    span = frozen.w[-1]-frozen.w[0]
    tail_distance = np.geomspace(max(np.diff(frozen.w).min(),span*1e-6),span*1e4,256)
    if max_training_points is not None and (int(max_training_points)!=max_training_points or max_training_points<3):
        raise ValueError('max_training_points must be an integer of at least 3')
    sample=frozen.w if max_training_points is None else frozen.w[
        np.unique(np.linspace(0,len(frozen.w)-1,min(int(max_training_points),len(frozen.w)),dtype=int))]
    core=np.array([],float)
    if core_window is not None:
        left,right=map(float,core_window)
        if not frozen.w[0]<=left<right<=frozen.w[-1]:raise ValueError('Invalid core window')
        core=frozen.w[(frozen.w>=left)&(frozen.w<=right)]
    extra=np.r_[frozen.w[0]-tail_distance,frozen.w[-1]+tail_distance] if outside_window_zero else np.array([])
    probes = np.unique(np.r_[sample, (sample[1:]+sample[:-1])/2,core,extra,pole_probes(poles)])
    if not outside_window_zero:probes=probes[(probes>=frozen.w[0])&(probes<=frozen.w[-1])]
    basis = 1/(probes[:,None]-p[None,:])
    design = 2*np.c_[basis.real, -basis.imag]
    constraint = np.array([np.r_[np.ones(len(p)),np.zeros(len(p))],
                           np.r_[np.zeros(len(p)),np.ones(len(p))]])
    null = null_space(constraint)
    moments_target = np.array([0., np.trapezoid(target,frozen.w)/(2*np.pi)])
    particular = np.linalg.lstsq(constraint,moments_target,rcond=None)[0]
    values = function(probes)
    scale = sys.lesser_fit_abs_tol + sys.lesser_fit_rel_tol*np.abs(values)
    coefficients = particular + null @ np.linalg.lstsq((design @ null)/scale[:,None],
        (values-design@particular)/scale,rcond=1e-12)[0]
    a = coefficients[:len(p)] + 1j*coefficients[len(p):]
    return np.r_[p,p.conjugate()], np.r_[a,a.conjugate()]


def validate_lesser(sys, frozen, poles, weights, *, tail_reference=None):
    grid = frozen.w
    target = np.asarray((-1j * frozen.Sigma_ep_less).real)
    near=pole_probes(poles,validation=True)
    near=near[(near>=grid[0]) & (near<=grid[-1])]
    probes = np.unique(np.r_[grid, (grid[1:] + grid[:-1]) / 2,
                             .75*grid[1:]+.25*grid[:-1],.25*grid[1:]+.75*grid[:-1],near])
    expected = np.interp(probes, grid, target)
    candidate = LesserPoleCache(poles, weights)
    fitted = candidate.spectrum(probes).real
    error = np.abs(fitted - expected)
    band = sys.lesser_fit_abs_tol + sys.lesser_fit_rel_tol * np.abs(expected)
    lower = poles.imag < 0
    # A nonzero 1/E coefficient is not integrable on the full real line.
    tail_coefficient = abs(np.sum(weights))
    scale = max(1., float(np.sum(np.abs(weights))))
    if tail_coefficient > 1e-11 * scale:
        raise LesserFitError(f'Lesser fit has a nonintegrable 1/E tail ({tail_coefficient:.3e})')
    fitted_weight = float((-1j * np.sum(weights[lower])).real)
    expected_weight = float(np.trapezoid(target, grid) / (2*np.pi))
    # The legacy outside-core weight is not an error estimate and must not
    # gate or introduce quadrature failures into resolved-reference checks.
    tail = None if tail_reference is not None else (
        tail_integral_bound(candidate,grid[0],grid[-1],sys.lesser_spectral_weight_tol)
        if len(poles) else 0.)
    integrated = float(np.trapezoid(error, probes) / (2*np.pi))
    # This is an estimate on the sampled finite stationary window, not a
    # rigorous continuum norm or a bound on the transient current.
    grid_error = fitted[np.searchsorted(probes, grid)] - target
    grid_l2_error = float(np.sqrt(np.trapezoid(grid_error**2, grid) / (2*np.pi)))
    resolved_tail=None
    if tail_reference is not None:
        from frozen_scba.tail_accuracy import tail_accuracy_metrics
        tail_tolerance=getattr(sys,'lesser_tail_error_tol',None)
        if tail_tolerance is None:tail_tolerance=sys.lesser_spectral_weight_tol
        resolved_tail=tail_accuracy_metrics(candidate,grid,target,tail_reference,tail_tolerance,
            pointwise_abs_tol=sys.lesser_fit_abs_tol,pointwise_rel_tol=sys.lesser_fit_rel_tol)
        resolved_tail['tail_error_tolerance']=float(tail_tolerance)
        # The target integral must include the resolved physical tail. The
        # unobserved nonnegative target weight is bounded separately.
        expected_weight=float(np.trapezoid(np.asarray(tail_reference.spectrum,float),
                                         np.asarray(tail_reference.energy,float))/(2*np.pi))
    diagnostics = dict(max_abs_error=float(error.max()), max_scaled_error=float(np.max(error/band)),
                       spectral_weight_error=abs(fitted_weight-expected_weight),
                       tail_abs_integral=None if tail is None else float(tail), integrated_abs_error=integrated,
                       grid_l2_error_estimate=grid_l2_error,
                       minimum_spectrum=float(fitted.min()), tail_coefficient=float(tail_coefficient),
                       pointwise_valid=bool(np.max(error/band) <= 1),
                       spectral_weight_valid=bool(abs(fitted_weight-expected_weight) <= sys.lesser_spectral_weight_tol),
                       tail_valid=bool(tail is not None and tail <= sys.lesser_spectral_weight_tol),
                       integrated_valid=bool(integrated <= sys.lesser_integrated_abs_tol),
                       sign_valid=bool(np.all(fitted >= -band)),
                       symmetry_valid=paired_symmetry_valid(poles,weights))
    if resolved_tail is not None:
        omitted=resolved_tail['physical_outside_reference_abs_bound']
        diagnostics['resolved_reference_weight']=expected_weight
        diagnostics['spectral_weight_valid']=bool(omitted is not None and
            abs(fitted_weight-expected_weight)+omitted<=sys.lesser_spectral_weight_tol)
        diagnostics.update(resolved_tail)
        diagnostics['sign_valid']=bool(diagnostics['sign_valid'] and resolved_tail['resolved_tail_sign_valid'])
        diagnostics['pointwise_valid']=bool(diagnostics['pointwise_valid'] and resolved_tail['resolved_tail_pointwise_valid'])
    accepted = all(diagnostics[k] for k in ('pointwise_valid','spectral_weight_valid',
                   'tail_valid','integrated_valid','sign_valid','symmetry_valid'))
    return bool(accepted), diagnostics


def tail_integral_bound(candidate, left, right, tolerance):
    """Resolved finite-tail quadrature plus an explicit asymptotic bound.

    Splitting at pole-width scales prevents missing narrow exterior features.
    The geometric expansion bounds the unintegrated part of both tails; no
    infinite-interval QUADPACK estimate is accepted without a tail bound.
    """
    p,w=candidate.poles,candidate.weights
    radius=max(1.,float(np.max(abs(p))))
    moments=np.array([np.sum(w*p**k) for k in range(1,8)])
    rounding=np.array([8*np.finfo(float).eps*np.sum(abs(w*p**k)) for k in range(1,8)])
    bound_at=lambda R: (sum((abs(moments[k-1])+rounding[k-1])/(k*R**k) for k in range(1,8))
                        +np.sum(abs(w))*radius**8/(8*R**8*(1-radius/R)))
    R=16*max(radius,abs(left),abs(right))
    for _ in range(40):
        bound=2*bound_at(R)/(2*np.pi)
        if bound<=tolerance*.05:
            break
        R*=2
    else:
        raise LesserFitError('Could not bound the lesser asymptotic tails')
    probes=pole_probes(p,validation=True)
    total=bound
    with warnings.catch_warnings():
        warnings.simplefilter('error',IntegrationWarning)
        for a,b in ((-R,left),(right,R)):
            # Geometric spacing also resolves the near-window contribution
            # when R had to grow far beyond the sampled energy window.
            extent=b-a
            offsets=np.geomspace(max(extent*1e-12,1e-8),extent,40)
            nodes=np.unique(np.r_[a,b,a+offsets,b-offsets,probes[(probes>a)&(probes<b)]])
            nodes=nodes[(nodes>=a)&(nodes<=b)]
            for lo,hi in zip(nodes[:-1],nodes[1:]):
                value,error=quad(lambda x: abs(candidate.spectrum(x).real),lo,hi,
                                 epsabs=tolerance*.05/len(nodes),epsrel=1e-7,limit=100)
                total+=(value+error)/(2*np.pi)
    return float(total)


def build_lesser_poles(sys, frozen, *, tail_reference=None):
    if sys.g_q == 0:
        return None
    for name in ('lesser_fit_abs_tol','lesser_fit_rel_tol','lesser_spectral_weight_tol',
                 'lesser_integrated_abs_tol','lesser_mapping_scale','mpm_tol'):
        value = getattr(sys,name)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and positive')
    tail_tolerance=getattr(sys,'lesser_tail_error_tol',None)
    if tail_tolerance is not None and (not np.isfinite(tail_tolerance) or tail_tolerance<=0):
        raise ValueError('lesser_tail_error_tol must be finite and positive when supplied')
    if sys.lesser_moment_limit < 8 or int(sys.lesser_moment_limit) != sys.lesser_moment_limit:
        raise ValueError('lesser_moment_limit must be an integer >= 8')
    target_complex = -1j * frozen.Sigma_ep_less
    if np.max(np.abs(target_complex.imag)) > sys.lesser_fit_abs_tol:
        raise LesserFitError('Frozen lesser self-energy is not purely imaginary within tolerance')
    target = target_complex.real
    if not np.all(np.isfinite(target)) or not np.all(np.isfinite(frozen.w)) or np.any(np.diff(frozen.w)<=0):
        raise LesserFitError('Invalid frozen lesser data or energy grid')
    core_frozen=frozen
    if tail_reference is not None:
        from types import SimpleNamespace
        xref=np.asarray(tail_reference.energy,float);yref=np.asarray(tail_reference.spectrum,float)
        outside=tail_reference.outside_abs_weight_bound
        if (not tail_reference.stationary_window_converged or outside is None
                or not np.isfinite(outside) or outside<0 or not tail_reference.outside_bound_provenance):
            raise LesserFitError('A converged tail reference and justified omitted-tail bound are required')
        if (xref.ndim!=1 or yref.shape!=xref.shape or len(xref)<2 or not np.all(np.isfinite(xref))
                or not np.all(np.isfinite(yref)) or np.any(np.diff(xref)<=0)
                or xref[0]>=frozen.w[0] or xref[-1]<=frozen.w[-1]
                or not np.isfinite(tail_reference.overlap_max_abs_tolerance)
                or tail_reference.overlap_max_abs_tolerance<0
                or np.max(abs(np.interp(frozen.w,xref,yref)-target))>tail_reference.overlap_max_abs_tolerance):
            raise LesserFitError('Extended stationary reference is invalid or does not agree with the core')
        frozen=SimpleNamespace(w=xref,Sigma_ep_less=1j*yref)
        target=yref
    if np.all(target == 0):
        empty = np.array([],complex); empty.flags.writeable=False
        if tail_reference is not None:
            valid,diagnostics=validate_lesser(sys,core_frozen,empty,empty,tail_reference=tail_reference)
            if not valid:raise LesserFitError(f'Zero sampled spectrum has unresolved tail: {diagnostics}')
            return LesserPoleCache(empty,empty,fit_method='identically_zero',tail_policy='resolved_reference',
                                   tail_error_bound=diagnostics['tail_error_bound'])
        return LesserPoleCache(empty,empty,fit_method='identically_zero')
    function = lambda x: np.interp(x, frozen.w, target, left=0., right=0.)
    function.grid = frozen.w
    rep = sys.reporter()
    identity = hashlib.sha256(np.asarray(frozen.w).tobytes()+np.asarray(target).tobytes()).hexdigest()
    rep.artifact('lesser_fit_input',dict(energy=frozen.w,target=target),
                 sha256=identity,interpolation='linear',outside_window=('bounded_zero_extension' if tail_reference is not None else 'zero'))
    last_error = None
    for attempt, moments in enumerate((sys.lesser_moment_limit, 2*sys.lesser_moment_limit), 1):
        tolerance = sys.mpm_tol / (10**(attempt-1))
        started = time.monotonic()
        rep.event('lesser_fit', attempt=attempt, method='minipole_rf',
                  fitted_quantity='-i Sigma_ep_less', moment_limit=moments,
                  tolerance=tolerance, outcome='started')
        try:
            poles, weights = fit_real_spectrum(function, tolerance=tolerance,
                moment_limit=moments, mapping_scale=sys.lesser_mapping_scale)
            rep.artifact('lesser_raw',dict(poles=poles,weights=weights),attempt=attempt,
                         tolerance=tolerance,moment_limit=moments,input_sha256=identity)
            # Enforce the known zero 1/E moment by a constrained least-squares
            # residue refinement on the fixed MiniPole poles. This is not
            # clipping: validation below checks the entire resulting fit.
            poles, weights = refine_lesser_residues(sys, frozen, poles,
                outside_window_zero=tail_reference is None,
                max_training_points=None if tail_reference is None else 10000,
                core_window=None if tail_reference is None else (core_frozen.w[0],core_frozen.w[-1]))
            p = poles[poles.imag < 0]
            accepted, diagnostics = validate_lesser(sys, core_frozen, poles, weights,tail_reference=tail_reference)
            rep.artifact('lesser_pole_candidate', dict(poles=poles, weights=weights,
                         energy=frozen.w, target=target), attempt=attempt,
                         accepted=accepted, **diagnostics)
            rep.event('lesser_fit', kind='lesser_fit', attempt=attempt, method='minipole_rf',
                      terms=len(p), moment_limit=moments, tolerance=tolerance,
                      accepted=accepted, step_seconds=time.monotonic()-started, **diagnostics)
            if accepted:
                for value in (poles, weights):
                    value.flags.writeable = False
                extras={k:diagnostics[k] for k in ('max_abs_error','max_scaled_error','spectral_weight_error','tail_abs_integral','integrated_abs_error')}
                if tail_reference is not None:extras.update(tail_policy='resolved_reference',tail_error_bound=diagnostics['tail_error_bound'])
                return LesserPoleCache(poles,weights,**extras)
            last_error = f'validation failed: {diagnostics}'
        except Exception as exc:
            last_error = str(exc)
            rep.event('lesser_fit', kind='lesser_fit', attempt=attempt, method='minipole_rf',
                      accepted=False, error=last_error, step_seconds=time.monotonic()-started)
    raise LesserFitError(f'Frozen lesser self-energy pole fit failed; no transient result produced: {last_error}')
