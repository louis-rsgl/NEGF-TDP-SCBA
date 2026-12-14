"""One-energy current evaluation: Lorentzian leads and fitted lesser poles."""
import numpy as np

from frozen_scba.distribution import fermi_dirac
from frozen_scba.pole_history import PoleHistory, phonon_self_energy_contracted

CURRENT_METHOD = 'lorentzian_leads_frozen_sigma_ep_poles_v2'


def estimate_current_workspace(sys, cache, lesser, n_energy, n_t, *, square_method='residue'):
    """Conservative incremental array budget, with no energy-squared term."""
    ns = len(cache.zeta)+len(sys.lead_names)+2
    nl = 0 if lesser is None else len(lesser.poles)
    # The modal path still uses the untiled upward branch, which can allocate
    # pole-by-energy temporaries. Keep the legacy reservation conservatively.
    square_arrays = (len(sys.lead_names)+2)*len(cache.xi_unbiased)*n_energy if sys.pulse_protocol=='square' else 0
    pole_workspace = 12*(nl+4*ns+4)**2 + 16*ns**2
    batch_workspace = 8*max(1,sys.current_energy_batch)*ns
    # Two copies cover construction temporaries and retained arrays. Library
    # fitting workspace is separate and has already been released at this stage.
    return int(2*16*(square_arrays+pole_workspace+batch_workspace+12*n_energy+4*n_t))


def current_all_poles(sys, t_max, n_t, n_energy, *, duration=None, square_method='residue', cluster_fallback=False, eta_treatment='legacy'):
    from frozen_scba import observables as o
    from frozen_scba.square_pulse import build_square_kernel_cache, A_square, C_square
    if square_method not in ('residue', 'modal'):
        raise ValueError('Unknown square-pulse method')
    if square_method == 'modal' and sys.pulse_protocol != 'square':
        raise ValueError('Modal square-pulse method requires a square pulse')
    if eta_treatment not in ('legacy', 'absorbing'):
        raise ValueError('Unknown eta treatment')
    if eta_treatment == 'absorbing' and (sys.pulse_protocol != 'square' or square_method != 'modal'):
        raise ValueError('Absorbing eta requires modal square-pulse treatment')
    if eta_treatment == 'absorbing' and (not np.isfinite(sys.ETA) or sys.ETA < 0):
        raise ValueError('Absorbing eta must be finite and nonnegative')
    if n_t < 2:
        raise ValueError('n_t must be at least 2 for continuity diagnostics.')
    if not np.isfinite(t_max) or t_max <= 0:
        raise ValueError('t_max must be finite and positive')
    method = CURRENT_METHOD if eta_treatment == 'legacy' else 'lorentzian_leads_frozen_sigma_ep_poles_finite_eta_absorber_v1'
    frozen = sys.frozen_scba()
    cache = sys.prepare_poles()
    energies = o._current_grid(sys, frozen, None, n_energy)
    rep = sys.reporter()
    rep.event('analytic_history', current_method=method, outcome='started')
    history = PoleHistory(sys, cache, dot_broadening=sys.ETA if eta_treatment == 'absorbing' else 0.)
    lesser = sys.prepare_lesser_poles()
    memory_bytes = estimate_current_workspace(sys,cache,lesser,len(energies),n_t,square_method=square_method)
    rep.event('current_memory', additional_bytes=memory_bytes, n_energy=len(energies),
              current_method=method, outcome='reserve')
    square = sys.pulse_protocol == 'square'
    sq = None
    extra = dict(current_method=method, lead_reduction='upper_lorentzian_residue',
                 eta_treatment=eta_treatment,
                 phonon_cluster_fallback=bool(cluster_fallback),
                 phonon_reduction='frozen_sigma_ep_inner_residues_outer_lorentzian',
                 dense_energy_history_bytes=0,
                 estimated_current_workspace_bytes=memory_bytes,
                 lesser_poles=0 if lesser is None else len(lesser.poles))
    if lesser is not None:
        extra.update(lesser_max_scaled_error=lesser.max_scaled_error,
                     lesser_spectral_weight_error=lesser.spectral_weight_error,
                     lesser_tail_abs_integral=lesser.tail_abs_integral,
                     lesser_tail_policy=lesser.tail_policy,
                     lesser_tail_error_bound=lesser.tail_error_bound)
    if square:
        duration = sys.pulse_duration if duration is None else float(duration)
        if duration is None or duration != sys.pulse_duration:
            raise ValueError('Square duration must match the System cache duration')
        times = o.square_time_grid(t_max, n_t, duration)
        if square_method == 'residue':
            sq = build_square_kernel_cache(sys, energies, duration, cache)
        else:
            from frozen_scba.square_modal import SquareModal, validate_switch, validate_finite_eta_switch
            modal = SquareModal(history, duration)
            rep.event('square_validation', outcome='started', method='modal')
            if eta_treatment == 'absorbing':
                switch_metrics = validate_finite_eta_switch(sys, modal, energies, max(1,int(sys.current_energy_batch)))
            else:
                switch_metrics = validate_switch(sys, cache, modal, energies, max(1,int(sys.current_energy_batch)))
            rep.event('square_validation', kind='outcome', method='modal', accepted=True, **switch_metrics)
            extra.update(switch_metrics)
        extra.update(square_post_turnoff_method=square_method)
        extra.update(pulse_duration=duration,
                     square_pre_turnoff_points=int(np.count_nonzero(times<=duration)),
                     square_post_turnoff_points=int(np.count_nonzero(times>duration)),
                     square_turnoff_index=int(np.argmin(abs(times-duration))),
                     **({} if sq is None else dict(square_turnoff_A_abs_error=sq.turnoff_A_abs_error,
                     square_turnoff_A_scaled_error=sq.turnoff_A_scaled_error,
                     square_turnoff_C_abs_error=sq.turnoff_C_abs_error,
                     square_turnoff_C_scaled_error=sq.turnoff_C_scaled_error,
                     square_residue_n_theta=int(sys.square_residue_n_theta),
                     square_residue_abs_tolerance=sys.square_residue_abs_tol,
                     square_residue_rel_tolerance=sys.square_residue_rel_tol,
                     square_residue_cancellation_rel_tolerance=sys.square_residue_cancellation_rel_tol,
                     square_residue_candidates=sq.residue_candidate_count,
                     square_residue_clusters=sq.residue_cluster_count,
                     square_residue_cancelled=sq.residue_cancelled_count,
                     square_residue_negligible=sq.residue_negligible_count,
                     square_residue_abs_error=sq.residue_max_abs_error,
                     square_residue_scaled_error=sq.residue_max_scaled_error)))
    else:
        times = np.linspace(0.,t_max,n_t)
        if sys.pulse_protocol == 'upward':
            extra.update(o._upward_boundary_gate(sys,cache,energies))
    currents = {lead:np.empty(n_t) for lead in sys.lead_names}
    occupation = np.empty(n_t)
    occupation_leads = np.empty(n_t)
    occupation_ph = np.empty(n_t)
    batch = max(1, int(sys.current_energy_batch))
    total = n_t * len(sys.lead_names) * ((len(energies) + batch - 1) // batch)
    completed = 0
    rep.event('transient_current', completed=completed, total=total, unit='energy_batches',
              current_method=method)
    for ti, t in enumerate(times):
        if square and square_method == 'modal' and t > duration:
            av = {a:modal.evaluate(energies, t, sys.Delta(a), batch) for a in sys.lead_names}
            cv = {w:modal.evaluate(energies + w, t, 0., batch) for w in (-sys.w_q,sys.w_q)}
        elif square and eta_treatment == 'absorbing':
            av = {a:np.empty(len(energies),complex) for a in sys.lead_names}
            cv = {w:np.empty(len(energies),complex) for w in (-sys.w_q,sys.w_q)}
            aterms = {a:history.terms(t,a,-1j*sys.W,source_lead=a) for a in sys.lead_names}
            cterms = {w:history.terms(t,sys.lead_names[0],-1j*sys.W,omega=w) for w in cv}
            for start in range(0,len(energies),batch):
                sl = slice(start,min(start+batch,len(energies))); e=energies[sl]
                for alpha in av: av[alpha][sl] = sum(term.values(e) for term in aterms[alpha])[0]
                for omega in cv: cv[omega][sl] = sum(term.values(e) for term in cterms[omega])[0]
        elif square:
            av = {a:np.asarray(A_square(sys,energies,t,a,cache,sq)).reshape(-1) for a in sys.lead_names}
            cv = {w:np.asarray(C_square(sys,w,energies,t,cache,sq)).reshape(-1) for w in (-sys.w_q,sys.w_q)}
        else:
            af = o.A_up if sys.pulse_protocol=='upward' else o.A_down
            cf = o.C_up if sys.pulse_protocol=='upward' else o.C_down
            av = {a:np.asarray(af(sys,energies,t,a,cache)).reshape(-1) for a in sys.lead_names}
            cv = {w:np.asarray(cf(sys,w,energies,t,cache)).reshape(-1) for w in (-sys.w_q,sys.w_q)}
        occupation[ti], occupation_leads[ti], occupation_ph[ti] = o._occupation(sys,frozen,energies,av,cv,components=True)
        for alpha in sys.lead_names:
            lead_integrand = np.empty(len(energies),complex)
            outer_integrand = np.empty(len(energies))
            phonon_integral = (phonon_self_energy_contracted(history,lesser,t,alpha,cluster_fallback=True)
                               if lesser is not None and cluster_fallback else
                               phonon_self_energy_contracted(history,lesser,t,alpha)
                               if lesser is not None else 0j)
            for start in range(0,len(energies),batch):
                stop = min(start+batch,len(energies)); e=energies[start:stop]
                lead_integrand[start:stop] = 0
                for beta in sys.lead_names:
                    h,k = history.evaluate(e,t,alpha,-1j*sys.W,source_lead=beta)
                    lead_integrand[start:stop] += (1j * fermi_dirac(e,sys.beta_fc(beta),sys.mu_fc(beta))
                        * o.linewidth(sys,beta,e) * h * k.conjugate())
                outer_integrand[start:stop] = o.linewidth(sys,alpha,e).real * np.imag(
                    fermi_dirac(e,sys.beta_fc(alpha),sys.mu_fc(alpha))*av[alpha][start:stop])
                completed += 1
                rep.event('transient_current',kind='batch',lead=alpha,completed=completed,total=total,
                          unit='energy_batches',time_index=ti+1,time_total=n_t,time_dimless=float(t))
            contracted_leads = sys.Gamma0(alpha)*sys.W/2 * o._integrate_energy(sys,lead_integrand,energies)/(2*np.pi)
            currents[alpha][ti] = -2 * (contracted_leads.imag + phonon_integral.imag
                + o._integrate_energy(sys,outer_integrand,energies)/(2*np.pi))
        if not all(np.isfinite(currents[a][ti]) for a in sys.lead_names):
            raise RuntimeError('Non-finite pole current')
        rep.event('transient_current',kind='timepoint',time_index=ti+1,time_total=n_t,time_dimless=float(t),
                  occupation=float(occupation[ti]),currents={a:float(currents[a][ti]) for a in sys.lead_names},
                  region='post-turnoff' if square and t>duration else 'pulse')
    rep.event('transient_validation', outcome='started')
    continuity = o.continuity_residual(currents,occupation,times)
    if eta_treatment == 'absorbing':
        sink = 2*sys.ETA*occupation
        stationary_n = float(np.trapezoid(frozen.G_reference_less.imag,frozen.w)/(2*np.pi))
        extra.update(eta_absorber=float(sys.ETA), eta_absorber_model='retarded -i eta; no lesser source',
                     initial_stationary_occupation=stationary_n,
                     initial_occupation_difference=float(occupation[0]-stationary_n),
                     max_eta_sink=float(np.max(np.abs(sink))),
                     max_continuity_minus_eta_sink=float(np.max(np.abs(continuity-sink))))
    diagnostics = o._transient_diagnostics(sys,frozen,cache,energies,continuity,extra)
    o._archive_transient(sys,times,currents,occupation,continuity,diagnostics)
    rep.artifact('occupation_components',
                 dict(time_dimless=times, n_leads=occupation_leads, n_ph=occupation_ph),
                 definition='contributions to electronic dot occupation')
    return o.TransientResult(times, currents, occupation, continuity, diagnostics,
                             occupation_leads, occupation_ph)
