"""Tiled endpoint propagation for post-turnoff square-pulse amplitudes."""
import numpy as np


class SquareModal:
    """Evaluate dot responses from the existing PoleHistory realization."""

    def __init__(self, history, duration):
        self.history = history
        self.duration = float(duration)
        self.modes = []
        for biased in (False, True):
            poles, vectors, inverse, transfer = history.endpoints[biased]
            active = np.max(np.abs(transfer), axis=0) > 1e-13
            self.modes.append((poles, vectors, inverse, poles[active], transfer[:, active]))

    def _row(self, biased, time):
        poles, vectors, inverse, _, _ = self.modes[biased]
        return (vectors[0] * np.exp(-1j * poles * time)) @ inverse

    def _switched_row(self, row):
        poles, vectors, inverse, _, _ = self.modes[1]
        return ((row @ vectors) * np.exp(-1j * poles * self.duration)) @ inverse

    def evaluate(self, energies, time, delta, batch):
        if time <= self.duration:
            raise ValueError('Modal evaluator is only defined after turnoff')
        if batch < 1:
            raise ValueError('Energy batch size must be positive')
        x = np.asarray(energies, complex).reshape(-1) + 1e-14j
        _, _, _, p0, v0 = self.modes[0]
        _, _, _, p1, v1 = self.modes[1]
        row = self._row(False, time - self.duration)
        switched = self._switched_row(row)
        out = np.empty(len(x), dtype=complex)
        for start in range(0, len(x), batch):
            z = x[start:start + batch]
            a = 1 / (z[None, :] - p0[:, None])
            b = 1 / (z[None, :] + delta - p1[:, None])
            def apply(r):
                return (r @ v0) @ a - (r @ v1) @ b
            out[start:start + len(z)] = (v0[0] @ a
                - np.exp(1j * z * (time - self.duration)) * apply(row)
                + np.exp(1j * (z * time + delta * self.duration)) * apply(switched))
        return out


def validate_switch(sys, cache, modal, energies, batch):
    """Check post-turnoff continuation against the analytic pulse endpoint."""
    from frozen_scba.observables import _A_up_residue, _C_up_residue
    energies = np.asarray(energies, dtype=float).reshape(-1)
    t = np.nextafter(modal.duration, np.inf)
    max_a = max_c = 0.
    abs_a = abs_c = 0.
    for start in range(0, len(energies), batch):
        e = energies[start:start+batch]
        z = e.astype(complex) + 1e-14j
        for lead in sys.lead_names:
            actual = modal.evaluate(e, t, sys.Delta(lead), batch)
            expected = np.asarray(_A_up_residue(sys,z,modal.duration,lead,cache,enforce_boundary=False)).reshape(-1)
            error = np.abs(actual-expected)
            abs_a = max(abs_a, float(np.max(error)))
            max_a = max(max_a, float(np.max(error/(sys.mpm_fit_abs_tol+sys.mpm_green_rel_tol*np.abs(expected)))))
        for omega in (-sys.w_q, sys.w_q):
            actual = modal.evaluate(e+omega,t,0.,batch)
            expected = np.asarray(_C_up_residue(sys,omega,z,modal.duration,cache,enforce_boundary=False)).reshape(-1)
            error = np.abs(actual-expected)
            abs_c = max(abs_c, float(np.max(error)))
            max_c = max(max_c, float(np.max(error/(sys.mpm_fit_abs_tol+sys.mpm_green_rel_tol*np.abs(expected)))))
    if not np.all(np.isfinite([max_a, max_c, abs_a, abs_c])) or max(max_a, max_c) > 1:
        raise RuntimeError(f'Modal analytic turnoff validation failed: A={max_a:.3g}, C={max_c:.3g}')
    return dict(square_turnoff_A_abs_error=abs_a, square_turnoff_A_scaled_error=max_a,
                square_turnoff_C_abs_error=abs_c, square_turnoff_C_scaled_error=max_c)


def validate_finite_eta_switch(sys, modal, energies, batch):
    """Compare finite-eta state histories to the post-switch modal limit."""
    energies = np.asarray(energies, dtype=float).reshape(-1)
    t = np.nextafter(modal.duration, np.inf)
    maxima = {'A_abs': 0., 'A_scaled': 0., 'C_abs': 0., 'C_scaled': 0.}
    for start in range(0, len(energies), batch):
        e = energies[start:start+batch]
        for alpha in sys.lead_names:
            expected = modal.history.evaluate(e,modal.duration,alpha,-1j*sys.W,source_lead=alpha)[0]
            actual = modal.evaluate(e,t,sys.Delta(alpha),batch)
            err = np.abs(actual-expected)
            scale = sys.mpm_fit_abs_tol+sys.mpm_green_rel_tol*np.abs(expected)
            maxima['A_abs'] = max(maxima['A_abs'],float(np.max(err)))
            maxima['A_scaled'] = max(maxima['A_scaled'],float(np.max(err/scale)))
        for omega in (-sys.w_q,sys.w_q):
            expected = modal.history.evaluate(e,modal.duration,sys.lead_names[0],-1j*sys.W,omega=omega)[0]
            actual = modal.evaluate(e+omega,t,0.,batch)
            err = np.abs(actual-expected)
            scale = sys.mpm_fit_abs_tol+sys.mpm_green_rel_tol*np.abs(expected)
            maxima['C_abs'] = max(maxima['C_abs'],float(np.max(err)))
            maxima['C_scaled'] = max(maxima['C_scaled'],float(np.max(err/scale)))
    if not np.all(np.isfinite(list(maxima.values()))) or max(maxima['A_scaled'],maxima['C_scaled'])>1:
        raise RuntimeError(f'Finite-eta turnoff validation failed: {maxima}')
    return {f'square_turnoff_{key}_error': value for key,value in maxima.items()}
