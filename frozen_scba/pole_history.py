"""Analytic histories of the existing rational Dyson propagator.

The auxiliary arrowhead matrix is a realization of the fitted self-energy,
not a new approximation. Its first resolvent entry is the cached Dyson GR.
An additional triangular row integrates the current history. This supplies
analytic continuation without conjugating a complex argument incorrectly.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eig


def exp_divided(a, b, t):
    """(exp(a*t)-exp(b*t))/(a-b), stable for decaying exponents."""
    a, b = np.broadcast_arrays(np.asarray(a, complex), np.asarray(b, complex))
    d = a - b
    out = np.empty_like(d)
    near = np.abs(d * t) < 1e-7
    out[near] = t * np.exp(b[near] * t) * (
        1 + d[near] * t / 2 + (d[near] * t)**2 / 6
    )
    left = (~near) & (a.real >= b.real)
    out[left] = -np.exp(a[left] * t) * np.expm1(-d[left] * t) / d[left]
    right = (~near) & ~left
    out[right] = np.exp(b[right] * t) * np.expm1(d[right] * t) / d[right]
    return out


@dataclass
class RationalTerm:
    time: float
    poles: np.ndarray
    weights: np.ndarray  # rows: dot response, integrated history

    def values(self, energies):
        energies = np.asarray(energies, complex).reshape(-1)
        return (self.weights @ (1 / (energies[None, :] - self.poles[:, None]))) * np.exp(
            1j * self.time * energies
        )[None, :]


class PoleHistory:
    """Finite sums for A/C and their integrated histories, all pulse protocols."""

    def __init__(self, sys, cache, *, dot_broadening=0.0):
        self.sys = sys
        self.cache = cache
        if not np.isfinite(dot_broadening) or dot_broadening < 0:
            raise ValueError('dot_broadening must be finite and nonnegative')
        self.dot_broadening = float(dot_broadening)
        self.endpoints = {}
        for biased in (False, True):
            diagonal = [sys.e_0 + cache.sigma_H + (sys.DELTA if biased else 0)
                        - 1j*self.dot_broadening]
            diagonal += [(sys.Delta(b) if biased else 0) - 1j * sys.W
                         for b in sys.lead_names]
            diagonal += list(cache.zeta)
            matrix = np.diag(np.asarray(diagonal, complex))
            matrix[0, 1:] = [sys.Gamma0(b) * sys.W / 2 for b in sys.lead_names] + list(cache.weights)
            matrix[1:, 0] = 1
            poles, vectors = eig(matrix)
            inverse = np.linalg.inv(vectors)
            if np.linalg.cond(vectors) > 1e12:
                raise RuntimeError("Defective rational history realization; pole basis is ill-conditioned")
            transfer = vectors * inverse[:, 0][None, :]
            self.endpoints[biased] = (poles, vectors, inverse, transfer)
        self._evolution_cache = {}

    def _evolution(self, biased, time, observation):
        key = (biased, float(time))
        poles, vectors, inverse, _ = self.endpoints[biased]
        if key not in self._evolution_cache:
            # Cache only the current observation time, not all Nt matrices.
            if len(self._evolution_cache) > 6:
                self._evolution_cache.clear()
            self._evolution_cache[key] = (vectors * np.exp(-1j * poles * time)) @ inverse
        base = self._evolution_cache[key]
        n = len(poles)
        result = np.zeros((n + 1, n + 1), complex)
        result[:n, :n] = base
        result[n, :n] = (vectors[0] * exp_divided(-1j * poles, -1j * observation, time)) @ inverse
        result[n, n] = np.exp(-1j * observation * time)
        return result

    def _transfer(self, biased, source_shift, observation):
        poles, _, _, transfer = self.endpoints[biased]
        n = len(poles)
        # Unexcited auxiliary modes (e.g. equal lead shifts) do not occur in
        # the driven resolvent. Remove them before dividing at a bath pole.
        active = np.max(np.abs(transfer), axis=0) > 1e-13
        p = poles[active]
        v = transfer[:, active]
        if np.any(np.abs(p - observation) < 1e-12):
            raise RuntimeError("History pole coincides with a driven Green pole")
        weights = np.zeros((n + 1, len(p) + 1), complex)
        weights[:n, :-1] = v
        weights[n, :-1] = 1j * v[0] / (p - observation)
        weights[n, -1] = 1j * np.sum(v[0] / (observation - p))
        return np.r_[p - source_shift, observation - source_shift], weights

    def terms(self, time, alpha, observation, *, omega=0.0, source_lead=None):
        """Expand normalized dot/history responses as sum exp(i*z*tau) R(z).

        For phonons z is epsilon_prime and omega supplies the phonon shift.
        For leads observation=-iW yields the advanced history at +iW after
        conjugation. For real observation, -i0 specifies the history boundary.
        """
        s = self.sys
        observation = complex(observation)
        if observation.imag == 0:
            observation -= 1e-14j
        shift0 = omega
        shift1 = omega + (s.Delta(source_lead) if source_lead is not None else 0)
        obs0, obs1 = observation, observation + s.Delta(alpha)
        p0, r0 = self._transfer(False, shift0, obs0)
        p1, r1 = self._transfer(True, shift1, obs1)
        poles = np.r_[p0, p1]
        zero0, zero1 = np.zeros_like(r0), np.zeros_like(r1)
        off, on = np.c_[r0, zero1], np.c_[zero0, r1]
        if s.pulse_protocol == "downward":
            raw = [(0.0, off), (time, np.exp(1j * shift0 * time)
                    * self._evolution(False, time, obs0) @ (on - off))]
        elif s.pulse_protocol == "upward" or time <= s.pulse_duration:
            raw = [(0.0, on), (time, np.exp(1j * shift1 * time)
                    * self._evolution(True, time, obs1) @ (off - on))]
        else:
            d = s.pulse_duration
            u0 = self._evolution(False, time - d, obs0)
            u1 = self._evolution(True, d, obs1)
            raw = [(0.0, off), (time - d, np.exp(1j * shift0 * (time - d)) * u0 @ (on - off)),
                   (time, np.exp(1j * (shift0 * (time - d) + shift1 * d)) * u0 @ u1 @ (off - on))]
        # Combine identical phases and poles before evaluation (essential at
        # initial time and a zero-duration pulse).
        unique, index = np.unique(poles, return_inverse=True)
        grouped = {}
        for tau, weights in raw:
            out = grouped.setdefault(float(tau), np.zeros((2, len(unique)), complex))
            for row, source in enumerate((weights[0], weights[-1])):
                np.add.at(out[row], index, source)
        return [RationalTerm(tau, unique, w) for tau, w in grouped.items()]

    def evaluate(self, energies, time, alpha, observation, **kwargs):
        terms = self.terms(time, alpha, observation, **kwargs)
        return sum(term.values(energies) for term in terms)


def fourier_product(factors, time, *, cluster_fallback=False):
    """Integral dz/(2pi) exp(i*z*time) of three simple-pole functions.

    Exact coincident poles use Laurent coefficients through third order.
    All real-axis history poles carry an explicit upper/lower prescription.
    """
    cleaned = []
    for poles, weights in factors:
        mask = np.asarray(weights) != 0
        cleaned.append((np.asarray(poles)[mask], np.asarray(weights)[mask]))
    if any(len(p) == 0 for p, _ in cleaned):
        return 0j
    all_p = np.concatenate([p for p, _ in cleaned])
    poles, index = np.unique(all_p, return_inverse=True)
    weights = np.zeros((3, len(poles)), complex)
    offset = 0
    for row, (p, w) in enumerate(cleaned):
        np.add.at(weights[row], index[offset:offset + len(p)], w)
        offset += len(p)
    difference = poles[:, None] - poles[None, :]
    np.fill_diagonal(difference, np.inf)
    inverse = 1 / difference
    regular = weights @ inverse.T
    derivative = -weights @ (inverse**2).T
    a, b, c = weights
    A, B, C = regular
    Ap, Bp, Cp = derivative
    third = a * b * c
    second = a * b * C + a * B * c + A * b * c
    first = a * B * C + A * b * C + A * B * c + a * b * Cp + a * Bp * c + Ap * b * c
    upper = time > 0
    selected = poles.imag > 0 if upper else poles.imag < 0
    if np.any(poles.imag == 0):
        raise ValueError("A real pole requires an explicit i0 prescription")
    residues = np.exp(1j * poles[selected] * time) * (
        first[selected] + 1j * time * second[selected] - time**2 / 2 * third[selected]
    )
    # Close distinct poles cannot safely be evaluated as separately large,
    # cancelling residues. Integrate their combined local Laurent coefficient.
    chosen = np.flatnonzero(selected)
    selected_poles = poles[chosen]
    adjacency = abs(selected_poles[:,None]-selected_poles[None,:]) < (
        1e-4*np.maximum(1.,np.maximum(abs(selected_poles[:,None]),abs(selected_poles[None,:]))))
    np.fill_diagonal(adjacency,False)
    remaining = set(np.flatnonzero(np.any(adjacency,axis=1)))
    while remaining:
        group = {remaining.pop()}
        growing = True
        while growing:
            additions = set(np.flatnonzero(np.any(adjacency[list(group)],axis=0))) & remaining
            growing = bool(additions)
            group.update(additions); remaining.difference_update(additions)
        if len(group) < 2:
            continue
        local = sorted(group)
        indices = chosen[local]
        center = np.mean(poles[indices])
        extent = np.max(abs(poles[indices]-center))
        other = np.delete(poles, indices)
        nearest = np.min(abs(other-center)) if len(other) else 1.
        radius = min(.2*nearest, .1/(1+abs(time)), .02*max(1.,abs(center)))
        alternate_radius = None
        if radius <= 2*extent:
            if not cluster_fallback:
                raise RuntimeError('Unresolved near-coincident Fourier pole cluster')
            lower = 2*extent
            upper_radius = min(.8*nearest, .1/(1+abs(time)), .02*max(1.,abs(center)))
            if lower >= upper_radius:
                raise RuntimeError('Unresolved near-coincident Fourier pole cluster')
            radius = np.sqrt(lower*upper_radius)
            alternate_radius = np.sqrt(radius*upper_radius)
        previous = None
        for count in (32,64,128,256):
            offsets = radius*np.exp(2j*np.pi*(np.arange(count)+.37)/count)
            z = center+offsets
            values = np.exp(1j*z*time)
            for p,w in cleaned:
                values *= np.sum(w[None,:]/(z[:,None]-p[None,:]),axis=1)
            combined = np.mean(offsets*values)
            if previous is not None and abs(combined-previous) <= 1e-10+1e-7*abs(combined):
                break
            previous = combined
        else:
            raise RuntimeError('Fourier pole cluster residue did not converge')
        if alternate_radius is not None:
            offsets = alternate_radius*np.exp(2j*np.pi*(np.arange(count)+.37)/count)
            z = center+offsets
            values = np.exp(1j*z*time)
            for p,w in cleaned:
                values *= np.sum(w[None,:]/(z[:,None]-p[None,:]), axis=1)
            alternate = np.mean(offsets*values)
            if abs(alternate-combined) > 1e-10+1e-7*abs(combined):
                raise RuntimeError('Fourier residue failed second radius check')
        residues[local] = 0
        residues[local[0]] = combined
    result = (1j if upper else -1j) * np.sum(residues)
    if not np.isfinite(result):
        raise RuntimeError("Non-finite Fourier residue contraction")
    return result


def phonon_psi(history, lesser, outer, time, alpha, omega):
    result = np.empty(len(outer), complex)
    for i, energy in enumerate(outer):
        terms = history.terms(time, alpha, energy, omega=omega)
        result[i] = sum(fourier_product([
            (lesser.poles, 1j * lesser.weights),
            (a.poles, a.weights[0]),
            (b.poles.conjugate(), b.weights[1].conjugate()),
        ], a.time - b.time) for a in terms for b in terms)
    return result


def phonon_self_energy_psi(history, lesser, time, alpha, z, *, cluster_fallback=False):
    """Upper-half-plane continuation of the frozen phonon lesser transform.

    The retarded history is evaluated at z* and reflected to z. The dot
    response has no observation dependence.
    The lesser weights represent -i Sigma_ep^<, with all phonon factors
    already included.  Fourier times select the complete residue half-plane.
    """
    z = complex(z)
    if not np.isfinite(z) or z.imag <= 0:
        raise ValueError('Phonon transform requires a finite upper-half-plane z')
    if not np.isfinite(time) or time < 0:
        raise ValueError('Phonon transform requires finite nonnegative time')
    terms = history.terms(time, alpha, z.conjugate())
    return sum(fourier_product([
        (lesser.poles, 1j * lesser.weights),
        (a.poles, a.weights[0]),
        (b.poles.conjugate(), b.weights[1].conjugate()),
    ], a.time - b.time, cluster_fallback=cluster_fallback) for a in terms for b in terms)


def phonon_self_energy_contracted(history, lesser, time, alpha, *, cluster_fallback=False):
    """Integral of Gamma_alpha * Psi_ep over the outer frequency."""
    psi = phonon_self_energy_psi(history, lesser, time, alpha, 1j*history.sys.W, cluster_fallback=cluster_fallback)
    return history.sys.Gamma0(alpha) * history.sys.W / 2 * psi
