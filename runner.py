"""Compatibility for the dimensionless System and constant-driven runner."""

import sys

import numpy as np

from frozen_scba.archive import run_archive
from frozen_scba.cli import main as cli_main, output_root
from frozen_scba.config import RunSettings
from frozen_scba.observables import current_all
from frozen_scba.system import LeadParams, System
from frozen_scba.units import current_to_uA, energy_mev_to_gamma, time_to_ps

GAMMA: float = 0.01  # eV
VERBOSE: bool = False

ALPHA_DEFAULT: str = "L"
T_MAX = 6.0
N_T = 201

N_W_SCBA = 2001
OMEGA_INT_N_X = 1001
OMEGA_INT_N_OMEGA = 1001

N0_DEFAULT: float | None = None

# Physical controls. Defaults reproduce the original runner exactly.
# Energies below are dimensionless in Gamma except where explicitly noted.
BIAS = 10.0              # Delta_L - Delta_R; convention Delta_R = 0
DOT_SHIFT = 5.0          # central-level pulse shift DELTA
EPSILON_0 = 0.0          # bare dot level
OMEGA_PH = 0.2           # phonon frequency
GAMMA_L = 0.5
GAMMA_R = 0.5
BETA_L = 10.0
BETA_R = 10.0
MU_L = 0.0
MU_R = 0.0
BETA_PH = 20.0
MU_PH = 0.0
BETA_FD = 10.0
MU_FD = 0.0

MPM_TOL: float = 1e-8
MPM_N_IW: int = 512
MPM_BETA_FIT: float = 80.0
MPM_AAA_INITIAL_TERMS: int = 120
MPM_AAA_MAX_TERMS: int = 240
MPM_AAA_GROWTH_FACTOR: float = 1.5
STATIONARY_MODE = "self_consistent"
PULSE_PROTOCOL = "square"
SQUARE_DURATION = 3.0  # hbar/Gamma

W_GRID = np.array([1.0, 2.5, 5.0, 10.0, 20.0, 100.0])
# Physical electron-phonon couplings in meV.  They are converted exactly once
# at the runner/backend boundary; System always stores dimensionless g/Gamma.
GQ_GRID = np.array([0.0, 0.01, 0.5, 1.0, 2.5, 5.0])

PARALLEL = False
MAX_WORKERS = 1
CONTINUE_ON_FAILURE = True

RUN_BASE = output_root()



def make_sys(W: float, g_q: float) -> System:
    g_q_gamma = float(energy_mev_to_gamma(g_q, GAMMA))
    if W <= 1.0:
        if PULSE_PROTOCOL in ("upward", "square") and g_q >= 20.0:
            scba_points = 40001
        else:
            scba_points = 20001 if g_q >= 20.0 else 10001
    elif W <= 2.5 and g_q >= 20.0:
        scba_points = 8001
    elif W <= 5.0 and g_q >= 20.0:
        scba_points = 4001
    else:
        scba_points = N_W_SCBA
    return System(
        pulse_protocol=PULSE_PROTOCOL,
        pulse_duration=SQUARE_DURATION if PULSE_PROTOCOL == "square" else None,
        ETA=1e-3,
        DELTA=DOT_SHIFT,
        leads={
            "L": LeadParams(
                Gamma0=GAMMA_L,
                Delta=BIAS,
                beta=BETA_L,
                mu=MU_L,
            ),
            "R": LeadParams(
                Gamma0=GAMMA_R,
                Delta=0.0,
                beta=BETA_R,
                mu=MU_R,
            ),
        },
        W=W,
        g_q=g_q_gamma,
        w_q=OMEGA_PH,
        e_0=EPSILON_0,
        beta_ph=BETA_PH,
        mu_ph=MU_PH,
        N0=N0_DEFAULT,
        beta_fd=BETA_FD,
        mu_fd=MU_FD,
        e_min=-20.0,
        e_max=20.0,
        omega_min=-100.0,
        omega_max=100.0,
        scba_max_iter=200_000,
        scba_mode=STATIONARY_MODE,
        scba_tol_abs=1e-5,
        scba_tol_rel=1e-4,
        scba_mixing=0.05,
        scba_min_iter=10,
        n_w_scba=scba_points,
        mpm_tol=MPM_TOL,
        mpm_n_iw=MPM_N_IW,
        mpm_beta_fit=MPM_BETA_FIT,
        mpm_aaa_initial_terms=MPM_AAA_INITIAL_TERMS,
        mpm_aaa_max_terms=MPM_AAA_MAX_TERMS,
        mpm_aaa_growth_factor=MPM_AAA_GROWTH_FACTOR,
        mpm_green_rel_tol=7e-2,
        verbose=VERBOSE,
    )



def _current_points():
    if OMEGA_INT_N_X != OMEGA_INT_N_OMEGA:
        raise ValueError("The two legacy current energy counts must match")
    return OMEGA_INT_N_X


def compute_current(W, g_q, alpha=None, t_max=None, n_t=None):
    """Return time [ps] and the selected lead current [µA]."""
    alpha = ALPHA_DEFAULT if alpha is None else alpha
    system = make_sys(W, g_q)
    result = current_all(system, T_MAX if t_max is None else t_max,
                         N_T if n_t is None else n_t, n_energy=_current_points())
    return time_to_ps(result.t, GAMMA), current_to_uA(result.currents[alpha], GAMMA)


def _run_point(W, g_q):
    system = make_sys(W, g_q)
    settings = RunSettings(system, GAMMA, T_MAX, N_T, _current_points(), "residue", "legacy")
    config = dict(schema_version=1, compatibility_interface="runner", gamma_eV=GAMMA,
                  bandwidth_gamma=float(W), coupling_meV=float(g_q))
    return run_archive(config, settings, RUN_BASE)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if args:
        return cli_main(args)
    from concurrent.futures import ProcessPoolExecutor
    from itertools import product

    points = list(product(W_GRID, GQ_GRID))
    if PARALLEL and CONTINUE_ON_FAILURE:
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = [pool.submit(_run_point, W, g_q) for W, g_q in points]
            return _collect(future.result for future in futures)
    return _collect((lambda W=W, g_q=g_q: _run_point(W, g_q)) for W, g_q in points)


def _collect(calls):
    failed = False
    for run in calls:
        try:
            print(run(), flush=True)
        except (ValueError, RuntimeError, OSError) as exc:
            print(str(exc), file=sys.stderr)
            failed = True
            if not CONTINUE_ON_FAILURE:
                break
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
