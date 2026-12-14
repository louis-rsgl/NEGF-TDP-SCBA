import numpy as np

import runner
from backend.observables import current_alpha
from backend.system_classes import System
from frozen_scba import System as CanonicalSystem
from frozen_scba.cli import main


def test_legacy_system_and_selected_current(monkeypatch):
    monkeypatch.setattr(runner, "PULSE_PROTOCOL", "downward")
    monkeypatch.setattr(runner, "OMEGA_INT_N_X", 41)
    monkeypatch.setattr(runner, "OMEGA_INT_N_OMEGA", 41)
    system = runner.make_sys(2.5, 0.)
    assert type(system) is System is CanonicalSystem
    assert system.solve_noneq().converged
    t, currents = current_alpha(system, "R", t_max=.2, n_t=3, n_energy=41)
    actual_t, actual_current = runner.compute_current(2.5, 0., alpha="R", t_max=.2, n_t=3)
    np.testing.assert_allclose(actual_t, runner.time_to_ps(t, runner.GAMMA))
    np.testing.assert_allclose(actual_current, runner.current_to_uA(currents, runner.GAMMA))


def test_legacy_constant_driven_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, "RUN_BASE", tmp_path)
    monkeypatch.setattr(runner, "W_GRID", [2.5])
    monkeypatch.setattr(runner, "GQ_GRID", [0.0])
    monkeypatch.setattr(runner, "N_T", 3)
    monkeypatch.setattr(runner, "OMEGA_INT_N_X", 41)
    monkeypatch.setattr(runner, "OMEGA_INT_N_OMEGA", 41)
    assert runner.main([]) == 0
    assert len(list(tmp_path.glob("*/scalar.npz"))) == 1
    archive = capsys.readouterr().out.strip()
    assert main(["status", archive]) == 0
    assert '"complete"' in capsys.readouterr().out
