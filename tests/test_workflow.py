from pathlib import Path

import numpy as np
import pytest

from frozen_scba.archive import read_arrays, run_archive
from frozen_scba.config import read_json, resolve_config
from frozen_scba.maps import energy_time_maps

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "square.json"


def test_physical_units_archive_and_finite_eta_balance(tmp_path):
    config = read_json(EXAMPLE)
    config["phonon"]["coupling_meV"] = 0.
    settings = resolve_config(config)
    system = settings.system
    assert system.ETA == pytest.approx(.001)
    assert system.W == pytest.approx(3.)
    assert system.beta_fc("L") == pytest.approx(2.)
    assert system.pulse_duration == pytest.approx(.4)
    archive = run_archive(config, settings, tmp_path)
    assert read_json(archive / "config.json") == config
    scalars = read_arrays(archive / "scalar.npz")
    np.testing.assert_allclose(scalars["n"], scalars["n_leads"] + scalars["n_ph"])
    np.testing.assert_allclose(scalars["continuity_residual"], scalars["J_sum"] - scalars["dn_dt"])
    np.testing.assert_allclose(scalars["eta_sink"], 2 * system.ETA * scalars["n"])
    assert system.pulse_duration in scalars["t"]
    assert read_json(archive / "convergence.json")["converged"]
    assert read_json(archive / "poles.json")["retarded"]["accepted"]
    assert read_json(archive / "provenance.json")["runtime"]["dependencies"]["scipy"]
    maps, info = energy_time_maps(archive, max_times=7, max_energies=31)
    assert not info["unavailable"]
    np.testing.assert_allclose(maps["R_analytic"], maps["R_ph"] + maps["R_eta"], atol=2e-13)
    np.testing.assert_allclose(maps["R_time_discretization"], maps["dn_dt_analytic"] - maps["dn_dt"], atol=2e-16)
    switch = int(np.argmin(abs(scalars["t"] - system.pulse_duration)))
    assert {switch - 1, switch, switch + 1} <= set(maps["time_indices"])
    for check in info["full_grid_checks"]:
        assert abs(check["analytic_closure"]) < 1e-13
        assert max(abs(value) for value in check["difference_from_scalar"].values()) < 1e-11


def test_legacy_maps_do_not_publish_balance(tmp_path):
    config = read_json(EXAMPLE)
    config["pulse"] = {"protocol": "downward"}
    config["time"]["points"] = 2
    config["phonon"]["coupling_meV"] = 0.
    archive = run_archive(config, resolve_config(config), tmp_path)
    data, metadata = energy_time_maps(archive, max_times=2, max_energies=20)
    assert {"A_L", "A_R"} <= data.keys()
    assert {"R_analytic", "rho", "R_eta", "injection_ph"} <= metadata["unavailable"].keys()
    assert not (metadata["unavailable"].keys() & data.keys())
    assert "eta_sink" not in read_arrays(archive / "scalar.npz")


def test_interior_switch_requires_three_samples():
    config = read_json(EXAMPLE)
    config["time"]["points"] = 2
    with pytest.raises(ValueError, match="three points"):
        resolve_config(config)


def test_lead_linewidth_must_be_positive():
    config = read_json(EXAMPLE)
    config["leads"]["L"]["linewidth_meV"] = 0
    with pytest.raises(ValueError, match=r"leads\.L\.linewidth_meV"):
        resolve_config(config)
