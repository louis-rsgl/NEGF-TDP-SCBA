"""Optional numerical regression against a read-only Brego snapshot."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from frozen_scba.archive import read_arrays, run_archive
from frozen_scba.config import read_json, resolve_config
from tests.test_workflow import EXAMPLE

SOURCE = os.environ.get("FROZEN_SCBA_BREGO_SOURCE")
REFERENCE = """
import json
from pathlib import Path
import sys

import numpy as np
from backend.pole_current import current_all_poles
from backend.system_classes import LeadParams, System

root = Path(sys.argv[1])
info = json.loads((root / 'provenance.json').read_text())['calculation']
values = info['settings']
values['leads'] = {name: LeadParams(**lead) for name, lead in values['leads'].items()}
system = System(**values)
result = current_all_poles(
    system, info['time_end'], info['time_points'], info['current_energy_points'],
    square_method=info['square_method'], eta_treatment=info['eta_treatment'],
)
frozen = system.frozen_scba()
retarded = system.prepare_poles()
lesser = system.prepare_lesser_poles()
np.savez(root / 'brego_reference.npz', t=result.t, J_L=result.currents['L'],
         J_R=result.currents['R'], n=result.occupation, n_leads=result.occupation_leads,
         n_ph=result.occupation_ph, continuity_residual=result.continuity_residual,
         G_reference_R=frozen.G_reference_R, G_reference_less=frozen.G_reference_less,
         Sigma_ep_R=frozen.Sigma_ep_R, Sigma_ep_less=frozen.Sigma_ep_less,
         zeta=retarded.zeta, weights=retarded.weights,
         lesser_poles=lesser.poles, lesser_weights=lesser.weights)
"""


@pytest.mark.skipif(not SOURCE, reason="set FROZEN_SCBA_BREGO_SOURCE to the read-only scientific snapshot")
@pytest.mark.parametrize("protocol", ["upward", "downward", "square"])
def test_against_brego(protocol, tmp_path):
    config = read_json(EXAMPLE)
    if protocol != "square":
        config["pulse"] = dict(protocol=protocol)
    settings = resolve_config(config)
    archive = run_archive(config, settings, tmp_path)
    subprocess.run(
        [sys.executable, "-B", "-c", REFERENCE, str(archive)], cwd=Path(SOURCE),
        env=dict(os.environ, PYTHONPATH=""), check=True, timeout=180,
    )
    reference = read_arrays(archive / "brego_reference.npz")
    actual = {}
    for artifact in ("scalar", "stationary", "poles"):
        actual.update(read_arrays(archive / f"{artifact}.npz"))
    for key, target in reference.items():
        np.testing.assert_allclose(actual[key], target, rtol=1e-11, atol=3e-13, err_msg=key)
    print(protocol, "maximum absolute array difference",
          max(float(np.max(abs(actual[key] - values))) for key, values in reference.items()))
    pole_metrics = read_json(archive / "poles.json")
    assert pole_metrics["retarded"]["accepted"] and pole_metrics["retarded"]["causal"]
    assert pole_metrics["lesser"]["accepted"]
    if protocol == "square":
        switch = int(np.argmin(abs(actual["t"] - settings.system.pulse_duration)))
        assert actual["t"][switch] == settings.system.pulse_duration
        neighborhood = slice(switch - 1, switch + 2)
        np.testing.assert_allclose(actual["n"][neighborhood], reference["n"][neighborhood], atol=3e-13)
