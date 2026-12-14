"""Source-energy amplitudes and continuity checks from a saved run."""

from pathlib import Path

import numpy as np

from .archive import external_path, restore_run, write_arrays, write_json
from .observables import A_down, A_up, _integrate_energy
from .pole_history import PoleHistory
from .source_energy import SourceEnergyBalance
from .square_modal import SquareModal
from .square_pulse import A_square, build_square_kernel_cache

BALANCE_FIELDS = (
    "rho", "rho_leads", "rho_ph", "j_L", "j_R", "injection_ph", "absorption_ph",
    "R_ph", "R_eta", "dn_dt_analytic", "R_analytic", "dn_dt", "R", "R_time_discretization",
)


def _sample_indices(size, limit, required=()):
    regular = np.rint(np.linspace(0, size - 1, min(size, limit))).astype(int)
    return np.unique(np.r_[regular, required].astype(int))


def _stencil(index, count):
    first = max(0, min(index - 1, count - 3))
    return np.arange(first, min(first + 3, count)), index - first


def _balance_rows(history, energies, times, selected):
    model = SourceEnergyBalance(history, energies)
    needed = np.unique(np.concatenate([_stencil(i, len(times))[0] for i in selected]))
    keep = set(selected)
    rows, density = {}, {}
    for i in needed:
        row = model.evaluate(times[i])
        density[i] = row["rho"]
        if i in keep:
            rows[i] = row
    data = {key: np.stack([rows[i][key] for i in selected]) for key in rows[selected[0]]}
    derivative = []
    for i in selected:
        stencil, position = _stencil(i, len(times))
        values = np.stack([density[j] for j in stencil])
        derivative.append(np.gradient(values, times[stencil], axis=0,
                                      edge_order=2 if len(stencil) > 2 else 1)[position])
    data["dn_dt"] = np.stack(derivative)
    data["R"] = data["j_L"] + data["j_R"] - data["dn_dt"]
    data["R_time_discretization"] = data["R"] - data["R_analytic"]
    return data


def _legacy_amplitudes(system, history, energies, times, method):
    cache = history.cache
    protocol = system.pulse_protocol
    if protocol == "square" and method == "residue" and np.any(times > system.pulse_duration):
        square_cache = build_square_kernel_cache(system, energies, system.pulse_duration, cache)
        return {
            f"A_{lead}": np.stack([np.asarray(A_square(system, energies, t, lead, cache,
                                                       square_cache)).reshape(-1) for t in times])
            for lead in system.lead_names
        }
    modal = SquareModal(history, system.pulse_duration) if protocol == "square" and method == "modal" else None
    transform = A_down if protocol == "downward" else A_up
    return {
        f"A_{lead}": np.stack([
            modal.evaluate(energies, t, system.Delta(lead), system.current_energy_batch)
            if modal is not None and t > system.pulse_duration
            else np.asarray(transform(system, energies, t, lead, cache)).reshape(-1)
            for t in times
        ])
        for lead in system.lead_names
    }


def _validate_integrations(system, history, scalar, selected):
    """Integrate the original scalar energy grid with its configured rule."""
    grid = scalar["energy"]
    times = scalar["t"]
    fields = ("rho", "rho_leads", "rho_ph", "j_L", "j_R", "dn_dt", "R",
              "R_analytic", "R_ph", "R_eta", "R_time_discretization")
    values = {key: np.empty((len(selected), len(grid))) for key in fields}
    batch_size = min(1024, system.current_energy_batch * 8)
    for start in range(0, len(grid), batch_size):
        batch = slice(start, start + batch_size)
        rows = _balance_rows(history, grid[batch], times, selected)
        for key in fields:
            values[key][:, batch] = rows[key]
    totals = {key: _integrate_energy(system, values[key], grid) for key in fields}
    scalar_keys = dict(rho="n", rho_leads="n_leads", rho_ph="n_ph", j_L="J_L", j_R="J_R",
                       dn_dt="dn_dt", R="continuity_residual", R_eta="eta_sink")
    checks = []
    for row, i in enumerate(selected):
        integrated = {key: float(totals[key][row]) for key in fields}
        difference = {key: integrated[key] - float(scalar[trace][i]) for key, trace in scalar_keys.items()}
        checks.append(dict(
            time_index=int(i), t=float(times[i]), totals=integrated,
            difference_from_scalar=difference,
            analytic_closure=integrated["R_analytic"] - integrated["R_ph"] - integrated["R_eta"],
        ))
    return checks


def energy_time_maps(run_directory, *, max_times=201, max_energies=601):
    """Calculate maps and full-grid balance checks without fitting new poles."""
    if max_times < 2 or max_energies < 2:
        raise ValueError("Map sampling limits must be at least two")
    system, info, scalar = restore_run(run_directory)
    times, energies = scalar["t"], scalar["energy"]
    switch_neighborhood = []
    if system.pulse_protocol == "square":
        switch = int(np.argmin(abs(times - system.pulse_duration)))
        switch_neighborhood = list(range(max(0, switch - 1), min(len(times), switch + 2)))

    consistent = info["eta_treatment"] == "absorbing" and info["square_method"] == "modal"
    history = PoleHistory(system, system.prepare_poles(), dot_broadening=system.ETA if consistent else 0.0)
    selected = _sample_indices(len(times), max_times, switch_neighborhood)
    nodes = _sample_indices(len(energies), max_energies)
    checks = []
    if consistent:
        data = _balance_rows(history, energies[nodes], times, selected)
        anchors = _sample_indices(len(times), 3, switch_neighborhood)
        checks = _validate_integrations(system, history, scalar, anchors)
        unavailable = {}
    else:
        data = _legacy_amplitudes(system, history, energies[nodes], times[selected], info["square_method"])
        unavailable = {name: "Legacy " + system.pulse_protocol + " propagation mixes boundary conventions"
                       for name in BALANCE_FIELDS}

    if any(not np.all(np.isfinite(values)) for values in data.values()):
        raise RuntimeError("Energy–time evaluation contains non-finite values")
    data.update(t=times[selected], energy=energies[nodes], time_indices=selected, energy_indices=nodes)
    metadata = dict(
        schema_version=1, protocol=system.pulse_protocol, gamma_eV=info["gamma_eV"],
        square_method=info["square_method"], eta_treatment=info["eta_treatment"],
        pulse_duration=system.pulse_duration, source_energy="unshifted source energy",
        units=dict(t="hbar/Gamma", energy="Gamma", amplitude="1/Gamma", rho="1/Gamma",
                   current_density="(e Gamma/hbar)/Gamma"),
        unavailable=unavailable, full_grid_checks=checks,
    )
    return data, metadata


def save_maps(directory, data, metadata):
    directory = external_path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_arrays(directory / "maps.npz", data)
    write_json(directory / "maps.json", metadata)
