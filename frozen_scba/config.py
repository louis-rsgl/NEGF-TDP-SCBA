"""Versioned physical inputs and the conversion to backend units."""

from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path

from .system import LeadParams, System
from .units import energy_mev_to_gamma, gamma_to_time_unit_s

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class RunSettings:
    system: System
    gamma_eV: float
    time_end: float
    time_points: int
    current_energy_points: int
    square_method: str
    eta_treatment: str


def _object(value, section, required, optional=()):
    if not isinstance(value, dict):
        raise ValueError(f"{section} must be an object")
    missing = set(required) - value.keys()
    unknown = value.keys() - set(required) - set(optional)
    if missing or unknown:
        raise ValueError(f"{section} has missing fields {sorted(missing)} and unknown fields {sorted(unknown)}")
    return value


def _number(value, name, *, minimum=None, positive=False):
    if type(value) not in (float, int) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if (minimum is not None and value < minimum) or (positive and value <= 0):
        raise ValueError(f"{name} is outside its allowed range")
    return float(value)


def _count(value, name, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _window(grid, name):
    _object(grid, name, ("min_meV", "max_meV", "points"))
    lo = _number(grid["min_meV"], f"{name}.min_meV")
    hi = _number(grid["max_meV"], f"{name}.max_meV")
    if lo >= hi:
        raise ValueError(f"{name}.min_meV must be less than max_meV")
    return lo, hi, _count(grid["points"], f"{name}.points", 3)


def _unique_keys(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"Duplicate JSON field {key!r}")
        data[key] = value
    return data


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)


def load_config(path):
    """Read and validate a physical run configuration."""
    config = read_json(path)
    return config, resolve_config(config)


def resolve_config(config):
    _object(config, "config",
            ("schema_version", "gamma_eV", "device", "leads", "phonon", "pulse",
             "stationary_grid", "time"),
            ("current_grid", "numerics"))
    if type(config["schema_version"]) is not int or config["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION}")
    gamma = _number(config["gamma_eV"], "gamma_eV", positive=True)
    time_unit_ps = 1e12 * gamma_to_time_unit_s(gamma)

    def energy(value):
        return float(energy_mev_to_gamma(value, gamma))

    device = _object(config["device"], "device", ("level_meV", "pulse_shift_meV", "eta_meV"))
    lead_values = _object(config["leads"], "leads", ("L", "R"))
    leads = {}
    for name in ("L", "R"):
        lead = _object(lead_values[name], f"leads.{name}",
                       ("linewidth_meV", "bandwidth_meV", "pulse_shift_meV",
                        "chemical_potential_meV", "inverse_temperature_per_eV"))
        leads[name] = LeadParams(
            Gamma0=energy(_number(lead["linewidth_meV"], f"leads.{name}.linewidth_meV", positive=True)),
            Delta=energy(_number(lead["pulse_shift_meV"], f"leads.{name}.pulse_shift_meV")),
            beta=gamma * _number(lead["inverse_temperature_per_eV"],
                                 f"leads.{name}.inverse_temperature_per_eV", positive=True),
            mu=energy(_number(lead["chemical_potential_meV"], f"leads.{name}.chemical_potential_meV")),
        )
    bandwidth = _number(lead_values["L"]["bandwidth_meV"], "leads.L.bandwidth_meV", positive=True)
    if _number(lead_values["R"]["bandwidth_meV"], "leads.R.bandwidth_meV", positive=True) != bandwidth:
        raise ValueError("This model requires the same bandwidth_meV for both leads")

    phonon = _object(config["phonon"], "phonon",
                     ("energy_meV", "coupling_meV", "inverse_temperature_per_eV"),
                     ("occupation",))
    coupling = _number(phonon["coupling_meV"], "phonon.coupling_meV", minimum=0)
    phonon_energy = _number(phonon["energy_meV"], "phonon.energy_meV", minimum=0, positive=coupling > 0)
    occupation = phonon.get("occupation")
    if occupation is not None:
        occupation = _number(occupation, "phonon.occupation", minimum=0)

    pulse = _object(config["pulse"], "pulse", ("protocol",),
                    ("duration_ps", "square_method", "eta_treatment"))
    protocol = pulse["protocol"]
    if protocol not in ("upward", "downward", "square"):
        raise ValueError("pulse.protocol must be upward, downward, or square")
    time = _object(config["time"], "time", ("end_ps", "points"))
    end = _number(time["end_ps"], "time.end_ps", positive=True)
    points = _count(time["points"], "time.points", 2)
    square_method = pulse.get("square_method", "residue")
    eta_treatment = pulse.get("eta_treatment", "legacy")
    duration = None
    if protocol == "square":
        duration = _number(pulse.get("duration_ps"), "pulse.duration_ps", minimum=0)
        if duration > end or (0 < duration < end and points < 3):
            raise ValueError("Square switch must lie within the time grid and needs three points for an interior switch")
        if square_method not in ("residue", "modal"):
            raise ValueError("pulse.square_method must be residue or modal")
        if eta_treatment not in ("legacy", "absorbing") or (eta_treatment == "absorbing" and square_method != "modal"):
            raise ValueError("pulse.eta_treatment must be legacy or absorbing with the modal square method")
    elif set(pulse) != {"protocol"}:
        raise ValueError("Square duration and propagation options require pulse.protocol=square")

    wmin, wmax, nw = _window(config["stationary_grid"], "stationary_grid")
    emin, emax, ne = _window(config.get("current_grid", config["stationary_grid"]), "current_grid")
    numerics = _object(config.get("numerics", {}), "numerics", (),
                       ("scba_max_iterations", "scba_mixing", "current_energy_batch", "current_quadrature",
                        "lesser_fit_abs_tolerance_meV"))
    controls = {}
    if "scba_max_iterations" in numerics:
        controls["scba_max_iter"] = _count(numerics["scba_max_iterations"], "numerics.scba_max_iterations", 5)
    if "scba_mixing" in numerics:
        mixing = _number(numerics["scba_mixing"], "numerics.scba_mixing", positive=True)
        if mixing > 1:
            raise ValueError("numerics.scba_mixing must be <= 1")
        controls["scba_mixing"] = mixing
    if "current_energy_batch" in numerics:
        controls["current_energy_batch"] = _count(numerics["current_energy_batch"], "numerics.current_energy_batch", 1)
    if "lesser_fit_abs_tolerance_meV" in numerics:
        controls["lesser_fit_abs_tol"] = energy(_number(
            numerics["lesser_fit_abs_tolerance_meV"], "numerics.lesser_fit_abs_tolerance_meV", positive=True))
    quadrature = numerics.get("current_quadrature", "trapezoid")
    if quadrature not in ("simpson", "trapezoid"):
        raise ValueError("numerics.current_quadrature must be simpson or trapezoid")
    system = System(
        pulse_protocol=protocol, pulse_duration=None if duration is None else duration / time_unit_ps,
        ETA=energy(_number(device["eta_meV"], "device.eta_meV", minimum=0)),
        DELTA=energy(_number(device["pulse_shift_meV"], "device.pulse_shift_meV")),
        e_0=energy(_number(device["level_meV"], "device.level_meV")),
        leads=leads, W=energy(bandwidth), g_q=energy(coupling), w_q=energy(phonon_energy),
        beta_ph=gamma * _number(phonon["inverse_temperature_per_eV"],
                                  "phonon.inverse_temperature_per_eV", positive=True),
        N0=occupation, omega_min=energy(wmin), omega_max=energy(wmax), n_w_scba=nw,
        e_min=energy(emin), e_max=energy(emax), current_quadrature=quadrature, verbose=False,
        **controls,
    )
    return RunSettings(system, gamma, end / time_unit_ps, points, ne, square_method, eta_treatment)
