"""Versioned, external archives for frozen-SCBA runs."""

from dataclasses import asdict, fields
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from . import calculate
from .minimal_poles import MINIPOLE_COMMIT, PoleCache
from .observables import _current_grid
from .stationary import FrozenSCBA, SCBAConvergenceError, SolverResult
from .system import LeadParams, System
from .units import gamma_to_current_unit_A, gamma_to_time_unit_s

ARCHIVE_VERSION = 1


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_value(value):
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _atomic_write(path, mode, write):
    stream = tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            write(stream)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    def write(stream):
        json.dump(_json_value(value), stream, indent=2, allow_nan=False)
        stream.write("\n")
    _atomic_write(Path(path), "w", write)


def write_arrays(path, arrays):
    _atomic_write(Path(path), "wb", lambda stream: np.savez_compressed(stream, **arrays))


def read_arrays(path):
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


def external_path(path):
    path = Path(path).expanduser().resolve()
    for root in (Path(__file__).resolve().parents[1], Path.cwd(), *Path.cwd().parents):
        if (root / ".git").exists() and (root / "frozen_scba" / "archive.py").is_file():
            if path.is_relative_to(root):
                raise ValueError(f"Output must be outside the code checkout ({root})")
    return path


def make_directory(root, prefix):
    root = external_path(root)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(tempfile.mkdtemp(prefix=f"{prefix}_{stamp}_", dir=root))


def _split_fields(record):
    arrays, metadata = {}, {}
    for item in fields(record):
        value = getattr(record, item.name)
        (arrays if isinstance(value, np.ndarray) else metadata)[item.name] = value
    return arrays, metadata


def _relative(numerator, scale):
    return np.divide(numerator, scale, out=np.full_like(scale, np.nan), where=scale > 0)


def scalar_arrays(result, energies, eta):
    def derivative(trace):
        return np.gradient(trace, result.t, edge_order=2 if len(result.t) > 2 else 1)

    left, right = result.currents["L"], result.currents["R"]
    summed = left + right
    current_scale = np.abs(left) + np.abs(right)
    dn_dt = derivative(result.occupation)
    activity = np.abs(summed) + np.abs(dn_dt)
    raw = result.continuity_residual
    arrays = dict(
        t=result.t, energy=energies, J_L=left, J_R=right, J_sum=summed, n=result.occupation,
        n_leads=result.occupation_leads, n_ph=result.occupation_ph,
        dn_dt=dn_dt, dn_leads_dt=derivative(result.occupation_leads),
        dn_ph_dt=derivative(result.occupation_ph), continuity_residual=raw,
        relative_current_sum=_relative(summed, current_scale),
        relative_residual=_relative(np.abs(raw), activity),
    )
    if eta is not None:
        sink = 2 * eta * result.occupation
        arrays.update(eta_sink=sink, continuity_minus_eta_sink=raw - sink,
                      relative_eta_corrected_residual=_relative(np.abs(raw - sink), activity))
    return arrays


def run_archive(config, settings, output_root):
    """Run one point and return its archive directory."""
    directory = make_directory(output_root, settings.system.pulse_protocol)
    system = settings.system
    observer = system.progress_callback
    last_update = 0.0
    started = utc_now()

    def progress(phase, details):
        nonlocal last_update
        if observer is not None:
            observer(phase, details)
        now = time.monotonic()
        if details["kind"] == "stage" or now - last_update >= 2:
            write_json(directory / "status.json", dict(state="running", phase=phase,
                       started_utc=started, updated_utc=utc_now(), pid=os.getpid(), progress=details))
            last_update = now

    write_json(directory / "status.json", dict(state="running", phase="initializing",
               started_utc=started, updated_utc=started, pid=os.getpid()))
    try:
        write_json(directory / "config.json", config)
        provenance = system.provenance()
        provenance["archive_version"] = ARCHIVE_VERSION
        provenance["calculation"].update(
            gamma_eV=settings.gamma_eV, time_end=settings.time_end, time_points=settings.time_points,
            current_energy_points=settings.current_energy_points, eta_treatment=settings.eta_treatment,
            square_method=settings.square_method, minipole_required_commit=MINIPOLE_COMMIT,
            time_unit_ps=1e12 * gamma_to_time_unit_s(settings.gamma_eV),
            current_unit_A=gamma_to_current_unit_A(settings.gamma_eV),
        )
        write_json(directory / "provenance.json", provenance)
        system.progress_callback = progress
        system._reporter = None

        stationary = system.solve_stationary()
        frozen = system.frozen_scba()
        arrays, station_metadata = _split_fields(frozen)
        station_metadata.pop("result")
        write_json(directory / "convergence.json", asdict(stationary))
        write_arrays(directory / "stationary.npz", arrays)
        write_json(directory / "stationary.json", station_metadata)

        retarded = system.prepare_poles()
        arrays, pole_metadata = _split_fields(retarded)
        lesser = system.prepare_lesser_poles()
        lesser_metadata = dict(applicable=False, reason="zero electron–phonon coupling")
        if lesser is not None:
            lesser_arrays, lesser_metadata = _split_fields(lesser)
            arrays.update({f"lesser_{key}": value for key, value in lesser_arrays.items()})
            lesser_metadata.update(applicable=True, accepted=True)
        write_arrays(directory / "poles.npz", arrays)
        write_json(directory / "poles.json",
                   dict(retarded=dict(pole_metadata, accepted=True), lesser=lesser_metadata))

        result = calculate(settings)
        energy = _current_grid(system, frozen, None, settings.current_energy_points)
        eta = system.ETA if settings.eta_treatment == "absorbing" else None
        traces = scalar_arrays(result, energy, eta)
        numerical = [value for key, value in traces.items() if not key.startswith("relative_")]
        if not all(np.all(np.isfinite(value)) for value in numerical):
            raise RuntimeError("Transient archive contains non-finite numerical observables")
        provenance["calculation"]["current_method"] = result.diagnostics["current_method"]
        write_json(directory / "provenance.json", provenance)
        write_arrays(directory / "scalar.npz", traces)
        write_json(directory / "diagnostics.json", result.diagnostics)
        write_json(directory / "status.json", dict(state="complete", started_utc=started,
                   updated_utc=utc_now()))
    except BaseException as exc:
        if isinstance(exc, SCBAConvergenceError):
            write_json(directory / "convergence.json", asdict(exc.result))
        state = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        write_json(directory / "status.json", dict(state=state, started_utc=started,
                   updated_utc=utc_now(), error=f"{type(exc).__name__}: {exc}"))
        if isinstance(exc, Exception):
            raise RuntimeError(f"{directory}: {exc}") from exc
        raise
    finally:
        system.progress_callback = observer
        system._reporter = None
    return directory


def open_run(directory):
    """Check the archive state and return its metadata."""
    from .config import read_json

    directory = Path(directory).expanduser().resolve()
    status = read_json(directory / "status.json")
    if status["state"] != "complete":
        raise ValueError(f"Run at {directory} is {status['state']}")
    info = read_json(directory / "provenance.json")
    if info["archive_version"] != ARCHIVE_VERSION:
        raise ValueError(f"Unsupported run archive version {info['archive_version']}")
    return directory, info["calculation"]


def restore_run(directory):
    """Recover the exact dimensionless state and accepted retarded fit for maps."""
    from .config import read_json

    directory, info = open_run(directory)
    values = dict(info["settings"])
    values["leads"] = {name: LeadParams(**lead) for name, lead in values["leads"].items()}
    system = System(**values)
    system._frozen_scba = FrozenSCBA(
        **read_arrays(directory / "stationary.npz"),
        **read_json(directory / "stationary.json"),
        result=SolverResult(**read_json(directory / "convergence.json")),
    )
    arrays = read_arrays(directory / "poles.npz")
    metadata = read_json(directory / "poles.json")["retarded"]
    metadata.pop("accepted")
    system._pole_cache = PoleCache(
        **{name: value for name, value in arrays.items() if not name.startswith("lesser_")},
        **metadata,
    )
    return system, info, read_arrays(directory / "scalar.npz")
