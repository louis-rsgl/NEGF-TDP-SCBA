from __future__ import annotations

from datetime import datetime
import time
import sys

from frozen_scba.units import gamma_to_current_unit_A, gamma_to_time_unit_s


def format_seconds(seconds: float) -> str:
    total = int(round(seconds))
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    return f"{hours:03d}:{minutes:02d}:{secs:02d}"


def reporting_warning(message):
    try:
        print(message, file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass


def event_line(phase, details):
    """Plain terminal/log representation of a scalar progress event."""
    kind = details.get("kind", "stage")
    if kind == "lesser_fit":
        if details.get('tail_policy') == 'resolved_reference':
            bound = details.get('tail_error_bound')
            tail = f"tail error={bound if bound is not None else 'unresolved'}"
        else:
            tail = f"tail={details.get('tail_abs_integral', '?')}"
        return (f"Lesser fit {details.get('attempt', '?')} · "
                f"poles={details.get('terms', '?')} · "
                f"scaled error={details.get('max_scaled_error', '?')} · "
                f"spectral weight error={details.get('spectral_weight_error', '?')} · "
                f"{tail} · "
                f"accepted={details.get('accepted', False)}" +
                (f" · {details['error']}" if details.get('error') else ''))
    if kind == "iteration":
        return (
            f"{details['iteration']:5d} {details['step_seconds']:9.3f}s "
            f"{details['res_GR_abs']:10.3e} {details['res_GR_rel']:10.3e} "
            f"{details['res_Gless_abs']:10.3e} {details['res_Gless_rel']:10.3e} "
            f"{details['res_Sigma_abs']:10.3e} {details['mixing_method']:>8} "
            f"{details['mixing_factor']:.3f}"
        )
    if kind == "fit" and "accepted" in details:
        return (
            f"{details['method']:12} {str(details['term_limit']):>8} "
            f"{str(details['terms']):>6} {str(details['sigma_poles']):>6} "
            f"{details['sigma_error']:10.3e} {details['Gfr_error']:10.3e} "
            f"{details['Gbar_error']:10.3e} {str(details['causal']):>7} "
            f"{str(details['accepted']):>8} {details['step_seconds']:9.3f}s"
        )
    fields = " · ".join(f"{key}={value}" for key, value in details.items()
                        if key not in {"kind", "elapsed_seconds"})
    title = phase.replace("_", " ").capitalize()
    if phase == "stationary_scba" and kind == "stage":
        fields += "\n Iter  Step time      |ΔGR| abs    relative  |ΔG<| abs    relative       |ΔΣ|   Mixing  Factor"
    if phase == "pole_fit" and kind == "stage":
        fields += "\n Method          Limit  Terms  Poles    Σ scaled  Gfr scaled Gbar scaled  Causal Accepted  Step time"
    return f"{title} · {fields}"


class Reporter:
    def __init__(self, verbose: bool = True, progress_callback=None, artifact_callback=None):
        self.verbose = verbose
        self.progress_callback = progress_callback
        self.artifact_callback = artifact_callback
        self._fit_attempt = 0
        self._fit_context = {}
        self._started = time.monotonic()
        self._last_batch = 0.0
        self._phase = None
        self._phase_started = self._started
        self.run_name = "NEGF FrSCBA"
        self.author = "Louis Rossignol and Hong Guo"

    def event(self, phase: str, *, kind="stage", **details) -> None:
        """Report independently of verbosity; never change a solver outcome."""
        if not self.verbose and self.progress_callback is None and self.artifact_callback is None:
            return
        if phase == "pole_fit" and kind == "stage":
            self._fit_attempt += 1
            self._fit_context = dict(attempt=self._fit_attempt, **details)
        if phase in ("pole_fit", "pole_validation"):
            details.setdefault("attempt", self._fit_attempt)
        now = time.monotonic()
        if (kind == "batch" and self._phase == phase
                and details.get("completed") != details.get("total")
                and now - self._last_batch < 0.5):
            return
        if phase != self._phase:
            previous_phase = self._phase
            previous_seconds = now - self._phase_started
            self._phase_started = now
            if previous_phase is not None:
                details.update(previous_phase=previous_phase, previous_phase_seconds=previous_seconds)
        self._last_batch = now
        self._phase = phase
        payload = dict(kind=kind, elapsed_seconds=now - self._started,
                       phase_seconds=now - self._phase_started, **details)
        if self.progress_callback is not None:
            try:
                self.progress_callback(phase, dict(payload))
            except Exception as exc:
                self.progress_callback = None
                reporting_warning(f"FrSCBA reporting disabled: {exc}")
        if self.verbose:
            try:
                print(event_line(phase, payload), flush=True)
            except (OSError, ValueError):
                self.verbose = False
                reporting_warning("FrSCBA terminal reporting disabled: output unavailable")

    def artifact(self, name, arrays, **metadata):
        """Synchronously archive diagnostics without exposing arrays to JSON logs."""
        if self.artifact_callback is None:
            return
        if name.startswith(("pole_", "aaa_", "minipole_")):
            metadata = {**self._fit_context, **metadata}
        try:
            self.artifact_callback(name, arrays, metadata)
        except Exception as exc:
            self.artifact_callback = None
            reporting_warning(f"FrSCBA artifact reporting disabled: {exc}")

    def banner(self):
        if not self.verbose:
            return

        now = datetime.now().strftime("%d-%b-%Y %H:%M:%S")

        width = 82
        side = "##########"
        border = "#" * width
        inner_width = width - 2 * len(side)

        def line(text: str) -> str:
            return f"{side}{text:^{inner_width}}{side}"

        print()
        print(border)
        print(line(f"Welcome to work with {self.run_name}"))
        print(line(self.author))
        print(line(now))
        print(border)
        print()

    def section(self, title: str) -> None:
        if not self.verbose:
            return
        print()
        print("+" * 82)
        print(title)
        print("+" * 82)

    def info(self, message: str) -> None:
        if not self.verbose:
            return
        print(message, flush=True)

    def timed(self, title: str):
        return TimedBlock(self, title)

    def print_unit_system(self, gamma_eV: float) -> None:
        if not self.verbose:
            return

        t_unit_ps = 1e12 * gamma_to_time_unit_s(gamma_eV)
        I_unit_uA = 1e6 * gamma_to_current_unit_A(gamma_eV)

        self.section("Physical unit system")
        self.info(f"Gamma = {gamma_eV:.6e} eV")
        self.info(f"Time unit   = ħ/Gamma = {t_unit_ps:.6e} ps")
        self.info(f"Current unit = e Gamma / ħ = {I_unit_uA:.6e} µA")


class TimedBlock:
    def __init__(self, reporter: Reporter, title: str):
        self.reporter = reporter
        self.title = title
        self.t0: float | None = None

    def __enter__(self):
        self.t0 = time.perf_counter()
        if self.reporter.verbose:
            print(f"{self.title} ......", flush=True)
        return self

    def __exit__(self, exc_type, exc, tb):
        dt = 0.0 if self.t0 is None else (time.perf_counter() - self.t0)

        if self.reporter.verbose:
            if exc_type is None:
                print(f"------ finished. time used: {format_seconds(dt)}", flush=True)
            else:
                print(f"------ failed. time used: {format_seconds(dt)}", flush=True)

        return False
