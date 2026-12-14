"""Render plots from archived numbers in physical units."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from .archive import external_path, open_run, read_arrays
from .maps import BALANCE_FIELDS
from .units import current_to_uA, energy_gamma_to_mev, time_to_ps

SCALAR_GROUPS = (
    ("Current [µA]", [("J_L", r"$J_L$"), ("J_R", r"$J_R$"), ("J_sum", r"$J_L+J_R$")]),
    ("Occupation", [("n", r"$n$"), ("n_leads", r"$n_{\mathrm{leads}}$"), ("n_ph", r"$n_{\mathrm{ph}}$")]),
    ("Charge rate [µA]", [("dn_dt", r"$e\,dn/dt$"),
                          ("dn_leads_dt", r"$e\,dn_{\mathrm{leads}}/dt$"),
                          ("dn_ph_dt", r"$e\,dn_{\mathrm{ph}}/dt$")]),
    ("Residual / sink [µA]", [("continuity_residual", r"$R=J_L+J_R-e\,dn/dt$"),
                               ("eta_sink", r"$R_\eta=2e\eta n/\hbar$"),
                               ("continuity_minus_eta_sink", r"$R-R_\eta$")]),
    ("Relative value", [("relative_current_sum", r"$(J_L+J_R)/(|J_L|+|J_R|)$"),
                        ("relative_residual", r"$|R|/(|J_L+J_R|+|e\,dn/dt|)$"),
                        ("relative_eta_corrected_residual", r"$|R-R_\eta|/(|J_L+J_R|+|e\,dn/dt|)$")]),
)


def _write(figure, output):
    try:
        output = external_path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=140)
    finally:
        plt.close(figure)
    return output


def _switch(ax, info, *, color="0.35"):
    duration = info.get("pulse_duration", info.get("settings", {}).get("pulse_duration"))
    if duration is not None:
        ax.axvline(time_to_ps(duration, info["gamma_eV"]), color=color, lw=0.9, ls=":")


def _run_data(directory):
    directory, info = open_run(directory)
    return info, read_arrays(directory / "scalar.npz")


def _scaled(key, values, gamma):
    if key.startswith("relative_") or key in {"n", "n_leads", "n_ph"}:
        return values
    return current_to_uA(values, gamma)


def plot_scalar(directory, output):
    info, arrays = _run_data(directory)
    gamma = info["gamma_eV"]
    t = time_to_ps(arrays["t"], gamma)
    fig, axes = plt.subplots(len(SCALAR_GROUPS), 1, sharex=True, figsize=(10, 13),
                             layout="constrained")
    for ax, (unit, series) in zip(axes, SCALAR_GROUPS):
        for key, label in series:
            if key in arrays:
                ax.plot(t, _scaled(key, arrays[key], gamma), label=label)
        _switch(ax, info)
        ax.set_ylabel(unit)
        ax.grid(alpha=0.2)
        ax.legend(loc="best", fontsize=9)
    axes[-1].set_xlabel("Time [ps]")
    fig.suptitle(f"{info['pulse_protocol'].capitalize()} pulse · {info['eta_treatment']} η convention")
    if "eta_sink" not in arrays:
        axes[3].set_title("Finite-η sink unavailable for legacy propagation", fontsize=9)
    return _write(fig, output)


def plot_comparison(directories, output):
    keys = ("J_L", "J_R", "J_sum", "n", "continuity_residual", "eta_sink")
    labels = {key: (unit, label) for unit, series in SCALAR_GROUPS for key, label in series}
    runs = [_run_data(directory) for directory in directories]
    fig, axes = plt.subplots(3, 2, sharex=True, figsize=(13, 9), layout="constrained")
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for index, (directory, (info, arrays)) in enumerate(zip(directories, runs)):
        gamma = info["gamma_eV"]
        settings = info["settings"]
        width, coupling = energy_gamma_to_mev([settings["W"], settings["g_q"]], gamma)
        label = f"{directory.name} · W={width:g}, g={coupling:g} meV · {info['eta_treatment']} η"
        color = palette[index % len(palette)]
        for ax, key in zip(axes.flat, keys):
            if key in arrays:
                ax.plot(time_to_ps(arrays["t"], gamma), _scaled(key, arrays[key], gamma),
                        color=color, label=label)
                _switch(ax, info, color=color)
    for ax, key in zip(axes.flat, keys):
        unit, label = labels[key]
        ax.set_title(label)
        ax.set_ylabel(unit)
        ax.grid(alpha=0.2)
        if not any(key in arrays for _, arrays in runs):
            ax.text(.5, .5, "Unavailable for the selected runs", transform=ax.transAxes,
                    ha="center", va="center")
        elif key == "eta_sink":
            ax.legend(fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("Time [ps]")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Frozen-SCBA run comparison")
    return _write(fig, output)


MAP_LABELS = dict(
    rho=r"$\rho$", rho_leads=r"$\rho_{\mathrm{leads}}$", rho_ph=r"$\rho_{\mathrm{ph}}$",
    j_L=r"$j_L$", j_R=r"$j_R$", injection_ph=r"$I_{\mathrm{ph}}$ (injection)",
    absorption_ph=r"$B_{\mathrm{ph}}$ (absorption)", R_ph=r"$R_{\mathrm{ph}}$",
    R_eta=r"$R_\eta$", dn_dt_analytic=r"$e\,\partial_t\rho$ (analytic)",
    R_analytic=r"$R_{\mathrm{analytic}}$", dn_dt=r"$e\,\partial_t\rho$ (stencil)",
    R=r"$R$ (stencil)", R_time_discretization=r"$R-R_{\mathrm{analytic}}$ (time stencil)",
)


def plot_maps(directory, data, metadata):
    gamma = metadata["gamma_eV"]
    t = time_to_ps(data["t"], gamma)
    e = energy_gamma_to_mev(data["energy"], gamma)
    per_meV = 1 / (1000 * gamma)

    def panel(fig, ax, z, label, positive, unit):
        peak = np.max(abs(z)) or 1
        color = ax.pcolormesh(t, e, z.T, shading="nearest", rasterized=True,
                              cmap="viridis" if positive else "RdBu_r",
                              norm=Normalize(0 if positive else -peak, peak))
        fig.colorbar(color, ax=ax, label=unit, shrink=.82)
        ax.set_title(label)
        _switch(ax, metadata)
        ax.set(xlabel="Time [ps]", ylabel="Source energy [meV]")

    title = f"{metadata['protocol'].capitalize()} pulse · {metadata['eta_treatment']} η convention"
    amplitude, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained", sharex=True, sharey=True)
    for lead, row in zip(("L", "R"), axes):
        values = data[f"A_{lead}"] * per_meV
        panel(amplitude, row[0], values.imag, rf"$\mathrm{{Im}}\,A_{lead}$", False, "1/meV")
        panel(amplitude, row[1], abs(values), rf"$|A_{lead}|$", True, "1/meV")
    amplitude.suptitle(title)
    if metadata["unavailable"]:
        amplitude.supxlabel("Density, collision and continuity maps unavailable with legacy propagation")
    paths = [_write(amplitude, directory / "amplitudes.png")]
    if metadata["unavailable"]:
        return paths

    balance, axes = plt.subplots(5, 3, figsize=(16, 17), layout="constrained", sharex=True, sharey=True)
    for ax, key in zip(axes.flat, BALANCE_FIELDS):
        density = key.startswith("rho")
        scale = per_meV if density else float(current_to_uA(per_meV, gamma)) * 1000
        panel(balance, ax, data[key] * scale, MAP_LABELS[key], density, "1/meV" if density else "nA/meV")
    for ax in list(axes.flat)[len(BALANCE_FIELDS):]:
        ax.set_visible(False)
    balance.suptitle(title + " · source-energy balance")
    paths.append(_write(balance, directory / "balance.png"))
    return paths
