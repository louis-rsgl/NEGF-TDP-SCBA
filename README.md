# Frozen-SCBA pulse transport

This code calculates the response of a single electronic level coupled to two finite-bandwidth leads and one Einstein phonon mode. It solves stationary electron–phonon self-consistent Born approximation (SCBA) for the state before the pulse, then holds the resulting phonon self-energies fixed while propagating the driven electronic system. The calculation is partition-free. The leads, level and phonons are already coupled before the voltage switches.

## Physical problem and conventions

The voltage shifts are $U_d(t)=s(t)\Delta_d$ on the dot and $U_\alpha(t)=s(t)\Delta_\alpha$ in lead $\alpha\in\{L,R\}$. These shifts translate the lead spectrum and its distribution together. The model has one electronic channel and uses $J_\alpha=-e\,d\langle N_\alpha\rangle/dt$, with $e>0$. Positive current enters the dot from a lead.

| Protocol | State before $t=0$ | Voltage after $t=0$ |
|---|---|---|
| `upward` | Unbiased stationary SCBA | On |
| `downward` | Biased stationary SCBA | Off |
| `square` | Unbiased stationary SCBA | On to the configured duration, then off |

With `eta_treatment: "absorbing"` and a modal square pulse, $-i\eta$ acts on the dot in both voltage segments and in the initial resolvent. This absorber has zero lesser source. The `legacy` option uses the Brego mixed-boundary convention, with $+i\eta$ in the stationary Dyson denominator and selected amplitude evaluations, and zero dot broadening in the rational current history. The legacy square pulse can use the residue or modal turn-off implementation. Only the consistent absorbing modal convention defines the archived energy-resolved density and balance diagnostics.

The backend sets $\hbar=e=1$ in dimensionless variables. With the physical energy unit $\Gamma$, it uses $E/\Gamma$, $t\Gamma/\hbar$, $\beta\Gamma$, and current in $e\Gamma/\hbar$. Occupation is dimensionless. A configuration in meV, eV, ps and $\mathrm{eV}^{-1}$ is converted at entry. Plots use ps and µA for scalar traces, and meV, $\mathrm{meV}^{-1}$ or nA/meV for maps.

## Parameter guide

Use the version-1 [square example](examples/square.json) as a starting point.

| JSON fields | Meaning |
|---|---|
| `schema_version`, `gamma_eV` | Version 1 and a positive physical energy scale. The two lead linewidths are given independently. |
| `device.level_meV`, `pulse_shift_meV`, `eta_meV` | Bare dot level, voltage shift of the dot, and nonnegative retarded broadening. |
| `leads.L`, `leads.R` | Each takes positive `linewidth_meV`, `bandwidth_meV`, `pulse_shift_meV`, `chemical_potential_meV`, and `inverse_temperature_per_eV`. Specify the same positive Lorentzian half-width $W$ for both leads. |
| `phonon.energy_meV`, `coupling_meV`, `inverse_temperature_per_eV` | Mode energy $\omega_q=hf_q$, coupling $g_q$, and inverse temperature $1/(k_BT)$. Optional `occupation` sets $N_0$ explicitly. Omit it or use JSON `null` for $N_0=1/(e^{\beta_{\rm ph}\omega_q}-1)$. |
| `pulse.protocol`, `duration_ps` | Select one protocol. Supply the duration for a square pulse in the interval from zero to `time.end_ps`. |
| `pulse.square_method`, `pulse.eta_treatment` | Square-only options. Defaults are `residue` and `legacy`. For a consistent absorber select `modal` and `absorbing`. |
| `stationary_grid`, `current_grid` | Uniform energy grids with `min_meV`, `max_meV`, and `points`. Omit `current_grid` to reuse the stationary grid. |
| `time.end_ps`, `time.points` | Final time and total samples. The square grid includes the turn-off exactly. An interior switch needs at least three samples. |
| `numerics` | Optional `scba_max_iterations`, `scba_mixing`, `current_energy_batch`, `current_quadrature` (`trapezoid` or `simpson`), and `lesser_fit_abs_tolerance_meV`. The archive records the complete effective solver settings. |

## Stationary solution and pole reduction

Write $\delta_\alpha$ and $\delta_d$ for the stationary reference shifts. They equal $\Delta_\alpha,\Delta_d$ for the downward protocol and zero otherwise. With $f_\alpha(E)=1/[1+e^{\beta_\alpha(E-\mu_\alpha)}]$, the lead terms are

$$
\begin{aligned}
\Sigma_\alpha^R(z)&=\frac{\Gamma_{0\alpha}W/2}{z-\delta_\alpha+iW},&
\Gamma_\alpha(E)&=\frac{\Gamma_{0\alpha}W^2}{E^2+W^2},\\
\Sigma_\alpha^<(E)&=i\,f_\alpha(E-\delta_\alpha)\Gamma_\alpha(E-\delta_\alpha).
\end{aligned}
$$

The phonon SCBA uses $G^>=G^<+G^R-G^A$ and

$$
\begin{aligned}
\Sigma_{\rm ph}^<(E)&=g_q^2[(N_0+1)G^<(E+\omega_q)+N_0G^<(E-\omega_q)],\\
\Sigma_{\rm ph}^>(E)&=g_q^2[(N_0+1)G^>(E-\omega_q)+N_0G^>(E+\omega_q)],\\
\Gamma_{\rm ph}(E)&=i(\Sigma_{\rm ph}^>-\Sigma_{\rm ph}^<),\\
\Sigma_{\rm ph}^R(E)&=-\frac{2g_q^2n_{\rm stat}}{\omega_q}
 +\mathrm{PV}\int\frac{dE'}{2\pi}\frac{\Gamma_{\rm ph}(E')}{E-E'}
 -\frac{i}{2}\Gamma_{\rm ph}(E),&
 n_{\rm stat}&=\int\frac{dE}{2\pi}(-iG^<(E)).
\end{aligned}
$$

The Hartree term vanishes at zero coupling. At each iteration the code obtains new trial functions from

$$
G^R(E)=[E-\epsilon_0-\delta_d-\textstyle\sum_\alpha\Sigma_\alpha^R(E)
             -\Sigma_{\rm ph}^R(E)+i\eta]^{-1},
\qquad
G^<(E)=G^R(E)(\textstyle\sum_\alpha\Sigma_\alpha^<(E)+\Sigma_{\rm ph}^<(E))G^A(E).
$$

It interpolates the shifted lesser and greater functions, evaluates the principal value with an FFT-based finite-window convolution and local correction, and mixes Dyson/Keldysh trial values by linear mixing or DIIS. Absolute and relative integrated $L^2$ residuals for $G^R$ and $G^<$ must converge. It also records the retarded self-energy residual and tests spectral weight and boundary amplitude before freezing the state.

For the retarded reduction, MiniPole fits the dynamic self-energy $\sum_j s_j/(z-\zeta_j)$ from upper-half-plane samples of the Cauchy transform of $\Gamma_{\rm ph}$. A causal AAA fit with a residue least-squares refit provides a fallback. The Dyson arrowhead eigenvalues yield the two sets of device Green poles, and the residues come from the derivative of the Dyson denominator. The fit must pass causality and reconstruction gates for the self-energy and both voltage endpoints. The raw candidate-discovery convergence flag is distinct from acceptance.

The lesser reduction fits the real spectrum $F_{\rm ph}=-i\Sigma_{\rm ph}^<$ with a conjugate-paired MiniPoleRf dictionary. The code refits its residues, enforcing the integrated spectral moment and vanishing $1/E$ term. It checks pointwise and integrated error, spectral weight, tail weight, sign and symmetry. Zero coupling bypasses the phonon fits and gives zero phonon contribution.

## Pulse amplitudes and scalar observables

The complex amplitude $A_\alpha(t,E)$ is the source-phase transform of $G^R$ for a particle originating in lead $\alpha$ at unshifted energy $E$.

$$
A_\alpha(t,E)=\int_{-\infty}^t du\,
 G^R(t,u)\exp\!\left[i E(t-u)+i\int_u^t U_\alpha(v)\,dv\right].
$$

Define $C(t,x)$ by the same expression without $U_\alpha$ and at input frequency $x$. On a constant-voltage segment the rational history is an arrowhead evolution with matrix $M$. Its dot diagonal contains $\epsilon_0+\Sigma_H+s\Delta_d-i\eta_{\rm dyn}$, its auxiliary diagonals contain $s\Delta_\alpha-iW$ and $\zeta_j$, and its first row couples to them with $c_\alpha=\Gamma_{0\alpha}W/2$ and $s_j$. The auxiliary rows couple back from the dot with unit coefficients.

For a channel of frequency $x$ and voltage shift $u$, set $v=[(x+u)I-M]^{-1}e_d$, where $e_d$ is the dot basis vector. The response across a segment of duration $\tau$ starting at $q_0$ is

$$
q(\tau)=v+e^{i(x+u)\tau}e^{-iM\tau}(q_0-v).
$$

The dot entry is the corresponding amplitude. The square history carries the state at the switch into the next segment. The legacy scalar paths use their original step residue formulas for $A_\alpha$ and $C$, and the square residue method uses cached contour contractions after turn-off. The modal absorber uses the same broadened rational realization throughout.

Define $w_\alpha(E)=f_\alpha(E)\Gamma_\alpha(E)/(2\pi)$ and $w_-(E)=g_q^2(N_0+1)(-iG^<_{\rm stat}(E))/(2\pi)$, $w_+(E)=g_q^2N_0(-iG^<_{\rm stat}(E))/(2\pi)$. The equal-time lesser function gives

$$
\begin{aligned}
n_{\rm leads}(t)&=\int dE\,\sum_\alpha w_\alpha(E)|A_\alpha(t,E)|^2,\\
n_{\rm ph}(t)&=\int dE\,[w_-(E)|C(t,E-\omega_q)|^2+w_+(E)|C(t,E+\omega_q)|^2],\\
n(t)&=-iG^<(t,t)=n_{\rm leads}(t)+n_{\rm ph}(t).
\end{aligned}
$$

These two contributions come from inserting the frozen lead and phonon lesser sources separately in the transient Keldysh convolution $G^R\Sigma^<G^A$. The code applies the configured quadrature on the unshifted source grid.

Each lead current consists of direct injection and a history contraction. Let $a_\lambda$ be the dot response to source $\lambda$ in the rational current history. The current history $b_{\alpha\lambda}$ is evaluated at the lower Lorentzian pole $-iW$ in lead $\alpha$'s frame. Within one segment it obeys $\dot b=i(x+u_\lambda-s\Delta_\alpha+iW)b+a_\lambda$, initialized with the stationary history and propagated across the same switches. Conjugation reflects this history to the upper pole used in the current. Let $\tilde F_{\rm ph}$ be the accepted lesser spectrum fit. Write the three contributions as

$$
Q_{\alpha,\mathrm{inj}}(t)=\int dE\,w_\alpha(E)A_\alpha(t,E).
$$

$$
Q_{\alpha,\mathrm{leads}}(t)=i c_\alpha \sum_\lambda\int dE\,w_\lambda(E)
a_\lambda(t,E)b_{\alpha\lambda}(t,E)^{\ast}.
$$

$$
Q_{\alpha,\mathrm{ph}}(t)=i c_\alpha\int\frac{dx}{2\pi}\,\tilde F_{\rm ph}(x)
a_{\rm ph}(t,x)b_{\alpha,\rm ph}(t,x)^{\ast}.
$$

$$
J_\alpha(t)=-2e\,\mathrm{Im}\!\left[
Q_{\alpha,\mathrm{inj}}(t)+Q_{\alpha,\mathrm{leads}}(t)+Q_{\alpha,\mathrm{ph}}(t)
\right].
$$

The sum over $\lambda$ here runs over electronic leads. The two phonon shifts are already present in $\tilde F_{\rm ph}(x)$, and the phonon history has zero lead-source voltage. The outer Lorentzian integrals in the history term reduce to an upper-half-plane residue. Lead source integrals use real-axis quadrature, and the remaining phonon source integral uses Fourier residues. This evaluates $J_L$, $J_R$, and $J_L+J_R$ without storing a two-energy history.

The code differentiates $n$, $n_{\rm leads}$ and $n_{\rm ph}$ on the saved time grid, using centered three-point differences inside the interval and one-sided endpoint differences. With only two time points it uses a secant. This gives $e\,dn/dt$ and its two components. The raw residual is $R=J_L+J_R-e\,dn/dt$. The plotted relative current is $(J_L+J_R)/(|J_L|+|J_R|)$ and the relative residual is $|R|/(|J_L+J_R|+|e\,dn/dt|)$. A zero denominator leaves a gap.

With the absorber, $-i\eta$ contributes $-2\eta n$ to $dn/dt$ in backend units, with no compensating lesser source. The sink $2e\eta n$ in those units, the residual with the sink subtracted, and its relative magnitude using the same activity denominator are saved separately. The diagnostic also records the initial stationary occupation difference and peak sink. Frozen phonon exchange, fitting, quadrature and the time stencil can contribute to the sink-corrected residual.

## Energy–time diagnostics

The horizontal axis is observation time and the vertical axis is unshifted source energy $E$. The $A_L$, $A_R$ panels show $\mathrm{Im} A_\alpha$ and $|A_\alpha|$. Here $A_\alpha$ is the complex source amplitude from the pulse transform. For the legacy residue square pulse, maps reuse its residue history after turn-off.

For the consistent modal absorber, use channels $\lambda=L,R,-,+$ with weights above and dot amplitude $a_\lambda$, including the $E\mp\omega_q$ shifts in the two phonon channels. Then $\rho_\lambda=w_\lambda|a_\lambda|^2$ and $\rho=\sum_\lambda\rho_\lambda$. The sum over lead channels gives $\rho_{\rm leads}$ and the sum over phonon channels gives $\rho_{\rm ph}$. Integrating these densities gives the corresponding scalar occupations.

Write $y_{j\lambda}$ for the auxiliary row amplitudes multiplied by their dot-row coefficient, grouping the phonon pole rows into $y_{{\rm ph},\lambda}$. The dot equation gives

$$
\begin{aligned}
\dot a_\lambda
 &= i(x_\lambda+u_\lambda-M_{dd})a_\lambda-i\sum_j y_{j\lambda}-i,\\
\dot\rho_{\rm analytic}
 &= \sum_\lambda 2w_\lambda\mathrm{Re}(a_\lambda^*\dot a_\lambda).
\end{aligned}
$$

The source term gives $I_\lambda=-2w_\lambda\mathrm{Im}a_\lambda$. The memory terms give $B_{j\lambda}=-2w_\lambda\mathrm{Im}(a_\lambda^*y_{j\lambda})$. With this sign convention the mapped densities are

$$
\begin{aligned}
j_\alpha&=e(I_\alpha-\textstyle\sum_\lambda B_{\alpha\lambda}),&
 I_{\rm ph}&=e(I_-+I_+),&
 B_{\rm ph}&=e\textstyle\sum_\lambda B_{{\rm ph},\lambda},\\
R_{\rm ph}&=B_{\rm ph}-I_{\rm ph},&
 R_\eta&=2e\eta\rho,&
 R_{\rm analytic}&=j_L+j_R-e\dot\rho_{\rm analytic}=R_{\rm ph}+R_\eta.
\end{aligned}
$$

Injection and absorption are signed lesser-source and retarded-memory terms. The analytic identity follows by substituting the dot equation before time differencing. The time-stencil residual $R(t,E)=j_L+j_R-e\,D_t\rho$ uses the original saved time neighbors, even when the displayed time grid is sampled. The difference $R(t,E)-R_{\rm analytic}=e(\dot\rho_{\rm analytic}-D_t\rho)$ isolates the derivative stencil.

The map command integrates these quantities at selected archived times on the original current grid, including the turn-off and its adjacent nodes. `maps.json` records differences from the scalar totals and analytic closure. Occupation uses the same sampled unfitted lesser source in both paths. The scalar phonon current uses its fitted lesser spectrum and a full-line residue integral, so its agreement with the finite-window energy integral has a fit and window error. With legacy propagation, the command writes only the amplitude maps and lists each unavailable quantity in `maps.json`.

## Workflow

```mermaid
flowchart LR
    A[Physical JSON] --> B[Convert to Gamma units]
    B --> C[Converge and freeze stationary SCBA]
    C --> D[Accept retarded and lesser pole fits]
    D --> E[Propagate pulse history]
    E --> F[Integrate currents and occupation]
    F --> G[External run archive]
    G --> H[Status and scalar plots]
    G --> I[Energy–time maps and balance checks]
```

## Install and run

Python 3.10 or newer and Git are required. MiniPole is installed from the revision pinned in `pyproject.toml`.

```bash
git clone https://github.com/louis-rsgl/NEGF-TDP-SCBA.git
cd NEGF-TDP-SCBA
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'

results="$HOME/frozen-scba-runs"
run=$(frozen-scba run examples/square.json --output-root "$results")
frozen-scba status "$run"
frozen-scba plot "$run"
frozen-scba maps "$run" --max-times 61 --max-energies 301

sweep=$(frozen-scba sweep examples/sweep.json --output-root "$results" --workers 2)
frozen-scba status "$sweep"
frozen-scba compare "$sweep"/square_* --output "$sweep/comparison.png"
```

Set `FROZEN_SCBA_OUTPUT` to change the default output root. `python -m frozen_scba` exposes the same commands. The sweep file specifies a base configuration path and Cartesian axes under `parameters`, using dot-separated paths to leaf fields of the base JSON. A failed point retains its own status, and the sweep continues through the remaining points. To run an upward or downward step, replace the entire `pulse` object with `{"protocol": "upward"}` or `{"protocol": "downward"}`.

### Python API and compatibility

```python
from frozen_scba import calculate, load_config
from frozen_scba.archive import run_archive

config, settings = load_config("examples/square.json")
result = calculate(settings)
left_current_in_backend_units = result.currents["L"]
archive = run_archive(config, settings, "../frozen-scba-runs")
```

`System.solve_stationary()`, `solve_noneq()`, `frozen_scba()`, `prepare_poles()` and `prepare_lesser_poles()` remain callable in backend units. The `backend.system_classes` and `backend.observables` imports still expose `System`, `LeadParams`, `current_all`, `current_alpha`, and their protocol-specific forms. Construct a new `System` when changing the pulse reference or model parameters.

`runner.py` accepts the new CLI subcommands. With no arguments it reads the legacy module constants and runs their grid. `runner.make_sys(W, g_q)` and `runner.compute_current(W, g_q, ...)` take width in $\Gamma$ units and coupling in meV. `compute_current` returns ps and µA for the requested lead. The three `runner_*_full_scba.py` scripts remain preset entry points. Legacy calls now archive the full two-lead result in the external run format.

## Outputs and validation limits

Each point writes to a unique run directory with these files.

| File | Contents |
|---|---|
| `config.json`, `provenance.json` | Physical inputs, resolved backend settings and units, method IDs, software Git revision and source hash, dependency versions and MiniPole commit. |
| `convergence.json`, `stationary.npz`, `stationary.json` | SCBA iteration history and frozen stationary Green functions, kernels, grid and reference metadata. |
| `poles.npz`, `poles.json` | Accepted retarded self-energy and endpoint Green poles, lesser spectrum poles when applicable, reconstruction and acceptance diagnostics. |
| `scalar.npz`, `diagnostics.json` | Time and current quadrature grids, currents, occupations, derivatives, residuals, relative values and available absorber diagnostics. |
| `status.json` | Latest phase or terminal outcome. A normal exception records the failure and, for SCBA nonconvergence, preserves the residual history. |
| `scalars.png`, `maps/` | Plots and separate map exports produced on demand. Map NPZ arrays have axes ordered time then source energy. |

Read the NPZ files with `numpy.load(path, allow_pickle=False)`. The automated checks cover stationary limits, pole acceptance, source currents, switch continuity, units and archive round-tripping. See the [validation record](docs/validation.md) for the Brego comparisons. A converged finite-grid SCBA and accepted pole fits establish numerical acceptance for the chosen inputs. Check sensitivity to the stationary window and resolution, current integration grid, and time steps independently before interpreting a new parameter regime. A stencil that crosses an abrupt voltage switch can give a larger residual than neighboring points. The model holds the phonon kernel fixed during the drive, so the resulting residual can reflect frozen phonon charge exchange.

## Citation

Cite the software and the methods used. The finite-bandwidth partition-free pulse formulation is due to Maciejko, Wang and Guo. The Minimal Pole Method is due to Zhang, Yu and Gull. [Software citation](CITATION.cff) · [Pulse theory](https://doi.org/10.1103/PhysRevB.74.085324) · [Minimal Pole Method](https://doi.org/10.1103/PhysRevB.110.235131)
