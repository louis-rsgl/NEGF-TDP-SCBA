# Validation

The refactor was compared against the read-only Brego snapshot at
`/brego/dat0/louisr/TIME-DEPPHONONS_20261204/NEGF-TDP-FrSCBA-finite-eta`.
The reference subprocess imports Brego's backend with bytecode writes disabled
and writes its comparison arrays into a temporary test archive.

```bash
FROZEN_SCBA_BREGO_SOURCE=/brego/dat0/louisr/TIME-DEPPHONONS_20261204/NEGF-TDP-FrSCBA-finite-eta \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -qs
```

The three test points use the [square example](../examples/square.json) with
$\Gamma=2$ meV, $W=6$ meV, $g_q=0.1$ meV, $\omega_q=0.6$ meV, stationary and
current grids of 1,001 points over ±40 meV, and 81 time samples. The step
points use the legacy current history. The square point uses the modal
absorber with $\eta=0.002$ meV and a switch near 0.132 ps.

| Protocol | SCBA iterations | Retarded self-energy scaled error | Lesser scaled error | Maximum absolute Brego difference |
|---|---:|---:|---:|---:|
| Upward | 11 | 0.0959 | 0.3392 | 0 |
| Downward | 11 | 0.0394 | 0.3128 | 0 |
| Square with absorber | 11 | 0.0959 | 0.3392 | 0 |

The comparison covers stationary $G^R$, $G^<$ and both phonon self-energies,
retarded and lesser self-energy poles and residues, both lead currents,
occupation and its components, and the continuity residual on the entire time
grid. It includes time samples 39–41 around the square turn-off at index 40.
The separate pre/post modal boundary gate gave a maximum absolute amplitude
difference of $3.4\times10^{-14}$ at the turn-off. The example sets the
lesser absolute tolerance to $2\times10^{-6}$ meV for the sampled spectrum.

For the square point, energy-resolved integrals on the original Simpson grid
agreed with the saved total occupation to $9.2\times10^{-15}$ and with
$J_L$ and $J_R$ to $1.8\times10^{-7}$ and $2.6\times10^{-7}$, respectively, in
backend current units. The integrated raw residual differed by up to
$4.3\times10^{-7}$ in those units. The analytic balance
$R_{\rm analytic}-R_{\rm ph}-R_\eta$ closed to $6.3\times10^{-18}$ at the
integration checks. The finite differences use the original saved time
neighbors, including at the switch.

The installed CLI was exercised for a single run, a two-worker sweep,
status, scalar plots, comparison plots and energy–time maps. The legacy map
check produced the amplitude figure and listed the unavailable balance
fields. The suite also exercises the `System` imports and selected-current
interface, the legacy runner's external archives, the physical-to-backend
unit conversion and saved provenance. Validation used Python 3.13, NumPy
2.3.3, SciPy 1.16.3, and the MiniPole revision pinned in `pyproject.toml`.

These comparisons establish agreement with the source at the tested points.
They give finite-window, finite-resolution integration checks for the
reported map quantities.
