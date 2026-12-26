# How the Python port maps onto the Julia code

This file is for anyone changing either code. It records the conventions the
port uses so the two stay comparable.

## Layout

| Julia | Python |
|---|---|
| `SoftDFT/src/molecular_system/` | `softdft/molecular_system/` |
| `SoftDFT/src/geometry/` | `softdft/geometry/` |
| `SoftDFT/src/NonlinearSolvers/` | `softdft/solvers/` (continuation in `softdft/continuation.py`, see "Continuation") |
| `SoftDFT/src/iLST/` | `softdft/ilst/` |
| `SoftDFT/src/iDFT/` | `softdft/idft/` |
| `SoftDFT/src/phase_equilibria/` | `softdft/phase_equilibria/` |
| `SoftMC/scmf/` | `softdft/softmc/` |
| MFMT / MSA / TPT1 formulas used by both | `softdft/kernels.py` |

Entry points keep the Julia names: `molecular_system`, `geometry_system`,
`iLST`, `iDFT`, `setup_iDFT`, `solver_dft`, `phase_equilibria`, `SCMF`.

## Index and array conventions

* Every index is **0-based**: monomer indices, segment indices, state
  indices, bond-type tuples `(i, j)` with `i <= j`, the two bond ends `0/1`,
  grafting coordinates.
* Arrays put the **non-spatial indices first, in reversed Julia order, and the
  spatial axes last in their natural order**. A Julia array `A[K..., a, b]`
  becomes `A[b, a, K...]` in Python. This keeps every per-species field
  contiguous and lets one batched FFT run over the trailing axes.

  | field | Python | Julia |
  |---|---|---|
  | bulk `rho.segments[u]` | `[seg, state]` | `[state, seg]` |
  | bulk `rho.pairs[u]` | `[seg_i, state_i, seg_j, state_j]` | `[state_j, seg_j, state_i, seg_i]` |
  | bulk `rho.bonds` | `[bond, end]` | `[end, bond]` |
  | grid beads, `mu_ex_K`, `lambda_K`, `Ext`, `trapez` | `[NB, *NP]` | `[NP..., NB]` |
  | grid bonds, `lng_K` | `[MB, 2, *NP]` | `[NP..., 2, MB]` |
  | grid `segments[u]` | `[nseg, max_states, *NP]` | `[NP..., max_states, nseg]` |
  | propagator `gC` | `[parent, state_p, child_slot, state_c, *NP]` | `[NP..., state_c, child_slot, state_p, parent]` |
  | propagator `gP` | `[child, state_c, state_p, *NP]` | `[NP..., state_p, state_c, child]` |

* Monomer and pair property dictionaries use the Julia symbol names as string
  keys: `"diameters"`, `"valences"`, `"delta_muH"`; pair properties live in
  `properties.pairs["square_well"]` with keys `"pairs"`, `"energys"`,
  `"lambdas"`, `"species"`.
* Bulk `BulkState.lambda_` is Julia's `bulk.lambda` (`lambda` is a Python
  keyword); `FixedSpecies.lambda_` likewise.
* Files written by the analysis routines use 1-based grid indices with the
  first coordinate running fastest, the same as Julia's `CartesianIndices`,
  so output files can be compared line by line.

## Faithfulness

The port reproduces Julia's behaviour, including the places a code review
flagged as likely bugs. Those places carry a `JULIA-COMPAT(<flag>)` comment
and a switch in `softdft/compat.py` (default: the current Julia behaviour; the three
flags whose Julia code has been fixed now default to the fixed behaviour). Other
oddities that are kept as written carry a `# JULIA:` comment.

Things the port deliberately does differently:

* The solvers return a `SolverResult` (an `int` iteration count with
  `.converged` and `.error`) instead of returning silently when they do not
  converge.
* The error log `error_log.txt` is only written when `error_file=` is given.
* `find_component_membership`, which Julia calls but never defines, is
  implemented as a connected-component search.
* The `input_external` field reads its file; in Julia that handler fails.
* Random numbers (SoftMC) come from NumPy, not Julia's Mersenne Twister, so
  Monte Carlo results agree statistically, not move by move.

## GPU / parallel

All grid arrays go through `softdft.backend.xp` and the FFT helpers in
`softdft.backend`. `softdft.backend.set_backend("cupy")` switches the array
module and FFTs to CuPy; `set_backend("numpy", workers=N)` lets `scipy.fft`
use N threads. Call it before building a system.

Measured on the 4-core cloud machine used for the port (no GPU there), one
objective evaluation (densities, functionals, Poisson) with
`benchmarks/run_benchmarks.sh`:

| case | grid points | 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|
| 1D brush (5 segments) | 201 | 7.7 ms | 8.6 ms | 8.4 ms |
| 3D salt slit [2, 2, 10] | 44,541 | 719 ms | 653 ms | 725 ms |
| 3D salt slit [4, 4, 10] | 169,781 | 3.56 s | 3.25 s | 3.05 s |

About half the time is FFTs and most of the rest is single-threaded NumPy
arithmetic, so threads give at most about 15% (a long iDFT run was using one
core during these timings). Grid sizes matter more: the mirrored grid of
dims 10.0 / bin width 0.1 has 202 points, which contains the prime 101, and
dims 9.9 (200 points) makes the same 3D objective about 25% faster. Julia's
FFTW has the same sensitivity. The CuPy path is wired through every grid
array and FFT but has not been run, because no GPU was available;
`examples/gpu_backend.py` and `benchmarks/run_benchmarks.sh` run it where
CuPy is installed.

## Phase equilibria

`softdft/phase_equilibria/` follows the Julia files one module each (see its
`__init__.py`). The solver, residual, continuation and CSV output are the
Julia ones, weaknesses included (marked `# JULIA:`). Python-only additions:
`PhaseEquilibriaWork.residual_norm`, a `converged` entry in each
`continue_binodal` history point, an optional `save_file` for
`phase_equilibria(coexistence)`, a dict input, and `set_verbose(False)` to
silence the progress printing. The CSV numbers are printed the way Julia
prints them (`1.0e-5`), so files compare line by line. The tests check the
port against the Julia output files binodal_9.csv and binodal_10.csv.

## Continuation

`softdft/continuation.py` ports `NonlinearSolvers/continuation/new_continuation.jl`
function by function (`!` dropped from names; `setter!` is `setter`; the
`λ0`/`λ1` keys are `lambda0`/`lambda1`; records are `ContinuationRecord`
with `lambda_`). Same algorithm, defaults, printed diagnostics, step
directories (`step_%04d_lambda_%+.8f`) and `continuation_summary.csv`
(numbers printed as Julia prints them). The state vector `X` has the same
element order as Julia's, because the reversed array layout flattened
row-major matches Julia's column-major order. `update_dft_state!` in that
file is identical to `idft.core.update_dft_state`, which is reused. The
legacy `pac_continuation` (objective_pac*.jl) is commented out of Julia's
includes and is not ported; validation/README.md still refers to it.

Kept as in Julia: the PAC corrector is the fixed-point form (lambda updated
from the arclength condition inside Anderson mixing, the system rebuilt at
every iteration). It is very stiff when the fields move much more than
lambda; on `tests/data/salt_1d.yaml` (charged walls) it cycles with the
input's mixing, so the PAC test uses `tests/data/salt_1d_hardwalls.yaml`.

**Python additions** (not in Julia): `make_ph_parameter` (pSpecies of the
proton species; also drops a stale explicit pSpecies of its neutralisation
partner, which the setup re-derives), `ph_titration` (natural-parameter
continuation over given pH values, warm-started from the previous fields,
writing `summary_brush_alpha.csv` with `step,pH,brush_height,alpha` in
`%.12g`, the file `validation/scripts/compare_titration.py --run` reads),
`charged_state_fraction`, `TitrationResult`, and a `verbose=` switch.
`ph_titration(drop_coul=True)` removes `coul` from the model list with a
warning; by default an input with `coul` fails as in Julia (no `coul`
model is registered; Coulomb always enters through the Poisson solve).
Unconverged points get a `RuntimeWarning` (and `nan` rows in the titration
summary with `mark_unconverged=True`, the default).
