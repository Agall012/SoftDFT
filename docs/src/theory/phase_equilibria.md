# Phase equilibria

`src/phase_equilibria/` finds two coexisting bulk phases ``\alpha`` and ``\beta`` (for example a complex coacervate and its supernatant), traces the binodal to its critical point, and tests the local stability and thermodynamic consistency of the bulk model that it uses. Each phase is a full iLST bulk state ([Bulk thermodynamics (iLST)](ilst.md)), so chain connectivity, electrostatic correlations and charge regulation enter exactly as they do in iLST.

## The coexistence problem

The unknowns are the logarithms of the densities of the species that are explicit in each phase, plus shared unknowns: the Galvani (Donnan) potential ``\psi_G`` of phase ``\alpha`` relative to phase ``\beta``, and optionally a midpoint density ``\rho_{mid}`` or a lever fraction ``w``. The equations are built from the input:

| Equation | Residual | Scale |
|---|---|---|
| `MuEqual(s)` | ``\beta\mu^\alpha_s - \beta\mu^\beta_s`` | 1 |
| `MuFixedAlpha(s)`, `MuFixedBeta(s)` (from `pSpecies`) | ``\beta\mu_s - \beta\mu_s^{target}`` | 1 |
| `PressureEqual` | ``\beta P^\alpha - \beta P^\beta`` | mean number density |
| `ChargeNeutralityAlpha`, `ChargeNeutralityBeta` | ``\sum_j Z_j \rho_j`` | ``\sum_j \lvert Z_j\rvert\rho_j`` of that phase |
| `MidpointDensity`, `MidpointRatio`, `LeverRule`, `EqualOverallTotals` | mass-balance forms | the densities involved |
| `LogSeparation(s)` | ``\ln\rho^\alpha_s - \ln\rho^\beta_s - \Delta`` | 1 |
| `FixedDensityAlpha`, `FixedDensityBeta` | imposed directly | — |

The chemical potential of a charged species in phase ``\alpha`` includes ``Z\,\beta e\psi_G``, so `MuEqual` is the equality of electrochemical potentials, and a `pSpecies` such as pH fixes the electrochemical potential of H⁺ in both phases. Each residual is divided by its scale, so that a chemical potential (in ``k_BT``), a pressure and a charge imbalance are compared on the same footing.

## Newton solver

`solve_phase_equilibria!(peq)` (`evaluation/solver_peq.jl`) does, at every iteration:

1. a forward-difference Jacobian of the scaled residual, with the bulk warm start (``\mu^{ex}``, ``\ln g``, ``\lambda``, ``\Xi``) reset before every column, so that every column is differentiated about the same state;
2. a Newton step, or a Levenberg–Marquardt step when the Jacobian is singular or the Newton step is not productive;
3. a cap on the step (`max_step`, default 10, in any log density; `max_step_psi`, default 2, in ``\psi_G``);
4. a backtracking line search on ``\tfrac12\lvert F\rvert^2``, with the residual scales frozen during the iteration; a trial point whose bulk state cannot be solved is rejected, not fatal.

If Newton stalls (25 iterations at most), the solver switches to a residual homotopy from the initial guess ``x_0``: it solves ``F(x) = (1-t)\,F(x_0)`` while ``t`` goes from 0 to 1 in adaptive steps, each corrected by Newton from the previous one. This follows the Newton flow to the root without needing ``\lvert F\rvert`` to fall monotonically, which is what an initial guess with a trace density of ``10^{-20}`` in one phase requires.

A solve that does not reach `tol` throws `PhaseEquilibriaConvergenceError` (pass `throw_on_failure = false` to get the state back instead). A converged solution with ``\max_s\lvert\ln\rho^\alpha_s-\ln\rho^\beta_s\rvert<`` `trivial_tol` (default ``10^{-4}``) is the trivial solution ``\alpha=\beta`` and is flagged in `peq.work.trivial`.

## Finding a two-phase solution

`find_coexistence!(peq)` (`evaluation/find_coexistence.jl`) tries, in order:

1. Newton from the `phase_bias` initial guess;
2. if that fails or gives the trivial solution, a free-energy descent (`descent_flash!`) from the feed (the mean of the two initial phases) when the feed is unstable: particles are moved between the phases against their chemical-potential differences, volume against the pressure difference, and `pSpecies` toward their target, and a step is accepted only if the total (semi-grand) free energy decreases. Inside the spinodal the trivial solution is a saddle point of the free energy, so the descent moves away from it, whereas Newton is attracted to it. Newton then finishes from the split;
3. otherwise a separation homotopy: the fixed density (the control) is released and ``\ln\rho^\alpha_s-\ln\rho^\beta_s=\Delta`` is imposed for the order-parameter species, with the initial phases split along the softest mode of the feed;
4. the control density is then walked back to its input value in steps of ``\ln\rho``.

If no stage succeeds the error says which stage failed. Conditions beyond the critical point have no two-phase solution, and the error says so.

## Tracing a binodal

`trace_binodal!(peq)` (`evaluation/draw_phase_diagram.jl`) needs exactly one fixed-density equation, the control (for example the salt in the supernatant). It runs in two stages:

1. **Control stage.** The control density is stepped with an adaptive step: it grows after easy solves (three Newton iterations or fewer), shrinks after hard ones (eight or more), and is halved from the last accepted state after a failure. A step is rejected when the solve does not converge, gives the trivial solution, swaps the phases or drops the separation below `max_drop` (0.3) times the previous value.
2. **Separation stage.** Near a critical point ``d\rho/dc`` diverges, the trivial branch comes arbitrarily close, and the control can turn back (in the coacervate example the supernatant salt has a maximum just before the critical point). Once the separation falls below `separation_switch` (1.0), the fixed density is released and the order parameter ``\Delta=\ln\rho^\alpha_s-\ln\rho^\beta_s`` of the species that differs most between the phases is fixed instead. ``\Delta`` is reduced geometrically to `separation_min` (0.01). A nonzero ``\Delta`` excludes the trivial solution, and the solution is a smooth function of ``\Delta`` through the turning point.

The critical point is extrapolated from the separation stage with the mean-field expansion. The control is a density in one phase, so it is odd and even in ``\Delta``,
```math
c(\Delta) = c_c + a\,\Delta + b\,\Delta^2 ,
```
while the mean density of each species is even, ``\tfrac12(\rho^\alpha_s+\rho^\beta_s) = \rho_{s,c} + b_s\,\Delta^2``. The fit uses the five points with the smallest ``\lvert\Delta\rvert``. At the critical point the control equals the mean density of the control species, which is a check on the fit.

The binodal goes to a CSV file with the columns of the earlier version (`step, control, ds, niters`, species and bead densities of both phases, norms of their differences, `P_alpha, P_beta, PsiG`) plus `separation` and `mode` (`control` or `separation`). The critical-point estimate goes to `<name>_critical.csv`.

## Local stability and spinodals

`stability_analysis(phase)` (`evaluation/stability.jl`) tests a homogeneous phase. From central differences of the iLST chemical potentials, ``G_{ij}=\partial\beta\mu_i/\partial\ln\rho_j``, the Hessian of the free energy density is ``H_{ij}=G_{ij}/\rho_j``. It is used in the scaled, symmetrized form
```math
B = S H S,\qquad S=\mathrm{diag}(\sqrt{\rho}),
```
whose eigenvalues are 1 for an ideal mixture and do not depend on the unit of density. Species with an imposed chemical potential (`pSpecies`) are in a semi-grand ensemble, so they are removed by the Schur complement ``B_{ff}-B_{fp}B_{pp}^{-1}B_{pf}``, and the remaining matrix is restricted to electroneutral directions (the null space of the scaled charge gradient). The smallest eigenvalue `lambda_min` is positive for a locally stable phase and crosses zero on the spinodal; the eigenvector is the softest mode. Charge regulation is included because the species chemical potentials come from the chain partition function with its internal states equilibrated.

- `check_coexistence_stability(peq)`: both coexisting phases should have `lambda_min > 0`.
- `spinodal_along(phase, rho_a, rho_b)`: the spinodal on the straight path between two electroneutral compositions, by scan and bisection.

## Thermodynamic consistency

Coexistence needs a pressure and chemical potentials that come from one free energy. `check_gibbs_duhem(phase)` (`evaluation/consistency.jl`) compares ``d\beta P`` with ``\sum_i\rho_i\,d\beta\mu_i`` for a small change of each species density, keeping `pSpecies` at their target. For the inputs in the repository:

| Input | Model | Largest relative error |
|---|---|---|
| `new_phase.yaml` (polyampholyte, no salt) with `TPT1msa` | ideal + TPT1mfmt + TPT1msa | ``2\times10^{-8}`` |
| `phase_input.yaml` without its reactions | ideal + TPT1mfmt + TPT1msa | ``5\times10^{-9}`` |
| `phase_input.yaml` (pH 5.5, charge regulation) | ideal + TPT1mfmt + TPT1msa | ``2.7\times10^{-2}`` |
| `new_phase.yaml` as written | ideal + TPT1mfmt + bimsa | 1.0 |

With `bimsa` the pressure is not consistent with the chemical potentials (``d\beta P/d\ln\rho=0.12`` while ``\sum\rho\,d\beta\mu=-0.0007`` for the polyampholyte), so no coexistence computed with it can be trusted; this is why `new_phase.yaml` never gave a two-phase solution. With `TPT1msa` the same system phase separates and traces to a critical point. With charge regulation the pressure is consistent to about 2–3 %, which shifts coexistence points by a similar relative amount; the term responsible has not been identified yet (see [Reconstruction notes](../notes.md)).

## Coexistence as a function of pH

`trace_pSpecies!(dataset, "Y", values)` (`evaluation/trace_pspecies.jl`) follows coexistence along a sequence of `pSpecies` values (for example pH) at fixed other inputs. The `pSpecies` enters the charge-state free energies through the reaction setup (`assign_delta_muH!`), so the problem is rebuilt from the input at each value and started from the previous solution, with step halving when a value is not reached.

## Usage

```julia
using YAML
include("SoftDFT/src/SoftDFT.jl"); using .SoftDFT
const S = SoftDFT

peq = S.setup_phase_equilibria(YAML.load_file("phase_input.yaml"))
S.find_coexistence!(peq)                     # two-phase solution at the input conditions
S.check_coexistence_stability(peq)           # both phases should be locally stable
res = S.trace_binodal!(peq; filename = "binodal.csv")
res.critical                                  # critical-point estimate

S.check_gibbs_duhem(peq.alpha)               # is the bulk model consistent?
S.trace_pSpecies!(YAML.load_file("phase_input.yaml"), "Y", 5.5:-0.25:4.75)
```

`phase_equilibria(input_file[, save_file])` does `find_coexistence!` and `trace_binodal!` in one call, with settings from the input:

```yaml
phase_equilibria:
  type: two_phase
  shared_unknowns: [PsiG]
  pressure_equal: true
  charge_neutrality_alpha: true
  charge_neutrality_beta: true
  numerics:
    max_iter: 100        # Newton iterations
    tol: 1e-8            # max-norm of the scaled residual
    max_step: 10         # largest change of a log density per Newton step
    max_step_psi: 2      # largest change of the Galvani potential per step
    homotopy: true       # residual homotopy when Newton stalls
    verbose: 0           # 1 summary, 2 every iteration, 3 every line-search trial
  continuation:
    ds: 0.001            # first step of the control density (sign = direction)
    nsteps: 200
    mode: auto           # auto, control or separation
    separation_switch: 1.0
    separation_min: 0.01
```

## Examples

For `phase_input.yaml` (25-mer polyanion and polycation, salt fixed at 0.01 ``l_{sc}^{-3}`` in the supernatant, pH 5.5):

| | Before | After |
|---|---|---|
| First coexistence point | 139 damped iterations | 8 Newton iterations |
| Newton iterations per binodal step | 19 to 114 | 2 to 5 |
| End of the trace | stopped at supernatant salt 0.0304, separation 0.35, no critical point | critical point at supernatant salt ``\approx 0.03030\,l_{sc}^{-3}``, ``\rho_c\approx 5.9\times10^{-4}`` chains per ``l_{sc}^3`` |

At the extrapolated critical composition `lambda_min` is about ``10^{-4}`` (against eigenvalues of order 1 elsewhere), and the midpoint of the first tie line has `lambda_min` = −0.78, as it should.

For the salt-free polyampholyte with `TPT1msa`, the old code returned the trivial solution as converged; the new solver finds the coexistence directly (separation 16 in ``\ln\rho``) and traces it to a critical salt density of about 0.0217 ``l_{sc}^{-3}``, where `lambda_min` is ``-2\times10^{-7}``.

## Tests

`SoftDFT/test/phase_equilibria/runtests.jl` covers the cases above (convergence counts, stability of the coexisting phases, the turning point, the critical point on the spinodal, no coexistence beyond the critical salt, the Gibbs–Duhem check, the pH sweep, and that an unconverged solve throws). The workflow `.github/workflows/PhaseEquilibriaTests.yml` runs it on every pull request that touches `SoftDFT/`.

## Code

| File | Contents |
|---|---|
| `phase_equilibria.jl` | `phase_equilibria(...)`, `continuation_settings` |
| `structures/PhaseEquations.jl`, `PhaseProblem.jl`, `PhaseWork.jl` | Equations (including `LogSeparation`), problem and work storage (`converged`, `trivial`, `residual_norm`, `scales`) |
| `setup/setup_peq.jl` | Builds the problem from the input |
| `evaluation/eval_phase_equilibria.jl` | Residuals and scales, `phase_separation`, `order_parameter_species` |
| `evaluation/solver_peq.jl` | Newton / Levenberg–Marquardt with line search, residual homotopy, snapshots |
| `evaluation/find_coexistence.jl` | `find_coexistence!`, `descent_flash!`, `split_along_instability!` |
| `evaluation/draw_phase_diagram.jl` | `trace_binodal!`, `continue_binodal!`, `estimate_critical_point` |
| `evaluation/stability.jl` | `stability_analysis`, `check_coexistence_stability`, `spinodal_along` |
| `evaluation/consistency.jl` | `check_gibbs_duhem` |
| `evaluation/trace_pspecies.jl` | `trace_pSpecies!` |
