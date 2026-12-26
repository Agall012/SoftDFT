# Bulk thermodynamics: Ising liquid-state theory (iLST)

An inhomogeneous calculation is a grand-canonical one: it needs the chemical potential of every species in the reservoir that the interface is in contact with. iLST supplies them. It is the same theory as iDFT, applied to a homogeneous fluid, where every convolution collapses to a scalar.

## The bulk problem

In the bulk, ``V^{ext}=0`` and all densities are uniform. Inserting the Euler–Lagrange equation into the normalization of the configurational density,

```math
\frac{1}{V}\int d\mathbf{X}\;\rho_u(\mathbf{X})=\rho^b_u,
```

gives the chemical potential of the neutral chain in terms of a single-chain partition function,

```math
\beta\mu_u=\ln\rho^b_u-\ln Q_u,\qquad
Q_u=\int d\mathbf{X}\;\delta(\mathbf{r}_1)\exp\!\Big\{-\beta\big[V^B_u(\mathbf{R})+\mu^\infty_u(\mathbf{X})+\mu^H_u(\mathbf{S})+\mu^{ex}_u(\mathbf{X})\big]\Big\},
```

where ``\delta(\mathbf{r}_1)`` fixes the first segment at the origin, an arbitrary choice in a homogeneous fluid. Conformation and states cannot be separated, because the excess chemical potential depends on both.

## The semi-grand partition function

Under TPT1 the conformational integral can be done for each state pattern, which leaves a sum over the ``\prod_i n_{s,i}`` state patterns ``\mathbf{S}`` of the chain. This is the semi-grand partition function of the 2021 SI (Eq. S57):

```math
\Xi_u=\sum_{\mathbf{S}'}\exp\!\Big[\ln y_u(\mathbf{S}')-\beta\mu^\infty_u(\mathbf{S}')-\beta\mu^H_u(\mathbf{S}')-\beta\sum_{i=1}^{M}\mu^{ex,b}_{u,i}(s'_i)\Big],
```

where ``\ln y_u(\mathbf{S})=\sum_{\text{bonds}}\ln y^c(s_i,s_j)`` and ``\mu^\infty_u(\mathbf{S})=\sum_{\text{bonds}}\mu^\infty(s_i,s_j)``. The bulk density of chains in pattern ``\mathbf{S}`` is

```math
\rho^b_u(\mathbf{S})=\frac{\rho^b_u}{\Xi_u}\exp\!\Big[\ln y_u(\mathbf{S})-\beta\mu^\infty_u(\mathbf{S})-\beta\mu^H_u(\mathbf{S})-\beta\sum_i\mu^{ex,b}_{u,i}(s_i)\Big],\qquad
\rho^b_u=\sum_{\mathbf{S}'}\rho^b_u(\mathbf{S}').
```

Chemical equilibrium between patterns is built in: the chemical potential of the fully neutral chain equals that of any pattern corrected by its intrinsic and intramolecular terms (Eq. S58),

```math
\beta\mu_u(\mathbf{S}=\mathbf{0})=\beta\mu_u(\mathbf{S}')+\beta\mu^\infty_u(\mathbf{S}')+\beta\mu^H_u(\mathbf{S}'),
```

and from Wertheim's TPT1 equation of state applied to weak polyelectrolytes (Eqs. S56, S60),

```math
\beta\mu_u(\mathbf{S})=\ln\rho^b_u(\mathbf{S})-\ln y_u(\mathbf{S})+\sum_{i=1}^M\beta\mu^{ex,b}_{u,i}(s_i)=\ln\rho^b_u-\ln\Xi_u-\beta\mu^\infty_u(\mathbf{S})-\beta\mu^H_u(\mathbf{S}).
```

Enumerating all patterns is exponential in ``M``, but for a loop-free chain ``\Xi_u`` factorizes over bonds and is computed exactly by the same child and parent recursions as in iDFT, with scalars in place of fields. This is how SoftDFT evaluates it.

## Self-consistency and constraints

The state probabilities determine the excess chemical potentials through the liquid-state theory, and the excess chemical potentials feed back into the weights of the states, so the bulk is itself a fixed-point problem. iLST solves it for the vector of species densities under these constraints:

- species with `pSpecies` (for example the proton, through pH) have a fixed chemical potential;
- species with `density` or `concentration` have a fixed density;
- species in remaining reactions satisfy chemical equilibrium;
- the bulk is electroneutral, enforced by adjusting the species marked `adjustable` (`balance_charge!`).

The result is a full bulk equation of state: densities, excess chemical potentials (per bead `mu_ex`, per segment and state `mu_ex_seg`), bond contact values `lng`, state-resolved segment and pair densities, pressure, the Galvani potential `Psi` and the species chemical potentials `mu_species` that iDFT takes as input. In particle simulations the same chemical potentials require Widom insertion, thermodynamic integration or similar free-energy methods.

## Code

| Step | Where |
|---|---|
| Entry point | `iLST/iLST.jl`: `iLST(input_file)`, `iLST(dataset)`, `iLST(::IsingLST)` |
| Setup | `iLST/setup/setup_iLST.jl`, `initialize_densities.jl`, `initialize_fe_model.jl` |
| Residuals and solver | `iLST/evaluation/objective/residual_iLST.jl`, `solver_iLST.jl` (`AndersonResidual`, defaults `damping=0.1`, `mixing_max=0.1`, `tole=1e-10`) |
| Chemical potentials | `iLST/evaluation/analysis/bulk_chemical_potential.jl`: sums `chemical_potential!` over the models, builds ``\lambda``, then `bulk.mu_species[u] -= log(bulk.Xi[u])` |
| Partition function | `iLST/species_model/freely_jointed/partition_function.jl`, `child_propagators.jl`, `parent_propagators.jl` |
| Pressure, free energy | `iLST/evaluation/analysis/eval_pressure.jl`, `excess_free_energy.jl` |
| Electroneutrality | `iLST/evaluation/objective/functions/balance_charge.jl` |
| Two-phase coexistence (built on iLST) | `phase_equilibria/` |

In the bulk the one-body potential is ``\beta\lambda_i=\beta\mu^{ex}_i+Z_i\,\beta e\psi_G+\beta\Delta\mu^H_i``, with ``\psi_G`` the Galvani potential of the `coul` model.

## Phase equilibria

`phase_equilibria(input_file)` builds two iLST phases ``\alpha`` and ``\beta`` and solves equal chemical potentials of every exchanged species, equal pressure and electroneutrality of each phase (with a shared Galvani potential), with optional lever-rule and fixed-density constraints, by Newton iteration with a finite-difference Jacobian (`phase_equilibria/evaluation/solve_phase_equalibria.jl`). `continue_binodal!` then traces the binodal by stepping a control density and writes it to CSV, which is how the `binodal_*.csv` files of polyelectrolyte complex coacervation in the repository were produced.
