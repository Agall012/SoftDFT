# Grand potential and Euler–Lagrange equations

## The grand potential functional

The equilibrium structure and thermodynamics of the system follow from a grand potential written as a functional of the **configurational density** of each polymer species, ``\rho_u(\mathbf{X})``, and the density of each small ion, ``\rho_\alpha(\mathbf{r})``:

```math
\begin{aligned}
\beta\Omega\left[\{\rho_u(\mathbf{X})\},\{\rho_\alpha(\mathbf{r})\}\right]
={}&\sum_u\int d\mathbf{X}\;\rho_u(\mathbf{X})\Big[\ln\rho_u(\mathbf{X})-1+\beta V^{B}_u(\mathbf{R})+\beta\mu^{\infty}_u(\mathbf{X})+\beta\mu^{H}_u(\mathbf{S})+\beta V^{ext}_u(\mathbf{X})-\beta\mu_u\Big]\\
&+\sum_\alpha\int d\mathbf{r}\;\rho_\alpha(\mathbf{r})\Big[\ln\rho_\alpha(\mathbf{r})-1+\beta V^{ext}_\alpha(\mathbf{r})-\beta\mu_\alpha\Big]
+\beta F^{ex}\!\left[\{\rho_{u,i}(\mathbf{r},s_i)\},\{\rho_\alpha(\mathbf{r})\}\right].
\end{aligned}
```

The first line is the ideal free energy of a solution of ionizable chains: the entropy of sampling chain microstates, the bond potential, and two terms that a conventional polymer DFT does not have.

- ``\mu^\infty_u(\mathbf{X})`` is the **intramolecular electrostatic energy** of the chain in configuration ``\mathbf{X}`` at infinite dilution, the binding energy between its charged segments. In iDFT it is kept between bonded neighbours, Eq. (S39); in SC-iDFT it is part of the non-bonded intrachain energy ``V^{nb}_u(\mathbf{X})`` and is kept for all pairs.
- ``\mu^H_u(\mathbf{S})=\sum_i\Delta\mu^H_i(s_i)`` is the **intrinsic free energy of the state pattern**, set by pH and the equilibrium constants of the ionization reactions (see [Ising charge states](ising_states.md)). It plays the role of the field acting on the spins of an Ising chain.

``\mu_u`` is the chemical potential of polymer ``u`` **in its fully neutral state**, and ``\mu_\alpha`` that of ion ``\alpha``. Both come from the bulk reservoir solved by [iLST](ilst.md). The excess Helmholtz energy ``F^{ex}`` holds every non-ideal contribution: excluded volume, electrostatics, short-range attraction and chain connectivity. It depends on the polymer only through the state-resolved segment densities.

!!! note "Reconstructed equation"
    The grand potential of the 2021 letter (its Eq. 1) was lost in the text conversion. The form above is assembled from the SC-iDFT supporting information (Eq. S1), the topical review (Eq. 3) and the bulk relations (S38, S56–S60) of the iDFT supporting information, which all share this structure. Please check it against the published letter.

### Why a grand-canonical treatment of states

Read canonically, every chain with a fixed state pattern ``\mathbf{S}`` would be a separate species with its own chemical potential. Read grand-canonically, the states are fluctuating degrees of freedom of one species. All patterns of the same backbone are weighted by their intrinsic free energies, and one chemical potential controls the number of chains:

```math
\mu_u(\mathbf{S})=\mu_u+\mu^H_u(\mathbf{S}).
```

This is what lets protonation equilibria and conformational fluctuations be treated on equal footing, and lets any change in the local environment feed back into the distribution of states.

## Euler–Lagrange equations

Minimizing ``\Omega`` with respect to ``\rho_u(\mathbf{X})`` and ``\rho_\alpha(\mathbf{r})`` gives

```math
\rho_u(\mathbf{X})=\exp\Big\{\beta\mu_u-\beta V^B_u(\mathbf{R})-\beta\mu^\infty_u(\mathbf{X})-\beta\mu^H_u(\mathbf{S})-\beta V^{ext}_u(\mathbf{X})-\beta\mu^{ex}_u(\mathbf{X})\Big\},
```

```math
\rho_\alpha(\mathbf{r})=\exp\Big\{\beta\mu_\alpha-\beta V^{ext}_\alpha(\mathbf{r})-\beta\mu^{ex}_\alpha(\mathbf{r})\Big\},
```

with the local excess chemical potentials

```math
\mu^{ex}_u(\mathbf{X})=\frac{\delta F^{ex}}{\delta\rho_u(\mathbf{X})},\qquad
\mu^{ex}_\alpha(\mathbf{r})=\frac{\delta F^{ex}}{\delta\rho_\alpha(\mathbf{r})}.
```

Taking the logarithm, ``k_BT\ln\rho_u(\mathbf{X})`` balances the entropic drive to explore microstates against the chemical potential, the intrinsic chemistry of each state, chain connectivity, the external field and every inter- and intramolecular correlation. Because ``\mu^{ex}`` depends on the densities, the equations are solved self-consistently.

These equations are **formally exact** within the coarse-grained model, in the bulk and at interfaces. Everything that follows (an approximate ``F^{ex}``, a nearest-neighbour closure of the intrachain correlations, the propagators, or single-chain sampling) is a way of evaluating them.

## From chains to segments

``F^{ex}`` is written in the thermodynamic perturbation theory (TPT) form, a monomeric part plus a chain-connectivity part:

```math
F^{ex}\approx F^{ex}_m\!\left[\{\rho_{u,i}(\mathbf{r},s_i)\},\{\rho_\alpha(\mathbf{r})\}\right]-k_BT\sum_u\int d\mathbf{X}\;\rho_u(\mathbf{X})\ln y_u(\mathbf{X}),
```

where ``y_u(\mathbf{X})`` is the multibody cavity correlation function of the chain. The excess chemical potential then splits into a sum of one-body terms and the intrachain correlation,

```math
\beta\mu^{ex}_u(\mathbf{X})=\sum_i\beta\mu^{ex}_{m,i}(\mathbf{r}_i,s_i)-\ln y_u(\mathbf{X})+\sum_i\beta\mu^{ch}_{u,i}(\mathbf{r}_i,s_i),
```

where the last term is how the presence of segment ``i`` changes the cavity correlations of **other** chains (Eq. S46). The monomeric part is described in [Excess free energy](excess.md) and the connectivity part in [Chain connectivity](tpt.md).

## Code

| Equation | Where |
|---|---|
| Euler–Lagrange equations, one-body potential | `iDFT/evaluation/objective/functions/eval_spatial_density.jl`, `get_onebody_potential!` |
| Self-consistent loop | `iDFT/evaluation/objective/objective_dft.jl`, `solver_dft.jl` |
| Grand potential of the solution | `iDFT/evaluation/analysis/grand_potential.jl` |
| Reservoir chemical potentials | `iLST/evaluation/analysis/bulk_chemical_potential.jl` |
