# Theory overview and notation

Ising density functional theory treats a chain molecule as a set of segments that each carry **two kinds of variables**: a position, as in any polymer DFT, and a discrete internal state, like a spin in the Ising model. For a weak polyacid the state is the charge of each acidic group, ``s_i\in\{0,-1\}``. The theory is a variational, grand-canonical description in which chain conformation and the pattern of segment states are found together and self-consistently, under the same free-energy functional that describes excluded volume, electrostatics and chain connectivity.

The Theory pages follow the order of the calculation:

1. [Molecular model](model.md): what a segment, a chain, an ion and a state are.
2. [Grand potential and Euler–Lagrange equations](grand_potential.md): the exact formal framework.
3. [Ising charge states](ising_states.md): how reactions and pH become state free energies ``\mu^H``.
4. [Excess free energy of the monomeric system](excess.md): hard spheres (MFMT), Poisson electrostatics, MSA correlations, square wells.
5. [Chain connectivity](tpt.md): Wertheim's TPT1 and the state-dependent cavity correlation function.
6. [Propagators and segment densities](propagators.md): the recursions that turn the theory into numbers, for any loop-free architecture.
7. [Bulk thermodynamics (iLST)](ilst.md): the reservoir that fixes every chemical potential.
8. [Observables](observables.md): degree of ionization, pair probabilities, brush height.
9. [iDFT, PDFT and PMFT compared](comparison.md): what each approximation keeps and drops.
10. [Single-chain simulation and SC-iDFT](scidft.md): sampling chains in the iDFT field to recover long-range intrachain correlations.
11. [Numerical methods](numerics.md): FFT convolutions, spectral Poisson solver, Picard and Anderson iteration, continuation.

## Notation

| Symbol | Meaning |
|---|---|
| ``u`` | Polymer species (``k`` in the 2021 letter) |
| ``i, j`` | Segment indices; ``j\in C_i`` is a child of ``i`` in the chain topology, ``P_i`` the parent |
| ``\alpha`` | Monomeric (small-ion) species |
| ``s_i`` | Internal state of segment ``i``; for an acid ``s_i\in\{0,-1\}``, for a base ``\{0,+1\}`` |
| ``\mathbf{x}_i=(\mathbf{r}_i,s_i)`` | Position and state of segment ``i`` |
| ``\mathbf{R}=(\mathbf{r}_1,\dots,\mathbf{r}_M)`` | Conformation of a chain of ``M`` segments |
| ``\mathbf{S}=(s_1,\dots,s_M)`` | State vector of a chain |
| ``\mathbf{X}=(\mathbf{R},\mathbf{S})`` | Full configuration of a chain |
| ``\rho_u(\mathbf{X})`` | Configurational density of species ``u`` |
| ``\rho_{u,i}(\mathbf{r},s_i)`` | State-resolved density of segment ``i`` |
| ``\rho_{u,i\vert j}(\mathbf{r},s_i,s_j)`` | Pair-conditioned density of segment ``i`` at ``\mathbf{r}`` in state ``s_i`` with bonded neighbour ``j`` in state ``s_j`` |
| ``\rho_\alpha(\mathbf{r})`` | Density of small ion ``\alpha`` |
| ``\sigma_i(s_i)``, ``Z_i(s_i)`` | Hard-sphere diameter and valence of a segment in a given state |
| ``\sigma_{ij}=(\sigma_i+\sigma_j)/2`` | Contact (bond) distance |
| ``\beta=1/k_BT`` | Inverse thermal energy |
| ``l_B=\beta e^2/(4\pi\varepsilon_0\varepsilon_r)`` | Bjerrum length (0.714 nm in water at 298 K) |
| ``V^B_u(\mathbf{R})`` | Bond potential |
| ``V^{ext}`` | External potential |
| ``\mu_u,\ \mu_\alpha`` | Chemical potentials (of the fully neutral polymer, and of ions) |
| ``\mu^H_u(\mathbf{S})=\sum_i\Delta\mu^H_i(s_i)`` | Intrinsic free energy of the chain's state pattern |
| ``\lambda_{u,i}(\mathbf{r},s_i)`` | One-body potential of segment ``i`` in state ``s_i`` |
| ``\psi(\mathbf{r})`` | Mean electrostatic potential |
| ``y,\ g`` | Cavity and radial distribution functions |
| ``n_\alpha`` | Fundamental-measure weighted densities (``\alpha=0,1,2,3,V1,V2``) |

In the code, lengths are in units of ``l_{sc}`` (0.5 nm by default), energies in ``k_BT``, and ``\beta`` is absorbed: arrays such as `mu_ex_K`, `lambda_K` and `Psi` hold ``\beta\mu^{ex}``, ``\beta\lambda`` and ``\beta e\psi``.
