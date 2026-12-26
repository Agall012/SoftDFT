# Excess free energy of the monomeric system

The monomeric part ``F^{ex}_m`` treats every segment in every state as if it were a free sphere. It is a sum of independent contributions, each a separate functional in SoftDFT:

```math
F^{ex}_m=F^{hs}+F^{C}+F^{el}+F^{sw}\;\Big(+F^{cp}\Big).
```

Every functional is evaluated from **weighted densities**, convolutions of the bead densities with kernels that set the length scale of the interaction. In SoftDFT all convolutions are done in Fourier space (see [Numerical methods](numerics.md)).

## Hard spheres: modified fundamental measure theory

The excluded-volume contribution follows the modified fundamental measure theory (MFMT) of Yu and Wu:

```math
F^{hs}=k_BT\int d\mathbf{r}\;\Phi^{hs}\!\left[n_\alpha(\mathbf{r})\right],\qquad
n_\alpha(\mathbf{r})=\sum_i\int d\mathbf{r}'\,\rho_i(\mathbf{r}')\,\omega^{(\alpha)}_i(\mathbf{r}-\mathbf{r}'),
```

with the weight functions of a sphere of radius ``R_i=\sigma_i/2``:

```math
\omega^{(3)}_i(\mathbf{r})=\theta\!\left(R_i-r\right),\qquad
\omega^{(2)}_i(\mathbf{r})=\delta\!\left(R_i-r\right),\qquad
\boldsymbol{\omega}^{(V2)}_i(\mathbf{r})=\frac{\mathbf{r}}{r}\,\delta\!\left(R_i-r\right),
```

```math
\omega^{(1)}_i=\frac{\omega^{(2)}_i}{2\pi\sigma_i},\qquad
\omega^{(0)}_i=\frac{\omega^{(2)}_i}{\pi\sigma_i^2},\qquad
\boldsymbol{\omega}^{(V1)}_i=\frac{\boldsymbol{\omega}^{(V2)}_i}{2\pi\sigma_i}.
```

``\omega^{(3)}`` measures volume, ``\omega^{(2)}`` surface area and ``\boldsymbol{\omega}^{(V2)}`` the variation across the surface. The reduced free-energy density is

```math
\Phi^{hs}=-n_0\ln(1-n_3)+\frac{n_1n_2-\mathbf{n}_{V1}\cdot\mathbf{n}_{V2}}{1-n_3}
+\frac{\left(n_2^3-3n_2\,\mathbf{n}_{V2}\cdot\mathbf{n}_{V2}\right)\left[n_3+(1-n_3)^2\ln(1-n_3)\right]}{36\pi\,n_3^2(1-n_3)^2}.
```

The vector densities vanish in the bulk, where ``\Phi^{hs}`` reduces to the Boublík–Mansoori–Carnahan–Starling–Leland (BMCSL) equation of state. The excess chemical potential is

```math
\beta\mu^{hs}_i(\mathbf{r})=\sum_\alpha\int d\mathbf{r}'\,\frac{\partial\Phi^{hs}}{\partial n_\alpha(\mathbf{r}')}\,\omega^{(\alpha)}_i(\mathbf{r}'-\mathbf{r}).
```

**Code.** `iLST/free_energy/excluded_volume/mfmt.jl` (`free_energy_mfmt`, `compute_mfmt_deriv!`) holds ``\Phi^{hs}`` and its derivatives; `iDFT/functionals/excluded_volume/mfmt.jl` (`mfmtFunctional`) and `TPT1mfmt.jl` build the Fourier weights (`delta_func_fft!` for ``\omega^{(2)}``, `step_func_fft!` for ``\omega^{(3)}``, `vectored_delta_func_fft!` for ``\boldsymbol{\omega}^{(V2)}``), form the weighted densities, evaluate ``\partial\Phi/\partial n_\alpha`` pointwise and convolve back. For numerical safety ``n_3`` is capped at 0.95 by rescaling all weighted densities at that point.

## Mean electrostatic potential: Poisson equation

The long-range Coulomb interaction between all charges (segments, ions and fixed surface charges) is treated at the mean-field level:

```math
F^{C}=\frac12\int d\mathbf{r}\;\psi(\mathbf{r})\,q(\mathbf{r}),\qquad
q(\mathbf{r})=\sum_i Z_i e\,\rho_i(\mathbf{r})+f(\mathbf{r}),
```

where ``f(\mathbf{r})`` is the fixed charge, ``f=Q\,\delta(z)`` for a wall at ``z=0`` with surface charge density ``Q``. Writing the energy this way includes the charged part of the wall's external potential. ``\psi`` solves Poisson's equation, in reduced units

```math
\nabla^2\beta e\psi(\mathbf{r})=-4\pi l_B\,\frac{q(\mathbf{r})}{e},
```

and each charged species feels ``Z_i e\psi(\mathbf{r})``. Global electroneutrality, ``\int q\,d\mathbf{r}=0``, fixes the additive constant of ``\psi``.

For a planar wall with the density varying only along ``z`` the solution is

```math
\beta e\psi(z)=\beta e\psi_s+4\pi l_B\,z\int_z^\infty\sum_iZ_i\rho_i(z')\,dz'+4\pi l_B\int_0^z z'\sum_iZ_i\rho_i(z')\,dz',
```

with the surface potential ``\psi_s`` chosen so that ``\int_0^\infty\sum_iZ_i e\rho_i\,dz+Q=0`` (Eqs. S69–S70).

**Code.** `iDFT/coulomb/models/coulomb.jl` (`CoulombFFT`, `solve_poisson_eq`) solves Poisson's equation spectrally on the grid, and `iDFT/coulomb/neutrality_shift.jl` (`compute_neutrality_shift`) returns the constant `PsiC` that restores neutrality. Surface charges are placed on the wall planes by `eval_External(…, ::ExtChargedWalls)`. In the bulk, `coul` is the Galvani (Donnan) potential of `iLST/free_energy/coulomb/coulomb.jl`.

## Electrostatic correlations: mean spherical approximation

Beyond mean field, charged hard spheres correlate: each ion carries a correlation hole whose size depends on ion size and screening. The mean spherical approximation (MSA) gives this in closed form for a homogeneous mixture:

```math
\beta f^{el}=\frac{\Gamma^3}{3\pi}-l_B\sum_i\rho_iZ_i\,\frac{Z_i\Gamma+\eta\sigma_i}{1+\Gamma\sigma_i},
```

```math
\eta=\frac{1}{H(\Gamma)}\sum_i\frac{\rho_iZ_i\sigma_i}{1+\Gamma\sigma_i},\qquad
H(\Gamma)=\sum_i\frac{\rho_i\sigma_i^3}{1+\Gamma\sigma_i}+\frac{2}{\pi}\Big(1-\frac{\pi}{6}\sum_i\rho_i\sigma_i^3\Big),
```

where the screening parameter ``\Gamma`` minimizes the free energy, ``\partial f^{el}/\partial\Gamma=0``, which gives the implicit equation

```math
\Gamma^2=\pi l_B\sum_i\rho_i\left(\frac{Z_i-\eta\sigma_i^2}{1+\Gamma\sigma_i}\right)^2 .
```

The excess chemical potential is

```math
\beta\mu^{el}_i=-l_B\left[\frac{Z_i^2\Gamma}{1+\Gamma\sigma_i}+\eta\sigma_i\left(\frac{2Z_i-\eta\sigma_i^2}{1+\Gamma\sigma_i}+\frac{\eta\sigma_i^2}{3}\right)\right].
```

It is convenient to define the MSA effective valence ``Z'_i=(Z_i-\eta\sigma_i^2)/(1+\Gamma\sigma_i)``, which reappears in the chain-connectivity term.

**Code.** `Gamma_msa` (`iLST/free_energy/electrostaticcorrelations/msa.jl`) solves for ``\Gamma`` by damped fixed-point iteration from the Debye-like start ``\Gamma_0=(\sqrt{1+2\kappa\bar\sigma}-1)/(2\bar\sigma)``, ``\kappa^2=4\pi l_B\sum_i\rho_iZ_i^2``; `free_energy_msa` and `compute_msa_deriv!` give ``f^{el}`` and its derivatives.

### Extension to inhomogeneous fluids

**What the papers describe.** The iDFT supporting information extends MSA to inhomogeneous fluids by a quadratic functional Taylor expansion about a reference fluid ``\{\rho^{ref}_i(\mathbf{r})\}`` (Eqs. S14–S27):

```math
F^{el}\approx\int d\mathbf{r}'\,f^{el}[\rho^{ref}(\mathbf{r}')]+\sum_j\int d\mathbf{r}'\,\Delta\rho_j(\mathbf{r}')\,\mu^{el}_j[\rho^{ref}]
-\frac{k_BT}{2}\sum_{j,k}\iint d\mathbf{r}'d\mathbf{r}''\,\Delta\rho_j(\mathbf{r}')\Delta\rho_k(\mathbf{r}'')\,c^{(2),el}_{jk}[\rho^{ref}],
```

with ``\Delta\rho=\rho-\rho^{ref}``, the direct correlation function of two charged shells (Blum–Rosenfeld),

```math
c^{(2),el}_{ij}(\mathbf{r},\mathbf{r}')=\frac{Z_iZ_jl_B}{4b_ib_j}\,\frac{\lvert\mathbf{r}-\mathbf{r}'\rvert^2-2\lvert\mathbf{r}-\mathbf{r}'\rvert(b_i+b_j)+(b_i-b_j)^2}{\lvert\mathbf{r}-\mathbf{r}'\rvert},\qquad b_i=\frac{\sigma_i}{2}+\frac{1}{2\Gamma},
```

(for ``\lvert\mathbf{r}-\mathbf{r}'\rvert<b_i+b_j``), and the reference fluid of Gillespie, Valiskó and Boda: a locally charge-neutral average of the true densities over a sphere of capacitance radius ``R_f(\mathbf{r})=\sum_i\rho_i\sigma_i/2\big/\sum_i\rho_i+1/(2\Gamma(\mathbf{r}))``, iterated to self-consistency.

**What SoftDFT 0.1 implements.** The `msa` and `TPT1msa` functionals use a simpler weighted-density form: the bulk MSA expressions are evaluated pointwise with each bead density averaged over a spherical shell of its own radius,

```math
\bar\rho_i(\mathbf{r})=\int d\mathbf{r}'\,\rho_i(\mathbf{r}')\,\frac{\delta\!\left(\sigma_i/2-\lvert\mathbf{r}-\mathbf{r}'\rvert\right)}{\pi\sigma_i^2},
```

and the chemical potential is obtained by convolving ``\partial f^{el}/\partial\bar\rho_i`` back with the same kernel (`iDFT/functionals/electrostaticcorrelations/msa.jl`). The reference-fluid expansion above is not implemented in this version.

## Local electric potential (papers only)

The iDFT supporting information adds a correction for the change in the local electric potential at the surface of a charged species with ionic strength, taken relative to infinite dilution (Eqs. S28–S35), mapped onto a Debye–Hückel-like fit

```math
eZ_i\,\Delta\phi^{local}_i=-\frac{A_\sigma\sqrt{I}}{1+B_\sigma\sqrt{I}},\qquad
A_\sigma=2.27769+0.55745\,e^{-\sigma/2.32949},\quad
B_\sigma=-2.25294+2.99137\,e^{\sigma/25.82945},
```

with ``\sigma`` in Å and ``I`` the ionic strength (M) of the reference fluid. This term is **not** part of SoftDFT 0.1.

!!! note "Check against the published SI"
    The square roots of the ionic strength in this fit, and the exact form of the shell DCF, were read from the layout of the PDF supporting information (Eqs. S21, S33); confirm them before relying on them.

## Square-well attraction

Short-range attraction between monomer types ``i`` and ``j`` is a square well of depth ``\varepsilon_{ij}`` and range ``\lambda_{ij}\sigma_{ij}``, treated in mean field:

```math
\beta f^{sw}=-\frac12\sum_{i,j}\rho_i\rho_j\,\beta\varepsilon_{ij}\,V_{ij},\qquad V_{ij}=\frac{4\pi}{3}\sigma_{ij}^3\left(\lambda_{ij}^3-1\right)
```

in the bulk (`iLST/free_energy/short_range_interactions/square_well.jl`). The inhomogeneous functional (`iDFT/functionals/short_range_interactions/square_well.jl`) convolves each density with the well's shell kernel. Attractive walls are a separate external field (`sw_walls`).

## Bulk binding MSA

The `bimsa` model (bulk only, `iLST/free_energy/electrostaticcorrelations/bimsa.jl`) extends MSA to chain molecules by including a correlation term for **every** pair of segments in a chain, ``\tau_{mn}\propto l_B Z'_mZ'_n/\mathcal{D}_{mn}``, with the path distance ``\mathcal{D}_{mn}`` and path weight ``\mathcal{W}_{mn}`` along the chain from `calc_path_variables`. It is the bulk counterpart of the long-range intrachain correlations that SC-iDFT brings to inhomogeneous systems.
