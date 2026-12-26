# Numerical methods

## Grids

Space is a regular Cartesian grid, `CartesianGrid{D}` with ``D=1,2,3``, holding the box size, bin width and number of points ``N_v=\lceil L_v/\Delta_v\rceil+1`` in each direction. Integrals use trapezoidal weights (`fields.excess.trapez`), which also mask the region excluded by hard walls for each monomer type.

## Convolutions by FFT

Every functional needs convolutions of densities with kernels: weighted densities ``n_\alpha=\rho*\omega^{(\alpha)}``, the back-convolution of ``\partial\Phi/\partial n_\alpha``, and the bond kernel of the propagators. A direct real-space sum costs ``O(N^2)`` and needs elaborate quadrature in 3D. SoftDFT uses the convolution theorem: transform, multiply pointwise, transform back, at ``O(N\log N)`` with FFTW plans cached in `FourierCache`.

The kernels are known analytically in Fourier space (`iDFT/coordinate_system/Cartesian/fourier_transforms/`), for a sphere of radius ``R``:

| Kernel | Real space | Fourier space | Function |
|---|---|---|---|
| Surface | ``\delta(R-r)`` | ``4\pi R\,\dfrac{\sin kR}{k}`` | `delta_func_fft!` |
| Volume | ``\theta(R-r)`` | ``4\pi\,\dfrac{\sin kR-kR\cos kR}{k^3}`` | `step_func_fft!` |
| Vector surface | ``\dfrac{\mathbf{r}}{r}\delta(R-r)=-\nabla\theta(R-r)`` | ``-i\,k_v\,\hat\omega^{(3)}(k)`` for component ``v`` | `vectored_delta_func_fft!` |
| Bond | ``\dfrac{\delta(r-\sigma_{ij})}{4\pi\sigma_{ij}^2}`` | ``\dfrac{\sin k\sigma_{ij}}{k\sigma_{ij}}`` | `process_propagator` |

with ``k=0`` limits ``4\pi R^2`` and ``\tfrac43\pi R^3``. Real-valued kernels are stored and multiplied by ``i`` or ``-i`` for the odd (vector) weights.

### Walls and mirroring

A direction with walls is not periodic, but an FFT is. SoftDFT reflects the domain about the walls (`mirrored`, `offset`, `compute_full_domain`, `to_star_index`, `apply_mirroring!`), so the convolution runs over an even extension and the wall boundaries are respected without zero-padding. A spectral filter, ``\hat f(\mathbf{k})\to\hat f(\mathbf{k})\,e^{-(k/k_{cut})^4}`` with ``k_{cut}`` half the Nyquist wavenumber (`apply_filter!`), damps ringing in the propagator convolutions.

## Poisson equation

The mean electrostatic potential is solved spectrally with the Fourier symbol of the **discrete** Laplacian, consistent with the grid:

```math
\widehat{\beta e\psi}(\mathbf{k})=\frac{4\pi l_B\,\hat q(\mathbf{k})}{\displaystyle\sum_v\frac{2\left[1-\cos(k_v\Delta_v)\right]}{\Delta_v^2}},\qquad \mathbf{k}\ne0,
```

with ``\hat q`` the transform of ``\sum_iZ_i\rho_i`` plus the wall surface charge (`coul_func_fft!`, `solve_poisson_eq`). The ``\mathbf{k}=0`` mode, the arbitrary constant of ``\psi``, is set separately: `compute_neutrality_shift` finds the shift `PsiC` that makes the whole system, mobile charges plus fixed charges, neutral.

## Self-consistent iteration

### What is iterated

In iDFT the unknowns are the **fields**, not the densities:

```math
\mathbf{x}=\Big(\beta\mu^{ex}(\mathbf{r}),\ \overline{\ln y}(\mathbf{r}),\ \beta e\psi(\mathbf{r}),\ \beta e\psi_C\Big).
```

One evaluation of the map ``\mathbf{x}\mapsto\mathbf{g}(\mathbf{x})`` (`objective_dft`) is:

1. densities from the fields: one-body potentials, child and parent propagators, pair and segment densities (`eval_spatial_density!`);
2. bead and bond densities and their transforms (`update_spatial_structures!`, `eval_rho_hat!`);
3. every functional's ``\mu^{ex}`` and ``\overline{\ln y}`` (`eval_mu_functionals`);
4. the Poisson solve and neutrality shift (`solve_coulomb`).

The residual is ``\mathbf{r}=\mathbf{g}(\mathbf{x})-\mathbf{x}`` and convergence is ``\lVert\mathbf{r}\rVert_\infty<`` `tole`.

### Picard mixing

Far from the solution, for example under a strong external field, direct fixed-point updates diverge. SoftDFT then under-relaxes:

```math
\mathbf{x}^{(k+1)}=\mathbf{x}^{(k)}+a_k\,\mathbf{r}^{(k)},\qquad a_k=\min\!\Big(\texttt{mixing\_max},\ \frac{\texttt{damping}}{\lVert\mathbf{r}^{(k)}\rVert_\infty}\Big).
```

The adaptive step shrinks automatically when the residual is large.

### Anderson mixing

Once ``\lVert\mathbf{r}\rVert_\infty<`` `switch_tole` (and at least `anderm` iterates are stored), SoftDFT switches to Anderson acceleration. With the last ``m`` iterates, the differences ``\Delta X=[\mathbf{x}^{(j)}-\mathbf{x}^{(k)}]`` and ``\Delta R=[\mathbf{r}^{(j)}-\mathbf{r}^{(k)}]``, it solves the least-squares problem

```math
\boldsymbol{\gamma}=\arg\min_{\boldsymbol{\gamma}}\ \big\lVert\mathbf{r}^{(k)}+\Delta R\,\boldsymbol{\gamma}\big\rVert_2
```

(by LSQR) and updates

```math
\mathbf{x}^{(k+1)}=\mathbf{x}^{(k)}+\Delta X\,\boldsymbol{\gamma}+a_k\big(\mathbf{r}^{(k)}+\Delta R\,\boldsymbol{\gamma}\big).
```

The new iterate combines the recent history so as to cancel the residual in the subspace it spans, capturing local curvature that plain mixing ignores. Anderson mixing usually converges far faster than Picard near the solution; Picard's role is to bring the iterate into the region where it does.

Implementation: `NonlinearSolvers/fixed_point/AndersonMixing.jl` (fixed-point form, used by iDFT) and `residual/AndersonResidual.jl` (residual form, used by iLST), with `PicardMixing` and `PicardResidual` alongside. Solution variables are flattened into one vector (`flatten_solution!`, `apply_flat_solution!`), so any tuple of arrays can be solved. The residual of every iteration is written to `error_log.txt`.

## Continuation

Titration curves, salt scans and wall-separation scans are solution branches in a control parameter ``c`` (pH, salt, surface charge, distance). Two approaches are implemented:

- **Natural parameter sweeps** (`routines/adjust_pH.jl`, `routines/adjust_distanceZ.jl`): step ``c``, restart from the previous solution (`transfer_wall_fields!`, `load_dft_fields!`), record observables.
- **Pseudo-arc-length continuation** (`NonlinearSolvers/continuation/`): treat ``(\mathbf{x},c)`` as one unknown and parametrize the branch by arc length ``s``, which passes turning points where natural sweeps fail. A predictor extrapolates from the last `num_keep` points; the corrector solves the residual together with the arc-length constraint; the step ``\Delta s`` adapts between `ds_min` and `ds_max` (from `ds_init`) toward `n_target` corrector iterations, with gain `gamma`. `pac_continuation(input_file)` continues in the proton `pSpecies` (pH); `pac_continuation_graft` in the grafting density; `run_pac_continuation` in `new_continuation.jl` is a generic version driven by a `ContinuationParameter` (name, getter, setter, bounds).

## Restarts

`write_dft_fields` saves the converged fields (`restart_fields.txt`), and `read_dft_fields` / `load_dft_fields!` load them into a new `IsingDFT` of the same grid; `process_guess` builds the initial guess otherwise.
