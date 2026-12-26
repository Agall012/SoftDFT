# Single-chain simulation and SC-iDFT

## Why go beyond the propagators

The nearest-neighbour closure makes iDFT tractable, but it has two blind spots for polyelectrolytes:

1. **Long-range intrachain electrostatics.** Charged segments that are not bonded still repel each other. This matters at low salt and low grafting density, when screening inside the brush is weak.
2. **Self-avoidance.** Non-bonded segments of the same chain may overlap in iDFT, even for a neutral chain.

Including correlations beyond bonded pairs in the propagators would require multibody integrals. The **single-chain-in-mean-field (SCMF)** algorithm avoids them: it samples explicit chain configurations in the field that iDFT provides, then recomputes the field from the sampled chains. Combined with iDFT this is **SC-iDFT** (single-chain-in-Ising-density-functional-theory).

## The effective single-chain Hamiltonian

Each chain is simulated alone, interacting with all other molecules only through a field. Its Hamiltonian has four parts:

```math
\mathcal{H}_u(\mathbf{X})=V^{intra}_u(\mathbf{X})+\mu^H_u(\mathbf{S})+V^{ext}_u(\mathbf{X})+\mu^{ex}_u(\mathbf{X}),
```

- ``V^{intra}_u=V^B_u+V^{nb}_u``: bonds plus the instantaneous hard-sphere and Coulomb interactions between **all** segments of the chain, the part that iDFT truncates;
- ``\mu^H_u(\mathbf{S})``: the intrinsic free energy of the state pattern;
- ``V^{ext}_u``: walls and other external fields;
- ``\mu^{ex}_u(\mathbf{X})``: the local excess chemical potential from iDFT, which carries the averaged effect of every other chain, the ions and the solvent.

The last term is the "mean field" of SCMF. It is not simulated: it is computed from the iDFT functional with the current segment densities.

## Restricted grand potential

From the iDFT side, the polymer density is a fixed input. The ions minimize a **restricted** grand potential in which the configurational density ``\rho_u(\mathbf{X})`` is the one sampled by simulation (SC-iDFT SI, Eq. S1):

```math
\beta\Omega_r\left[\{\rho_\alpha\};\{\rho_u\}\right]=\sum_u\int d\mathbf{X}\,\rho_u(\mathbf{X})\big[\ln\rho_u-1+\beta V^B_u+\beta\mu^H_u+\beta V^{ext}_u-\beta\mu_u\big]
+\sum_\alpha\int d\mathbf{r}\,\rho_\alpha\big[\ln\rho_\alpha-1+\beta V^{ext}_\alpha-\beta\mu_\alpha\big]+\beta F^{ex}.
```

Only the ion densities are varied. The physical picture is a separation of time scales: ions relax around the current chain configurations much faster than the chains change.

## Long-range intrachain correlations

SC-iDFT extends the cavity function to **all** pairs of segments of a chain:

```math
\ln y_u(\mathbf{X})\approx\sum_{i<j}\ln g_{u}(\mathbf{x}_i,\mathbf{x}_j;r_{ij}),\qquad
g_u(\mathbf{x}_i,\mathbf{x}_j;r_{ij})\approx\Big\{g\big[n_\alpha(\mathbf{r}_i);s_i,s_j;r_{ij}\big]\;g\big[n_\alpha(\mathbf{r}_j);s_i,s_j;r_{ij}\big]\Big\}^{1/2},
```

with ``r_{ij}=\lvert\mathbf{r}_i-\mathbf{r}_j\rvert`` and each factor the two-body function of charged hard spheres in the fluid of the local weighted densities. The states of both segments are kept explicitly. The two-body function splits into a hard-sphere and an electrostatic part:

- the **hard-sphere** part is essentially zero except at contact, so it contributes only for bonded pairs, where it is the [TPT1 contact value](tpt.md):

```math
\ln g^{hs}_{ij}=\ln\!\left[\frac{1}{1-n_3}+\frac{n_2\xi\tau_{ij}}{4(1-n_3)^2}+\frac{n_2^2\xi\tau_{ij}^2}{72(1-n_3)^3}\right]\quad(\text{bonded } i,j);
```

- the **electrostatic** part is an accurate approximation to the MSA pair function of charged hard spheres (after Henderson and Smith, and Jiang, Liu, Hu and Prausnitz), a screened Coulomb interaction between effective MSA valences:

```math
\ln g^{el}_{ij}(r)\approx-\frac{l_B\,Z'_iZ'_j}{r}\,e^{-\kappa(r-\sigma_{ij})},\qquad r\ge\sigma_{ij},
```

with ``\kappa^2=4\pi l_B\sum_k\rho_kZ_k^2`` (from weighted densities) and ``Z'_i=(Z_i-\eta\sigma_i^2)/(1+\Gamma\sigma_i)``.

In a Monte Carlo move, the long-range energy of a chain is the sum of these terms over its segment pairs, each evaluated half at each segment's position:

```math
\beta E^{LR}_u(\mathbf{X})=\sum_{i<j}\frac12\Big[-\ln g_{ij}\big(\mathbf{r}_i\big)-\ln g_{ij}\big(\mathbf{r}_j\big)\Big],
```

with an infinite penalty for any overlap of two hard spheres of the same chain.

!!! note "Reconstructed from the implementation"
    The SC-iDFT SI equations for the CCF (Henderson-type ``g^{el}``, the contact ``g^{hs}``) and for the free energy and its derivative were lost in conversion and there is no PDF. The two expressions above are read from `calc_lny_hs` (`SoftMC/scmf/functionals/excluded_volume/TPTNmfmt.jl`) and `calculate_E_LR` / `terms_TPTNmsa` (`TPTNmsa.jl`). Please check them against the manuscript.

The functional derivative then has intrachain terms for every pair and an intermolecular one-body term, ``\mu^{ch}``, the effect of segment ``i`` on the correlations of other chains; small ions feel only the latter.

## Sampling

``n`` independent chains (`num_copies`, typically 100 to 1000) are sampled in the field. A larger ``n`` reduces the noise in the averaged densities at a proportional cost. For a brush, segment 1 of each chain is tangent to the wall and the wall is impenetrable. Each Monte Carlo cycle offers, on average, a complete update of the positions and states of all segments.

**Conformational moves** (with probability `p_conform`) use configurational-bias Monte Carlo: a segment is chosen (weighted towards segments far from a tether, `pick_segment`), several trial positions on the bond sphere are generated, one is selected by its Boltzmann weight and the move is accepted with the ratio of Rosenbluth weights of the new and old configurations (`move_onebead!`, `conformationbiasMC!`). The SC-iDFT paper also uses chain **regrowth** from a random segment and **rebridging** between two segments; a rebridging move is present in `rebridging.jl` but commented out in this version.

**State moves** (otherwise) flip the state of one ionizable segment, the Ising "spin flip", and accept with the Metropolis criterion

```math
P_{acc}=\min\!\Big\{1,\exp\!\big[-\beta\big(\lambda_{u,i}(\mathbf{r}_i,s^{new}_i)-\lambda_{u,i}(\mathbf{r}_i,s^{old}_i)\big)-\beta\Delta E^{LR}_u\big]\Big\}
```

(`chemicalstateMC!`). Charge neutrality is not imposed during a cycle, because the polymer charge is a dynamic variable; it is restored after each cycle when the ion densities are recomputed, so the simulation runs at a quasi-neutral condition.

## Density estimator

The segment densities are histograms over the ``n`` chains,

```math
\rho_{u,i}(\mathbf{r},s)=\frac{1}{n\,\Delta V}\sum_{c=1}^{n}\prod_{v}\theta\!\left(\frac{\Delta}{2}-\lvert r_v-r^{(c)}_{i,v}\rvert\right)\delta_{s,s^{(c)}_i},
```

normalized to the grafting density (or bulk density) of the species, with ``\Delta`` the bin width (`rebuild_profiles`).

## The self-consistent cycle

```
       ┌──────────────────────────────────────────────────────┐
       ▼                                                      │
 sampled chains ──► segment densities ρ_i(r,s)                │
                          │                                   │
                          ▼                                   │
   iDFT with polymer fixed: converge ions (Picard/Anderson)   │
                          │                                   │
                          ▼                                   │
     field λ_i(r,s) = μ_ex + V_ext + Δμ^H  (+ long-range g)    │
                          │                                   │
                          ▼                                   │
   Monte Carlo moves of every chain in the field  ────────────┘
```

1. Build the segment densities from the current chains.
2. Solve iDFT for the ions with the polymer density fixed. Converged ion profiles typically need about 200 iterations.
3. Compute the field on each segment and the long-range pair terms.
4. Move every chain by Monte Carlo in that field.
5. Repeat. After `n_equil` samples the averages fluctuate around equilibrium; `n_trial` further samples, one every ``1/p_{sample}`` cycles, are averaged.

The field approximation is quasi-instantaneous: it captures intermolecular and long-wavelength intrachain correlations correctly if the chain configurations change slowly compared with how often the field is updated, and if space and chain contour are discretized finely enough. Because each chain is independent, the method parallelizes naturally, including on GPUs.

## What SC-iDFT changes

For a PAA-like brush (``M=25``, 10 mM salt), SC-iDFT ionizes later than iDFT at 0.10 chains/nm², because long-range intrachain repulsion is now included; at 1.00 chains/nm² the two agree, because the counterions in the dense brush screen it. SC-iDFT brushes are thicker at every charge, even when neutral, because self-avoidance is now included, and the ratio of thicknesses falls as the brush charges and Coulomb repulsion takes over from excluded volume. Laterally resolved profiles show the collapsed neutral brush spreading over the surface and the charged brush stretching to about 75% of its contour length. See [Validation](../guide/validation.md).

## Code

See [SoftMC](../code/softmc.md) for the module map: `SCMF(input_file)` → `setup_scmf` → `eval_singlechainmeanfield` → `solver_scmf`, whose step is `objective_scmf`.
