# Chain connectivity: TPT1 and cavity correlations

## The connectivity free energy

The chain part of the excess free energy is the cost of joining segments into chains, written with the multibody cavity correlation function ``y_u(\mathbf{X})`` (Wertheim):

```math
\beta F^{ch}=-\sum_u\int d\mathbf{X}\;\rho_u(\mathbf{X})\,\ln y_u(\mathbf{X}).
```

``-k_BT\ln y_u`` is the potential of mean force for assembling the chain from its segments in the surrounding fluid. Mean-field theories usually drop this term, yet it is needed for the equation of state of polymer solutions and it is what makes the result depend on the sequence.

## Nearest-neighbour closure (TPT1)

In the first-order thermodynamic perturbation theory the multibody function is a product of two-body functions of **bonded** pairs, with the state of each segment kept explicitly. For a tree-like chain, with ``C_i`` the children of segment ``i``:

```math
\ln y_u(\mathbf{X})\approx\sum_{i}\sum_{j\in C_i}\ln y_u(\mathbf{x}_i,\mathbf{x}_j),\qquad \mathbf{x}_i=(\mathbf{r}_i,s_i).
```

For a linear chain this is ``\sum_{i=1}^{M-1}\ln y_u(\mathbf{x}_i,\mathbf{x}_{i+1})``. Writing it this way assumes that interactions beyond bonded neighbours are screened, which also lets the intramolecular Coulomb energy be truncated at the same level:

```math
\beta\mu^\infty_u(\mathbf{X})-\ln y_u(\mathbf{X})\approx\sum_i\sum_{j\in C_i}\Big[\beta\mu^\infty_u(s_i,s_j)-\ln y_u(\mathbf{x}_i,\mathbf{x}_j)\Big],
\qquad
\beta\mu^\infty_u(s_i,s_j)=\frac{l_B\,Z_i(s_i)Z_j(s_j)}{\sigma_{ij}(s_i,s_j)} .
```

``\mu^\infty(s_i,s_j)`` is the Coulomb energy of two bonded segments at contact at infinite dilution. Keeping both states in every bonded pair is what gives iDFT the correlation between the ionization of neighbours: two adjacent charges cost more than one.

## The inhomogeneous cavity function

No exact two-body cavity function is known for an inhomogeneous fluid. As in polymer DFT, it is approximated by the geometric mean of bulk contact values, each evaluated with the weighted densities at one segment's position:

```math
y_u(\mathbf{x}_i,\mathbf{x}_j)\approx\Big\{y^c_u\big[n_\alpha(\mathbf{r}_i);s_i,s_j\big]\;y^c_u\big[n_\alpha(\mathbf{r}_j);s_i,s_j\big]\Big\}^{1/2}.
```

The contact value is that of charged hard spheres. Its hard-sphere part is the BMCSL contact value written in MFMT weighted densities (Yu and Wu) and its electrostatic part comes from MSA:

```math
\ln y^c_{ij}=\ln\!\left[\frac{1}{1-n_3}+\frac{n_2\,\xi\,\tau_{ij}}{4(1-n_3)^2}+\frac{n_2^2\,\xi\,\tau_{ij}^2}{72(1-n_3)^3}\right]
+\frac{l_B}{\sigma_{ij}}\Big[Z_iZ_j-Z'_iZ'_j\Big],
```

```math
\tau_{ij}=\frac{\sigma_i\sigma_j}{\sigma_{ij}},\qquad
\xi=1-\frac{\mathbf{n}_{V2}\cdot\mathbf{n}_{V2}}{n_2^2},\qquad
Z'_i=\frac{Z_i-\eta\sigma_i^2}{1+\Gamma\sigma_i},
```

with ``\Gamma`` and ``\eta`` the MSA parameters of the local fluid. The sizes and valences are those of the two segments in their current states, ``\sigma_i=\sigma_i(s_i)`` and ``Z_i=Z_i(s_i)``.

!!! note "Difference from the printed SI"
    Eq. (S41) of the submitted SI shows only the first two hard-sphere terms and writes the second without the ``(1-n_3)^2``. The form above is the full Yu–Wu contact value, which is what `free_energy_TPT1mfmt` and `calc_lny_hs` implement; it reduces to BMCSL in the bulk.

Combining with ``\mu^\infty``, the bare Coulomb term cancels and each bond carries

```math
\ln y^{c}_{ij}-\beta\mu^\infty(s_i,s_j)=\ln y^{hs}_{ij}-\frac{l_B\,Z'_iZ'_j}{\sigma_{ij}},
```

a repulsion between like effective charges at contact. This is the form used in the code: the `TPT1mfmt` functional supplies ``\ln y^{hs}`` and the `TPT1msa` functional supplies ``-l_BZ'_iZ'_j/\sigma_{ij}``, and both are accumulated into the bond field `lng_K`.

## Free energy in terms of bond densities

Substituting the closure, the connectivity free energy needs only densities of **bonded pairs in given states**:

```math
\beta F^{ch}=-\frac12\sum_u\sum_i\sum_{j\in C_i}\sum_{s_i,s_j}\int d\mathbf{r}'\Big[n_{0,u,i\vert j}(\mathbf{r}',s_i,s_j)+n_{0,u,j\vert i}(\mathbf{r}',s_i,s_j)\Big]\,\ln y^c_u\big[n_\alpha(\mathbf{r}');s_i,s_j\big],
```

where the bond weighted densities spread each pair-conditioned density over its segment's surface,

```math
n_{0,u,i\vert j}(\mathbf{r},s_i,s_j)=\frac{1}{\pi\sigma_i^2}\int d\mathbf{r}'\,\rho_{u,i\vert j}(\mathbf{r}',s_i,s_j)\,\delta\!\left(\frac{\sigma_i}{2}-\lvert\mathbf{r}-\mathbf{r}'\rvert\right).
```

``\rho_{u,i\vert j}(\mathbf{r},s_i,s_j)`` is the density of segment ``i`` at ``\mathbf{r}`` in state ``s_i`` **given** that its bonded neighbour ``j`` is in state ``s_j``; ``\rho_{u,j\vert i}`` is the same from ``j``'s side. These pair-conditioned densities are the solution variables of iDFT ([Propagators](propagators.md)).

!!! note "Normalization of the bond weight"
    Eqs. (S43)–(S44) write the prefactor as ``1/(4\pi\sigma^2)``. The surface of a sphere of radius ``\sigma/2`` is ``\pi\sigma^2``, and the code (`compute_bond_weighted_densities`) divides the ``\omega^{(2)}`` convolution by ``\pi\sigma_i^2``, which makes ``n_0`` a proper surface average; the S54–S55 prefactor ``1/(\pi\sigma^2)`` agrees with this.

## Functional derivative

The derivative of ``F^{ch}`` with respect to the chain configuration has two parts (Eq. S45):

```math
\frac{\delta\beta F^{ch}}{\delta\rho_u(\mathbf{X})}=-\frac12\sum_i\sum_{j\in C_i}\Big[\overline{\ln y}_{u,i\vert j}(\mathbf{r}_i)+\overline{\ln y}_{u,j\vert i}(\mathbf{r}_j)\Big]+\sum_i\beta\mu^{ch}_{u,i}(\mathbf{r}_i,s_i),
```

- an **intrachain** part, the surface average of ``\ln y^c`` around each bonded segment,

```math
\overline{\ln y}_{u,i\vert j}(\mathbf{r},s_i,s_j)=\frac{1}{\pi\sigma_i^2}\int d\mathbf{r}'\,\ln y^c_u\big[n_\alpha(\mathbf{r}');s_i,s_j\big]\,\delta\!\left(\frac{\sigma_i}{2}-\lvert\mathbf{r}'-\mathbf{r}\rvert\right),
```

which enters the propagators with weight one half per bond end (each segment of a bond carries half of the two-body term), and

- an **intermolecular** one-body part, how segment ``i`` changes the weighted densities that set the cavity functions of all other bonds:

```math
\beta\mu^{ch}_{v,t}(\mathbf{r},s_t)=-\frac12\sum_u\sum_i\sum_{j\in C_i}\sum_{s_i,s_j}\int d\mathbf{r}'\Big[n_{0,u,i\vert j}+n_{0,u,j\vert i}\Big](\mathbf{r}')\sum_\alpha\frac{\partial\ln y^c_u[n_\alpha(\mathbf{r}');s_i,s_j]}{\partial n_{\alpha}}\,\omega^{(\alpha)}_{t,s_t}(\mathbf{r}'-\mathbf{r}).
```

Small ions feel only the second part.

## Code

| Quantity | Where |
|---|---|
| ``\ln y^{hs}``, bulk | `iLST/free_energy/excluded_volume/TPT1mfmt.jl`: `free_energy_TPT1mfmt`, `compute_TPT1mfmt_deriv!` (returns `lng`) |
| ``-l_BZ'_iZ'_j/\sigma_{ij}``, bulk | `iLST/free_energy/electrostaticcorrelations/TPT1msa.jl`: `free_energy_TPT1msa` |
| Bond weighted densities | `iDFT/functionals/excluded_volume/TPT1mfmt.jl`: `compute_bond_weighted_densities` |
| ``\overline{\ln y}`` on the grid | `accumulate_lng!` in `TPT1mfmt.jl` and `TPT1msa.jl`, into `fields.excess.lng_K` |
| ``\mu^{ch}`` | `accumulate_mu_ex!`, into `fields.excess.mu_ex_K` |
| Bond types | `properties.bond_types`: every ordered pair of monomer types ``(i\le j)`` that can be bonded, including every pair of states |
