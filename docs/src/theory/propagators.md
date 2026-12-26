# Propagators and segment densities

Under the nearest-neighbour closure, the multibody integral over chain configurations in the Euler–Lagrange equation factorizes along the bonds. It can then be evaluated exactly by recursion over the chain's tree: a **child** pass from the leaves to the root, then a **parent** pass from the root to the leaves. Each segment's statistical weight is computed once.

## One-body potential

Every segment in every state feels a one-body potential that collects its non-bonded interactions with the environment:

```math
\beta\lambda_{u,i}(\mathbf{r},s_i)=\frac{\delta\beta(F^{hs}+F^{el}+F^{sw})}{\delta\rho_{u,i}(\mathbf{r},s_i)}+\beta\mu^{ch}_{u,i}(\mathbf{r},s_i)+\beta\Delta\mu^H_i(s_i)+\beta V^{ext}_{u,i}(\mathbf{r},s_i)+Z_i(s_i)\,\beta e\psi(\mathbf{r}).
```

In the code this is `get_onebody_potential!`:

```julia
lambda_K[K, j] = mu_ex_K[K, j] + (Psi[K] + PsiC[1]) * valences[j] + Ext[K, j] + delta_muH[j]
```

with `j` a monomer type, so each state of each segment has its own potential. `PsiC` is the constant that keeps the system neutral.

## Pair-conditioned densities

The solution variables are the **pair-conditioned densities** of bonded segments. Take a bonded pair in which ``i`` is the parent of ``j``. The density of the parent ``i`` at ``\mathbf{r}`` in state ``s_i``, given that its child ``j`` is in state ``s_j``, is

```math
\rho_{u,i\vert j}(\mathbf{r},s_i,s_j)=e^{\beta\mu_u-\beta\lambda_{u,i}(\mathbf{r},s_i)}\;T^P_{u,i}(\mathbf{r},s_i)\;T^{C_j}_{u,i}(\mathbf{r},s_i,s_j)\prod_{k\in C_i,\,k\ne j}\;\sum_{s_k}T^{C_k}_{u,i}(\mathbf{r},s_i,s_k),
```

and the density of the child ``j``, given that its parent is in state ``s_i``, is

```math
\rho_{u,j\vert i}(\mathbf{r},s_i,s_j)=e^{\beta\mu_u-\beta\lambda_{u,j}(\mathbf{r},s_j)}\;T^P_{u,j}(\mathbf{r},s_j;s_i)\prod_{l\in C_j}\;\sum_{s_l}T^{C_l}_{u,j}(\mathbf{r},s_j,s_l).
```

The state-resolved segment density follows by summing over the neighbour's state, ``\rho_{u,i}(\mathbf{r},s_i)=\sum_{s_j}\rho_{u,i\vert j}(\mathbf{r},s_i,s_j)`` (or, for a leaf, from its parent's side).

- ``T^P_{u,i}`` (**parent propagator**) carries the weight of everything that is not a descendant of ``i``: the part of the polymer reached through ``i``'s parent.
- ``T^{C_j}_{u,i}`` (**child propagator**) carries the weight of the whole subtree hanging from ``i`` through child ``j``, with ``j`` in state ``s_j``.

## Child propagators (leaves to root)

```math
T^{C_j}_{u,i}(\mathbf{r},s_i,s_j)=e^{\frac12\overline{\ln y}_{u,i\vert j}(\mathbf{r},s_i,s_j)}\int d\mathbf{r}'\,w_{ij}(\lvert\mathbf{r}-\mathbf{r}'\rvert)\,
e^{-\beta\lambda_{u,j}(\mathbf{r}',s_j)+\frac12\overline{\ln y}_{u,j\vert i}(\mathbf{r}',s_i,s_j)}\prod_{l\in C_j}\sum_{s_l}T^{C_l}_{u,j}(\mathbf{r}',s_j,s_l),
```

with an empty product equal to one at a leaf. The bond kernel is the normalized ideal bond distribution of a freely jointed tangent chain,

```math
w_{ij}(r)=\frac{\delta(r-\sigma_{ij})}{4\pi\sigma_{ij}^2}.
```

``\overline{\ln y}`` is the surface-averaged log contact value of [Chain connectivity](tpt.md), which already includes the nearest-neighbour Coulomb energy ``-\beta\mu^\infty``. The factor ``\tfrac12`` reflects that each end of a bond carries half of the two-body term.

## Parent propagators (root to leaves)

For the root, ``T^P=1``. For a child ``j`` of ``i``:

```math
T^P_{u,j}(\mathbf{r},s_j;s_i)=e^{\frac12\overline{\ln y}_{u,j\vert i}(\mathbf{r},s_i,s_j)}\int d\mathbf{r}'\,w_{ij}(\lvert\mathbf{r}-\mathbf{r}'\rvert)\,
e^{-\beta\lambda_{u,i}(\mathbf{r}',s_i)+\frac12\overline{\ln y}_{u,i\vert j}(\mathbf{r}',s_i,s_j)}\;T^P_{u,i}(\mathbf{r}',s_i)\prod_{k\in C_i,\,k\ne j}\sum_{s_k}T^{C_k}_{u,i}(\mathbf{r}',s_i,s_k),
```

and ``T^P_{u,j}(\mathbf{r},s_j)=\sum_{s_i}T^P_{u,j}(\mathbf{r},s_j;s_i)`` is what ``j``'s own children see.

The recursions are contractions over intermediate positions and states, the same transfer-operator structure as the propagators of self-consistent field theory, generalized to carry the state of both ends of every bond.

!!! note "Sign convention, check against the SI"
    The submitted SI writes the linear-chain propagators (S52)–(S53) with ``\exp[-\beta\tau/2+\beta\mu^\infty]`` and ``\tau=+k_BT\,\overline{\ln y}`` (S54)–(S55). The functional derivative (S45), which carries ``-\tfrac12k_BT\,\overline{\ln y}``, implies the opposite sign: a bond with a larger contact value and a smaller Coulomb penalty should carry more weight. The equations on this page use ``\exp[+\tfrac12\overline{\ln y}-\beta\mu^\infty]``, which is what `compute_child_propagators` and `compute_parent_propagators` implement (`exp(lng_K/2)` with `lng_K` the log contact value).

## Linear chains

For a linear chain each segment has one parent and one child and the recursions reduce to left- and right-going propagators. With ``G^L_{u,i}(\mathbf{r},s_{i-1},s_i)`` the weight of segments ``1,\dots,i-1`` and ``G^R_{u,i}(\mathbf{r},s_i,s_{i+1})`` that of ``i+1,\dots,M``:

```math
\rho_{u,i\vert i+1}(\mathbf{r},s_i,s_{i+1})=e^{\beta\mu_u-\beta\lambda_{u,i}(\mathbf{r},s_i)}\Big[\sum_{s_{i-1}}G^L_{u,i}(\mathbf{r},s_{i-1},s_i)\Big]G^R_{u,i}(\mathbf{r},s_i,s_{i+1}),
```

```math
G^R_{u,i}(\mathbf{r},s_i,s_{i+1})=e^{\frac12\overline{\ln y}_{u,i}(\mathbf{r},s_i,s_{i+1})-\beta\mu^\infty(s_i,s_{i+1})}\int d\mathbf{r}'\,w(\mathbf{r}-\mathbf{r}')\,e^{-\beta\lambda_{u,i+1}(\mathbf{r}',s_{i+1})+\frac12\overline{\ln y}_{u,i+1}(\mathbf{r}',s_i,s_{i+1})}\sum_{s_{i+2}}G^R_{u,i+1}(\mathbf{r}',s_{i+1},s_{i+2}),
```

with ``G^L`` defined in the mirror image, and ``\sum_{s_0}G^L_{u,1}=\sum_{s_{M+1}}G^R_{u,M}=1``. (Here ``\overline{\ln y}`` and ``\mu^\infty`` are written separately to match Eqs. S49–S53; in the code they are one array.)

## Planar systems and grafted chains

When the densities vary only along ``z`` (a brush, or a slit with laterally homogeneous walls), the lateral directions integrate out and the bond kernel becomes a uniform distribution of the ``z``-separation of two bonded segments:

```math
w_{ij}(z-z')=\frac{\theta\!\left(\sigma_{ij}-\lvert z-z'\rvert\right)}{2\sigma_{ij}} .
```

In the code, `get_renorm` returns the normalization ``2\sigma_{ij}`` for `CartesianZ` and ``4\pi\sigma_{ij}^2`` for `CartesianXYZ`.

For a brush, the first segment is tethered at contact with the wall,

```math
\rho_{u,1}(z)=\sum_{s_1}\rho_{u,1}(z,s_1)\,\delta\!\left(z-\frac{\sigma_1(s_1)}{2}\right),\qquad
\sum_{s_1}\rho_{u,1}\!\left(\tfrac{\sigma_1(s_1)}{2},s_1\right)=\rho_{graft},
```

and ``e^{\beta\mu_u}`` is fixed by the normalization of any segment, ``\int\rho_{u,i}(z)\,dz=\rho_{graft}``, rather than by a bulk reservoir. Ions still exchange with the reservoir:

```math
\rho_\alpha(z)=\exp\{-\beta[V^{ext}_\alpha(z)+\mu^{ex}_\alpha(z)+Z_\alpha e\psi(z)-\mu_\alpha]\},\qquad
\beta V^{ext}_i(z)=\begin{cases}\infty & z<\sigma_i/2\\ 0 & \text{otherwise.}\end{cases}
```

In the input, `fixed: {density, segment, position}` marks the tethered segments (`process_fixed`, `determine_fixed`). The propagators treat a fixed segment as sitting on one grid point, and use `freely_jointed.max_distance` to zero the weight wherever a segment could not reach given its path length to the tether.

## Code

| Step | Where (`iDFT/coordinate_system/Cartesian/species_model/freely_jointed/`) |
|---|---|
| Child propagators `gC[K, s_j, child, s_i, i]` | `child_propagators.jl`: `compute_child_propagators`, `calc_f_hat_child!` |
| Parent propagators `gP` | `parent_propagators.jl`: `compute_parent_propagators`, `calc_f_hat_parent!` |
| Pair and segment densities | `accumulate_densities.jl` |
| Tethered segments | `handle_fixed.jl` |
| Bond kernel in Fourier space | `fourier_transforms/process_propagators.jl`: `process_propagator` |
| Bulk (homogeneous) versions | `iLST/species_model/freely_jointed/` |

The convolution with ``w_{ij}`` is done by FFT on the mirrored domain, with a smoothing filter (`apply_filter!`) to suppress ringing. A constant rescaling factor (`normative`, the geometric mean of the ideal state weights) divides every propagator step to keep long chains within floating-point range; `accumulate_densities` multiplies the product back in (`norm`), and for tethered chains the grafting normalization in `handle_fixed` absorbs it.
