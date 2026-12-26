# Long-range intrachain correlations (LRmsa)

The model key `LRmsa` adds the correlations between non-bonded segments of the
same chain, and the chain conformation that they set, to the TPT1 treatment of
bonded neighbours (`TPT1mfmt` + `TPT1msa`). It is the weak polyelectrolyte
coacervation method of the earlier Fortran code (Bulk_mu, Min_Conformation),
which it replaces.

```yaml
model:
  - ideal
  - TPT1mfmt
  - TPT1msa
  - LRmsa
```

## Free energy

For a linear chain ``p`` of ``M_p`` segments the model adds

```math
f^{\mathrm{LR}} = \sum_p \rho_p \Big[ \mu^{\mathrm{ent}}_p(\ell_p)
  - \sum_{|i-j|\ge 2} \sum_{s,t} h_p(i,s;j,t)\, \ln g_p(\hat r_{ij}; s,t) \Big].
```

- ``\ln g(r;s,t) = -\dfrac{\ell_B}{r} Z'(s) Z'(t)\, e^{-\kappa (r-\sigma_{ij})}``
  is the MSA cavity correlation function of two charged hard spheres at distance
  ``r`` minus their bare Coulomb energy (Henderson et al.), with the effective
  valence ``Z' = (Z - \eta\sigma^2)/(1+\Gamma\sigma)`` and the Debye parameter
  ``\kappa`` of all charged beads.
- ``\hat r_{ij}`` is the thermally averaged distance of segments ``i`` and
  ``j`` on a worm-like chain with the effective persistence length ``\ell_p``,
  ``\hat r^2 = 2\ell d\,[1 - (\ell/d)(1-e^{-d/\ell})]``, with ``d`` the contour
  distance; it is not allowed below contact, ``\sigma_{ij}``.
- ``h_p(i,s;j,t)`` is the joint probability that segment ``i`` is in state
  ``s`` and segment ``j`` in state ``t`` in the nearest-neighbour Ising chain.
  These pair probabilities are evaluated exactly with transfer matrices built
  from the propagators (`exact_pair_densities!`), not as products of segment
  probabilities.
- ``\mu^{\mathrm{ent}} = -\tfrac32 (M-1)\ln\!\big(1 - w^2/(M-1)\big) - 3\ln w``,
  ``w^2 = \hat r^2_{1M}/[(M-1)b^2]``, is Flory's uniform-expansion free energy.

## Conformation and ionization

The persistence length minimises the chain free energy
``\mu^{\mathrm{ent}}(\ell) - \sum h \ln g`` at the current densities. The
minimum is located as the root of the analytic derivative (bisection in
``\ln\ell``), to machine precision; a minimiser of the function value alone
only locates ``\ell`` to about ``10^{-8}``, which is too noisy for the bulk
solver at ``10^{-12}``. Because ``\ell`` is variational, no derivative with
respect to ``\ell`` enters the chemical potentials.

The charge state of segment ``i`` feels the one-body field

```math
\varphi_i(s) = -\sum_{|j-i|\ge 2}\sum_t P(s_j = t \mid s_i = s)\,\ln g(\hat r_{ij}; s,t),
```

stored in `mu_ex_seg` and mixed with `mu_ex` and `lng` by the bulk Anderson
solver. Because every pair appears twice in these fields, the chain chemical
potential is

```math
\mu_p = \ln\rho_p - \ln\Xi_p + \sum_{|i-j|\ge2}\sum_{s,t} h \ln g + \mu^{\mathrm{ent}}_p .
```

The bead excess chemical potentials get the derivative of ``f^{\mathrm{LR}}``
through ``\Gamma``, ``\eta`` and ``\kappa`` at fixed ``h`` and ``\ell``, and the
pressure follows from ``P = \sum_k \rho_k\mu_k - f``, in which the explicit
chain terms cancel.

## Consistency

For chains without charge regulation the conditional probabilities are trivial
and the model is exactly consistent: the Gibbs–Duhem check gives errors of
``10^{-9}``. With charge regulation the field ``\varphi_i(s)`` is the
conditional (mean-field) estimate of the original method, not the exact
derivative of ``f^{\mathrm{LR}}`` with respect to the chain state distribution;
the Gibbs–Duhem error is then small but finite (about ``5\times10^{-5}`` for the
coacervate test state). Check consistency at electroneutral states: away from
neutrality the MSA chemical potential carries a term proportional to the
valence (a shift of the electrostatic potential).

## Which phase sets the pH

With an imposed (electro)chemical potential such as pH, the pH holds in the
phase at zero electrostatic potential. By default that is the beta phase;
`phase_equilibria.numerics.alpha_potential_zero: true` puts alpha at zero
potential instead, and ``\Psi_G = \psi_\alpha - \psi_\beta`` either way. The
original Fortran code put the polymer-rich phase at zero potential, so the
coacervation inputs set alpha (polymer-rich) to zero.

## Restrictions

Linear chains only (branched chains raise an error); the bond length is the
mean of the two bead diameters and a segment's diameter is that of its first
state.

## Tests

`SoftDFT/test/coacervation/runtests.jl` checks the MSA and LRmsa derivatives
against finite differences, the exact pair probabilities against enumeration of
all states of a short chain, Gibbs–Duhem consistency, the critical salt of a
strong polycation/polyanion coacervate with and without LRmsa, and one solved
point of the original Fortran code (pH 5.65), which SoftDFT reproduces to
0.3–2 % in the densities, persistence lengths and degrees of ionization of
both phases. The inputs are in `SoftDFT/test/coacervation/inputs/`.
