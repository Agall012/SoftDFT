# Observables

Once the state-resolved densities are known, the observables follow by integration. The expressions below are for a brush grafted to a planar wall at ``z=0`` (Eqs. S71–S73); `iDFT/evaluation/analysis/` holds their general versions.

## Degree of ionization of each segment

```math
\alpha_{u,i}(s)=\frac{1}{\rho_{graft}}\int_0^\infty dz\;\rho_{u,i}(z,s),
```

the fraction of segment ``i`` in state ``s``. For a polyacid, ``\alpha_{u,i}(-1)`` is the segment's degree of ionization. Written by `write_total_state_fractions` to `total_state_fractions_<sequence>.txt`. The local state fraction ``\rho_{u,i}(z,s)/\sum_{s'}\rho_{u,i}(z,s')`` is written to `state_fraction_<sequence>.txt`.

## Degree of ionization of the chain

```math
\alpha_{brush}=\frac{1}{M\rho_{graft}}\sum_{i=1}^M\int_0^\infty dz\;\rho_{u,i}(z,s_i=-1).
```

Plotted against pH, this is the titration curve.

## Neighbour pair probabilities

The probability that two consecutive segments are in states ``s`` and ``s'``:

```math
P_u(s,s')=\frac{1}{(M-1)\rho_{graft}}\sum_{i=1}^{M-1}\int_0^\infty dz\;\rho_{u,i\vert i+1}(z,s,s').
```

For a polyacid the pairs are ``(-1,-1)``, ``(-1,0)``, ``(0,-1)`` and ``(0,0)``. In a mean-field theory ``P(s,s')=\alpha(s)\alpha(s')``; the deviation measures intrachain correlation of ionization. `calc_density_ij` (`density_ij.jl`) gives the pair densities.

## Brush height

The first-moment height:

```math
H=\frac{2}{M\rho_{graft}}\sum_{i=1}^M\int_0^\infty dz\;z\,\rho_{u,i}(z).
```

`brush_height` writes it to `brush_height.txt`.

## Grand potential, adsorption and contact theorem

- `grand_potential` evaluates ``\Omega`` from the converged fields (`grand_potential.txt`).
- `excess_adsorption` gives ``\Gamma_i=\int[\rho_i(z)-\rho^b_i]\,dz`` per species (`excess_adsorption.txt`).
- `contact_value_theorem` checks the wall contact densities against the bulk pressure and, for charged walls, the electrostatic term ``-2\pi l_BQ^2`` (`cvt.txt`), a sanity check on the converged solution.

## Fields

`MEP.txt` holds the mean electrostatic potential ``\beta e\psi(\mathbf{r})`` (in ``k_BT/e``); `rho_beads_K.txt` the density of each monomer type; `rho_segments_<sequence>.txt` every segment in every state; `restart_fields.txt` the converged ``\mu^{ex}``, ``\overline{\ln y}``, ``\psi`` and neutrality shift, which `load_dft_fields!` reads to start a nearby calculation.
