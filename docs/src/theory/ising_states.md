# Ising charge states

## States and state families

Each ionizable segment can exist in several **states**, each a monomer type with its own diameter and valence. In the input, states are separate entries under `monomers` (for example `A`, neutral, and `B`, deprotonated), and a reaction that converts one into the other places them in the same **state family**. `build_state_families` (`molecular_system/setup/species/chemistry/state_families.jl`) finds the families by a graph search over the reactions; `ConfigurationStruct.state_family[i]` lists the allowed monomer types of segment ``i``, and `states[i]` their number. A segment whose family has one member never changes state.

Nothing requires every segment to be ionizable, and nothing limits a family to two members: a diprotic group gives three states, which turns the Ising model into a Potts model.

## Free energy of a state

For the deprotonation of an acidic segment, ``\mathrm{HA}\rightleftharpoons \mathrm{A}^-+\mathrm{H}^+``, the change in grand potential when segment ``i`` switches state is

```math
\beta\Delta\mu^H_i(s_i)=\begin{cases}
0, & s_i=0\ \ \text{(neutral, the reference)}\\[4pt]
\ln 10\,\left(\mathrm{p}K_{a,i}-\mathrm{pH}\right), & s_i=-1\ \ \text{(deprotonated acid)}
\end{cases}
```

and for the protonation of a basic segment, ``\mathrm{B}+\mathrm{H}^+\rightleftharpoons\mathrm{BH}^+``,

```math
\beta\Delta\mu^H_i(+1)=\ln 10\,\left(\mathrm{pH}-\mathrm{p}K_{a,i}\right).
```

The chain's intrinsic state free energy is the sum over segments, ``\mu^H_u(\mathbf{S})=\sum_i\Delta\mu^H_i(s_i)``, and depends on no other segment's state: all coupling between states comes from ``F^{ex}`` and from ``\mu^\infty``. ``\Delta\mu^H`` describes **ideal** ionization. With the excess terms removed, each segment would titrate as ``\alpha_i/(1-\alpha_i)=10^{\mathrm{pH}-\mathrm{p}K_a}``.

The equilibrium constant ``K_a`` depends on the ionizable group and the temperature but not on the solution composition. It is the intrinsic constant of an isolated group, and its reference state is infinite dilution.

!!! note "Reconstructed equation"
    The letter's Eqs. (2)–(3), which define ``\Delta\mu^H``, were lost in conversion. The form above follows the topical review (Eq. 4) and the implementation in `assign_delta_muH!`.

## pH is uniform, local pH is not a state variable

In iDFT, pH is the bulk (reservoir) proton activity, ``\mathrm{pH}=-\log_{10}a_{\mathrm{H}^+}``. The proton concentration varies in space near a charged surface or inside a brush, but its chemical potential, and so its activity, is the same everywhere at equilibrium. Spatial variations in ionization therefore come from the full local free-energy balance in ``\lambda_{u,i}(\mathbf{r},s_i)``: the electrostatic potential, electrostatic and hard-sphere correlations, and chain connectivity. A "local pH" built from the local proton concentration mixes these up and is not used.

## How the code assigns ``\Delta\mu^H``

`assign_delta_muH!` (`molecular_system/setup/species/properties/assign_delta_muH.jl`):

1. Resolves neutralization reactions with no reactant or product, such as water (``\emptyset\rightleftharpoons\mathrm{Y}+\mathrm{Z}``, ``\mathrm{p}K_w=14``): if one partner has a `pSpecies`, the other's follows.
2. For each reaction between two members of one state family, starts from ``\ln10\,\mathrm{p}K`` and removes each context species. A species with a `pSpecies` contributes ``-\ln10\cdot\mathrm{p}Y\cdot\nu``, with ``\nu`` its coefficient; one with a fixed density contributes ``-\nu\ln c``.
3. Walks each family from its reference member (the alphabetically first name, given ``\Delta\mu^H=0``) and accumulates the shifts.

For `A ⇌ Y + B` with `pK` ``=\mathrm{p}K_a`` and the proton `Y` at `pSpecies` ``=\mathrm{pH}``, this gives ``\beta\Delta\mu^H(\mathrm{B})=\ln10(\mathrm{p}K_a-\mathrm{pH})``, as above. The shifts are stored in `properties.monomers[:delta_muH]`, indexed by monomer type, and enter the one-body potential ``\lambda`` (see [Propagators](propagators.md)).

Reactions must conserve charge, and coefficients are restricted to ``\pm1``.
