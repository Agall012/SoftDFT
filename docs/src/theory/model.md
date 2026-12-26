# Molecular model

SoftDFT uses an augmented primitive model of a weak polyelectrolyte solution.

- **Polymers** are chains of tangent hard spheres. Segment ``i`` of species ``u`` has a diameter ``\sigma_{u,i}(s_i)`` and a valence ``Z_{u,i}(s_i)`` that both depend on its state, because the solvation shell of a charged group differs from that of a neutral one.
- **Small ions**, including the proton and hydroxide, are charged hard spheres with fixed diameter ``\sigma_\alpha`` and valence ``Z_\alpha``. Treating protons and hydroxide explicitly is what lets the bulk pH and the local electrostatics act on the same footing as salt.
- **The solvent** is a dielectric continuum with relative permittivity ``\varepsilon_r``.

The reduced pair potential between two charged hard spheres at distance ``r`` is

```math
\beta u_{ij}(r)=\begin{cases}\infty, & r<\sigma_{ij}\\[4pt] \dfrac{l_B Z_i Z_j}{r}, & r\ge\sigma_{ij}\end{cases}
\qquad l_B=\frac{\beta e^2}{4\pi\varepsilon_0\varepsilon_r}.
```

## Chain configurations and states

A chain of ``M`` segments is specified by its conformation ``\mathbf{R}=(\mathbf{r}_1,\dots,\mathbf{r}_M)`` and its state vector ``\mathbf{S}=(s_1,\dots,s_M)``. Together they form the configuration ``\mathbf{X}=(\mathbf{R},\mathbf{S})``; for one segment, ``\mathbf{x}_i=(\mathbf{r}_i,s_i)``. The **state-resolved segment density** is

```math
\rho_{u,i}(\mathbf{r},s)=\int d\mathbf{X}\;\delta(\mathbf{r}-\mathbf{r}_i)\,\delta_{s,s_i}\,\rho_u(\mathbf{X}),
```

the joint density of finding segment ``i`` at ``\mathbf{r}`` and in state ``s``. Conventional theories carry a density ``\rho(\mathbf{r})`` and a separate local degree of ionization ``\alpha(\mathbf{r})``; iDFT carries one object that contains both, and its correlations along the chain.

## The intramolecular energy

The intramolecular energy of a chain has a bonded and a non-bonded part, ``V^{intra}_u(\mathbf{X})=V^B_u(\mathbf{R})+V^{nb}_u(\mathbf{X})``.

For tangent hard-sphere chains the bond potential is a constraint, written with a one-dimensional delta function:

```math
\exp\!\left[-\beta V^B_u(\mathbf{R})\right]\;\propto\;\prod_{(i,j)\,\text{bonded}}\delta\!\left(\lvert\mathbf{r}_i-\mathbf{r}_j\rvert-\sigma_{ij}\right),
```

with the proportionality fixed by normalization, so that each bonded pair is at contact. The non-bonded part, ``V^{nb}_u=\sum_{i<j}u_{ij}``, is the hard-sphere and Coulomb interaction between all segments of the same chain at infinite dilution. iDFT keeps only the nearest-neighbour Coulomb term of ``V^{nb}`` explicitly (as ``\mu^\infty``, see [Chain connectivity](tpt.md)); SC-iDFT keeps all of it, through explicit sampling.

## Architectures

SoftDFT is not limited to linear chains. Any **loop-free** architecture (linear, star, branched, dendrimer) is a tree: one segment is the root and every other segment reaches it through a unique chain of parent–child relations. A segment with no children is a leaf, and the number of parent–child steps from the root is a segment's level.

The `sequence` string encodes the tree in a SMILES-like notation, parsed by `parse_topology` (`molecular_system/setup/configurations/parse_topology.jl`):

| Sequence | Architecture |
|---|---|
| `"AAAAA"` | Linear 5-mer |
| `"A(BC)"` | `A` with a branch `BC` |
| `"A(BC)2"` | `A` with the branch repeated: `ABCBC` linearly |
| `"A(AAA)(AAA)(AAA)"` | Three-arm star |

`TopologyStruct` stores, for every segment, its parents, its children, its level, the sequential bonds and the path between every pair of segments. Loops are not supported, because a loop gives a segment more than one path to the root.

## Bond model

Two segment models are implemented (`molecular_system/setup/configurations/species_model/`):

- **`freely_jointed`**: tangent spheres with no angular potential. `bonding_constraint` precomputes, by breadth-first search over the tree, the largest possible distance between any two segments (the sum of bond lengths along their path), which the propagators use to skip impossible regions next to a tethered segment.
- **`monomerbead`**: a single bead (a small ion or a monomeric molecule).

Gaussian and worm-like chain models are named in the proposal as additions (see [Roadmap](../roadmap.md)).
