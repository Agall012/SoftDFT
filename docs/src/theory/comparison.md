# iDFT, PDFT and PMFT compared

The three theories differ in how much of the correlation between the states of bonded segments they keep. Comparing them shows what the Ising degree of freedom adds.

## iDFT

The propagators carry the state of both ends of every bond, so the degree of ionization of segment ``i`` at ``\mathbf{r}`` is

```math
\alpha_{u,i}(\mathbf{r})=\frac{\displaystyle\sum_{s_{i-1},s_{i+1}}G^L_{u,i}(\mathbf{r},s_{i-1},-1)\,e^{-\beta\lambda_{u,i}(\mathbf{r},-1)}\,G^R_{u,i}(\mathbf{r},-1,s_{i+1})}{\displaystyle\sum_{s_i}\sum_{s_{i-1},s_{i+1}}G^L_{u,i}(\mathbf{r},s_{i-1},s_i)\,e^{-\beta\lambda_{u,i}(\mathbf{r},s_i)}\,G^R_{u,i}(\mathbf{r},s_i,s_{i+1})},
```

which depends directly on the states of the neighbours.

## Polymer mean-field theory (PMFT)

If the intramolecular correlations are dropped, the propagators no longer depend on the state of segment ``i``, ``G^{L,R}_{u,i}(\mathbf{r},s_{i-1},s_i)\to G^{L,R}_{u,i}(\mathbf{r})``, and the degree of ionization reduces to a local two-state formula,

```math
\alpha_{u,i}(\mathbf{r})=\frac{e^{-\beta\lambda_{u,i}(\mathbf{r},-1)}}{e^{-\beta\lambda_{u,i}(\mathbf{r},0)}+e^{-\beta\lambda_{u,i}(\mathbf{r},-1)}}.
```

Segments are then coupled only through the one-body potential. Typical PMFT also drops electrostatic correlations and uses a simplified excluded volume (for example incompressibility) beside the mean electrostatic potential; for a like-for-like comparison, the 2021 letter keeps those and drops only the intramolecular correlations.

## Polymer DFT (PDFT)

PDFT keeps the bond cavity term but in mean field: the two-body term of segment ``i`` in state ``s_i`` is the average over the states of its neighbour, weighted by the neighbour's degree of ionization,

```math
\ln y_{u,i}(\mathbf{r},s_i)\approx\sum_{s_{i+1}}\alpha_{u,i+1}(\mathbf{r},s_{i+1})\,\ln y_{u,i}(\mathbf{r},s_i,s_{i+1}).
```

This avoids enumerating neighbour states but loses segment-level detail: PDFT feels an average repulsion from its neighbours, not the repulsion of a neighbour that is or is not charged.

!!! note "Reconstructed equations"
    The letter's Eqs. (10)–(12) were lost in conversion. The expressions above follow its text (PMFT: propagators independent of ``s_i``; PDFT: a weighted average over neighbour states) and the propagator structure of Eqs. (S49)–(S53).

## What the difference looks like

For a **weakly correlated** polyacid, poly(acrylic acid) (PAA), the three theories give similar average titration curves, but PMFT misses the sharp rise in ionization of the end segment and the small oscillation that follows along the chain.

For a **strongly correlated** polyacid, poly(maleic acid) (PMA), whose neighbouring acid groups repel strongly, only iDFT reproduces the plateau in the titration curve near half ionization. At that point the chain consists almost entirely of alternating charged and neutral segments, and further charging must overcome the repulsion of two charged neighbours. PDFT underpredicts ionization below the midpoint and overpredicts above it; the curves cross near 50%, where the average repulsion felt in PDFT happens to equal the true one. See [Weak polyacid brush titration](../guide/brush.md).

## Beyond nearest neighbours

All three keep intrachain correlations at most between bonded neighbours. iDFT therefore overestimates ionization and underestimates brush swelling when long-range intrachain electrostatics matter (low grafting density, low salt), and it lets non-bonded segments of the same chain overlap. Two routes go further: a variational (Gibbs–Bogoliubov) correction using iDFT as the reference system, and explicit single-chain sampling ([SC-iDFT](scidft.md)).
