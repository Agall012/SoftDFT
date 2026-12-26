# Weak polyacid brush titration (PAA and PMA)

This example reproduces the setting of the iDFT letter: a brush of weak polyacid chains grafted to a planar hard wall in aqueous NaCl, titrated by changing pH.

## The two polymers

- **Poly(acrylic acid), PAA**, is weakly correlated: neighbouring acid groups barely influence each other's ionization. Segment diameter 3.37 Å.
- **Poly(maleic acid), PMA**, is strongly correlated: in bulk its titration curve has a plateau, because the half-charged chain consists of alternating charged and neutral groups and further charging must overcome the repulsion of two charged neighbours. Its stereochemistry is approximated by an additional repulsion between consecutive charges.

Molecular parameters for both come from fits to bulk titration (Gallegos, Ong and Wu, Soft Matter 2021), with salt, proton and hydroxide parameters as in that work.

| Setting | Letter (Figs. 1–3) | SC-iDFT (Figs. 2–5) | Topical review (Figs. 6–7) |
|---|---|---|---|
| Chain length ``M`` | 25 | 25 | 25 |
| Segment diameter | 3.37 Å (PAA) | 5.0 Å (1.0 ``l_{sc}``) | 3.55 Å (0.71 ``l_{sc}``) |
| Intrinsic pK | see below | 4.756 | 4.0 |
| Grafting density | 0.1 chains/nm² | 0.10 and 1.00 chains/nm² (0.025 and 0.25 per ``l_{sc}^2``) | 0.079 and 0.79 chains/nm² (0.01975 and 0.1975 per ``l_{sc}^2``) |
| Salt | 1 mM and 500 mM NaCl (PAA); 500 mM (PMA) | 10 mM | 0.05, 5.0 and 500 mM (data also at 0.01 to 100 mM) |
| Wall | Uncharged hard wall | Uncharged hard wall | Uncharged hard wall |

The SC-iDFT values are from the open-access copy of that paper (NSF PAR) and match `src/iDFT/examples/input.yaml`. The review's values are from its text and its figure data; ready-made inputs for every review curve are in `validation/inputs/` (see [Validation](validation.md)).

!!! warning "Letter values still to confirm"
    The letter's intrinsic pK values and PMA's extra nearest-neighbour term were symbols lost in the text conversion. The letter takes its molecular parameters from the bulk fits of Gallegos, Ong and Wu (Soft Matter 2021), whose open-access copy gives these candidates:

    - **PAA:** fitted pK 5.22 ± 0.02 (isolated monomer 4.756) and site distance 3.37 Å in NaCl, which matches the letter's 3.37 Å segment.
    - **PMA:** pK 4.47; site distance 0.69 Å (racemic) or 1.95 Å (meso); non-electrostatic nearest-neighbour pair term −4.53 ± 0.18 ``k_BT`` (racemic, with −1.90 and −3.72 ``k_BT`` at other salts) or +1.99 and +4.86 ``k_BT`` (meso).

    These are likely the letter's values but have not been checked against the published letter. The `pK: 5.22` below uses the PAA candidate.

## Input

Lengths are in ``l_{sc}=0.5`` nm, so 3.37 Å is 0.674 and 0.1 chains/nm² is 0.025 chains per ``l_{sc}^2``.

```yaml
procedure: iDFT

geometry:
  coordinate_system: Cartesian
  dimensions: [30.0]
  bin_width: [0.01]
  external_field:
    hard_walls: {dims: [1]}

species:
  - sequence: "AAAAAAAAAAAAAAAAAAAAAAAAA"   # M = 25
    density: 0.0
    fixed: {density: 0.025, segment: [1], position: ["left"]}
  - {sequence: "c", concentration: 0.001, adjustable: true}   # Na+, 1 mM
  - {sequence: "a", concentration: 0.001, adjustable: true}   # Cl-
  - {sequence: "Y", pSpecies: 5.0}                            # H+, pH
  - {sequence: "Z"}                                           # OH-

reactions:
  - {species: ["A", "Y", "B"], coeffs: [-1, +1, +1], pK: 5.22}  # Soft Matter 2021 PAA fit; confirm against the letter
  - {species: ["Y", "Z"],      coeffs: [+1, +1],     pK: 14.0}

monomers:
  A: {diameter: 0.674, valence:  0.0}
  B: {diameter: 0.674, valence: -1.0}
  c: {diameter: 1.0,   valence: +1.0}
  a: {diameter: 1.0,   valence: -1.0}
  Y: {diameter: 1.0,   valence: +1.0}
  Z: {diameter: 1.0,   valence: -1.0}

system: {temperature: 298.15, dielectric_constant: 78.4}
numerical: {damping: 0.01, mixing_max: 0.01, tole: 1e-6}
model: [ideal, TPT1mfmt, TPT1msa, coul]
```

Small-ion diameters above are placeholders of 1 ``l_{sc}``; use the fitted ion sizes for a quantitative comparison.

## Running the titration

```julia
include("src/edit_SoftDFT.jl")
include("routines/adjust_pH.jl")
adjust_pH("paa_brush.yaml"; startZ = 3.0, stopZ = 10.0, stepZ = 0.05, out_root = "pH_sweep")
```

Each pH point restarts from the previous converged fields, and the sweep records the brush height and the average degree of ionization per point. `pac_continuation("paa_brush.yaml")` traces the same curve by arc length.

**PMA.** Use the same input with PMA's pK and segment size (candidates in the warning above), 500 mM salt, and the extra nearest-neighbour term, which enters as an additional bond term between two charged neighbours on top of the `TPT1msa` bond term. Check the sign convention of the Soft Matter pair term against the code before using it.

**PMFT and PDFT comparison.** Dropping `TPT1mfmt`/`TPT1msa` in favour of `mfmt`/`msa` removes the bond cavity term and gives the PMFT-like comparison of the letter (intramolecular correlations removed, all else kept).

## What to look at

| Output | Figure in the letter |
|---|---|
| Average of `total_state_fractions_*.txt` (state ``-1``) against pH | Fig. 1a (PAA), Fig. 2a (PMA): titration curves |
| `total_state_fractions_*.txt` by segment at fixed average ionization | Fig. 1b, 2b: segment-level ionization |
| Pair densities (`calc_density_ij`) summed along the chain | Fig. 3: neighbour pair probabilities |
| `brush_height.txt` against average ionization | SC-iDFT Fig. 3b |
| `rho_segments_*.txt` | SC-iDFT Fig. 4: segment profiles |

Results to expect are summarized on the [Validation](validation.md) page.
