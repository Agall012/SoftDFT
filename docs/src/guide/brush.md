# Weak polyacid brush titration (PAA and PMA)

This example reproduces the setting of the iDFT letter: a brush of weak polyacid chains grafted to a planar hard wall in aqueous NaCl, titrated by changing pH.

## The two polymers

- **Poly(acrylic acid), PAA**, is weakly correlated: neighbouring acid groups barely influence each other's ionization. Segment diameter 3.37 Å.
- **Poly(maleic acid), PMA**, is strongly correlated: in bulk its titration curve has a plateau, because the half-charged chain consists of alternating charged and neutral groups and further charging must overcome the repulsion of two charged neighbours. Its stereochemistry is approximated by an additional repulsion between consecutive charges.

Molecular parameters for both come from fits to bulk titration (Gallegos, Ong and Wu, Soft Matter 2021), with salt, proton and hydroxide parameters as in that work.

| Setting | Letter (Figs. 1–3) | SC-iDFT (Figs. 2–5) |
|---|---|---|
| Chain length ``M`` | 25 | 25 |
| Grafting density | 0.1 chains/nm² | 0.10 and 1.00 chains/nm² (0.025 and 0.25 per ``l_{sc}^2``) |
| Salt | 1 mM and 500 mM NaCl (PAA); 500 mM (PMA) | 10 mM |
| Wall | Uncharged hard wall | Uncharged hard wall |

!!! warning "Values lost in conversion"
    The intrinsic pK values of PAA and PMA and the size of PMA's extra nearest-neighbour repulsion were symbols in the letter and did not survive the text conversion. They need to be filled in from the published letter before these inputs reproduce its figures. The `pK: 4.25` below is the value in the repository's `test_input.yaml`, not a confirmed paper value.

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
  - {species: ["A", "Y", "B"], coeffs: [-1, +1, +1], pK: 4.25}  # see warning above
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

**PMA.** Use the same input with PMA's pK and diameter, 500 mM salt, and the extra nearest-neighbour repulsion, which enters as an additional bond term between two charged neighbours on top of the `TPT1msa` bond term.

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
