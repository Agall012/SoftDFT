# Validation against published results

These are the benchmarks that the method papers report. They set what SoftDFT and SoftMC should reproduce, and they are the natural first entries of the regression gallery planned in the [Roadmap](../roadmap.md). The letter and SC-iDFT figures are described in words. The topical review's brush figures are reproduced from the author's data.

## iDFT against experiment: PAA brush (letter, Fig. 1)

- **Titration.** For a PAA brush (25 segments, 0.1 chains/nm²) in 1 mM and 500 mM NaCl, iDFT reproduces the measured degree of ionization against pH (Ferrand-Drake del Castillo, Hailes and Dahlin, 2020) at both salt concentrations. PMFT, which drops the intrachain correlation of neighbouring ionization, deviates visibly, even at 500 mM, so the coupling of ionization and intrachain correlation is not just neighbour electrostatics that salt screens away. Chain length and grafting density were not reported by the experiment and were set to typical values; ionization is insensitive to chain length except in dilute conditions.
- **Segment-level ionization.** At average ionizations of 0.1 to 0.9, both theories ionize the exterior of the brush more than the interior, but iDFT gives a more gradual rise towards the free end, a sharp increase of the end segment (it has one neighbour, so less repulsion) and a small oscillation next to it. PMFT misses both, in line with Monte Carlo simulations of bulk weak polyelectrolytes (Uhlík et al., 2014).

## iDFT, PDFT and PMFT: PMA brush (letter, Figs. 2–3)

- **Titration.** At 500 mM, only iDFT gives the plateau of the strongly correlated polyacid. PDFT captures some resistance to charging but underpredicts ionization below 50% and overpredicts above; the iDFT and PDFT curves cross near half ionization, as in the nearest-neighbour site-binding model and its mean-field approximation (Koper and Borkovec, 2010). PMFT deviates throughout.
- **Segment level.** At half ionization PMA shows correlation over the whole chain, with the end segment more than five times as likely to be ionized as its neighbour.
- **Pair probabilities.** For PAA, iDFT and mean-field pair probabilities differ little. For PMA, iDFT strongly favours pairs with exactly one charge, and at half ionization there are essentially no two consecutive charged (or neutral) segments.

## iDFT against simulation (topical review, Figs. 6–7)

A polyacid brush (``N=25``, freely jointed tangent spheres, segment diameter 0.355 nm, ``\mathrm{p}K_a=4.0``) on an uncharged wall in NaCl, compared with grand-reaction Monte Carlo combined with molecular dynamics (GRxMC; soft repulsion, FENE bonds). The curves below are drawn from the author's figure data, stored in the repository under `validation/data/` with a manifest and a [README](https://github.com/Agall012/SoftDFT/tree/main/validation).

![Degree of ionization against pH at 0.79 and 0.079 chains/nm² for 0.05, 5.0 and 500 mM NaCl: iDFT with and without the intrachain term against GRxMC](../assets/review_titration.svg)

- At **high grafting density**, iDFT with ``F^{\mathrm{ch}}`` matches the simulated ionization over the whole pH range at every salt. Without ``F^{\mathrm{ch}}`` the curve shifts to lower pH by about 0.3 units and agrees only at low ionization.
- At **low grafting density**, iDFT reaches half ionization about 0.35 pH units before the simulation. The review attributes this to the nearest-neighbour closure, which misses long-range intrachain repulsion when there is too little charge in the brush to screen it. Dropping ``F^{\mathrm{ch}}`` nearly triples the error.

The table gives the pH at half ionization and the root-mean-square difference in ``\alpha`` from GRxMC at the GRxMC points, computed by `validation/scripts/compare_titration.py --reference`.

| Grafting (chains/nm²) | NaCl (mM) | pH at ``\alpha=0.5``: iDFT with ``F^{\mathrm{ch}}`` | without | GRxMC | RMS ``\Delta\alpha``: with | without |
|---|---|---|---|---|---|---|
| 0.79 | 0.05 | 8.83 | 8.56 | 8.87 | 0.008 | 0.058 |
| 0.79 | 5.0 | 6.92 | 6.62 | 6.97 | 0.009 | 0.064 |
| 0.79 | 500 | 5.08 | 4.79 | 5.13 | 0.009 | 0.064 |
| 0.079 | 0.05 | 8.03 | 7.55 | 8.37 | 0.051 | 0.143 |
| 0.079 | 5.0 | 6.08 | 5.58 | 6.44 | 0.055 | 0.150 |
| 0.079 | 500 | 4.43 | 4.00 | 4.76 | 0.054 | 0.143 |

The data also cover 0.01, 1 and 100 mM, with the same pattern.

![Segment concentration against distance from the wall at 5.0 mM and pH 2.0, 6.5 and 11.0, iDFT against GRxMC, at 0.79 and 0.079 chains/nm²](../assets/review_profiles.svg)

- **Density profiles** at 5.0 mM: iDFT brushes are thinner than simulated. They are close for the nearly neutral brush at pH 2.0 and differ more as charge grows at pH 6.5 and 11.0, for the same reason and because iDFT lacks self-avoidance. iDFT also shows packing layers next to the wall that the soft-repulsion simulation does not.
- **Cost**: about 5–10 minutes on one CPU core per state point for iDFT, against 12–24 hours on six cores for the simulations.

### Using these data as regression tests

`validation/inputs/` has a SoftDFT input for each figure curve (two grafting densities, three salts, with and without ``F^{\mathrm{ch}}``). Run one with `pac_continuation`, then compare its `summary_brush_alpha.csv` with the reference:

```bash
python3 validation/scripts/compare_titration.py \
    --run <output folder>/summary_brush_alpha.csv \
    --against validation/data/titration/idft_with_Fch_graft0.1975_salt5mM.csv --tol 0.02
```

The script exits with status 1 when the RMS difference exceeds the tolerance. The inputs assume small ions as large as a segment and a 30 ``l_{sc}`` box, since the review does not state either; if the original runs used other values, a small offset is expected. A CI job (`ValidationData.yml`) checks only that the data files are intact; it does not run SoftDFT.

## SC-iDFT (SC-iDFT manuscript and proposal)

- **Against iDFT** (``M=25``, 10 mM): at 0.10 chains/nm² SC-iDFT ionizes later and swells more; at 1.00 chains/nm² they agree on ionization, because counterions screen intrachain repulsion. SC-iDFT is thicker even for the neutral brush, through self-avoidance; the thickness ratio falls with charge.
- **Against experiment**: SC-iDFT reproduces the PAA brush titration at 1 and 500 mM semi-quantitatively (SC-iDFT SI, Fig. S1).
- **Against simulation**: titration curves of a weak polyelectrolyte brush at several salt concentrations from SC-iDFT are nearly indistinguishable from MD + G-RxMC, and SC-iDFT stays reliable in dilute systems where G-RxMC has finite-size problems (proposal, Fig. 1).
- **Structure**: the fully charged brush stretches to about 75% of its contour length; at 1.00 chains/nm² segment profiles show nearly discrete layers (rod-like chains); at very low grafting density the ions are unaffected by the chains.
- **Relaxation**: ionization relaxes much faster than conformation; regrowth moves speed up conformational relaxation.

## Internal checks in the code

- `contact_value_theorem` (`cvt.txt`): the wall contact densities against the bulk pressure and the surface-charge term.
- Bulk limit: far from the wall, every density should return to its iLST value, and with the vector weights vanishing MFMT reduces to BMCSL.
- `error_log.txt`: the residual history, for convergence.
