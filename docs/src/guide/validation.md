# Validation against published results

These are the benchmarks that the method papers report. They set what SoftDFT and SoftMC should reproduce, and they are the natural first entries of the regression gallery planned in the [Roadmap](../roadmap.md). Figures are described in words; numerical data is not reproduced here.

## iDFT against experiment: PAA brush (letter, Fig. 1)

- **Titration.** For a PAA brush (25 segments, 0.1 chains/nm²) in 1 mM and 500 mM NaCl, iDFT reproduces the measured degree of ionization against pH (Ferrand-Drake del Castillo, Hailes and Dahlin, 2020) at both salt concentrations. PMFT, which drops the intrachain correlation of neighbouring ionization, deviates visibly, even at 500 mM, so the coupling of ionization and intrachain correlation is not just neighbour electrostatics that salt screens away. Chain length and grafting density were not reported by the experiment and were set to typical values; ionization is insensitive to chain length except in dilute conditions.
- **Segment-level ionization.** At average ionizations of 0.1 to 0.9, both theories ionize the exterior of the brush more than the interior, but iDFT gives a more gradual rise towards the free end, a sharp increase of the end segment (it has one neighbour, so less repulsion) and a small oscillation next to it. PMFT misses both, in line with Monte Carlo simulations of bulk weak polyelectrolytes (Uhlík et al., 2014).

## iDFT, PDFT and PMFT: PMA brush (letter, Figs. 2–3)

- **Titration.** At 500 mM, only iDFT gives the plateau of the strongly correlated polyacid. PDFT captures some resistance to charging but underpredicts ionization below 50% and overpredicts above; the iDFT and PDFT curves cross near half ionization, as in the nearest-neighbour site-binding model and its mean-field approximation (Koper and Borkovec, 2010). PMFT deviates throughout.
- **Segment level.** At half ionization PMA shows correlation over the whole chain, with the end segment more than five times as likely to be ionized as its neighbour.
- **Pair probabilities.** For PAA, iDFT and mean-field pair probabilities differ little. For PMA, iDFT strongly favours pairs with exactly one charge, and at half ionization there are essentially no two consecutive charged (or neutral) segments.

## iDFT against simulation (topical review, Figs. 6–7)

A polyacid brush (``N=25``, freely jointed tangent spheres, segment diameter 0.355 nm; the review fixes a parameter at 4.0 whose symbol was lost, most likely ``\mathrm{p}K_a``) compared with Grand-Reaction Monte Carlo combined with molecular dynamics (soft repulsion, FENE bonds):

- At **high grafting density**, iDFT matches the simulated degree of ionization nearly quantitatively over the whole pH range at three salt concentrations. A version without intrachain correlations deviates systematically and agrees only at low ionization.
- At **low grafting density**, iDFT's titration curve is steeper than the simulation's: the nearest-neighbour closure misses long-range intrachain repulsion when there is too little charge in the brush to screen it.
- **Density profiles**: iDFT brushes are slightly thinner than simulated, close for the neutral brush (pH 2) and increasingly so as charge grows (pH 6.5 and 11), for the same reason, plus the missing self-avoidance.
- **Cost**: about 5–10 minutes on one CPU core per state point for iDFT, against 12–24 hours on six cores for the simulations.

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
