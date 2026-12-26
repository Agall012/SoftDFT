# Weak polyelectrolyte complex coacervation

This example computes the phase behaviour of complex coacervates of a strong
polycation with a strong polyanion or with a weak polyacid, all chains of
``M = 25`` segments, with the bulk Ising liquid-state theory and the long-range
intrachain correlations of [`LRmsa`](../theory/long_range.md). It reproduces
the results of the earlier Fortran coacervation code.

The model: segments, salt ions and ``\mathrm{H^+}``/``\mathrm{OH^-}`` are hard
spheres of diameter ``\sigma = 0.5`` nm in a dielectric continuum
(``\varepsilon_r = 80``, ``T = 298.15`` K, ``\ell_B = 1.43\,\sigma``); the
polyacid has ``\mathrm{p}K_a = 4.756``. The free energy is
`ideal + TPT1mfmt + TPT1msa + LRmsa`; leaving out `LRmsa` keeps the bonded
neighbours only.

## Running it

```bash
julia --project=<env> validation/coacervation/run_coacervation.jl validation/coacervation/data
python validation/coacervation/plot_coacervation.py validation/coacervation/data
```

`run_coacervation.jl` takes the parts to run as extra arguments (`strong`,
`twobody`, `titration`, `weak`, or `weak=<pH>` for one pH) so that they can run
in separate processes; the weak binodals take a few minutes per pH. The inputs
are in `SoftDFT/test/coacervation/inputs/`. The results in
`validation/coacervation/data/` are the output of this script.

![Coacervation results](../assets/coacervation.png)

## What is computed

1. **Strong polycation/polyanion binodals**, with all intrachain pairs and with
   bonded neighbours only (`coacervate_strong_LR.yaml`). The control is the
   salt cation density of the polymer-poor phase; the two polymers have equal
   midpoint densities. The long-range correlations almost double the critical
   salt: ``\rho_+ = 0.0664\,\sigma^{-3}`` (0.88 M) against ``0.0369\,\sigma^{-3}``
   with neighbours only.
2. **Two-body intrachain energy** of the end segment of a single polycation
   against ionic strength (`polycation_salt.yaml`): with every other segment of
   the chain and with its bonded neighbour only.
3. **Titration of a single weak polyacid** in 1 mM salt (`polyacid_titration.yaml`,
   0.1 mM of segments), and the ionization of each segment at a given mean
   ionization. The long-range repulsion shifts the titration curve by about one
   pH unit and makes the chain ends more ionized than the middle.
4. **Polycation + weak polyacid binodals at fixed pH** (`coacervate_weak_LR.yaml`):
   the degree of ionization and the persistence length of the polyacid in the
   dense and the dilute phase, against the salt in the polymer-rich phase. The
   polymer-rich phase is at zero electrostatic potential, so the pH is that of
   the polymer-rich phase (`alpha_potential_zero: true`), as in the original
   code. The polyacid is more ionized and more compact in the dense phase.

## Notes on the weak binodals

With the salt of the polymer-rich phase as control, the binodal has a largest
value of that salt beyond which the trace turns back. The original scan stopped
there, and the curves here end there too. Past that point the tracer follows
two-phase solutions whose separation shrinks slowly while the tie-line midpoint
stays locally stable; these are most likely an artifact of the small
Gibbs–Duhem inconsistency of the LRmsa ionization field with charge regulation
(see [Consistency](../theory/long_range.md#Consistency)) rather than a
critical point.
