# SoftDFT

**SoftDFT** is a Julia package for classical density functional theory (cDFT) of soft matter, built around **Ising density functional theory (iDFT)**: a polymer DFT in which every segment carries an internal state (for example protonated or deprotonated) alongside its position. **SoftMC** is its companion single-chain Monte Carlo code, which replaces the analytical chain propagators with sampled chain configurations and gives the **single-chain-in-Ising-density-functional-theory (SC-iDFT)** method.

These pages document both programs from the statistical mechanics up to the source files, so that a reader can follow every step from the grand potential to the line of Julia that evaluates it.

!!! note "Status of this documentation"
    This site documents SoftDFT version 0.1.0 and the SoftMC `scmf` code as supplied in December 2026. Where an equation in the papers was lost in file conversion and had to be rebuilt from the supporting information or from the code, the page says so, and every such case is listed in [Reconstruction notes](notes.md).

## What the programs compute

SoftDFT solves the equilibrium structure and thermodynamics of mixtures of chain molecules and small ions in which segments can change their chemical state. The central example is a **weak polyelectrolyte**: a chain of acidic or basic groups whose charge depends on pH, salt and the local environment. Charge regulation, chain conformation and the electrostatic environment are solved together and self-consistently.

The calculation runs as a pipeline:

```
input.yaml
   │
   ▼
molecular_system ──► iLST (bulk) ──► geometry ──► iDFT (inhomogeneous) ──► observables
                                                     │
                                                     └──► SoftMC: SCMF / SC-iDFT
```

1. **`molecular_system`** reads the species, their segment sequences and architectures, the monomer types and their state families, and the reactions that connect states.
2. **`iLST`** (Ising liquid-state theory) solves the bulk reservoir: densities, excess chemical potentials, state probabilities and the chemical potential of every species, with electroneutrality enforced.
3. **`geometry_system`** builds the grid and the external fields (hard walls, charged walls, square-well walls, user-supplied potentials).
4. **`iDFT`** solves the Euler–Lagrange equations for the state-resolved segment densities in the external field, by FFT-based convolutions, propagator recursions and Anderson-accelerated iteration.
5. **`SCMF`** in SoftMC couples iDFT to single-chain Monte Carlo: chains are sampled in the iDFT field, and the field is recomputed from the sampled chains, which brings in long-range intrachain correlations and self-avoidance.

## Where to start

- To run something, go to [Installation](guide/installation.md) and the [Quick start](guide/quickstart.md).
- To understand the method, read the [theory overview](theory/overview.md) and continue in order through the Theory pages.
- To work on the code, read [Architecture](code/architecture.md) and the [Source map and API](code/api.md).
- For the brush titration results of the iDFT and SC-iDFT papers, see [Weak polyacid brush titration](guide/brush.md) and [Validation](guide/validation.md).
- For the plans in the SoftDFT cyberinfrastructure proposal, see the [Roadmap](roadmap.md).

## Citing

If you use SoftDFT, please cite the software (see `CITATION.cff`) and the method papers:

- A. Gallegos, G. M. C. Ong and J. Wu, *Ising density functional theory for weak polyelectrolytes with strong coupling of ionization and intrachain correlations*, J. Chem. Phys. **155**, 241102 (2021).
- A. Gallegos, M. Müller and J. Wu, *Single-chain simulation of Ising density functional theory for weak polyelectrolytes* (SC-iDFT).
- A. Gallegos, G. M. C. Ong and J. Wu, *Thermodynamic non-ideality in charge regulation of weak polyelectrolytes*, Soft Matter **17**, 9221 (2021).

## License

SoftDFT is released under the MIT License (see `LICENSE`).
