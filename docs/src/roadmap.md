# Roadmap

The plan for SoftDFT comes from the proposal to turn it into open, community cyberinfrastructure for three-dimensional cDFT: a three-year project with three linked aims. Its motivation is that cDFT is mature as theory but has no general, extensible software comparable to GROMACS, LAMMPS or HOOMD-blue for molecular simulation. Existing open codes such as Tramonto and FeOs serve their domains well but hard-wire models or are built around equations of state, not a general field-theoretic cDFT for charged, polymeric and chemically responsive systems.

## Where SoftDFT stands

Already implemented: the full equilibrium pipeline `molecular_system → iLST → geometry → iDFT`; Picard and Anderson solvers; pseudo-arc-length continuation for selected problems; Cartesian geometries in 1D, 2D and 3D; flexible external fields; arbitrary sequences, loop-free architectures and monomer types; general reaction schemes; brushes; bulk phase equilibria; and SC-iDFT in SoftMC.

## Aim 1. A generalized equilibrium cDFT core

**1.1 A documented, modular functional framework.** Extract the latent pattern of the existing functionals (how `TPT1mfmtFunctional` bundles Fourier weights and bulk work arrays, how `eval_mu_functional!` is dispatched, how FFT convolutions are wired) into a small explicit interface: what data a functional owns, which methods it implements (bulk free energy, excess chemical potential, derivatives) and how it joins the iLST/iDFT pipeline. Clean up names and file structure, document each functional's theory and assumptions next to its code, and provide a heavily documented teaching "toy" functional and a worked example of adding an interaction purely through the input file.

**1.2 A geometry-aware core.** Route every geometry-dependent operation (grids, transforms, convolutions, boundary conditions, external fields, integration) through one `CoordSystem` hierarchy so that the solver is identical for Cartesian, cylindrical and spherical coordinates in 1, 2 or 3 dimensions, with external fields as reusable `AbstractExternalField` components configured from the input file.

**1.3 Validation and regression testing.** A benchmark gallery across models, geometries and dimensions (charged and neutral hard spheres, simple brushes, weak polyelectrolytes in slits) with reference data from other codes, analytic results and validated SoftDFT runs, run automatically in continuous integration, including 1D against 3D cross-checks of the same physics.

## Aim 2. Advanced workflows and time-dependent capabilities

**2.1 Parameter scans and continuation as first-class workflows.** Specify scans from the input file ("scan pH from 2 to 12 with PAC and these step controls", "trace brush height against grafting density"), with standard outputs for titration curves and adsorption isotherms and a choice between conservative and aggressive step control.

**2.2 Phase equilibria and transition paths.** Couple iLST bulk equations of state with iDFT to find coexistence (for example coacervate and supernatant) under constraints such as pH or salt, then use the coexisting phases as the boundary conditions for interfacial calculations: interfacial tension, adsorption, additives such as surfactants, wetting and capillary evaporation. Use dual numbers and automatic differentiation (ForwardDiff.jl, ReverseDiff.jl) so that chemical potentials, spinodals, critical points, response functions and continuation Jacobians come from the free energy without hand-derived derivatives. Add a string-method workflow on the cDFT free-energy landscape for transitions between metastable structures.

**2.3 Dynamic DFT and transport.** Evolve the segment densities in time with the equilibrium functionals,

```math
\frac{\partial\rho_{i,k}(\mathbf{r},t)}{\partial t}=\nabla\cdot\Big[D_{i,k}\,\rho_{i,k}(\mathbf{r},t)\,\nabla\beta\mu_{i,k}(\mathbf{r},t)\Big]+R_{i,k}(\mathbf{r},t),
```

where ``R_{i,k}`` implements local state transitions (acid–base reactions) consistent with detailed balance in the iDFT free energy, so that conformation and internal states relax together. Couple to Nernst–Planck transport and, in the Stokes regime, to hydrodynamic DFT for flow-coupled interfacial problems.

!!! note "Reconstructed equation"
    The time-dependent equation in the proposal was lost in conversion; the form above is the standard dynamic DFT continuity equation with the reaction term the proposal describes.

## Aim 3. Cyberinfrastructure, documentation and community

- **Software engineering and FAIR practice**: a public GitHub repository with feature branches, review and continuous integration; coverage tracking; structured YAML/JSON inputs and standard outputs such as NetCDF; versioned, DOI-tagged releases archived on Zenodo and linked to publications.
- **Layered documentation**: quick-start guides, user manuals for models, reactions, geometries, functionals and fields, and developer documentation for adding functionals, fields, geometries and workflows. Jupyter notebooks and scripts that reproduce the key test problems. This site is the start of that documentation.
- **Teaching**: SoftDFT workflows in graduate and advanced undergraduate courses at NMSU and UCR.
- **Community**: annual virtual workshops, GitHub Issues and Discussions, external collaborators as early adopters, and usage metrics (downloads, issues, pull requests, citations).

## Performance

GPU kernels through CUDA.jl, sharing code paths with the CPU, for FFT convolutions, Poisson solves and dynamic DFT time stepping, so that large three-dimensional and time-dependent systems become routine on laptops, clusters and cloud resources.

## Models to add

From the proposal and the papers: Gaussian and worm-like chain connectivity; association and hydrogen bonding; the Gillespie reference-fluid MSA and the local electric potential term of the 2021 SI; long-range intrachain correlations in iDFT through a Gibbs–Bogoliubov variational correction with iDFT as the reference; cylindrical and spherical geometries; and a full three-dimensional SC-iDFT.

## Licensing

The proposal plans a GPLv3 release; the current repository is MIT-licensed. The license should be settled before the first tagged release.
