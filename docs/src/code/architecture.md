# Architecture

SoftDFT mirrors the structure of the theory. Each stage of the calculation is a module that builds one immutable top-level object, and every physical contribution is a type that plugs into a registry and is selected by name in the input file.

## Pipeline and objects

```
input.yaml ─► molecular_system(dataset) ─► MolecularSystem
                        │
                        ▼
              setup_iLST + eval_bulkstate ─► IsingLST {molsys, bulk::BulkState, numerics}
                        │
geometry_system(dataset) ─► CartesianGrid{D}
                        │
                        ▼
      setup_iDFT(dataset, bulk_system, geom) ─► IsingDFT {bulk_system, geometry, fields, functionals, coulomb, numerics}
                        │
                        ▼
      eval_inhomogeneous ─► solver_dft (Anderson) ─► call_analysis (files)
                        │
                        ▼
      setup_scmf(dataset, dft_system) ─► SingleChainMeanField {dft_system, configuration, densityfield, lambda_K, functionals, solver_temps, numerics}
```

| Object | Holds | Defined in |
|---|---|---|
| `MolecularSystem` | `configurations` (one `ConfigurationStruct` per species), `properties::PropertiesStruct`, `constants::ConstantsStruct` | `molecular_system/structures/MolecularSystem.jl` |
| `ConfigurationStruct` | `species_model` (`freely_jointed`, `monomerbead`), `sequence`, `states`, `topology::TopologyStruct`, `state_family` | `ConfigurationStruct.jl` |
| `PropertiesStruct` | monomer properties (`diameters`, `valences`, `delta_muH`), `pairs`, `species`, `system` (`bjerrum_length`, …), `reactions`, `bond_types`, `fe_model` | `PropertiesStruct.jl` |
| `IsingLST` | `molsys`, `bulk::BulkState`, `numerics` | `iLST/structures/IsingLST.jl` |
| `BulkState` | `rho::BulkDensities`, `mu_species`, `lambda`, `mu_ex`, `mu_ex_seg`, `lng`, `Xi`, `Pressure`, `Psi`, `fe_model` (tuple of models), `evaluation`, `net_charge` | `BulkState.jl` |
| `BulkDensities` | `species`, `segments[u][state, segment]`, `pairs[u][s_j, j, s_i, i]`, `beads`, `bonds` | `BulkDensities.jl` |
| `CartesianGrid{D}` | `dimensions`, `bin_width`, `NP`, `periodic`, `mirrored`, `offset`, `total_charge`, `external_field`, `features` | `geometry/structures/Cartesian.jl` |
| `IsingDFT` | `bulk_system`, `geometry`, `fields::SpatialFields`, `functionals` (tuple), `coulomb`, `numerics` | `iDFT/structures/IsingDFT.jl` |
| `SpatialFields` | `rho_K::DensityFields`, `excess::ExcessFields`, `fourier::FourierCache`, `fixed` | `SpatialFields.jl` |
| `DensityFields` | `beads`, `bonds`, `simulated`, `segments` | `DensityFields.jl` |
| `ExcessFields` | `lambda_K`, `mu_ex_K`, `lng_K`, `Ext`, `trapez`, `Psi`, `PsiC` | `ExcessFields.jl` |
| `FourierCache` | FFT plans and work arrays (`rho_beads_hat`, `rho_bonds_hat`, `mu_ex_hat`, `lng_hat`, `surf_hat`, `weight_bonds_hat`, `f_hat`) | `FourierCache.jl` |
| `SingleChainMeanField` | the `IsingDFT`, chain configurations, sampled densities, field, functionals, work arrays, `scmfNumerics` | `SoftMC/scmf/structures/SCMF.jl` |

Array layouts: a bead field is `(NP..., n_monomer_types)`, a bond field `(NP..., 2, n_bond_types)` with the second index the end of the bond, and a segment density `(NP..., n_states, n_segments)` per species. Every field is in reduced units with ``\beta`` absorbed.

## Design principles

**Registries and multiple dispatch.** Free-energy models (bulk) and functionals (inhomogeneous) are types registered under a symbol:

```julia
register_model(:TPT1mfmt, TPT1MFMTFreeEnergy)        # iLST/free_energy/Abstract_Types/model_registry.jl
register_functional(:TPT1mfmt, TPT1mfmtFunctional)   # iDFT/functionals/Abstract_Types/functional_registry.jl
```

The `model:` list in the input is looked up in these registries; the solver iterates over the resulting tuple and dispatches `chemical_potential!` (bulk) or `eval_mu_functional!` (inhomogeneous) on each element's type. Switching models needs no change to the solver, and adding one needs no change outside its own file. The Coulomb model has its own small registry (`coulomb_registry`, `:coul => CoulombFFT`) because it is solved through Poisson's equation, not as a local functional.

**Geometry as a type.** Every grid operation, from Fourier kernels to wall placement and propagator normalization, dispatches on `CoordSystem` (`CartesianCoord`, `CartesianGrid{D}`). External fields are `AbstractExternalField` subtypes (`ExtHardWalls`, `ExtChargedWalls`, `ExtPointChargeWalls`, `ExtSquareWellWalls`, `ExtInputExt`) with an `eval_External` method each; `eval_external_field` loops over them.

**Species models.** `freely_jointed` and `monomerbead` select how densities, propagators and partition functions are computed; `AnalyticalEval` and `SimulationEval` select whether a species is handled by propagators or by SoftMC sampling.

**One nonlinear solver interface.** iLST, iDFT, SCMF and continuation all call `solver_function(solver_type, problem_data, objective_function, solution_variables, numerics, constraints)`, where `solution_variables` is a tuple of arrays updated in place.

## The iDFT evaluation in one call

`objective_dft(bulk_system, geometry, fields, functionals, coulomb)`:

1. `eval_spatial_density!`: one-body potentials, propagators, pair and segment densities for every species;
2. `update_spatial_structures!`: bead and bond densities;
3. `eval_rho_hat!`: their Fourier transforms;
4. `eval_mu_functionals`: ``\mu^{ex}`` and ``\overline{\ln y}`` from every functional;
5. `solve_coulomb`: ``\psi`` and the neutrality shift.

It returns `(mu_ex_K, lng_K, Psi, PsiC)`, the next iterate of exactly the arrays that `solver_dft` passes as solution variables.

## Modules and files

| Module | Folder | Entry point |
|---|---|---|
| Molecular system | `src/molecular_system/` | `molecular_system(input_file or dataset)` |
| Geometry | `src/geometry/` | `geometry_system(input_file or dataset)` |
| Nonlinear solvers | `src/NonlinearSolvers/` | `solver_function`, `solve` |
| Bulk (iLST) | `src/iLST/` | `iLST(input_file or dataset or IsingLST)` |
| Inhomogeneous (iDFT) | `src/iDFT/` | `iDFT(input_file)` |
| Phase equilibria | `src/phase_equilibria/` | `phase_equilibria(input_file)` |
| Parameter sweeps | `routines/` | `adjust_pH`, `adjust_distancesZ` |
| SC-iDFT | `SoftMC/scmf/` | `SCMF(input_file)` |

See the [Source map and API](api.md) for every file.
