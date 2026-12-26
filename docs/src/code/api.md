# Source map and API

## Public entry points

| Function | Returns | What it does |
|---|---|---|
| `molecular_system(input_file::String)` | `MolecularSystem` | Checks the YAML for duplicate keys (`check_yaml`), then builds the system |
| `molecular_system(dataset::Dict)` | `MolecularSystem` | Builds the system from a parsed dataset (`setup_molsys`) |
| `iLST(input_file::String)` / `iLST(dataset::Dict)` | `IsingLST` | Sets up and solves the bulk state |
| `iLST(bulk_system::IsingLST)` | `IsingLST` | Re-solves an existing bulk object (after changing a parameter) |
| `geometry_system(input_file or dataset)` | `CartesianGrid{D}` | Builds the grid and external fields |
| `iDFT(input_file::String)` | `IsingDFT` | iLST, geometry, `setup_iDFT`, `eval_inhomogeneous` (solve and write analysis) |
| `phase_equilibria(input_file[, save_file])` | `PhaseEquilibria` | Two-phase coexistence and binodal to the critical point (`binodal.csv` and `binodal_critical.csv` by default) |
| `pac_continuation(input_file)` | | Pseudo-arc-length continuation in pH |
| `pac_continuation_graft(input_file)` | | Continuation in grafting density |
| `adjust_pH(input; startZ, stopZ, stepZ, out_root)` | | Natural pH sweep with restarts (`routines/adjust_pH.jl`) |
| `adjust_distancesZ(input; startZ, stopZ, stepZ, errP, out_root)` | | Wall-separation sweep (`routines/adjust_distanceZ.jl`) |
| `SCMF(input_file[, old_system or config_file])` | `SingleChainMeanField` | SC-iDFT, optionally restarted from a previous run or a saved configuration |

## Extension interfaces

| Interface | Methods to implement |
|---|---|
| Bulk free-energy model `<: ExcessFreeEnergy` | `construct_free_energy(::Type, rho::BulkDensities)`, `free_energy(molsys, bulk, model)`, `chemical_potential!(molsys, bulk, model)`; register with `register_model` |
| iDFT functional `<: AbstractFunctional` | `construct_functional(::Type, molsys, bulk, geometry)`, `eval_mu_functional!(bulk_system, fields, f)`, `eval_fe_functional(bulk_system, geometry, fields, f)`; register with `register_functional` |
| External field `<: AbstractExternalField` | `cartesian_features(features, data, ::Val{:name})` (setup), `eval_External(molsys, geometry, fields, f)`, optionally `contact_value_theorem` |
| Nonlinear solver `<: AbstractNonlinearSolver` | `solver_function(::MySolver, problem_data, objective, solution_variables, numerics, constraints)` |
| SoftMC functional | `construct_functional`, `eval_two_body_terms!`, `eval_mu_functional!(bulk_system, fields, geometry, configuration, f)`, `calculate_E_LR(u, config, dft_system, f)` |

## File map

### `src/molecular_system/`

| File | Contents |
|---|---|
| `molecular_system.jl` | Entry point |
| `setup/setup_molsys.jl` | `setup_molsys`: species, reactions, state families, monomers, pairs, constants, configurations |
| `setup/io/check_yaml.jl` | Duplicate-key check |
| `setup/configurations/parse_topology.jl` | Sequence string → `TopologyStruct` (tree, levels, bonds, paths) |
| `setup/configurations/process_configs.jl`, `process_bonds.jl` | Configurations and bond types |
| `setup/configurations/species_model/freely_jointed.jl` | Maximum inter-segment distances by BFS |
| `setup/species/chemistry/parse_species.jl`, `parse_reactions.jl` | Input validation |
| `setup/species/chemistry/state_families.jl` | State families and neutralizer roles |
| `setup/species/properties/assign_delta_muH.jl` | ``\Delta\mu^H`` from pK and pSpecies |
| `setup/species/properties/process_monomers.jl`, `process_pairs.jl`, `assign_species_charge.jl` | Monomer and pair properties |
| `setup/core/` | Constants, temperature, dielectric constant, Bjerrum length, unit conversions |
| `structures/` | `MolecularSystem`, `ConfigurationStruct`, `PropertiesStruct`, `TopologyStruct`, `ReactionStruct`, `ConstantsStruct` |

### `src/iLST/`

| File | Contents |
|---|---|
| `iLST.jl`, `setup/setup_iLST.jl` | Entry point and setup |
| `free_energy/ideal/ideal.jl` | Ideal gas |
| `free_energy/excluded_volume/mfmt.jl`, `TPT1mfmt.jl` | BMCSL/MFMT and TPT1 hard-sphere chain |
| `free_energy/electrostaticcorrelations/msa.jl`, `TPT1msa.jl`, `bimsa.jl` | MSA, TPT1-MSA bond term, binding MSA |
| `free_energy/coulomb/coulomb.jl` | Galvani potential |
| `free_energy/short_range_interactions/square_well.jl` | Square well |
| `species_model/freely_jointed/` | Bulk propagators, partition function, densities, ``\mu`` |
| `species_model/monomerbead/` | The same for single beads |
| `evaluation/objective/` | Residuals, Anderson solver, charge balance, density update |
| `evaluation/analysis/` | Chemical potentials, pressure, free energy, summary |

### `src/iDFT/`

| File | Contents |
|---|---|
| `iDFT.jl`, `setup/setup_iDFT.jl`, `setup/setup_steps/` | Entry, fields, functionals, Coulomb, fixed segments, guess, numerics |
| `functionals/excluded_volume/mfmt.jl`, `TPT1mfmt.jl` | Inhomogeneous MFMT and TPT1 |
| `functionals/electrostaticcorrelations/msa.jl`, `TPT1msa.jl` | Shell-averaged MSA and TPT1-MSA |
| `functionals/short_range_interactions/square_well.jl` | Square-well functional |
| `coulomb/` | `CoulombFFT`, Poisson solver, neutrality shift |
| `coordinate_system/Cartesian/fourier_transforms/` | Analytic Fourier kernels, bond kernel, density transforms |
| `coordinate_system/Cartesian/species_model/freely_jointed/` | Child and parent propagators, densities, tethered segments |
| `coordinate_system/Cartesian/external_fields/` | `eval_External` for each field |
| `coordinate_system/Cartesian/utilities/` | Mirroring and spectral filter |
| `evaluation/objective/` | `objective_dft`, `solver_dft`, one-body potential |
| `evaluation/analysis/` | Grand potential, ionization, brush height, adsorption, contact theorem, output, restarts |

### `src/NonlinearSolvers/`

| File | Contents |
|---|---|
| `fixed_point/AndersonMixing.jl`, `PicardMixing.jl` | Fixed-point solvers |
| `residual/AndersonResidual.jl`, `PicardResidual.jl` | Residual solvers |
| `continuation/` | Pseudo-arc-length continuation |
| `core/helpers/` | Flatten and apply solution tuples, mixing |

### `src/phase_equilibria/`

`setup/setup_peq.jl` builds the coexistence problem; `structures/PhaseEquations.jl` defines its equations (`MuEqual`, `PressureEqual`, `ChargeNeutralityAlpha`, `LeverRule`, `LogSeparation`, …); `evaluation/` solves it, traces binodals and tests stability. Main functions:

| Function | Purpose |
|---|---|
| `setup_phase_equilibria(dataset)` | Build a `PhaseEquilibria` from a parsed input |
| `solve_phase_equilibria!(peq)` | Newton / Levenberg–Marquardt with line search and residual homotopy; throws `PhaseEquilibriaConvergenceError` when not converged |
| `find_coexistence!(peq)` | Non-trivial solution at the input conditions (direct, free-energy descent, separation homotopy) |
| `trace_binodal!(peq)` | Binodal to the critical point; returns `(points, critical, peq_final)` |
| `continue_binodal!(peq; ds, nsteps)` | Earlier interface, now calls `trace_binodal!` |
| `stability_analysis(phase)` | Smallest eigenvalue and softest mode of the constrained Hessian |
| `check_coexistence_stability(peq)`, `spinodal_along(...)` | Stability of coexisting phases; spinodal on a composition path |
| `check_gibbs_duhem(phase)` | Thermodynamic consistency of the bulk model |
| `trace_pSpecies!(dataset, species, values)` | Coexistence along a sequence of pSpecies (pH) values |

See [Phase equilibria](../theory/phase_equilibria.md).
