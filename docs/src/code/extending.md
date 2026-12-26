# Extending SoftDFT

Adding physics means adding a type and its methods in one file, and registering it. The solver, FFT machinery and I/O do not change.

## A new bulk free-energy model

```julia
# src/iLST/free_energy/my_term/my_term.jl
struct MyFreeEnergy <: ExcessFreeEnergy
    dPhi :: Vector{Float64}      # per-bead derivative work array
end

construct_free_energy(::Type{MyFreeEnergy}, rho::BulkDensities) =
    MyFreeEnergy(zeros(length(rho.beads)))

function free_energy(molsys::MolecularSystem, bulk::BulkState, m::MyFreeEnergy)
    ρ = bulk.rho.beads
    # return the free-energy density, in kT per l_sc^3
end

function chemical_potential!(molsys::MolecularSystem, bulk::BulkState, m::MyFreeEnergy)
    # add ∂f/∂ρ_i to bulk.mu_ex (per bead type)
    # add bond contributions (ln y) to bulk.lng if the term acts on bonds
end
```

Register it in `iLST/free_energy/Abstract_Types/model_registry.jl`:

```julia
include("../my_term/my_term.jl")
register_model(:myterm, MyFreeEnergy)
```

and list `myterm` under `model:` in the input.

## A matching iDFT functional

```julia
struct MyFunctional{P} <: AbstractFunctional
    weight_fft_K :: Array{Float64, P}   # Fourier kernels on the (mirrored) domain
    model        :: MyFreeEnergy        # reuse the bulk expressions pointwise
end

function construct_functional(::Type{MyFunctional}, molsys, bulk, geometry::CartesianCoord)
    NP_star = compute_full_domain(geometry.NP, geometry.mirrored, geometry.offset)
    # fill kernels with delta_func_fft!, step_func_fft!, ...
end

function eval_mu_functional!(bulk_system::IsingLST, fields::SpatialFields, f::MyFunctional)
    # 1. weighted densities: rho_beads_hat .* kernel, backward FFT
    # 2. pointwise derivative of the free-energy density
    # 3. forward FFT, multiply by kernel, add into fields.fourier.mu_ex_hat
    #    (and into lng_hat for bond terms)
end

eval_fe_functional(bulk_system, geometry, fields, f::MyFunctional) = # total free energy
```

Register in `iDFT/functionals/Abstract_Types/functional_registry.jl` under the same key. `process_functionals` builds every functional whose key is in `model:` and `eval_mu_functionals` calls them in turn.

The pattern of `mfmt.jl` (bulk) and `iDFT/functionals/excluded_volume/mfmt.jl` (inhomogeneous) is the reference to follow: the bulk file holds the closed-form free energy and its derivatives as plain functions of scalars, and the functional calls them at every grid point.

## A new external field

1. Setup: a struct `<: AbstractExternalField` and a method `cartesian_features(features, data, ::Val{:my_field})` in `geometry/setup/coordinate_system/Cartesian/external_fields/`, which reads its input block, marks the affected directions non-periodic if needed and returns the struct.
2. Evaluation: `eval_External(molsys, geometry::CartesianCoord, fields, f::MyField)` in `iDFT/coordinate_system/Cartesian/external_fields/`, which adds to `fields.excess.Ext` (or to `fields.fourier.surf_hat` for fixed charge).
3. Optionally `contact_value_theorem(molsys, geometry, fields, f::MyField)`.

## A new geometry

Subtype `CoordSystem` and provide the geometry-dependent methods that `CartesianCoord` provides today: grid construction, Fourier kernels, propagator normalization (`get_renorm`), mirroring and index maps, `eval_External`, `determine_fixed`. The proposal's Aim 1.2 plans to route every such operation through this interface so the solver is identical for Cartesian, cylindrical and spherical systems.

## Testing a change

The proposal's validation plan (Aim 1.3) is to keep a gallery of reference problems (hard spheres at a wall, simple brushes, weak polyelectrolyte slits) with stored results and to compare every change against them in continuous integration. Until that suite exists, the examples under `src/*/examples/` and the brush inputs on the [brush page](../guide/brush.md) are the natural regression checks: compare `total_state_fractions_*.txt`, `brush_height.txt` and `grand_potential.txt` before and after.
