# ============================================================
# Phase-equilibrium problem definition
# ============================================================
include("PhaseEquations.jl")

"""
    PhaseEquilibriaProblem

Defines the unknowns and equations for a phase-equilibrium problem.

# Fields
- `coexistence_type`: Broad label for the problem, e.g. `:two_phase`
- `alpha_explicit_species`: Species whose densities are explicit unknowns in phase α
- `beta_explicit_species`: Species whose densities are explicit unknowns in phase β
- `shared_unknowns`: Symbols for global/shared unknowns, e.g. `[:w_lever]`
- `equations`: Vector of explicit phase-equilibrium equations
"""
struct PhaseEquilibriaProblem
    coexistence_type      :: Symbol
    alpha_explicit_species:: Vector{String}
    beta_explicit_species :: Vector{String}
    shared_unknowns       :: Vector{Symbol}
    equations             :: Vector{AbstractPhaseEquation}
end

# ============================================================
# Helper functions for counts
# ============================================================

"""
    n_unknowns(problem)

Return the total number of unknowns in the phase-equilibrium problem.
"""
function n_unknowns(problem::PhaseEquilibriaProblem)
    return length(problem.alpha_explicit_species) +
           length(problem.beta_explicit_species) +
           length(problem.shared_unknowns)
end

"""
    n_residuals(problem)

Return the total number of residual equations in the phase-equilibrium problem.
"""
function n_residuals(problem::PhaseEquilibriaProblem)
    n = 0
    for eq in problem.equations
        if eq isa FixedDensityAlpha || eq isa FixedDensityBeta
            continue
        end
        n += 1
    end
    return n
end

# ============================================================
# Convenience display
# ============================================================

function Base.show(io::IO, problem::PhaseEquilibriaProblem)
    println(io, "PhaseEquilibriaProblem:")
    println(io, "  coexistence_type:        ", problem.coexistence_type)
    println(io, "  alpha_explicit_species:  ", problem.alpha_explicit_species)
    println(io, "  beta_explicit_species:   ", problem.beta_explicit_species)
    println(io, "  shared_unknowns:         ", problem.shared_unknowns)
    println(io, "  equations:")
    for eq in problem.equations
        println(io, "    - ", eq)
    end
    println(io, "  n_unknowns:              ", n_unknowns(problem))
    print(io,   "  n_residuals:             ", n_residuals(problem))
end

# ============================================================
# Utilities for resolving species names to indices
# ============================================================

"""
    species_index(molsys, species_name)

Return the index of `species_name` in `molsys.properties.species.species`.
Throws an error if the species is not found.
"""
function species_index(molsys::MolecularSystem, species_name::String)
    species_names = molsys.properties.species.species
    idx = findfirst(isequal(species_name), species_names)
    idx === nothing && error("Species `$species_name` not found in molecular system.")
    return idx
end