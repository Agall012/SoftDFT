# -------------------------------------------------------------------------
# AbstractFreeEnergy.jl
#
# This module defines abstract types for thermodynamic model components
# used in bulk theories (e.g., classical DFT, liquid-state theory, and
# chain-based theories).
#
# Each model contributes a specific Helmholtz free energy term such as 
# ideal entropy, excluded volume, Coulombic interactions, or bonding.
#
# Abstract types enable consistent typing, dispatch, and trait logic.
#
# Key Abstract Types:
# - `AbstractFreeEnergy`: Base class for all bulk thermodynamic models.
# - `IdealFreeEnergy`:    Subclass for ideal-gas contributions.
# - `ExcessFreeEnergy`:   Subclass for all non-ideal contributions.
#
# Trait Utilities:
# - `is_ideal(model::AbstractFreeEnergy)`: returns true for ideal terms.
#
# Note: Model registration is handled externally in `model_registry.jl`.
# -------------------------------------------------------------------------

# -------------------------
# Abstract Type Hierarchy
# -------------------------
abstract type AbstractFreeEnergy end

abstract type ExcessFreeEnergy <: AbstractFreeEnergy end

# -------------------------
# Trait Dispatch
# -------------------------
"""
    is_ideal(model::AbstractFreeEnergy) -> Bool

Trait function that returns `true` for ideal gas models,
`false` for all others by default.
"""
is_ideal(::AbstractFreeEnergy) = false

"""
    needs_exact_pairs(model::AbstractFreeEnergy) -> Bool

`true` for models that need the exact joint state probabilities of every pair
of segments of a chain (`rho.pairs`). By default non-neighbour pairs are only
estimated as products of the segment probabilities.
"""
needs_exact_pairs(::AbstractFreeEnergy) = false

"""
    mixes_segment_field(model::AbstractFreeEnergy) -> Bool

`true` for models whose segment field `mu_ex_seg` should be one of the unknowns
of the bulk fixed-point solver (mixed with `mu_ex` and `lng`) rather than
recomputed at every iteration.
"""
mixes_segment_field(::AbstractFreeEnergy) = false

"""
    pressure_species_term(molsys, bulk, model) -> Float64

Contribution of `model` to `Σ_p ρ_p μ_p` that is not contained in `-ln Ξ_p` or in
the bead and segment fields (used by `eval_bulk_pressure`). Zero by default.
"""
pressure_species_term(molsys, bulk, ::AbstractFreeEnergy) = 0.0
