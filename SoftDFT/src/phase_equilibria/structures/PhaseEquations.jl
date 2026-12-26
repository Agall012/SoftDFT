# ============================================================
# Phase-equilibrium equation definitions
# ============================================================

abstract type AbstractPhaseEquation end

struct EqualOverallTotals <: AbstractPhaseEquation
    species1::String
    species2::String
end

"""
    MuEqual(species)

Enforce equality of the chemical potential of `species`
between phase α and phase β:
    μᵅ(species) - μᵝ(species) = 0
"""
struct MuEqual <: AbstractPhaseEquation
    species :: String
end

"""
    MuFixedAlpha(species, target)

Enforce a fixed chemical potential for `species` in phase α:
    μᵅ(species) - target = 0
Useful for imposed pH / pOH / reservoir conditions.
"""
struct MuFixedAlpha <: AbstractPhaseEquation
    species :: String
    target  :: Float64
end

"""
    MuFixedBeta(species, target)

Enforce a fixed chemical potential for `species` in phase β:
    μᵝ(species) - target = 0
Useful for imposed pH / pOH / reservoir conditions.
"""
struct MuFixedBeta <: AbstractPhaseEquation
    species :: String
    target  :: Float64
end

"""
    PressureEqual()

Enforce equality of pressure between phase α and phase β:
    Pᵅ - Pᵝ = 0
"""
struct PressureEqual <: AbstractPhaseEquation end

"""
    ChargeNeutralityAlpha()

Enforce charge neutrality in phase α:
    Qᵅ = 0
"""
struct ChargeNeutralityAlpha <: AbstractPhaseEquation end

"""
    ChargeNeutralityBeta()

Enforce charge neutrality in phase β:
    Qᵝ = 0
"""
struct ChargeNeutralityBeta <: AbstractPhaseEquation end

"""
    LeverRule(species, total_density, lever_symbol)

Enforce a lever-rule balance for `species`:
    w * ρᵅ(species) + (1-w) * ρᵝ(species) - total_density = 0

`lever_symbol` is the name of the shared unknown storing the phase fraction,
for example `:w_lever`.
"""
struct LeverRule <: AbstractPhaseEquation
    species       :: String
    total_density :: Vector{Float64}
    lever_symbol  :: Symbol
end

"""
    FixedDensityAlpha(species, value)

Enforce a fixed density for `species` in phase α:
    ρᵅ(species) - value = 0
"""
struct FixedDensityAlpha <: AbstractPhaseEquation
    species :: String
    value   :: Vector{Float64}
end

"""
    FixedDensityBeta(species, value)

Enforce a fixed density for `species` in phase β:
    ρᵝ(species) - value = 0
"""
struct FixedDensityBeta <: AbstractPhaseEquation
    species :: String
    value   :: Vector{Float64}
end

struct MidpointDensity <: AbstractPhaseEquation
    species::String
    value :: Vector{Float64}
    symbol::Symbol
end

struct MidpointRatio <: AbstractPhaseEquation
    species_num::String
    ratio::Vector{Float64}
    symbol::Symbol
end

"""
    LogSeparation(species, target)

Fix the separation between the two phases in the order parameter
`ln ρᵅ(species) - ln ρᵝ(species)`:
    ln ρᵅ(species) - ln ρᵝ(species) - target = 0

This equation replaces a fixed density when a binodal is traced with the
separation as the control variable (see `trace_binodal!`). Because the target
is nonzero, the trivial solution ρᵅ = ρᵝ cannot satisfy it, which is what makes
the approach to a critical point robust.
"""
struct LogSeparation <: AbstractPhaseEquation
    species :: String
    target  :: Vector{Float64}
end
