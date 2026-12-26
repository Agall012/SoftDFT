# ============================================================
# Phase-equilibria work storage
# ============================================================

"""
    PhaseEquilibriaWork

Mutable work storage of a phase-equilibrium solve.

# Fields
- `x`: packed unknowns (log densities of the explicit species, then shared unknowns)
- `residual`: residual vector, one entry per active equation (unscaled)
- `shared`: physical values of the shared unknowns (`:PsiG`, `:rho_mid`, `:w_lever`, ...)
- `converged`: whether the last solve met the tolerance
- `iter`: Newton iterations used by the last solve
- `trivial`: whether the last converged solution has the two phases merged (ρᵅ = ρᵝ)
- `residual_norm`: max-norm of the scaled residual at the end of the last solve
- `scales`: residual scales used to make every equation dimensionless
"""
mutable struct PhaseEquilibriaWork
    x             :: Vector{Float64}
    residual      :: Vector{Float64}
    shared        :: Dict{Symbol, Vector{Float64}}
    converged     :: Bool
    iter          :: Int
    trivial       :: Bool
    residual_norm :: Float64
    scales        :: Vector{Float64}
end

function PhaseEquilibriaWork(x, residual, shared, converged, iter)
    return PhaseEquilibriaWork(
        x, residual, shared, converged, iter,
        false, Inf, ones(length(residual)),
    )
end

function Base.show(io::IO, work::PhaseEquilibriaWork)
    println(io, "PhaseEquilibriaWork:")
    println(io, "  n_unknowns:    ", length(work.x))
    println(io, "  n_residuals:   ", length(work.residual))
    println(io, "  shared keys:   ", collect(keys(work.shared)))
    println(io, "  converged:     ", work.converged)
    println(io, "  trivial:       ", work.trivial)
    println(io, "  residual norm: ", work.residual_norm)
    print(io,   "  iter:          ", work.iter)
end
