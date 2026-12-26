# ============================================================
# Phase-equilibria work storage
# ============================================================

mutable struct PhaseEquilibriaWork
    x          :: Vector{Float64}
    residual   :: Vector{Float64}
    shared     :: Dict{Symbol, Vector{Float64}}
    converged  :: Bool
    iter       :: Int
end

function Base.show(io::IO, work::PhaseEquilibriaWork)
    println(io, "PhaseEquilibriaWork:")
    println(io, "  n_unknowns:  ", length(work.x))
    println(io, "  n_residuals: ", length(work.residual))
    println(io, "  shared keys: ", collect(keys(work.shared)))
    println(io, "  converged:   ", work.converged)
    print(io,   "  iter:        ", work.iter)
end