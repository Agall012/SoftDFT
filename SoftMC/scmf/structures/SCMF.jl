"""
    SingleChainMeanField

Encapsulates all components required to solve an inhomogeneous density functional theory (DFT)
problem for weak polyelectrolyte systems using the Ising DFT framework.

This structure is constructed from a bulk reference state (`IsingLST`), a coordinate grid, 
a list of excess free energy functionals, and spatially resolved field variables. It serves 
as the core data object passed through setup, evaluation, and analysis routines for iDFT.

# Fields
- `dft_system::IsingDFT` — Inhomogeneous state
- `numerics::Dict{Symbol, Any}` — Numerical parameters for convergence, tolerances, and solver behavior.
"""

include("Numerics.jl")
include("SolverTemps.jl")
struct SingleChainMeanField{isingdft, M, N, CS, AF, ST}
    dft_system :: isingdft
    configuration :: CS # (x, L, num_chains) for u species
    densityfield :: Vector{Array{Float64, N}} # segment profile
    lambda_K :: Array{Float64, M}
    functionals :: AF
    solver_temps :: ST
    numerics :: scmfNumerics
end
