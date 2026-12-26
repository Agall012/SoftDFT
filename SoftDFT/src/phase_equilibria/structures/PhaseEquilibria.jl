# ============================================================
# Phase-equilibria container
# ============================================================
include("PhaseProblem.jl")
include("PhaseWork.jl")

struct PhaseEquilibria{A, B, N}
    alpha     :: A
    beta      :: B
    numerics  :: N
    problem   :: PhaseEquilibriaProblem
    work      :: PhaseEquilibriaWork
end