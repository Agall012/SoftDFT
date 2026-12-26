# ============================================================
# Initialize work from problem
# ============================================================

function setup_phase_equilibria_work(problem::PhaseEquilibriaProblem)
    shared = Dict{Symbol, Vector{Float64}}()
    for s in problem.shared_unknowns
        shared[s] = [0.0]
    end

    return PhaseEquilibriaWork(
        zeros(n_unknowns(problem)),
        zeros(n_residuals(problem)),
        shared,
        false,
        0
    )
end