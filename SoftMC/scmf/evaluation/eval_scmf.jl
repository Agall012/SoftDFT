include("objective/solver_scmf.jl")
include("analysis/analysis.jl")

function eval_singlechainmeanfield(scmf_system :: SingleChainMeanField)

    # Solve the scmf problem
    solver_scmf(scmf_system)

    call_analysis(scmf_system)

    println("inhomogeneous system solved.\n")
end

