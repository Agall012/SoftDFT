include("functions/get_scmf_fields.jl")
include("functions/eval_electroneutrality.jl")
include("functions/eval_mu_functional.jl")

function objective_scmf(scmf_system)

    @unpack dft_system, lambda_K, numerics = scmf_system
    @unpack functionals, configuration = scmf_system

    solver_dft(dft_system)

    get_scmf_fields(dft_system, lambda_K, functionals)

    configurationalMC!(scmf_system)

    rebuild_profiles(configuration, dft_system)

    # Charge neutralize system
    eval_electroneutrality!(dft_system.bulk_system, dft_system.geometry, dft_system.fields)

    # Calculate excess field (update dft_system.fields.excess.mu_sim_K)
    eval_mu_functional!(dft_system, configuration, functionals)
end