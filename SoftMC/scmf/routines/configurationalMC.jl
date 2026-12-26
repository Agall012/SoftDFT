include("energy/calculate_E_LR.jl")
include("conformational/conformationbiasMC.jl")
include("chemicalstate/chemicalstateMC.jl")

# === Base case ===
@inline function configurationalMC!(
    ::Any, ::Any, ::Any, ::Any,
    ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Int
)
    return
end


# === Recursive case ===
@inline function configurationalMC!(
    numerics, dft_system, lambda_K, functionals,
    solver_temps :: Tuple, configuration::Tuple, evaluation::Tuple, u::Int
)
    configurationalMC_species!(
        numerics, dft_system, lambda_K, functionals,
        first(solver_temps),
        first(configuration), first(evaluation), u
    )

    configurationalMC!(
        numerics, dft_system, lambda_K, functionals,
        Base.tail(solver_temps),
        Base.tail(configuration), Base.tail(evaluation), u + 1
    )
end


# --- Analytical species (skip) ---
@inline function configurationalMC_species!(
    numerics, dft_system, lambda_K, functionals, solver_temps_u, config_u, ::AnalyticalEval, u :: Int
)
    return
end


@inline function configurationalMC_species!(
    numerics, dft_system, lambda_K, functionals,
    solver_temps_u :: SolverTemps,
    config_u::Vector{Matrix{Float64}},
    ::SimulationEval, u :: Int
)
    @unpack p_conform = numerics

    new_config = solver_temps_u.new_config

    for old_config in config_u
        @. new_config = old_config
        if rand() < p_conform
            conformationbiasMC!(u, solver_temps_u, old_config, dft_system, lambda_K, functionals, new_config)
        else
            chemicalstateMC!(u, old_config, dft_system, lambda_K, functionals, new_config)
        end
        @. old_config = new_config
    end
end


function configurationalMC!(scmf_system)
    @unpack numerics, solver_temps, dft_system, lambda_K, functionals, configuration = scmf_system
    configurationalMC!(numerics, dft_system, lambda_K, functionals,
                    solver_temps,
                    configuration,
                    dft_system.bulk_system.bulk.evaluation, 1)
end