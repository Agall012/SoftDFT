
# function process_ensemble(dft_system, sim_details)

#     evaluator = dft_system.bulk_system.bulk.evaluation

#     configuration = Tuple{Array{Float64, 3}}()
#     for (u, config) in enumerate(dft_system.bulk_system.molsys.configurations)

#         MTS = length(config.sequence)
#         num_chains = sim_details.num_copies

#         if evaluator[u] isa SimulationEval
#             push!(configuration, zeros(Float64, (4, MTS, num_chains)))
#         else
#             push!(configuration, Array{Float64, 3}(undef, 0, 0, 0))
#         end
#     end

#     return configuration
# end

# function process_ensemble(dft_system, sim_details)
#     evaluator = dft_system.bulk_system.bulk.evaluation
#     configs   = Vector{Array{Float64,3}}()

#     for (u, config) in enumerate(dft_system.bulk_system.molsys.configurations)
#         MTS = length(config.sequence)
#         num_chains = sim_details.num_copies

#         if evaluator[u] isa SimulationEval
#             push!(configs, zeros(Float64, 4, MTS, num_chains))
#         else
#             push!(configs, Array{Float64,3}(undef, 0, 0, 0))
#         end
#     end

#     return Tuple(configs)
# end

function process_ensemble(dft_system, sim_details)
    evaluator = dft_system.bulk_system.bulk.evaluation
    configs   = Vector{Vector{Matrix{Float64}}}(undef, length(evaluator))

    for (u, config) in enumerate(dft_system.bulk_system.molsys.configurations)
        MTS = length(config.sequence)
        num_chains = sim_details.num_copies

        if evaluator[u] isa SimulationEval
            configs[u] = [zeros(Float64, 4, MTS) for _ in 1:num_chains]
        else
            configs[u] = Matrix{Float64}[]
        end
    end

    return Tuple(configs)
end


function process_ensemble(dft_system, sim_details, old_scmf_system)

    evaluator = dft_system.bulk_system.bulk.evaluation

    configuration = Vector{Array{Float64, 3}}()
    for (u, config) in enumerate(dft_system.bulk_system.molsys.configurations)

        MTS = length(config.sequence)
        num_chains = sim_details.num_copies

        if evaluator[u] isa SimulationEval
            push!(configuration, zeros(Float64, (4, MTS, num_chains)))
        else
            push!(configuration, Array{Float64, 3}(undef, 0, 0, 0))
        end
    end


    return configuration
end