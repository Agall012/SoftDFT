include("objective_scmf.jl")

function solver_scmf(scmf_system)

    filename = "end_to_end_data.txt"
    open(filename, "w") do f
        println(f, "n_iter, sum_e2")  # write header


    @unpack dft_system, densityfield, numerics = scmf_system
    @unpack n_equil, n_trial, p_sample = numerics
    
    measure = Int(1.0/p_sample)
    equil_steps = n_equil*measure
    trial_steps = n_trial*measure

    for (u, ρ) in enumerate(densityfield)
        @. ρ = 0.0
    end

    start_time = time()
    for n_iter in 1:equil_steps
        elapsed = time() - start_time
        println("SCMF iteration $n_iter — elapsed time: $(round(elapsed; digits=2)) s")

        objective_scmf(scmf_system)

        report_config(f, n_iter, scmf_system)
    end

    k = 0
    for n_iter in equil_steps+1:equil_steps+trial_steps
        elapsed = time() - start_time
        println("SCMF iteration $n_iter — elapsed time: $(round(elapsed; digits=2)) s")

        objective_scmf(scmf_system)
        report_config(f, n_iter, scmf_system)
        if n_iter % measure == 0 
            k += 1
            collect_result(scmf_system)
        end
    end
    
    for (u, ρ) in enumerate(densityfield)
        @. ρ /= n_trial
    end
    
    end
end