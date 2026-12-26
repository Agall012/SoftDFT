include("setup_steps/process_simulation.jl")
include("setup_steps/process_ensemble.jl")
include("setup_steps/process_functionals.jl")
include("setup_steps/initialize_configs.jl")
include("setup_steps/rebuild_profiles.jl")

function setup_scmf(dataset, dft_system)

    sim_details = process_simulation(dataset)
    configuration = process_ensemble(dft_system, sim_details)
    
    functionals = process_functionals(sim_details, dft_system.bulk_system, dft_system.geometry)

    densityfield = deepcopy(dft_system.fields.rho_K.segments)
    lambda_K = copy(dft_system.fields.excess.mu_ex_K)
    
    @unpack bulk_system, geometry, fields = dft_system
    eval_external_field(bulk_system.molsys, geometry, fields)

    process_guess(bulk_system, geometry, fields)

    # Initialize configuration
    initialize_configuration(configuration, dft_system)

    # Build profiles from configurations
    rebuild_profiles(configuration, dft_system)

    solver_temps = SolverTemps(configuration, 3)

    return SingleChainMeanField(dft_system, configuration, densityfield, lambda_K, functionals, solver_temps, sim_details)
end


function setup_scmf(dataset, dft_system, old_scmf_system :: SingleChainMeanField)

    sim_details = process_simulation(dataset)
    configuration = process_ensemble(dft_system, sim_details)
    functionals = process_functionals(sim_details, dft_system.bulk_system, dft_system.geometry)
    densityfield = deepcopy(old_scmf_system.densityfield)
    lambda_K = copy(dft_system.fields.excess.mu_ex_K)
    
    @unpack bulk_system, geometry, fields = dft_system
    eval_external_field(bulk_system.molsys, geometry, fields)

    # Initialize configuration
    initialize_configuration(configuration, dft_system, old_scmf_system)

    solver_temps = SolverTemps(configuration, 3)

    return SingleChainMeanField(dft_system, configuration, densityfield, lambda_K, functionals, solver_temps, sim_details)
end



function setup_scmf(dataset, dft_system, config_file :: String)

    sim_details = process_simulation(dataset)
    configuration = process_ensemble(dft_system, sim_details)
    functionals = process_functionals(sim_details, dft_system.bulk_system, dft_system.geometry)
    densityfield = copy(dft_system.fields.rho_K.segments)
    lambda_K = copy(dft_system.fields.excess.mu_ex_K)
    
    @unpack bulk_system, geometry, fields = dft_system
    eval_external_field(bulk_system.molsys, geometry, fields)

    # Initialize configuration
    initialize_configuration(configuration, dft_system, config_file)

    solver_temps = SolverTemps(configuration, 3)

    return SingleChainMeanField(dft_system, configuration, densityfield, lambda_K, functionals, solver_temps, sim_details)
end