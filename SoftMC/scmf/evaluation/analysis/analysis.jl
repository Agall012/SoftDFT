include("update_spatial_structures.jl")
include("report_config.jl")
include("collect_result.jl")

function call_analysis(scmf_system :: SingleChainMeanField)

    update_spatial_structures!(scmf_system)

    solver_dft(scmf_system.dft_system)
    
    update_excess_field!(scmf_system)

    call_analysis(scmf_system.dft_system)
end

function update_excess_field!(scmf_system :: SingleChainMeanField)

    @unpack dft_system, configuration, functionals = scmf_system
    @unpack bulk_system, geometry, fields = dft_system

    eval_rho_hat!(bulk_system, geometry, fields)

    eval_mu_functional!(bulk_system, fields, geometry, configuration, functionals)
end
