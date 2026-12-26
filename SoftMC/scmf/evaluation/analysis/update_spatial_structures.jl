function update_spatial_structures!(scmf_system :: SingleChainMeanField)

    @unpack dft_system, densityfield = scmf_system
    @unpack bulk_system, geometry, fields = dft_system

    @unpack configurations = bulk_system.molsys
    @unpack fixed = fields
    @unpack NP, bin_width, features = geometry
    @unpack trapez = fields.excess
    
    rho_segments_K = fields.rho_K.segments
    rho_beads_K = fields.rho_K.beads
    Rsys = CartesianIndices(NP)

    @. rho_beads_K = 0.0
    for (u, config) in enumerate(configurations)
        for seg_i in eachindex(config.sequence)                
            for (idx_i, state_i) in enumerate(config.state_family[seg_i])
                for K in Rsys
                    rho_beads_K[K, state_i] += densityfield[u][K, idx_i, seg_i]
                end
            end
        end
        @. rho_segments_K[u] = densityfield[u]
    end
end