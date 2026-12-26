
@inline function rebuild_profiles(scmf_system)
    @unpack configuration, dft_system = scmf_system
    return rebuild_profiles(configuration, dft_system)
end


@inline function rebuild_profiles(configuration::Tuple, dft_system)
    for (u, config_species) in enumerate(configuration)
        isempty(config_species) && continue
        rebuild_profiles(u, config_species, dft_system)
    end
    return nothing
end


@inline function rebuild_profiles(u::Int, config_species::Vector{Matrix{Float64}}, dft_system)
    @unpack molsys = dft_system.bulk_system
    @unpack fields, geometry = dft_system
    @unpack trapez = fields.excess
    @unpack bin_width = geometry

    ndim = length(bin_width) + 1
    binned = prod(bin_width)

    fixed_segments = fields.fixed[u].segments
    state_family   = molsys.configurations[u].state_family
    num_chains     = length(config_species)
    rho_segments_K = fields.rho_K.segments[u]

    @. rho_segments_K = 0.0

    norm = any(fixed_segments) ?
        fields.fixed[u].density[1] :
        dft_system.bulk_system.bulk.rho.species[u]

    # Loop over chains
    for chain in config_species   # chain :: Matrix{Float64} (4 × MTS)
        L = 0
        for segment_i in eachslice(chain; dims = 2)
            L += 1

            # Compute bin index tuple
             # --- Compute grid index ---
            _, K = build_index(segment_i, bin_width)
            j   = state_family[L][round(Int, segment_i[4])]

            if fixed_segments[L]
                rho_segments_K[K, round(Int, segment_i[4]), L] += norm / num_chains
            else
                rho_segments_K[K, round(Int, segment_i[4]), L] += norm / num_chains / binned #/ trapez[K, j]
            end
        end
    end

    return nothing
end
