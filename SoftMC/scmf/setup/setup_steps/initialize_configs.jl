# function initialize_configuration(configuration, dft_system)

#     for (u, configuration) in enumerate(configuration)
#         i = 0
#         for config in eachslice(configuration; dims=3)
#             i = i + 1

#             # Initialize to first state
#             @. config[4, :] = 1.0

#             positions = generate_random_configs(u, dft_system)

#             @. config[1:3, :] = positions
#         end
#     end
# end

function initialize_configuration(configuration::Tuple, dft_system)
    for (u, species_configs) in enumerate(configuration)
        for config in species_configs   # config :: Matrix{Float64} (4 × MTS)
            # Initialize states (row 4)
            @. config[4, :] = 1.0

            # Get new random positions (3 × MTS)
            positions = generate_random_configs(u, dft_system)

            # Fill in coordinates (rows 1:3)
            @. config[1:3, :] = positions
        end
    end
    return nothing
end

function initialize_configuration(configuration, dft_system, old_scmf_system :: SingleChainMeanField)
    for (u, configuration) in enumerate(configuration)
        initialize_configuration!(configuration, old_scmf_system, u)

        rho_segments_u = dft_system.fields.rho_K.segments[u]
        densityfield_u = old_scmf_system.densityfield[u]

        for Kj in CartesianIndices(rho_segments_u)
            rho_segments_u[Kj] = densityfield_u[Kj]
        end
    end

    @unpack bulk_system, geometry, fields = dft_system
    update_spatial_structures!(bulk_system, geometry, fields)
    @. fields.excess.PsiC = old_scmf_system.dft_system.fields.excess.PsiC
end



@views function initialize_configuration!(configuration, old_scmf_system :: SingleChainMeanField, u)
    old_config = old_scmf_system.configuration[u]
    old_num_chains = length(old_config)
    num_chains = length(configuration)

    for i in 1:num_chains
        # choose old chain index cyclically
        j = ((i - 1) % old_num_chains) + 1
        @. configuration[i] = old_config[j]
    end
    return nothing
end


function initialize_configuration(configuration, dft_system, config_file :: String)
    for (u, config_u) in enumerate(configuration)
        initialize_configuration!(config_u, config_file, u)
    end
end


@views function initialize_configuration!(configuration::Vector{Matrix{Float64}}, config_file::String, u)
    # === Load data ===
    data = readdlm(config_file)
    data = Array{Float64}(data)  # ensure numeric

    # === Extract columns ===
    seg_idx = Int.(data[:, 1])
    coords  = data[:, 2:4]    # x, y, z
    states  = data[:, 5]      # state column

    # === Identify chains ===
    chain_starts = findall(seg_idx .== 1)
    n_chains_old = length(chain_starts)
    n_segments   = (chain_starts[2] - chain_starts[1])  # assumes equal-length chains

    # === Build old configuration as a Vector{Matrix{Float64}} ===
    old_config = [zeros(Float64, 4, n_segments) for _ in 1:n_chains_old]

    for (ci, start) in enumerate(chain_starts)
        stop = start + n_segments - 1
        chain = old_config[ci]
        @views begin
            chain[1:3, :] .= permutedims(coords[start:stop, :], (2,1))
            chain[4,   :] .= states[start:stop]
        end
    end

    # === Copy into the current configuration, repeating if needed ===
    n_chains_new = length(configuration)
    for i in 1:n_chains_new
        j = ((i - 1) % n_chains_old) + 1
        @. configuration[i] = old_config[j]
    end

    return nothing
end




function generate_random_configs(u, dft_system)

    @unpack bulk_system, geometry, fields = dft_system
    molsys = bulk_system.molsys

    state_family = molsys.configurations[u].state_family
    topology = molsys.configurations[u].topology

    N = length(state_family)  # Number of monomers
    positions = fill(NaN, 3, N)   # Store as a 3 x N (x, y, z as rows)

    visited = Set{Int}() 

    @unpack periodic, dimensions, offset = geometry.features
    @unpack bin_width = geometry
    @unpack Ext = fields.excess
    
    ndim = length(periodic)

    @unpack diameters = molsys.properties.monomers

    # Function to check the external field at a given position
    function check_external_field(current_idx, pos)
        idx = ()
        
        ndim = length(bin_width) + 1
        for v in 1:ndim-1
            idx = (floor(Int, pos[4-v] / bin_width[ndim-v]) + 1, idx..., )
        end

        K = CartesianIndex(idx)

        j = state_family[current_idx][1]

        if Ext[K, j] > 50.0
            return Inf
        end

        return 0.0
    end

    # Generate a random starting position inside the box
    function random_start_position(current_idx)
        while true
            pos = ()
            ndim = length(offsets) + 1
            for v in 1:ndim-1
                pos = (rand() * dimensions[ndim-v], pos..., )
            end
            for v in ndim:3
                pos = (rand(), pos..., )
            end

            if check_external_field(current_idx, pos) < 50.0
                return pos
            end
        end
    end

    
    function is_valid_position(current_idx, candidate_pos)
        ndim = length(dimensions) + 1
        for v in 1:ndim-1
            if !periodic[ndim-v] && (candidate_pos[4-v] < 0.0 || 
                        candidate_pos[4-v] > dimensions[ndim-v])
                return false
            end
        end

        # Reject if external field value is too high
        if check_external_field(current_idx, candidate_pos) > 100.0
            return false
        end
    
        # Check for overlap with existing monomers
        for i in visited
            σ_i = diameters[state_family[i][1]]
            σ_j = diameters[state_family[current_idx][1]]
            if norm(positions[:, i] - candidate_pos) < (σ_i + σ_j)/2.0 * 0.999  # Allow some tolerance
                return false  # Overlap detected
            end
        end
        return true
    end


    function walk_recursive(parent_idx, current_idx, attempt=1)
        max_attempts = 100
        
        if current_idx in visited
            return  # Already placed
        end
        if attempt > max_attempts
            println("❌ Too many failed attempts for segment $current_idx, restarting!")
            return false  # Failed too many times
        end

        σ_i = diameters[state_family[parent_idx][1]]
        σ_j = diameters[state_family[current_idx][1]]
        σ_ij = (σ_i + σ_j)/2.0
        for ii in 1:max_attempts  # Try multiple directions
            step = normalize(randn(3)) * σ_ij  # Random direction
            candidate_pos = positions[:, parent_idx] + step  # Ensure 3 × 1 vector

            if is_valid_position(current_idx, candidate_pos)  # Check extern field, walls, overlaps
                @. positions[:, current_idx] = candidate_pos  # Place segment
                push!(visited, current_idx)

                # Recursively place children
                for child in topology.children[current_idx]
                    if !walk_recursive(current_idx, child)
                        return false  # If a child fails, restart the walk
                    end
                end
                return true
            end
        end

        return walk_recursive(parent_idx, current_idx, attempt + 1)  # Retry if all directions failed
    end

    # Fixed Segments
    fixed_segments = fields.fixed[u].segments
    fixed_coordinates = fields.fixed[u].coordinates[1]

    # Start the walk at a random monomer position inside the box, obeying `extern`
    
    if any(x -> x == true, fixed_segments)
        parent = findfirst(x -> x == true, fixed_segments)

        pos = ()
        ndim = length(fixed_coordinates[parent]) + 1
        for v in 1:ndim-1
            pos = ((fixed_coordinates[parent][ndim-v] - 1) * bin_width[ndim-v], pos..., )
        end
        for v in ndim:3
            pos = (0.0, pos..., )
        end

        @. positions[:, 1] = pos
    else
        @. positions[:, 1] = random_start_position(1)
    end
    push!(visited, 1)

    for child in topology.children[1]  # Start placing children
        if !walk_recursive(1, child)
            println("❌ Walk failed, resetting!")
            return generate_random_configs(u, dft_system)  # Restart if failure
        end
    end

    return positions
end