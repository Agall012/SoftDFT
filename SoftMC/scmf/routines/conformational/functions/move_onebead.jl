
function move_onebead!(
    u::Int,
    IB::Int,
    solver_temps :: SolverTemps, 
    old_config::AbstractMatrix{Float64},
    dft_system,
    lambda_K,
    functionals::Tuple,
    new_config::AbstractMatrix{Float64}
)

    # --- Trial setup ---
    @unpack trialed_config, Weights, move = solver_temps

    loop_trials!(dft_system, lambda_K, functionals, trialed_config, old_config, Weights, move, u, IB, 1)
    
    total_weight = sum(Weights)

    # Perform selection & update conformation
    if total_weight == 0.0
        @. new_config = old_config
        return 0.0
    end
    ichoi = select_conform(Weights)
    @views @. new_config = trialed_config[ichoi]
    return total_weight
end


@inline function move_onebead!(
    u::Int,
    IB::Int,
    solver_temps :: SolverTemps,
    old_config::AbstractMatrix{Float64},
    dft_system,
    lambda_K,
    functionals::Tuple
)
    # --- Trial setup ---
    @unpack trialed_config, Weights, move = solver_temps

    # --- Run loop over trials ---
    # same recursive structure as main version
    loop_trials_eval!(dft_system, lambda_K, functionals, trialed_config, old_config, Weights, move, u, IB, 1)

    # --- Compute total weight (used for acceptance or diagnostics)
    total_weight = sum(Weights)
    return total_weight
end



# Base case — stop when tuple is empty
@inline function loop_trials!(:: IsingDFT,
                              :: AbstractMatrix{<:Float64}, :: Tuple,
                              ::Tuple{},
                              ::AbstractMatrix{<:Float64},
                              ::AbstractVector{<:Float64},
                              ::AbstractVector{<:Float64},
                              ::Int, ::Int,
                              ::Int)
    return nothing
end

@inline function loop_trials!(dft_system :: IsingDFT,
                             lambda_K :: AbstractMatrix{<:Float64}, functionals :: Tuple,
                              trialed_config::Tuple,
                              old_config::AbstractMatrix{<:Float64},
                              Weights::AbstractVector{<:Float64},
                              move::AbstractVector{<:Float64},
                              u :: Int, IB :: Int,
                              ichoi::Int)
    trial_i = first(trialed_config)
    loop_trial!(dft_system, lambda_K, functionals, trial_i, old_config, Weights, move, u, IB, ichoi)
    loop_trials!(dft_system, lambda_K, functionals, Base.tail(trialed_config), old_config, Weights, move, u, IB, ichoi + 1)
end


@inline function loop_trial!(dft_system :: IsingDFT,
                             lambda_K :: AbstractMatrix{<:Float64}, functionals :: Tuple,
                             trial_i::AbstractMatrix{<:Float64},
                             old_config::AbstractMatrix{<:Float64},
                             Weights::AbstractVector{<:Float64},
                             move::AbstractVector{<:Float64},
                             u :: Int, IB :: Int, 
                             ichoi::Int)

    @unpack bulk_system, geometry, fields = dft_system
    @unpack molsys = bulk_system
    @unpack Ext = fields.excess
    @unpack bin_width = geometry

    MTS = size(old_config, 2)
    j = molsys.configurations[u].state_family[IB][round(Int, old_config[4, IB])]
    σ = molsys.properties.monomers[:diameters][j]

    @. trial_i = old_config

    if IB == MTS
        get_sphere!(move, σ)
        @inbounds for d in 1:3
            trial_i[d, IB] = old_config[d, IB - 1] + move[d]
        end
    else
        @inbounds for d in 1:3
            move[d] = old_config[d, IB + 1] - old_config[d, IB - 1]
        end
        get_cone!(move, σ)
        @inbounds for d in 1:3
            trial_i[d, IB] = old_config[d, IB - 1] + move[d]
        end
    end

    idx, K = build_index(@views(trial_i[:, IB]), bin_width)

    out_of_bounds = false
    @inbounds for d in eachindex(idx)
        if idx[d] < 1 || idx[d] > size(Ext, d)
            out_of_bounds = true
            break
        end
    end

    if out_of_bounds
        Weights[ichoi] = 0.0
    else
        E_LR = calculate_E_LR(u, trial_i, dft_system, functionals)
        Weights[ichoi] = exp(-lambda_K[K, j] - E_LR)
    end
end

@inline function loop_trials_eval!(
    dft_system,
    lambda_K,
    functionals,
    trialed_config::Tuple,
    old_config::AbstractMatrix{<:Float64},
    Weights::AbstractVector{<:Float64},
    move::AbstractVector{<:Float64},
    u::Int,
    IB::Int,
    ichoi::Int,
)
    # Base case — stop recursion
    if isempty(trialed_config)
        return nothing
    end

    trial_i = first(trialed_config)
    @inbounds copyto!(trial_i, old_config)

    @unpack bulk_system, geometry, fields = dft_system
    @unpack molsys = bulk_system
    @unpack bin_width = geometry
    @unpack Ext = fields.excess

    MTS = size(old_config, 2)
    j = molsys.configurations[u].state_family[IB][round(Int, old_config[4, IB])]

    σ = molsys.properties.monomers[:diameters][j]
    
    # Skip modification for ichoi == 1
    if ichoi != 1
        if IB == MTS
            get_sphere!(move, σ)
            @inbounds for d in 1:3
                trial_i[d, IB] = old_config[d, IB-1] + move[d]
            end
        else
            @inbounds for d in 1:3
                move[d] = old_config[d, IB+1] - old_config[d, IB-1]
            end
            get_cone!(move, σ)
            @inbounds for d in 1:3
                trial_i[d, IB] = old_config[d, IB-1] + move[d]
            end
        end
    end

    # --- Compute grid index ---
    idx, K = build_index(@views(trial_i[:, IB]), bin_width)

    # --- Check for out-of-bounds or forbidden region ---
    out_of_bounds = false
    @inbounds for d in eachindex(idx)
        if idx[d] < 1 || idx[d] > size(Ext, d)
            out_of_bounds = true
            break
        end
    end

    if out_of_bounds
        Weights[ichoi] = 0.0
    else
        E_LR = calculate_E_LR(u, trial_i, dft_system, functionals)
        Weights[ichoi] = exp(-lambda_K[K, j] - E_LR)
    end

    # --- Recursive call for remaining trials ---
    loop_trials_eval!(
        dft_system, lambda_K, functionals, Base.tail(trialed_config),
        old_config, Weights, move, u, IB, ichoi + 1
    )
end