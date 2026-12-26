
function chemicalstateMC!(u, old_config, dft_system, lambda_K, functionals, new_config)

    @unpack bulk_system, geometry = dft_system
    @unpack molsys = bulk_system
    @unpack state_family = molsys.configurations[u]
    @unpack bin_width = geometry

    n_beads = length(state_family)

    # --- Check for any flippable beads ---
    if all(length(sf) == 1 for sf in state_family)
        @. new_config = old_config
        return 0
    end
    
    # --- Randomly select a bead that can flip ---
    IB = 0
    while IB == 0
        candidate = rand(1:n_beads)
        if length(state_family[candidate]) > 1
            IB = candidate
        end
    end

    # --- Compute grid index ---
    _, K = build_index(@views(old_config[:, IB]), bin_width)

    # --- Determine old and new local states ---
    family = state_family[IB]
    old_local = round(Int, old_config[4, IB])
    n_family = length(family)

    # choose a different local index
    if n_family == 2
        new_local = ifelse(old_local == 1, 2, 1)
    else
        new_local = old_local
        while new_local == old_local
            new_local = rand(1:n_family)
        end
    end

    # map local indices → absolute species indices
    j_old = family[old_local]
    j_new = family[new_local]

    # --- Energy difference ---
    ΔE = lambda_K[K, j_new] - lambda_K[K, j_old]

    # Calculate long-range interaction energy
    new_config[4, IB] = Float64(new_local)
    E_LR = calculate_E_LR(u, new_config, dft_system, functionals)
    E_LR0 = calculate_E_LR(u, old_config, dft_system, functionals)

    ΔE_LR = E_LR - E_LR0

    # println(IB)
    # println(j_old, "  ", old_local)
    # println(j_new, "  ", new_local)
    # println(ΔE, " = ", lambda_K[K, j_new], "  - ", lambda_K[K, j_old])
    # println("$ΔE_LR  =  $E_LR -  $E_LR0")

    # a = rand()
    # println("$a   <   $(exp(-ΔE - ΔE_LR))")
    # --- Metropolis acceptance ---
    if rand() < exp(-ΔE-ΔE_LR)
        return 1
    else
        @. new_config = old_config
        return 0
    end
end