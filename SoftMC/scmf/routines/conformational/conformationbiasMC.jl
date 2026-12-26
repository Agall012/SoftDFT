include("utilities/utilities.jl")

include("functions/move_onebead.jl")
include("functions/rebridging.jl")

function conformationbiasMC!(u, solver_temps, old_config, dft_system, lambda_K, functionals, new_config)

    fixed_segments = dft_system.fields.fixed[u].segments
    IB = pick_segment(fixed_segments)
    # MTS = size(old_config, 2)
    # IB = 0
    # while true
    #     IB = rand(1:MTS)
    #     fixed_segments[IB] || break
    # end


    # Compute the weight for the new configuration:
    Wn = move_onebead!(u, IB, solver_temps, old_config, dft_system, lambda_K, functionals, new_config)

    # Compute the weight for the old configuration:
    Wo = move_onebead!(u, IB, solver_temps, old_config, dft_system, lambda_K, functionals)

    # Acceptance criteria:
    if Wn == 0.0
        @. new_config = old_config
        return 0
    end

    if rand() < (Wn / Wo)
        # Accept the new configuration.
        return 1
    else
        # Reject: revert to the old configuration.
        @. new_config = old_config
        return 0
    end
end



function pick_segment(fixed_segments; α = 0.5)
    MTS = length(fixed_segments)

    # --- compute total weight ---
    total_w = 0.0
    for i in 1:MTS
        fixed_segments[i] && continue
        min_d = typemax(Int)
        for j in 1:MTS
            fixed_segments[j] || continue
            d = abs(i - j)
            d < min_d && (min_d = d)
        end
        total_w += (min_d + 1e-6)^α
    end

    # --- weighted draw ---
    r = rand() * total_w
    accum = 0.0
    for i in 1:MTS
        fixed_segments[i] && continue
        min_d = typemax(Int)
        for j in 1:MTS
            fixed_segments[j] || continue
            d = abs(i - j)
            d < min_d && (min_d = d)
        end
        accum += (min_d + 1e-6)^α
        if accum >= r
            return i
        end
    end
    return MTS
end