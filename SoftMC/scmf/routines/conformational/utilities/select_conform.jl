function select_conform(Weights::Vector{Float64})
    total = sum(Weights)

    threshold = rand() * total

    cumulative = 0.0
    for (i, weight) in enumerate(Weights)
        cumulative += weight
        if cumulative >= threshold
            return i
        end
    end

    # In case of round-off issues, return the last index.
    return length(Weights)
end