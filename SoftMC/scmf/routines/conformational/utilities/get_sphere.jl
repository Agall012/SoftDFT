function get_sphere!(move::AbstractVector{<:Real}, σ_ij::Real=1.0)
    randn!(move)                    # 1. random Gaussian vector
nrm = norm(move)                    # 2. compute magnitude
    if nrm == 0.0
    @. move = 0.0                   # default direction if degenerate
        move[end] = σ_ij
        return move
    end
    @. move = σ_ij * move / nrm     # 3. normalize to unit length
                                    # 4. scale to target length σ_ij
    return move
end
