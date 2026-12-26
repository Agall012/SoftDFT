
function get_cone!(move::AbstractVector{<:Real}, σ::Real=1.0)
    # Compute cosine of cone half-angle (based on bond geometry)
    cosθ = norm(move) / (2σ)  # assumes neighbor–neighbor distance ≈ 2σ cosθ

    # Normalize previous direction
    Xprev, Yprev, Zprev = move
    prev_norm = sqrt(Xprev^2 + Yprev^2 + Zprev^2)
    if prev_norm == 0.0
        Xprev, Yprev, Zprev = 0.0, 0.0, 1.0
    else
        Xprev /= prev_norm
        Yprev /= prev_norm
        Zprev /= prev_norm
    end

    # Random unit vector
    get_sphere!(move, σ)

    # Make random vector orthogonal to previous direction
    ran1 = Xprev*move[1] + Yprev*move[2] + Zprev*move[3]
    move[1] -= ran1*Xprev
    move[2] -= ran1*Yprev
    move[3] -= ran1*Zprev

    # Tilt within cone
    ran1 = sqrt(abs(1.0 - cosθ^2)) / norm(move)
    move[1] = move[1]*ran1 + cosθ*Xprev
    move[2] = move[2]*ran1 + cosθ*Yprev
    move[3] = move[3]*ran1 + cosθ*Zprev

    # Normalize and scale to σ
    ran1 = σ / norm(move)
    @. move *= ran1

    return move
end


# function get_cone!(move::AbstractVector{<:Real})
#     # Compute cosine of cone half-angle (should be between 0 and 1)
#     cosθ = norm(move) / 2.0

#     # Previous direction normalized
#     Xprev, Yprev, Zprev = move
#     prev_norm = sqrt(Xprev^2 + Yprev^2 + Zprev^2)
#     if prev_norm == 0.0
#         Xprev, Yprev, Zprev = 0.0, 0.0, 1.0
#     else
#         Xprev /= prev_norm
#         Yprev /= prev_norm
#         Zprev /= prev_norm
#     end

#     # Random vector on sphere
#     get_sphere!(move)

#     # Make move orthogonal to previous direction
#     ran1 = Xprev*move[1] + Yprev*move[2] + Zprev*move[3]
#     move[1] -= ran1*Xprev
#     move[2] -= ran1*Yprev
#     move[3] -= ran1*Zprev

#     ran1 = sqrt(abs(1.0-cosθ^2))/norm(move)
#     move[1] = move[1]*ran1 + cosθ*Xprev
#     move[2] = move[2]*ran1 + cosθ*Yprev
#     move[3] = move[3]*ran1 + cosθ*Zprev

#     ran1 = 1.0/norm(move)
#     @. move *= ran1
    
#     return move
# end



# """
#     get_cone!(cosmax, move)

# Randomly rotates `move` (3-vector) within a cone of half-angle acos(cosmax)
# around its current direction.  Works in-place and allocates nothing.
# """
# function get_cone!(cosmax::Float64, move::Vector{Float64})
#     # Normalize the current axis
#     rinv = inv(norm(move))
#     Xprev = move[1] * rinv
#     Yprev = move[2] * rinv
#     Zprev = move[3] * rinv

#     # Random polar and azimuthal angles
#     cosθ = rand() * (1.0 - cosmax) + cosmax
#     sinθ = sqrt(1.0 - cosθ^2)
#     φ = 2π * rand()
#     cφ = cos(φ)
#     sφ = sin(φ)

#     # Build a simple orthonormal basis (u,v,w) with w = (Xprev,Yprev,Zprev)
#     # We do it explicitly without allocating new vectors.
#     if abs(Zprev) < 0.999
#         # u = normalize([-Yprev, Xprev, 0])
#         normu = inv(sqrt(Xprev^2 + Yprev^2))
#         u1 = -Yprev * normu
#         u2 =  Xprev * normu
#         u3 =  0.0
#     else
#         # u = [0,1,0]
#         u1, u2, u3 = 0.0, 1.0, 0.0
#     end

#     # v = cross(w, u)
#     v1 = Yprev*u3 - Zprev*u2
#     v2 = Zprev*u1 - Xprev*u3
#     v3 = Xprev*u2 - Yprev*u1

#     # Normalize v
#     rinv = inv(sqrt(v1^2 + v2^2 + v3^2))
#     v1 *= rinv; v2 *= rinv; v3 *= rinv

#     # Compose the new vector
#     move[1] = sinθ*(cφ*u1 + sφ*v1) + cosθ*Xprev
#     move[2] = sinθ*(cφ*u2 + sφ*v2) + cosθ*Yprev
#     move[3] = sinθ*(cφ*u3 + sφ*v3) + cosθ*Zprev

#     # Normalize (numerically safe)
#     rinv = inv(norm(move))
#     @. move *= rinv

#     return move
# end