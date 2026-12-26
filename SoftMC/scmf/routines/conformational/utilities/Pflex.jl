

# function Pflex(r::Real, n::Int)
#     if r >= n
#         return 0.0
#     end

#     # Precompute geometric prefactor
#     factor = π * r * 2.0^(n + 1) / (n * (n - 1))
#     sumF = 0.0

#     Kmax = floor(Int, (n - r) / 2.0)
#     inv_fact1 = 1.0     # 1/k!
#     inv_factn = 1.0 / factorial(n)

#     for k in 0:Kmax
#         sign = ifelse(isodd(k), -1.0, 1.0)
#         term = sign * (n - 2*k - r)^(n - 2) * inv_fact1 * inv_factn
#         sumF += term

#         inv_fact1 /= (k + 1)            # 1/(k+1)!
#         inv_factn *= (n - k)            # 1/(n-k-1)! effectively
#     end

#     return sumF / factor
# end
