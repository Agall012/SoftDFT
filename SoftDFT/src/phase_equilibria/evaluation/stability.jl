# ============================================================
# Local (spinodal) stability of a homogeneous bulk phase
# ============================================================
#
# A homogeneous phase is locally stable when the Hessian of its Helmholtz free
# energy density f(ρ), restricted to the composition changes that the ensemble
# allows, is positive definite. Two restrictions apply here:
#
# - species with an imposed chemical potential (pSpecies, e.g. H⁺ and OH⁻) are
#   in a semi-grand ensemble: their densities follow the others at fixed μ, so
#   the relevant matrix is the Schur complement over those species;
# - the phase must stay electroneutral, so only directions with dQ = 0 count.
#
# With ∂μᵢ/∂ln ρⱼ = Gᵢⱼ from finite differences of the iLST bulk state, the
# Hessian is Hᵢⱼ = Gᵢⱼ/ρⱼ. We work with the symmetric, scaled form
# B = S H S, S = diag(√ρ), whose eigenvalues are O(1) for an ideal mixture
# (B = I) and do not depend on the units of density. The smallest eigenvalue of
# B restricted to the allowed subspace is reported: it is positive for a stable
# phase and crosses zero on the spinodal. Charge regulation is included because
# the species chemical potentials come from the chain partition function with
# its internal (Ising) states equilibrated.

"""
    StabilityResult

- `lambda_min`: smallest eigenvalue of the scaled, constrained Hessian (< 0: unstable)
- `eigenvalues`: all eigenvalues, ascending
- `direction`: d ln ρ of every species along the softest mode (zero for unused species)
- `species`: species names
- `asymmetry`: relative asymmetry of the finite-difference Hessian (a check on its accuracy)
"""
struct StabilityResult
    lambda_min  :: Float64
    eigenvalues :: Vector{Float64}
    direction   :: Vector{Float64}
    species     :: Vector{String}
    asymmetry   :: Float64
end

function Base.show(io::IO, r::StabilityResult)
    println(io, "StabilityResult:")
    println(io, "  lambda_min:  ", r.lambda_min, r.lambda_min < 0 ? "  (unstable)" : "  (locally stable)")
    println(io, "  eigenvalues: ", r.eigenvalues)
    println(io, "  asymmetry:   ", r.asymmetry)
    print(io,   "  softest mode (d ln rho): ", Dict(zip(r.species, r.direction)))
end

"""
    stability_analysis(phase; h = 1e-5) -> StabilityResult

Local stability of the homogeneous bulk state of `phase` (an `IsingLST`, such
as `peq.alpha` or the result of `setup_iLST`) at its current species densities.
The phase is returned to its original state afterwards.
"""
function stability_analysis(phase; h::Float64 = 1e-5)
    rho0 = copy(phase.bulk.rho.species)
    snap = snapshot_phase(phase)
    names = phase.molsys.properties.species.species
    pS = phase.molsys.properties.species.input_pSpecies

    used = findall(>(0.0), rho0)
    isempty(used) && error("The phase has no species with a positive density.")
    n = length(used)

    solve_phase_bulk!(phase)
    μ0 = copy(phase.bulk.mu_species)
    Q0 = phase.bulk.net_charge[1]

    G = zeros(n, n)     # ∂μ_i / ∂ln ρ_j
    q = zeros(n)        # ∂Q / ∂ln ρ_j

    try
        for (jj, j) in enumerate(used)
            restore_phase!(phase, snap)
            phase.bulk.rho.species[j] = rho0[j] * exp(h)
            solve_phase_bulk!(phase)
            μp = copy(phase.bulk.mu_species)
            Qp = phase.bulk.net_charge[1]

            restore_phase!(phase, snap)
            phase.bulk.rho.species[j] = rho0[j] * exp(-h)
            solve_phase_bulk!(phase)
            μm = phase.bulk.mu_species
            Qm = phase.bulk.net_charge[1]

            for (ii, i) in enumerate(used)
                G[ii, jj] = (μp[i] - μm[i]) / (2h)
            end
            q[jj] = (Qp - Qm) / (2h)
        end
    finally
        restore_phase!(phase, snap)
        solve_phase_bulk!(phase)
    end

    ρ = rho0[used]
    sq = sqrt.(ρ)
    B = [sq[i] * G[i, j] / sq[j] for i in 1:n, j in 1:n]
    asym = norm(B - B') / max(norm(B), 1e-300)
    B = 0.5 * (B + B')
    g = q ./ sq

    # Semi-grand reduction over species with an imposed chemical potential
    fixed_mu = [!isnan(pS[i]) for i in used]
    f = findall(!, fixed_mu)
    p = findall(identity, fixed_mu)
    isempty(f) && error("Every species has an imposed chemical potential: nothing to test.")

    if isempty(p)
        Beff = B
        geff = g
    else
        Bpp_inv_Bpf = B[p, p] \ B[p, f]
        Bpp_inv_gp  = B[p, p] \ g[p]
        Beff = B[f, f] - B[f, p] * Bpp_inv_Bpf
        geff = g[f] - B[f, p] * Bpp_inv_gp
        Beff = 0.5 * (Beff + Beff')
    end

    # Restrict to electroneutral directions
    if norm(geff) > 1e-12 * max(1.0, norm(Beff)) && length(f) > 1
        N = nullspace(reshape(geff, 1, :))
    else
        N = Matrix{Float64}(I, length(f), length(f))
    end

    M = Symmetric(N' * Beff * N)
    E = eigen(M)
    yN = E.vectors[:, 1]
    y_f = N * yN

    direction = zeros(length(rho0))
    for (k, idx) in enumerate(f)
        direction[used[idx]] = y_f[k] / sq[idx]
    end
    if !isempty(p)
        y_p = -(Bpp_inv_Bpf * y_f)
        for (k, idx) in enumerate(p)
            direction[used[idx]] = y_p[k] / sq[idx]
        end
    end
    nd = maximum(abs, direction)
    nd > 0 && (direction ./= nd)

    return StabilityResult(E.values[1], collect(E.values), direction, String.(names), asym)
end

"""
    check_coexistence_stability(peq) -> (alpha, beta)

`stability_analysis` of both coexisting phases. Each phase of a binodal point
should be locally stable (`lambda_min > 0`); a negative value means the solver
found a point inside the spinodal, which is not a physical coexistence.
"""
function check_coexistence_stability(peq::PhaseEquilibria; h::Float64 = 1e-5)
    return (alpha = stability_analysis(peq.alpha; h = h),
            beta  = stability_analysis(peq.beta;  h = h))
end

"""
    spinodal_along(phase, rho_a, rho_b; tol = 1e-6, npoints = 21) -> NamedTuple

Locate the spinodal on the straight composition path ρ(t) = (1 - t) ρ_a + t ρ_b
(species densities, both end points electroneutral) by scanning `npoints` values of
t for a sign change of `lambda_min`, then bisecting. Returns the bracketing scan
and, when a crossing exists, `t`, the species densities and `lambda_min` there.
"""
function spinodal_along(phase, rho_a::AbstractVector, rho_b::AbstractVector;
                        tol::Float64 = 1e-6, npoints::Int = 21, h::Float64 = 1e-5)
    snap = snapshot_phase(phase)
    λ(t) = begin
        phase.bulk.rho.species .= (1 - t) .* rho_a .+ t .* rho_b
        stability_analysis(phase; h = h).lambda_min
    end

    ts = collect(range(0.0, 1.0; length = npoints))
    λs = Float64[]
    crossings = Tuple{Float64,Float64}[]
    try
        for t in ts
            push!(λs, λ(t))
        end
        for k in 1:npoints-1
            sign(λs[k]) != sign(λs[k+1]) && push!(crossings, (ts[k], ts[k+1]))
        end
        isempty(crossings) && return (t = nothing, species = nothing, lambda_min = nothing, scan_t = ts, scan_lambda = λs)

        lo, hi = crossings[1]
        λlo = λ(lo)
        while hi - lo > tol
            mid = 0.5 * (lo + hi)
            λm = λ(mid)
            if sign(λm) == sign(λlo)
                lo, λlo = mid, λm
            else
                hi = mid
            end
        end
        t = 0.5 * (lo + hi)
        ρt = (1 - t) .* rho_a .+ t .* rho_b
        λt = λ(t)
        return (t = t, species = ρt, lambda_min = λt, scan_t = ts, scan_lambda = λs)
    finally
        restore_phase!(phase, snap)
        solve_phase_bulk!(phase)
    end
end
