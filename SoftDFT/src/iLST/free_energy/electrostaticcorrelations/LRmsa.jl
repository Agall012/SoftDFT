"""
    LRmsa.jl — long-range intrachain electrostatic correlations with a
    variational persistence length, for weak polyelectrolyte coacervation
    (the method of the earlier Fortran coacervation code of A. Gallegos).

The model adds to TPT1 (`TPT1mfmt` + `TPT1msa`, which treat bonded neighbours)
the two-body correlations between every pair of non-bonded segments of the same
chain, `|i - j| ≥ 2`, and the conformational free energy of the chain:

    f^LR = Σ_p ρ_p [ μ^ent_p(ℓ_p) - Σ_{|i-j|≥2} Σ_{s,t} h_p(i,s; j,t) ln g_p(r̂_ij; s, t) ]

with

- `ln g(r; s, t) = -ℓB / r · Z'(s) Z'(t) · exp(-κ (r - σ_ij))`, the MSA cavity
  correlation of two charged hard spheres at distance `r` minus their bare
  Coulomb energy (Henderson et al.); `Z' = (Z - η σ²) / (1 + Γ σ)`, and `κ` is
  the Debye parameter of all charged beads.
- `r̂_ij`, the thermally averaged distance of segments `i` and `j` from the
  worm-like chain with effective persistence length `ℓ_p`:
  `r̂² = 2 ℓ d [1 - ℓ/d (1 - exp(-d/ℓ))]`, `d` the contour distance; `r̂` is not
  allowed below contact, `σ_ij`.
- `h_p(i,s; j,t)`, the joint probability that segment `i` is in state `s` and
  segment `j` in state `t` in the nearest-neighbour Ising reference chain
  (exact pair probabilities from the propagators; see `needs_exact_pairs`).
- `μ^ent = -3/2 (M-1) ln(1 - w²/(M-1)) - 3 ln w`, Flory's uniform expansion
  free energy, `w² = r̂²_{1M} / ((M-1) b²)`, `b` the bond length.

`ℓ_p` minimises `μ^ent - Σ h ln g` for each chain at the current densities, so
no derivative with respect to `ℓ_p` enters the chemical potentials.

The ionization of segment `i` feels the one-body field

    φ_i(s) = -Σ_{|j-i|≥2} Σ_t P(s_j = t | s_i = s) ln g(r̂_ij; s, t)

(stored in `mu_ex_seg`), which counts every pair twice; the chain chemical
potential therefore gets `+ Σ h ln g + μ^ent` on top of `-ln Ξ`. The density
dependence of `Γ`, `η` and `κ` gives the bead excess chemical potentials (the
inter-chain part). These are the expressions of the original Fortran code
(`Bulk_mu`, `Min_Conformation`, `deriv_CH_seg`).

Restrictions: linear chains only; the bond length is the mean of the two bead
diameters; the diameter of a segment is that of its first state.
"""
struct LRMSAFreeEnergy <: ExcessFreeEnergy
    dPhi     :: Vector{Float64}           # bead excess chemical potential (implicit Γ, η, κ dependence)
    dPhi_seg :: Vector{Matrix{Float64}}   # one-body field φ_i(s) per species [state, segment]
    lp       :: Vector{Float64}           # effective persistence length per species (NaN: not a chain)
    mu_ent   :: Vector{Float64}           # Flory conformational free energy per chain
    S_lr     :: Vector{Float64}           # Σ_{|i-j|≥2} Σ_st h ln g per chain
end

function construct_free_energy(::Type{LRMSAFreeEnergy}, rho::BulkDensities)
    nbeads   = length(rho.beads)
    nspecies = length(rho.species)
    dPhi_seg = [zeros(size(m)) for m in rho.segments]
    return LRMSAFreeEnergy(zeros(nbeads), dPhi_seg, fill(NaN, nspecies),
                           zeros(nspecies), zeros(nspecies))
end

needs_exact_pairs(::LRMSAFreeEnergy) = true
mixes_segment_field(::LRMSAFreeEnergy) = true

# -------------------------------------------------------------------------
# Worm-like chain and Flory expansion
# -------------------------------------------------------------------------

"""
    wlc_r2(ℓ, d) -> Float64

Mean squared distance of two points a contour length `d` apart on a worm-like
chain of persistence length `ℓ`: `2 ℓ d [1 - ℓ/d (1 - exp(-d/ℓ))]`.
"""
@inline function wlc_r2(ℓ::Float64, d::Float64)
    x = d / ℓ
    return 2.0 * ℓ * d * (1.0 + expm1(-x) / x)
end

"""
    flory_entropy(ℓ, M, b) -> Float64

Flory uniform-expansion free energy (in kBT) of a chain of `M` segments with
bond length `b`, for the worm-like end-to-end distance with persistence length
`ℓ`: `-3/2 (M-1) ln(1 - w²/(M-1)) - 3 ln w`, `w² = r̂²_ee / ((M-1) b²)`.
"""
function flory_entropy(ℓ::Float64, M::Int, b::Float64)
    n = M - 1
    w2 = wlc_r2(ℓ, n * b) / (n * b^2)
    return -1.5 * n * log1p(-w2 / n) - 1.5 * log(w2)
end

# -------------------------------------------------------------------------
# MSA screening parameters and their density derivatives
# -------------------------------------------------------------------------

"""
    msa_screening_derivatives(ρ, σ, Z, ℓB) -> (Γ, η, κ, dΓ, dη, dκ)

MSA parameters `Γ`, `η`, the Debye parameter `κ` and their derivatives with
respect to each bead density (vectors), from implicit differentiation of the
MSA closure (same expressions as `compute_TPT1msa_deriv!`).
"""
function msa_screening_derivatives(ρ, σ, Z, ℓB)
    nb = length(ρ)
    dΓ = zeros(nb); dη = zeros(nb); dκ = zeros(nb)

    κ = sqrt(4.0*π*ℓB * sum(@~ @. ρ * Z * Z))
    Γ, η, H = Gamma_msa(ρ, σ, Z, ℓB)

    if κ > 1e-300
        @. dκ = 2.0*π*ℓB * Z^2 / κ
    end

    if isapprox(Γ, 0.0)
        return Γ, η, κ, dΓ, dη, dκ
    end

    ∂f_Γ = -2.0*π*ℓB * sum(@~ @. ρ*σ * (Z - η*σ*σ)^2 / (1.0 + Γ*σ)^3)
    ∂f_η = -2.0*π*ℓB * sum(@~ @. ρ*σ*σ * (Z - η*σ*σ) / (1.0 + Γ*σ)^2)
    ∂η_Γ = -1.0/H * sum(@~ @. ρ*Z*σ*σ / (1.0 + Γ*σ)^2)
    ∂η_H = -η / H
    ∂H_Γ = -sum(@~ @. ρ*σ^4 / (1.0 + Γ*σ)^2)
    dη_Γ = ∂η_Γ + ∂η_H*∂H_Γ
    denom = 1.0 / (2.0*Γ - ∂f_η*dη_Γ - ∂f_Γ)

    for w in 1:nb
        inv1 = 1.0 / (1.0 + Γ*σ[w])
        X_w  = (Z[w] - η*σ[w]^2) * inv1
        ∂f_ρ = π*ℓB * X_w^2
        ∂η_ρ = σ[w] / H * Z[w] * inv1
        ∂H_ρ = σ[w]^3 * (inv1 - 1.0/3.0)

        dΓ[w] = (∂f_ρ + ∂f_η * (∂η_ρ + ∂η_H*∂H_ρ)) * denom
        dη[w] = ∂η_ρ + ∂η_H*∂H_ρ + dη_Γ * dΓ[w]
    end

    return Γ, η, κ, dΓ, dη, dκ
end

# -------------------------------------------------------------------------
# Chain geometry
# -------------------------------------------------------------------------

function is_linear_chain(topology)
    ch = topology.children
    n = length(ch)
    for k in 1:n-1
        ch[k] == [k + 1] || return false
    end
    return isempty(ch[n])
end

"""
    chain_geometry(config, σ) -> (σseg, contour, b)

Segment diameters (first state), cumulative contour position of each segment
and the mean bond length of a linear chain.
"""
function chain_geometry(config, σ)
    sf = config.state_family
    n = length(sf)
    σseg = [σ[sf[k][1]] for k in 1:n]
    contour = zeros(n)
    for k in 2:n
        contour[k] = contour[k-1] + 0.5 * (σseg[k-1] + σseg[k])
    end
    b = n > 1 ? contour[n] / (n - 1) : σseg[1]
    return σseg, contour, b
end

@inline function pair_distance(ℓ, d, σij)
    return max(σij, sqrt(wlc_r2(ℓ, d)))
end

# -------------------------------------------------------------------------
# Persistence length: stationary point of μ^ent - Σ h ln g along ln ℓ
# -------------------------------------------------------------------------

"""
    dwlc_r2(ℓ, d) -> Float64

`∂ r̂² / ∂ℓ` of the worm-like chain: `2d + 4ℓ (exp(-d/ℓ) - 1) + 2d exp(-d/ℓ)`.
"""
@inline function dwlc_r2(ℓ::Float64, d::Float64)
    x = d / ℓ
    return 2.0 * d + 4.0 * ℓ * expm1(-x) + 2.0 * d * exp(-x)
end

"""
    dflory_entropy(ℓ, M, b) -> Float64

`∂ μ^ent / ∂ℓ` for `flory_entropy`.
"""
function dflory_entropy(ℓ::Float64, M::Int, b::Float64)
    n = M - 1
    d = n * b
    w2 = wlc_r2(ℓ, d) / (n * b^2)
    dw2 = dwlc_r2(ℓ, d) / (n * b^2)
    return (1.5 / (1.0 - w2 / n) - 1.5 / w2) * dw2
end

"""
    optimal_persistence_length(g, dg, b; ℓ_guess = NaN) -> ℓ

Minimiser of the chain free energy `g(ℓ)` over `ℓ ∈ [1e-3 b, 1e4 b]`, found as
the root of its derivative `dg(ℓ)` by bisection on `ln ℓ` (the root is located
to machine precision, so that the fields built on `ℓ` do not limit the
convergence of the bulk solver). A finite `ℓ_guess` is used to bracket the root
first; otherwise a coarse scan of `g` on a log grid locates the minimum.
"""
function optimal_persistence_length(g, dg, b; ℓ_guess = NaN)
    D(x) = dg(b * exp(x))
    lo, hi = log(1e-3), log(1e4)

    bracket = nothing
    if isfinite(ℓ_guess) && ℓ_guess > 0
        x0 = log(ℓ_guess / b)
        for δ in (0.05, 0.5)
            a, c = max(x0 - δ, lo), min(x0 + δ, hi)
            if D(a) < 0.0 && D(c) > 0.0
                bracket = (a, c)
                break
            end
        end
    end

    if bracket === nothing
        xs = collect(range(lo, hi; length = 121))
        gs = [g(b * exp(x)) for x in xs]
        k = argmin(gs)
        a = xs[max(k - 1, 1)]
        c = xs[min(k + 1, length(xs))]
        if !(D(a) < 0.0 && D(c) > 0.0)
            return b * exp(xs[k])        # minimum at the edge of the range
        end
        bracket = (a, c)
    end

    a, c = bracket
    for _ in 1:200
        m = 0.5 * (a + c)
        (m == a || m == c) && break
        D(m) > 0.0 ? (c = m) : (a = m)
    end
    return b * exp(0.5 * (a + c))
end

# -------------------------------------------------------------------------
# Free energy interface
# -------------------------------------------------------------------------

function free_energy(molsys::MolecularSystem, bulk::BulkState, fe_model::LRMSAFreeEnergy)
    f = 0.0
    for u in eachindex(bulk.rho.species)
        isfinite(fe_model.lp[u]) || continue
        f += bulk.rho.species[u] * (fe_model.mu_ent[u] - fe_model.S_lr[u])
    end
    return f
end

"""
    pressure_species_term(molsys, bulk, fe_model::LRMSAFreeEnergy)

`Σ_p ρ_p (Σ h ln g + μ^ent)`: the part of `Σ_p ρ_p μ_p` that the chain
chemical potentials get from this model on top of `-ln Ξ` (see `eval_bulk_pressure`).
"""
function pressure_species_term(molsys::MolecularSystem, bulk::BulkState, fe_model::LRMSAFreeEnergy)
    t = 0.0
    for u in eachindex(bulk.rho.species)
        isfinite(fe_model.lp[u]) || continue
        t += bulk.rho.species[u] * (fe_model.S_lr[u] + fe_model.mu_ent[u])
    end
    return t
end

function chemical_potential!(molsys::MolecularSystem, bulk::BulkState, fe_model::LRMSAFreeEnergy)
    @unpack properties, configurations = molsys
    @unpack diameters, valences = properties.monomers
    @unpack bjerrum_length = properties.system
    @unpack dPhi, dPhi_seg, lp, mu_ent, S_lr = fe_model

    σ, Z, ℓB = diameters, valences, bjerrum_length
    ρ = bulk.rho.beads
    nb = length(ρ)

    Γ, η, κ, dΓ, dη, dκ = msa_screening_derivatives(ρ, σ, Z, ℓB)
    X = @. (Z - η*σ^2) / (1.0 + Γ*σ)

    # Accumulators for the implicit (Γ, η, κ) density derivative:
    #   A[s,t] = Σ_p ρ_p Σ_ij h(i,s; j,t) e^{-κ(r-σ)}/r,  B = Σ_p ρ_p Σ_ij K_ij (r-σ) e^{-κ(r-σ)}/r
    A = zeros(nb, nb)
    B = 0.0

    for (u, config) in enumerate(configurations)
        @. dPhi_seg[u] = 0.0
        sf = config.state_family
        n = length(sf)
        ρu = bulk.rho.species[u]

        if n < 3 || !(config.species_model isa freely_jointed)
            lp[u] = NaN; mu_ent[u] = 0.0; S_lr[u] = 0.0
            continue
        end
        is_linear_chain(config.topology) ||
            error("LRmsa supports linear chains only (species $u is branched).")

        P = bulk.rho.pairs[u]
        σseg, contour, b = chain_geometry(config, σ)

        # K[i,j] = Σ_st h(i,s; j,t) X_s X_t  (pair-state averaged product of effective valences)
        K = zeros(n, n)
        if ρu > 1e-300
            for i in 1:n-2, j in i+2:n
                kij = 0.0
                for (si, st_i) in enumerate(sf[i]), (sj, st_j) in enumerate(sf[j])
                    kij += P[sj, j, si, i] * X[st_i] * X[st_j]
                end
                K[i, j] = kij / ρu
            end
        end

        # chain free energy as a function of ℓ: μ^ent(ℓ) - Σ h ln g = μ^ent + ℓB Σ K e^{-κ(r-σ)}/r
        function g_chain(ℓ)
            v = flory_entropy(ℓ, n, b)
            for i in 1:n-2, j in i+2:n
                K[i, j] == 0.0 && continue
                σij = 0.5 * (σseg[i] + σseg[j])
                r = pair_distance(ℓ, contour[j] - contour[i], σij)
                v += ℓB * K[i, j] * exp(-κ * (r - σij)) / r
            end
            return v
        end
        function dg_chain(ℓ)
            v = dflory_entropy(ℓ, n, b)
            for i in 1:n-2, j in i+2:n
                K[i, j] == 0.0 && continue
                σij = 0.5 * (σseg[i] + σseg[j])
                d = contour[j] - contour[i]
                r2 = wlc_r2(ℓ, d)
                r2 > σij^2 || continue                 # at contact r̂ does not depend on ℓ
                r = sqrt(r2)
                q = exp(-κ * (r - σij)) / r
                v -= ℓB * K[i, j] * q * (κ + 1.0 / r) * dwlc_r2(ℓ, d) / (2.0 * r)
            end
            return v
        end

        ℓ = optimal_persistence_length(g_chain, dg_chain, b; ℓ_guess = lp[u])
        lp[u] = ℓ
        mu_ent[u] = flory_entropy(ℓ, n, b)

        S = 0.0
        for i in 1:n-2, j in i+2:n
            σij = 0.5 * (σseg[i] + σseg[j])
            r = pair_distance(ℓ, contour[j] - contour[i], σij)
            E = exp(-κ * (r - σij)) / r          # ln g(s,t) = -ℓB X_s X_t E
            S -= ℓB * K[i, j] * E

            ρu > 1e-300 || continue
            # implicit-derivative accumulators
            for (si, st_i) in enumerate(sf[i]), (sj, st_j) in enumerate(sf[j])
                A[st_i, st_j] += P[sj, j, si, i] * E
            end
            B += ρu * K[i, j] * (r - σij) * E

            # one-body fields: φ_i(s) = -Σ_t P(t|s) ln g = ℓB X_s E Σ_t P(t|s) X_t (and i ↔ j)
            for (si, st_i) in enumerate(sf[i])
                ρ_si = P[si, i, si, i]
                ρ_si > 1e-300 || continue
                acc = 0.0
                for (sj, st_j) in enumerate(sf[j])
                    acc += P[sj, j, si, i] * X[st_j]
                end
                dPhi_seg[u][si, i] += ℓB * X[st_i] * E * acc / ρ_si
            end
            for (sj, st_j) in enumerate(sf[j])
                ρ_sj = P[sj, j, sj, j]
                ρ_sj > 1e-300 || continue
                acc = 0.0
                for (si, st_i) in enumerate(sf[i])
                    acc += P[sj, j, si, i] * X[st_i]
                end
                dPhi_seg[u][sj, j] += ℓB * X[st_j] * E * acc / ρ_sj
            end
        end
        S_lr[u] = S

        bulk.mu_species[u] += S + mu_ent[u]
    end

    # dΦ_w = ∂f^LR/∂ρ_w at fixed h and ℓ:  f^LR ∋ +ℓB Σ A_st X_s X_t
    #   ∂X_s/∂ρ_w = -(σ_s² dη_w + σ_s X_s dΓ_w) / (1 + Γ σ_s);  ∂E/∂ρ_w = -(r-σ) E dκ_w
    @. dPhi = 0.0
    for w in 1:nb
        acc = 0.0
        for s in 1:nb, t in 1:nb
            A[s, t] == 0.0 && continue
            dXs = -(σ[s]^2 * dη[w] + σ[s] * X[s] * dΓ[w]) / (1.0 + Γ*σ[s])
            dXt = -(σ[t]^2 * dη[w] + σ[t] * X[t] * dΓ[w]) / (1.0 + Γ*σ[t])
            acc += A[s, t] * (dXs * X[t] + X[s] * dXt)
        end
        dPhi[w] = ℓB * (acc - B * dκ[w])
    end

    @. bulk.mu_ex += dPhi
    for u in eachindex(dPhi_seg)
        @. bulk.mu_ex_seg[u] += dPhi_seg[u]
    end
    return nothing
end
