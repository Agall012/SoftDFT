"""
    struct BIMSAFreeEnergy <: ExcessFreeEnergy

Represents the TPT1-enhanced Mean Spherical Approximation (MSA) contribution to the excess free energy.

# Fields
- `dPhi::Vector{Float64}`: Per-bead excess chemical potential.
- `lng::Vector{Float64}`: Logarithmic bonding contributions (TPT1 correction).
- `wt_rho::Vector{Float64}`: Working array for weighted bead densities.
- `wt_bonds::Matrix{Float64}`: Working array for weighted bond densities.
"""
struct BIMSAFreeEnergy <: ExcessFreeEnergy
    dPhi     :: Vector{Float64}
    dPhi_seg :: Vector{Matrix{Float64}}
    lng      :: Vector{Float64}
    wt_rho   :: Vector{Float64}
    wt_bonds :: Matrix{Float64}
end

"""
    construct_free_energy(::Type{BIMSAFreeEnergy}, rho::BulkDensities) -> BIMSAFreeEnergy

Initializes a `BIMSAFreeEnergy` instance with zeroed fields based on the bead and bond counts.

# Arguments
- `rho::BulkDensities`: Bulk density object containing bead and bond information.

# Returns
- A `BIMSAFreeEnergy` object with all fields initialized to zero.
"""
function construct_free_energy(::Type{BIMSAFreeEnergy}, rho::BulkDensities)
    nbeads = length(rho.beads)
    nbonds = size(rho.bonds, 2)
    dPhi_seg = deepcopy(rho.segments)
    return BIMSAFreeEnergy(zeros(nbeads), dPhi_seg, zeros(nbonds), zeros(nbeads), zeros(nbonds, nbonds))
end


"""
    free_energy(molsys::MolecularSystem, bulk::BulkState, fe_model::BIMSAFreeEnergy) -> Float64

Computes the excess Helmholtz free energy contribution from the TPT1-corrected MSA (Mean Spherical Approximation) model.

# Arguments
- `molsys::MolecularSystem`: Molecular system structure containing monomer and bond properties.
- `bulk::BulkState`: Bulk state containing bead and bond densities.
- `fe_model::BIMSAFreeEnergy`: Structure holding intermediate values for the TPT1-MSA model.

# Returns
- `Float64`: Total excess free energy contribution from the TPT1-MSA model.
"""

function free_energy(molsys::MolecularSystem, bulk::BulkState, fe_model :: BIMSAFreeEnergy)

    # Densities
    rho = bulk.rho.beads
    rho_pairs = bulk.rho.pairs

    # Configurations
    @unpack configurations = molsys

    # Properties
    @unpack properties = molsys
    @unpack diameters, valences = properties.monomers
    @unpack bjerrum_length = properties.system

    return free_energy_bimsa(rho_pairs, configurations, rho, diameters, valences, bjerrum_length)
end

"""
    chemical_potential!(molsys::MolecularSystem, bulk::BulkState, fe_model::BIMSAFreeEnergy)

Computes the excess chemical potentials and logarithmic bonding terms from the TPT1-corrected MSA model, and stores them in the bulk state.

# Arguments
- `molsys::MolecularSystem`: Molecular system structure containing monomer and bond properties.
- `bulk::BulkState`: Bulk state containing densities and storage arrays for chemical potentials.
- `fe_model::BIMSAFreeEnergy`: Structure holding working arrays and output buffers (`dPhi`, `lng`).

# Side Effects
- Updates `bulk.mu_ex` with excess chemical potentials.
- Updates `bulk.lng` with logarithmic bonding corrections.
"""

function chemical_potential!(molsys::MolecularSystem, bulk::BulkState, fe_model :: BIMSAFreeEnergy)
    # Densities
    rho = bulk.rho.beads
    rho_pairs = bulk.rho.pairs

    # Configurations
    @unpack configurations = molsys

    # Properties
    @unpack properties = molsys
    @unpack diameters, valences = properties.monomers
    @unpack bjerrum_length = properties.system
    @unpack dPhi, dPhi_seg, lng = fe_model

    # Initial formulation will assume that nearest-neighbor correlations are all implicit in \mu^{el}
    compute_bimsa_deriv!(dPhi, dPhi_seg, lng, rho_pairs, configurations, rho, diameters, valences, bjerrum_length)

    @. bulk.mu_ex += dPhi
    @. bulk.mu_ex_seg += dPhi_seg
    @. bulk.lng += 0.0 #lng
end

"""
    free_energy_TPT1msa(ρ_bonds, bond_types, ρ, σ, Z, ℓB) -> Float64

Computes the total excess free energy for an ionic chain fluid using 
TPT1 corrections to the Mean Spherical Approximation (MSA).

# Arguments
- `ρ_bonds`: Bond densities for each bonded pair.
- `bond_types`: Vector of index pairs `(i, j)` representing bonded bead types.
- `ρ`: Bead densities for each species.
- `σ`: Bead diameters.
- `Z`: Valences (charges) of each bead type.
- `ℓB`: Bjerrum length.

# Returns
- Total excess free energy density (in units of kBT per unit volume).

# Notes
The total excess free energy is given by:

    Fᵉˣ = Fᵉˡ + Fᶜʰ

where:

    Fᵉˡ = Γ³ / (3π) - ℓB ⋅ ∑ᵢ ρᵢ Zᵢ (Zᵢ Γ + η σᵢ) / (1 + Γ σᵢ)

and

    Fᶜʰ = -½ ⋅ ∑ᵤ ρᵦᵤ ⋅ ln gᵤ

with

    ln gᵤ = -ℓB / Dᵢⱼ ⋅ Zₑᶠᶠ(i) ⋅ Zₑᶠᶠ(j)

    Zₑᶠᶠ(i) = (Zᵢ - η σᵢ²) / (1 + Γ σᵢ)

    σᵢⱼ = (σᵢ + σⱼ) / 2
"""

function free_energy_bimsa(ρ_pairs, configs, ρ, σ, Z, ℓB)
    Γ, η, _ = Gamma_bimsa(ρ_pairs, configs, ρ, σ, Z, ℓB)

    f_el = Γ^3/(3.0 * pi)
    
    for (k, ρ_k) in enumerate(ρ)
        f_el -= ρ_k/σ[k]*Z[k]^2
    end

    for (u, config_u) in enumerate(configs)
        N = length(config_u.topology.indices)
        for m in 1:N
            for n in m+1:N
                𝒟_mn, _, 𝒲_mn = calc_path_variables(config_u, m, n, σ, Γ)

                for (si, state_i) in enumerate(config_u.state_family[m])
                    for (sj, state_j) in enumerate(config_u.state_family[n])
                        X_i  = (Z[state_i] - η*σ[state_i]^2)
                        X_j  = (Z[state_j] - η*σ[state_j]^2)
                        
                        τ_mn_ij = (ℓB / 𝒟_mn) * X_i * X_j / 𝒲_mn

                        ρ_mn_ij = ρ_pairs[u][si, n, sj, m]

                        f_el -= ρ_mn_ij * τ_mn_ij
                    end
                end
            end
        end
    end

    return f_el
end

"""
    compute_TPT1msa_deriv!(dΦ, lng, ρ_bonds, bond_types, ρ, σ, Z, ℓB)

Computes the functional derivative of the TPT1-MSA excess free energy with respect to bead densities.

# Arguments
- `dΦ::Vector{Float64}`: Output vector for chemical potential contributions ∂Fᵉˣ/∂ρᵢ (modified in-place).
- `lng::Vector{Float64}`: Output vector for `log(gᵢⱼ)` values from electrostatic correction (modified in-place).
- `ρ_bonds::Vector{Float64}`: Bond densities for each bonded pair.
- `bond_types::Vector{Tuple{Int, Int}}`: List of bonded bead type pairs `(i, j)`.
- `ρ::Vector{Float64}`: Bead number densities.
- `σ::Vector{Float64}`: Bead diameters.
- `Z::Vector{Float64}`: Bead valences (charges).
- `ℓB::Float64`: Bjerrum length.

# Description
This function computes:

1. The MSA free energy derivative via `compute_msa_deriv!`.
2. The chain connectivity correction via the electrostatic TPT1 approximation.

The electrostatic contribution is:

    ln gᵢⱼ = -ℓB / σᵢⱼ ⋅ X(i) ⋅ X(j)

with:

    X(i) = (Zᵢ - η σᵢ²) / (1 + Γ σᵢ)

where `Γ` and `η` are the MSA screening parameters.

Their implicit ρ-dependence is handled using chain rule derivatives:

- ∂X/∂ρ accounts for ∂Γ/∂ρ and ∂η/∂ρ,
- ∂Γ/∂ρ is computed from its self-consistent closure relation.

The correction is accumulated in `dΦ` as:

    dΦᵢ += ∑ⱼ ½ ⋅ ρ_bond ⋅ ∂ln gⱼ/∂ρᵢ

Returns `dΦ` and `lng`, both modified in-place.
"""

function compute_bimsa_deriv!(dΦ, dΦ_seg, lng, ρ_pairs, configs, ρ, σ, Z, ℓB)

    @. lng = 0.0
    @. dΦ = 0.0

    Γ, η, H = Gamma_bimsa(ρ_pairs, configs, ρ, σ, Z, ℓB)

    u_star = -π/6 * sum(@~ @. ρ* σ * σ * (2.0 * (Z - η*σ*σ) / (1.0 + Γ*σ) + Z))
    
    @. dΦ = -ℓB * (Γ*(Z-η*σ^2)^2 / (1.0 + Γ*σ)
                    + (2.0/3.0)*η*σ*(3.0*Z-η*σ^2) 
                    + Z*u_star)

    for (u, config_u) in enumerate(configs)
        @. dΦ_seg[u] = 0.0
        N = length(config_u.topology.indices)
        for m in 1:N
            for n in 1:N
                m == n && continue
                𝒟_mn, _, 𝒲_mn = calc_path_variables(config_u, m, n, σ, Γ)

                for (si, state_i) in enumerate(config_u.state_family[m])
                    for (sj, state_j) in enumerate(config_u.state_family[n])
                        Z_i = Z[state_i]
                        Z_j = Z[state_j] 

                        X_i  = (Z_i - η*σ[state_i]^2)
                        X_j  = (Z_j - η*σ[state_j]^2)
                        
                        lng_el = -(2.0 * ℓB / 𝒟_mn) * (X_i*X_j) / 𝒲_mn

                        α_n_j = ρ_pairs[u][sj, n, si, m] / (ρ_pairs[u][si, m, si, m] + 1e-100)

                        dΦ_seg[u][si, m] -= α_n_j * lng_el
                    end
                end
            end
        end
    end
end

function Gamma_bimsa(ρ_pairs, configs, ρ, σ, Z, ℓB)

    tol = 1e-10
    Γ1 = 0.0
    κ = sqrt(4.0*π*ℓB * sum(@~ @. ρ * Z * Z))

    if κ < tol
        Γ   = κ / 2.0
        η   = 0.0
        H   = 2.0 / π
    else
        σ_eff = sum(@~ @. ρ*σ)/sum(ρ)

        η = 0.0

        x = σ_eff * sqrt(4.0*π*ℓB * sum(@~ @. ρ*Z*Z))
        Γ = (sqrt(1.0 + 2.0*x) - 1.0) / (2.0*σ_eff)

        term2 = 2.0/pi*(1.0 - π/6.0 * sum(@~ @. ρ*σ*σ*σ))
    
        max_iter = 1000
        iter = 0

        while true
            H_poly = 0.0
            η_poly = 0.0
            Γsq_poly = 0.0
            for (u, config_u) in enumerate(configs)
                N = length(config_u.topology.indices)
                for m in 1:N
                    for n in m+1:N
                        𝒟_mn, 𝒟star_mn, 𝒲_mn = calc_path_variables(config_u, m, n, σ, Γ)

                        for (si, state_i) in enumerate(config_u.state_family[m])
                            for (sj, state_j) in enumerate(config_u.state_family[n])
                                X_i  = (Z[state_i] - η*σ[state_i]^2)
                                X_j  = (Z[state_j] - η*σ[state_j]^2)
                                
                                ρ_mn_ij = ρ_pairs[u][si, n, sj, m]

                                H_poly += ρ_mn_ij * (2.0 / 𝒟_mn) * σ[state_i]^2 * σ[state_j]^2 / 𝒲_mn

                                η_poly += ρ_mn_ij * (1.0 / 𝒟_mn) * (Z[state_i] * σ[state_j]^2 + Z[state_j] * σ[state_i]^2) / 𝒲_mn

                                Γsq_poly += ρ_mn_ij * 𝒟star_mn * (2.0 * ℓB/ 𝒟_mn) * X_i * X_j / 𝒲_mn
                            end
                        end
                    end
                end
            end
            H = sum(@~ @. ρ * σ * σ * σ / (1.0 + Γ * σ)) + term2 + H_poly

            η = sum(@~ @. ρ * Z * σ / (1.0 + Γ * σ) + η_poly) / H 

            Γ1 = sqrt(π * ℓB * sum(@~ @. ρ * (Z - η * σ * σ) * (Z - η * σ * σ) / (1.0 + Γ * σ) / (1.0 + Γ * σ)) + π * Γsq_poly)

            # Update Γ with damping
            amix = 0.9
            Γ_new = (1.0 - amix) * Γ + amix * Γ1

            iter += 1
            if abs(Γ1 - Γ) < tol || iter ≥ max_iter
                Γ = Γ_new
                println(Γsq_poly)
                break
            end

            Γ = Γ_new
        end

        if iter == max_iter
            if isnan(abs(Γ1 - Γ))
                error("Γ is NaN")
            end
            @warn "Γ iteration reached max_iter = $max_iter without convergence (Δ = $(abs(Γ1 - Γ)))"
        end
    end

    return Γ, η, H
end

function calc_path_variables(config_u, m, n, σ, Γ)
    path = config_u.topology.paths[m, n]
    isempty(path) && error("Empty path for segments $m and $n.")

    𝒟_mn = 0.0
    𝒟star_mn = 0.0
    𝒲_mn = 1.0

    for i in path
        seg_i = config_u.state_family[i][1]
        σ_i = σ[seg_i]

        𝒟_mn += σ_i
        𝒟star_mn += σ_i / (1.0 + Γ * σ_i)
        𝒲_mn *= (1.0 + Γ * σ_i)
    end

    return 𝒟_mn, 𝒟star_mn, 𝒲_mn
end