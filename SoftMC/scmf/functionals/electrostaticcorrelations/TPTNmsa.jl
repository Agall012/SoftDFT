
struct scTPTNmsaFunctional{M, N, O} <: AbstractFunctional
    weight_fft_K :: Array{Float64, N}
    Zeff_K :: Array{Float64, N} # real space
    kappa_K :: Array{Float64, M} # real space

    dZeff_K :: Array{Float64, O} # real space
    dkappa_K :: Array{Float64, N} # real space

    model        :: MSAFreeEnergy
end

"""
    construct_functional(::Type{scTPTNmsaFunctional}, molsys::MolecularSystem, bulk::BulkState, geometry::CartesianCoord) -> scTPTNmsaFunctional

Constructs a `scTPTNmsaFunctional` object for electrostatic correlation using TPT1 + MSA model.

# Arguments
- `molsys`: Molecular system containing monomer diameters.
- `bulk`: Bulk state with free energy model instances.
- `geometry`: Defines spatial discretization (`NP`, `bin_width`).

# Returns
- A fully initialized `scTPTNmsaFunctional` object.
"""
function construct_functional(::Type{scTPTNmsaFunctional},
                              molsys::MolecularSystem,
                              bulk::BulkState,
                              geometry::CartesianCoord)
                              
    @unpack NP, bin_width, features = geometry
    @unpack mirrored, offset = features
    @unpack diameters = molsys.properties.monomers
    
    # work on the calculation domain
    NP_star   = compute_full_domain(NP, mirrored, offset)
    dims_star = (NP_star..., length(diameters))
    
    dims_NB = (NP..., length(diameters))

    kappa_K = zeros(Float64, NP)
    Zeff_K = zeros(Float64, dims_NB)

    dims_deriv = (dims_NB..., length(diameters))
    dZeff_K = zeros(Float64, dims_deriv)
    dkappa_K = zeros(Float64, dims_star)

    weight_fft_K = zeros(Float64, dims_star)
    weight_fft   = zeros(Float64, NP_star)
    Rsys_star    = CartesianIndices(NP_star)

    for (j, σ) in enumerate(diameters)
        bval = σ / 2.0
        delta_func_fft!(weight_fft, bin_width, bval)
        @inbounds for K_star in Rsys_star
            weight_fft_K[K_star, j] = weight_fft[K_star] / (4π * bval^2)
        end
    end

    model = only(filter(e -> isa(e, MSAFreeEnergy), bulk.fe_model))

    return scTPTNmsaFunctional{ndims(kappa_K),ndims(weight_fft_K),ndims(dZeff_K)}(weight_fft_K, Zeff_K, kappa_K, dZeff_K, dkappa_K, model)
end



function compute_bead_weighted_densities(bulk_system::IsingLST,
                                         fields::SpatialFields,
                                         fe_term::scTPTNmsaFunctional)
    @unpack rho_beads_hat, f_hat, plan_backward = fields.fourier
    @unpack weight_fft_K = fe_term
    Rsys_star = CartesianIndices(f_hat)

    wt_rho_K = similar(rho_beads_hat, Float64)

    for j in axes(rho_beads_hat, ndims(rho_beads_hat))
        for K_star in Rsys_star
            f_hat[K_star] = rho_beads_hat[K_star, j] * weight_fft_K[K_star, j]
        end

        f_hat = plan_backward * f_hat

        for K_star in Rsys_star
            wt_rho_K[K_star, j] = abs(real(f_hat[K_star]))
        end
    end

    return wt_rho_K
end


function compute_pointwise_free_energy(fe_term::scTPTNmsaFunctional,
                                       wt_rho_K::AbstractArray,
                                       wt_bonds_K::AbstractArray,
                                       bulk_system, geometry)
    @unpack NP, features = geometry
    @unpack mirrored, offset = features

    @unpack wt_rho = fe_term.model
    @unpack bond_types = bulk_system.molsys.properties
    @unpack diameters, valences = bulk_system.molsys.properties.monomers
    @unpack bjerrum_length = bulk_system.molsys.properties.system

    fe = 0.0
    for K in CartesianIndices(NP)
        K_star = to_star_index(K, offset, mirrored)

        @views @. wt_rho   = wt_rho_K[K_star, :]

        
        # calc two-body free energy
        # --> actually, could just not have this term
        #     since it directly cancels with μ^ex part
    end

    return fe
end


function compute_pointwise_derivative(fe_term::scTPTNmsaFunctional,
                                      wt_rho_K::AbstractArray,
                                      bulk_system, geometry, fields, configuration)

    @unpack offset, mirrored = geometry.features

    @unpack dZeff_K, dkappa_K, Zeff_K, kappa_K = fe_term
    @unpack wt_rho = fe_term.model
    @unpack bond_types = bulk_system.molsys.properties
    @unpack diameters, valences = bulk_system.molsys.properties.monomers
    @unpack bjerrum_length = bulk_system.molsys.properties.system
    
    for K in CartesianIndices(kappa_K)
        K_star = to_star_index(K, offset, mirrored)
        @views @. wt_rho   = wt_rho_K[K_star, :]

        dZeff = @view dZeff_K[K, :, :]
        dkappa = @view dkappa_K[K, :]
        
        derivFE_TPTNmsa(dZeff, dkappa, wt_rho, diameters, valences, bjerrum_length)
    end

    @unpack bin_width = geometry
    binned = prod(bin_width)
    ndim = length(bin_width) + 1

    dPhi_K = zeros(Float64, size(wt_rho_K))
    BJ = bjerrum_length
    for (u, config_u) in enumerate(configuration)
        num_chains = size(config_u)[end]
        if any(x -> x == true, fields.fixed[u].segments)
            norm = fields.fixed[u].density[1]/num_chains/binned
        else
            norm = bulk_system.bulk.rho.species[u]/num_chains/binned
        end

        state_family = bulk_system.molsys.configurations[u].state_family
        for config in config_u
            L = 0
            for segment_i in eachslice(config; dims=2)
                L += 1

                _, K = build_index(segment_i, bin_width)
                K_star = to_star_index(K, offset, mirrored)

                i = state_family[L][round(Int, segment_i[4])]

                L1 = 0
                for segment_j in eachslice(config; dims=2)
                    L1 += 1
                    L1 <= L && continue  # only consider L < L1

                    _, K1 = build_index(segment_j, bin_width)
                    K1_star = to_star_index(K1, offset, mirrored)

                    j = state_family[L1][round(Int, segment_j[4])]

                    σ_ij = (diameters[i] + diameters[j])/2.0
                    r_ij = 0.0
                    for v in 1:3
                        r_ij += (config[v, L] - config[v, L1])^2
                    end
                    r_ij = sqrt(r_ij)

                    for M in eachindex(diameters)
                        dlny_el = -BJ/r_ij*exp(-kappa_K[K]*(r_ij-σ_ij)) *
                            (dZeff_K[K, i, M]*Zeff_K[K, j]+Zeff_K[K, i]*dZeff_K[K, j, M] 
                                + Zeff_K[K, i]*Zeff_K[K, j]*dkappa_K[K, M]*(r_ij-σ_ij))

                        dPhi_K[K_star, M] -= norm*dlny_el/2.0

                        dlny_el = -BJ/r_ij*exp(-kappa_K[K1]*(r_ij-σ_ij)) *
                            (dZeff_K[K1, i, M]*Zeff_K[K1, j]+Zeff_K[K1, i]*dZeff_K[K1, j, M] 
                                + Zeff_K[K1, i]*Zeff_K[K1, j]*dkappa_K[K1, M]*(r_ij-σ_ij))

                        dPhi_K[K1_star, M] -= norm*dlny_el/2.0
                    end
                end
            end
        end
    end

    apply_mirroring!(dPhi_K, geometry)

    return dPhi_K
end


function accumulate_mu_ex!(bulk_system::IsingLST,
                           fields::SpatialFields,
                           fe_term::scTPTNmsaFunctional,
                           dPhi_K::AbstractArray)

    @unpack f_hat, plan_forward, mu_sim_hat = fields.fourier
    @unpack weight_fft_K = fe_term
    Rsys_star = CartesianIndices(f_hat)
    
    for j in axes(dPhi_K, ndims(dPhi_K))
        for K_star in Rsys_star
            f_hat[K_star] = dPhi_K[K_star, j]
        end

        f_hat = plan_forward * f_hat

        for K_star in Rsys_star
            mu_sim_hat[K_star, j] += f_hat[K_star] * weight_fft_K[K_star, j]
        end
    end
end


function eval_mu_functional!(bulk_system::IsingLST,
                             fields::SpatialFields,
                             geometry,
                             configuration,
                             fe_term::scTPTNmsaFunctional)

    wt_rho_K = compute_bead_weighted_densities(bulk_system, fields, fe_term)

    dPhi_K = compute_pointwise_derivative(fe_term, wt_rho_K, bulk_system, geometry, fields, configuration)

    accumulate_mu_ex!(bulk_system, fields, fe_term, dPhi_K)
end


function eval_two_body_terms!(bulk_system::IsingLST,
                             fields::SpatialFields,
                             geometry,
                             fe_term::scTPTNmsaFunctional)

    wt_rho_K = compute_bead_weighted_densities(bulk_system, fields, fe_term)

    compute_pointwise_terms(fe_term, wt_rho_K, bulk_system, geometry)
end


function derivFE_TPTNmsa(dZeff, dkappa, rho, DP, ZP, BJ)

    @. dZeff = 0.0
    @. dkappa = 0.0

    Gam, eta, Hgam = Gamma_msa(rho, DP, ZP, BJ)

    kappa = sqrt(4.0*pi*BJ*sum(@~ @. rho*ZP*ZP))
    
    if kappa > 1e-10
        @. dkappa = 2.0*pi*BJ*ZP^2/kappa
    else
        @. dkappa = 0.0
    end

    pdf_gam = -2.0*pi*BJ*
        sum(@~ @. rho*(ZP-eta*DP*DP)/(1.0+Gam*DP)*(ZP-eta*DP*DP)/(1.0+Gam*DP)/(1.0+Gam*DP)*DP)

    pdf_eta = -2.0*pi*BJ*
        sum(@~ @. rho*DP*DP*(ZP-eta*DP*DP)/(1.0+Gam*DP)/(1.0+Gam*DP))

    pdeta_gam = -1.0/Hgam*sum(@~ @. rho*ZP*DP*DP/(1.0+Gam*DP)/(1.0+Gam*DP))

    pdeta_Hgam = -eta/Hgam

    pdHgam_gam = -6.0/pi*sum(@~ @. pi/6.0*rho*DP*DP*DP*DP/(1.0+Gam*DP)/(1.0+Gam*DP))

    deta_gam = pdeta_gam + pdeta_Hgam*pdHgam_gam

    denom = 1.0 / (2.0*Gam-pdf_eta*deta_gam-pdf_gam)
    for W in eachindex(rho)
        inv_1_plus_GamDP = 1.0 / (1.0 + Gam*DP[W])
        ZeffW = (ZP[W]-eta*DP[W]^2)*inv_1_plus_GamDP

        pdf_rho = pi*BJ*ZeffW^2
        pdeta_rho = DP[W]/Hgam*ZP[W]*inv_1_plus_GamDP
        pdHgam_rho = DP[W]^3*(inv_1_plus_GamDP-1.0/3.0)

        # total derivatives: eta depends on rho explicitly, through Hgam and through Gam
        dGam_rho = (pdf_rho+pdf_eta*(pdeta_rho + pdeta_Hgam*pdHgam_rho))*denom
        deta_rho = pdeta_rho + pdeta_Hgam*pdHgam_rho + deta_gam*dGam_rho

        for J in eachindex(rho)
            # J terms
            inv_1_plus_GamDPJ = 1.0/(1.0+Gam*DP[J])

            ZeffJ = (ZP[J]-eta*DP[J]^2)*inv_1_plus_GamDPJ

            pdZeffJ_eta = DP[J]^2 * inv_1_plus_GamDPJ
            pdZeffJ_Gam = DP[J] * ZeffJ * inv_1_plus_GamDPJ

            dZeff[J, W] = -(pdZeffJ_eta * deta_rho + pdZeffJ_Gam * dGam_rho)
        end
    end
end



function terms_TPTNmsa(Zeff, rho, DP, ZP, BJ)

    @. Zeff = ZP

    Gam, eta, _ = Gamma_msa(rho, DP, ZP, BJ)

    kappa = sqrt(4.0*pi*BJ*sum(@~ @. rho*ZP*ZP))

    for J in eachindex(rho)
        Zeff[J] = (ZP[J]-eta*DP[J]^2)/(1.0+Gam*DP[J])
    end
    
    return kappa
end


function compute_pointwise_terms(fe_term::scTPTNmsaFunctional,
                                      wt_rho_K::AbstractArray,
                                      bulk_system, geometry)

    @unpack Zeff_K, kappa_K = fe_term
    @unpack wt_rho = fe_term.model
    @unpack diameters, valences = bulk_system.molsys.properties.monomers
    @unpack bjerrum_length = bulk_system.molsys.properties.system
    @unpack offset, mirrored = geometry.features

    for K in CartesianIndices(kappa_K)
        K_star = to_star_index(K, offset, mirrored)
        @views @. wt_rho   = wt_rho_K[K_star, :]

        Zeff = @view Zeff_K[K, :]

        kappa_K[K] = terms_TPTNmsa(Zeff, wt_rho, diameters, valences, bjerrum_length)
    end
end




function calculate_E_LR(u, config, dft_system, fe_term :: scTPTNmsaFunctional)
    @unpack bulk_system, geometry = dft_system
    @unpack molsys = bulk_system
    @unpack bin_width = geometry
    @unpack diameters, valences = molsys.properties.monomers
    @unpack topology, state_family = molsys.configurations[u]
    @unpack Zeff_K, kappa_K = fe_term

    ℓB = molsys.properties.system[:bjerrum_length]

    E_LR = 0.0
    num_segments = length(state_family)
    for L in 1:num_segments-1
        _, K = build_index(config, L, bin_width)
        i = state_family[L][round(Int, config[4, L])]

        for L1 in L+1:num_segments
            _, K1 = build_index(config, L1, bin_width)
            j = state_family[L1][round(Int, config[4, L1])]
                
            σ_ij = (diameters[i] + diameters[j])/2.0
            r_ij = 0.0
            for v in 1:3
                r_ij += (config[v, L] - config[v, L1])^2
            end
            r_ij = sqrt(r_ij)

            lng_K = ℓB/r_ij*Zeff_K[K, i]*Zeff_K[K, j]*exp(-kappa_K[K]*(r_ij-σ_ij))
            lng_K1 = ℓB/r_ij*Zeff_K[K1, i]*Zeff_K[K1, j]*exp(-kappa_K[K1]*(r_ij-σ_ij))

            E_LR += (lng_K + lng_K1)/2.0
        end
    end

    return E_LR
end