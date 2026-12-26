
struct scTPTNmfmtFunctional{N, P} <: AbstractFunctional
    weight_fft_K :: Array{Float64, N}  # for each species
    nai_K        :: Array{Float64, N}
    dlny_na_K    :: Array{Float64, P}  # for each bond
    model        :: MFMTFreeEnergy
end

"""
    construct_functional(::Type{scTPTNmfmtFunctional}, molsys::MolecularSystem, bulk::BulkState, geometry::CartesianCoord) -> scTPTNmfmtFunctional

Constructs a `scTPTNmfmtFunctional` object for the TPT1-MFMT free energy model.

# Arguments
- `molsys`: Molecular system including segment diameters.
- `bulk`: Bulk state containing the TPT1-MFMT model.
- `geometry`: Simulation grid geometry (`NP`, `bin_width`).

# Returns
- A fully initialized `scTPTNmfmtFunctional` object.
"""
function construct_functional(::Type{scTPTNmfmtFunctional}, molsys::MolecularSystem, bulk::BulkState, geometry::CartesianCoord)
    @unpack NP, bin_width, mirrored, offset = geometry
    @unpack diameters = molsys.properties.monomers

    # work on the calculation domain
    NP_star   = compute_full_domain(NP, mirrored, offset)
    dims_star = (NP_star..., 5, length(diameters))

    weight_fft_K = zeros(Float64, dims_star)
    weight_fft   = zeros(Float64, NP_star)
    Rsys_star    = CartesianIndices(NP_star)

    # n2 term: scalar surface area
    for (j, σ) in enumerate(diameters)
        bval = σ / 2.0
        delta_func_fft!(weight_fft, bin_width, bval)
        for K_star in Rsys_star
            weight_fft_K[K_star, 1, j] = weight_fft[K_star]
        end
    end

    # n3 term: scalar volume
    for (j, σ) in enumerate(diameters)
        bval = σ / 2.0
        step_func_fft!(weight_fft, bin_width, bval)
        for K_star in Rsys_star
            weight_fft_K[K_star, 2, j] = weight_fft[K_star]
        end
    end

    # nV2 vector terms (x, y, z)
    for (j, σ) in enumerate(diameters)
        bval = σ / 2.0
        for v in eachindex(NP)
            bval = diameters[j] / 2.0
            vectored_delta_func_fft!(weight_fft, v, bin_width, bval)
            for K_star in Rsys_star
                weight_fft_K[K_star, v + 2, j] = weight_fft[K_star]
            end
        end
    end

    nai_K = zeros(Float64, (NP..., 5, length(diameters)))
    dims_types = (NP..., 5, length(diameters), length(diameters))
    dlny_na_K = zeros(Float64, dims_types)

    model = only(filter(e -> isa(e, MFMTFreeEnergy), bulk.fe_model))
    return scTPTNmfmtFunctional{ndims(weight_fft_K), ndims(dlny_na_K)}(weight_fft_K, nai_K, dlny_na_K, model)
end


function compute_bead_weighted_densities(bulk_system::IsingLST,
                                         fields::SpatialFields,
                                         fe_term::scTPTNmfmtFunctional)

    @unpack rho_beads_hat, plan_backward, f_hat = fields.fourier
    @unpack weight_fft_K = fe_term

    NB = size(rho_beads_hat, ndims(rho_beads_hat))
    nai_K = similar(f_hat, Float64, size(f_hat)..., 5, NB)
    Rsys_star = CartesianIndices(f_hat)

    for j in axes(rho_beads_hat, ndims(rho_beads_hat))
        # scalar (m=1,2)
        for m in 1:2
            @inbounds for K_star in Rsys_star
                f_hat[K_star] = rho_beads_hat[K_star, j] * weight_fft_K[K_star, m, j]
            end
            f_hat = plan_backward * f_hat
            @inbounds for K_star in Rsys_star
                nai_K[K_star, m, j] = abs(real(f_hat[K_star]))
            end
        end

        # vector (m=3:5)
        for m in 3:5
            @inbounds for K_star in Rsys_star
                f_hat[K_star] = rho_beads_hat[K_star, j] * (im * weight_fft_K[K_star, m, j])
            end
            f_hat = plan_backward * f_hat
            @inbounds for K_star in Rsys_star
                nai_K[K_star, m, j] = real(f_hat[K_star])
            end
        end
    end

    return nai_K
end


function compute_pointwise_derivative(fe_term::scTPTNmfmtFunctional,
                                      bulk_system, geometry, fields, configuration)


    @unpack nai_K, dlny_na_K = fe_term
    @unpack diameters = bulk_system.molsys.properties.monomers
    @unpack offset, mirrored = geometry

   for K in CartesianIndices(geometry.NP)
        n2i = @views nai_K[K, 1, :]
        n3i = @views nai_K[K, 2, :]
        nV2i = @views nai_K[K, 3:5, :]

        # cap at 0.95
        if sum(n3i) > 0.95
            fac = 0.95 / sum(n3i)
            @. n2i *= fac
            @. n3i *= fac
            @. nV2i *= fac
        end

        dlny_na = @view dlny_na_K[K, :, :, :]
        
        # derivative evaluation
        if sum(n3i) > 1e-10
            derivFE_TPTNmfmt!(dlny_na, n2i, n3i, nV2i, diameters)
        else
            @. dlny_na = 0.0
        end
    end

    @unpack bin_width = geometry
    binned = prod(bin_width)
    ndim = length(bin_width) + 1

    dPhi_K = zeros(Float64, size(fe_term.weight_fft_K))       # allocate output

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
                idx = ()

                for v in 1:ndim-1
                    idx = (floor(Int, segment_i[4-v] / bin_width[ndim-v]) + 1, idx..., )
                end

                K = CartesianIndex(idx)
                K_star = to_star_index(K, offset, mirrored)

                i = state_family[L][round(Int, segment_i[4])]

                L1 = 0
                for segment_j in eachslice(config; dims=2)
                    L1 += 1

                    L + 1 != L1 && continue # Skip if not adjacent segment

                    idx1 = ()
                    for v in 1:ndim-1
                        idx1 = (floor(Int, segment_j[4-v] / bin_width[ndim-v]) + 1, idx1..., )
                    end

                    K1 = CartesianIndex(idx1)
                    K1_star = to_star_index(K1, offset, mirrored)

                    j = state_family[L1][round(Int, segment_j[4])]

                    σ_ij = (diameters[i] + diameters[j])/2.0
                    r_ij = 0.0
                    for v in 1:3
                        r_ij += (config[v, L] - config[v, L1])^2
                    end
                    r_ij = sqrt(r_ij)

                    for m in 1:5
                        for α in eachindex(diameters)
                            dPhi_K[K_star, m, α] -= norm*dlny_na_K[K, m, i, j]/2.0
                            dPhi_K[K1_star, m, α] -= norm*dlny_na_K[K1, m, i, j]/2.0
                        end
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
                           fe_term::scTPTNmfmtFunctional,
                           dPhi_K)

    @unpack f_hat, plan_forward, mu_sim_hat = fields.fourier
    @unpack weight_fft_K = fe_term

    Rsys_star = CartesianIndices(f_hat)

    for j in axes(dPhi_K, ndims(dPhi_K))   # last dim = bead index
        # scalars (m = 1,2)
        for m = 1:2
            @inbounds for K_star in Rsys_star
                f_hat[K_star] = dPhi_K[K_star, m, j]
            end
            
            f_hat = plan_forward * f_hat

            @inbounds for K_star in Rsys_star
                mu_sim_hat[K_star, j] += f_hat[K_star] * weight_fft_K[K_star, m, j]
            end
        end

        # vectors (m = 3:5)
        for m = 3:5
            @inbounds for K_star in Rsys_star
                f_hat[K_star] = dPhi_K[K_star, m, j]
            end

            f_hat = plan_forward * f_hat

            @inbounds for K_star in Rsys_star
                mu_sim_hat[K_star, j] += f_hat[K_star] * (-im * weight_fft_K[K_star, m, j])
            end
        end
    end

    return mu_sim_hat
end


function eval_mu_functional!(bulk_system :: IsingLST, fields :: SpatialFields, geometry, configuration, fe_term :: scTPTNmfmtFunctional)

    # Calculate point-wise derivative
    dPhi_K = compute_pointwise_derivative(fe_term, bulk_system, geometry, fields, configuration)
    
    # Calculate excess chemical contribution by weighting point-wise derivative    
    accumulate_mu_ex!(bulk_system, fields, fe_term, dPhi_K)
end


function eval_two_body_terms!(bulk_system::IsingLST,
                             fields::SpatialFields,
                             geometry,
                             fe_term::scTPTNmfmtFunctional)

    nai_K_star = compute_bead_weighted_densities(bulk_system, fields, fe_term)

    @unpack nai_K = fe_term
    @unpack NP, mirrored, offset = geometry

    for K in CartesianIndices(NP)
        K_star = to_star_index(K, offset, mirrored)

        @views @. nai_K[K, :, :] = nai_K_star[K_star, :, :]
    end
end



function calculate_E_LR(u, config, dft_system, fe_term :: scTPTNmfmtFunctional)
    @unpack bulk_system, geometry = dft_system
    @unpack molsys = bulk_system
    @unpack bin_width = geometry
    @unpack diameters = molsys.properties.monomers
    @unpack state_family, topology = molsys.configurations[u]
    @unpack children = topology
    @unpack nai_K = fe_term

    check_overlap(u, config, molsys) && return 1e20 # hard spheres overlap -> infinity

    E_LR = 0.0
    for L in eachindex(children)
        _, K = build_index(config, L, bin_width)
        i = state_family[L][round(Int, config[4, L])]

        for L1 in children[L]
            _, K1 = build_index(config, L1, bin_width)
            j = state_family[L1][round(Int, config[4, L1])]
                
            σ_ij = (diameters[i] + diameters[j])/2.0
            r_ij = 0.0
            for v in 1:3
                r_ij += (config[v, L] - config[v, L1])^2
            end
            r_ij = sqrt(r_ij)
            τ_ij = diameters[i] * diameters[j] / σ_ij

            n2i = @views nai_K[K, 1, :]
            n3i = @views nai_K[K, 2, :]
            nV2i = @views nai_K[K, 3:5, :]
            lng_K = calc_lny_hs(n2i, n3i, nV2i, τ_ij)

            n2i = @views nai_K[K1, 1, :]
            n3i = @views nai_K[K1, 2, :]
            nV2i = @views nai_K[K1, 3:5, :]
            lng_K1 = calc_lny_hs(n2i, n3i, nV2i, τ_ij)

            E_LR -= (lng_K + lng_K1)/2.0
        end
    end

    return E_LR
end

function calc_lny_hs(n2i, n3i, nV2i, τ_ij)

    n2 = sum(n2i)
    n3 = sum(n3i)

    Xi = max(1.0-sum(sum(@view nV2i[v, :])^2 for v in 1:3)/n2^2, 0.0)

    y_hs = 1.0/(1.0-n3) + n2*Xi/4.0/(1.0-n3)^2 * τ_ij + n2^2*Xi/72.0/(1.0-n3)^3 * τ_ij^2

    return log(y_hs)
end

function derivFE_TPTNmfmt!(dlny_na, n2i, n3i, nV2i, σ)

    # Total weighted densities
    n2 = sum(n2i)
    n3 = sum(n3i)

    # TPT1 correction terms
    Xi = max(1.0-sum(sum(@view nV2i[v, :])^2 for v in 1:3)/n2^2, 0.0)
    
    inv_1_minus_n3 = 1.0 / (1.0-n3) 
    term2 = n2 * Xi / 4.0 * inv_1_minus_n3^2
    term3 = n2^2 * Xi / 72.0 * inv_1_minus_n3^3

    for i in eachindex(n2i)
        for j in eachindex(n2i)
            σ_ij = (σ[i] + σ[j]) / 2
            τ_ij = σ[i] * σ[j] / σ_ij

            y_HS = inv_1_minus_n3 + term2 * τ_ij + term3 * τ_ij^2

            # dlny_na2
            dlny_na[1, i, j] = (τ_ij / 4.0 * inv_1_minus_n3^2 +
                            n2 * τ_ij^2 * inv_1_minus_n3^3 / 36.0) / y_HS

            #dlny_na3
            dlny_na[2, i, j] = (inv_1_minus_n3^2 +
                        n2 * Xi / 2.0 * inv_1_minus_n3^3 * τ_ij +
                        n2^2 * Xi / 24.0 * inv_1_minus_n3^4 * τ_ij^2) / y_HS

            #dlny_naV2xyz
            for v = 1:3
                dlny_na[2+v, i, j] = -sum(@view nV2i[v, :]) * (τ_ij / (2.0 * n2) * inv_1_minus_n3^2 +
                                        τ_ij^2 / 36.0 * inv_1_minus_n3^3) / y_HS
            end
        end
    end
end