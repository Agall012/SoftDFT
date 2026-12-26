
# function rebridging!(
#     u::Int,
#     IB::Int,
#     IE::Int,
#     conform0::AbstractMatrix{<:Real},
#     state0::AbstractVector{<:Real},
#     struct_scmf;
#     conform::Union{Nothing,AbstractMatrix{<:Real}} = nothing,
#     ntrials::Int = 10,
# )
#     # === Unpack references ===
#     struct_iDFT   = struct_scmf.struct_iDFT
#     struct_molsys = struct_iDFT.struct_iLST.struct_molsys
#     Ext           = struct_iDFT.fields.Ext
#     λK            = struct_scmf.lambda_K
#     geometry      = struct_iDFT.geometry
#     bin_width     = geometry.bin_width
#     ndim          = length(bin_width) + 1

#     MTS = length(state0)
#     sequence = struct_molsys.configurations[u].sequence
#     j = sequence[IB] + state0[IB]

#     # === Preallocate ===
#     ncoords = size(conform0, 1)
#     trialed_conform = similar(conform0, ncoords, MTS, ntrials)
#     Weights = zeros(Float64, ntrials)
#     move = zeros(Float64, 3)

#     # === Subchain geometry ===
#     Ncut = IE - IB + 1
#     @inbounds for v in 1:3
#         move[v] = conform0[v, IE+1] - conform0[v, IB-1]
#     end
#     Rcut0 = sqrt(sum(abs2, move))
#     Pbond0 = Pflex(Rcut0, Ncut + 1)
#     if Pbond0 < 1e-6
#         return 0.0
#     end

#     total_weight = 1.0
#     conform_tmp = copy(conform0)

#     # === Sequential rebridging ===
#     for ibead in IB:IE
#         fill!(Weights, 0.0)

#         for ichoi in 1:ntrials
#             @views @. trialed_conform[:, :, ichoi] = conform_tmp

#             # For the first configuration: keep existing conformation if evaluating only
#             if isnothing(conform) && ichoi == 1
#                 continue
#             end

#             if ibead < IE
#                 amax = IE - ibead + 1
#                 cosmax = max((1 + Rcut0^2 - amax^2) / (2 * Rcut0), -1.0)

#                 # Vector from previous bead to target end
#                 Bx = conform_tmp[1, IE+1] - conform_tmp[1, ibead-1]
#                 By = conform_tmp[2, IE+1] - conform_tmp[2, ibead-1]
#                 Bz = conform_tmp[3, IE+1] - conform_tmp[3, ibead-1]
#                 move[1], move[2], move[3] = Bx, By, Bz

#                 get_cone!(cosmax, move)

#                 @views @. trialed_conform[:, ibead, ichoi] = conform_tmp[:, ibead-1] + move

#                 dx = conform_tmp[1, IE+1] - trialed_conform[1, ibead, ichoi]
#                 dy = conform_tmp[2, IE+1] - trialed_conform[2, ibead, ichoi]
#                 dz = conform_tmp[3, IE+1] - trialed_conform[3, ibead, ichoi]
#                 Rcut = sqrt(dx^2 + dy^2 + dz^2)

#                 Pbond = Pflex(Rcut, IE + 1 - ibead)
#                 if rand() >= Pbond / (4π * Pbond0)
#                     continue
#                 end
#             else
#                 # Last bead before endpoint
#                 @views move .= conform_tmp[:, IE+1] .- conform_tmp[:, IE-1]
#                 get_cone!(0.99, move)
#                 @views @. trialed_conform[:, ibead, ichoi] = conform_tmp[:, IE-1] + move
#             end

#             # --- External field and overlap check ---
#             idx = ntuple(v ->
#                 floor(Int, trialed_conform[ndim - v, IB, ichoi] / bin_width[ndim - v]) + 1,
#                 ndim - 1)
#             K = CartesianIndex(idx)

#             if Ext[K, j] <= 50.0 &&
#                check_overlap(u, IB-1, IB+1, IB, @view(trialed_conform[:, :, ichoi]), struct_molsys)
#                 E_LR = 0.0
#                 Weights[ichoi] = exp(-λK[K, j] - E_LR)
#             end
#         end

#         # --- Selection or weighting only ---
#         sumW = sum(Weights)
#         if sumW > 0.0
#             if isnothing(conform)
#                 # Weight-only mode
#                 total_weight *= sumW
#             else
#                 ichoi = select_conform(Weights)
#                 @views @. conform_tmp = trialed_conform[:, :, ichoi]
#                 total_weight *= sumW
#             end
#         end
#     end

#     # --- Update conform if requested ---
#     if !isnothing(conform)
#         @. conform = conform_tmp
#     end

#     return total_weight
# end
