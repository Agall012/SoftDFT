
function check_overlap(u, before, after, IB, conform, molsys)
    @unpack state_family = molsys.configurations[u]
    @unpack diameters = molsys.properties.monomers
    MTS = length(state_family)

    for L in 1:before
        overlap_between(L, IB, conform, state_family, diameters) && return false
    end
    for L in after:MTS
        overlap_between(L, IB, conform, state_family, diameters) && return false
    end
    return true
end

function check_overlap(u, conform, molsys)
    @unpack state_family = molsys.configurations[u]
    @unpack diameters = molsys.properties.monomers
    MTS = length(state_family)

    for L in 1:MTS-2
        for L1 in L+2:MTS
            overlap_between(L, L1, conform, state_family, diameters) && return false
        end
    end
    return true
end

@inline function overlap_between(seg_i, seg_j, conform, state_family, σ)
    i, j = state_family[seg_i][1], state_family[seg_j][1]
    σ_ij = 0.5 * (σ[i] + σ[j])
    dx = conform[1, seg_i] - conform[1, seg_j]
    dy = conform[2, seg_i] - conform[2, seg_j]
    dz = conform[3, seg_i] - conform[3, seg_j]
    return (dx*dx + dy*dy + dz*dz) < (0.999 * σ_ij)^2
end
