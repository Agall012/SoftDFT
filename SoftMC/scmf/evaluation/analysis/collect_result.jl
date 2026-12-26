function collect_result(scmf_system)
    @unpack densityfield, dft_system = scmf_system
    @unpack fields = dft_system

    for (u, rho_segments_u) in enumerate(fields.rho_K.segments)
        @. densityfield[u] += rho_segments_u
    end
end