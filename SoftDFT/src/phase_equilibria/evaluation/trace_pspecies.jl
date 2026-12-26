# ============================================================
# Coexistence as a function of an imposed pSpecies (e.g. pH)
# ============================================================

function transfer_state!(dst::PhaseEquilibria, src::PhaseEquilibria)
    restore_phase!(dst.alpha, snapshot_phase(src.alpha))
    restore_phase!(dst.beta,  snapshot_phase(src.beta))
    for (k, v) in src.work.shared
        haskey(dst.work.shared, k) && (dst.work.shared[k] .= v)
    end
    pack_phase_equilibria_unknowns!(dst)
    return dst
end

function pspecies_header(nspecies::Int, nbeads::Int)
    cols = ["step", "pSpecies", "niters"]
    for i in 1:nspecies; push!(cols, "alpha_species_$i"); end
    for i in 1:nspecies; push!(cols, "beta_species_$i");  end
    for i in 1:nbeads;   push!(cols, "alpha_beads_$i");   end
    for i in 1:nbeads;   push!(cols, "beta_beads_$i");    end
    push!(cols, "P_alpha", "P_beta", "PsiG", "separation")
    return join(cols, ",")
end

"""
    trace_pSpecies!(dataset, species, values; filename = "coexistence_pSpecies.csv",
                    max_halvings = 6, verbose = 1) -> points

Coexistence along a sequence of imposed `pSpecies` values of `species` (for
example `"Y"` for pH), with the other inputs of `dataset` held fixed. Because
the pSpecies enters the charge-regulation free energies through the reaction
setup (`assign_delta_muH!`), the problem is rebuilt from the input at every
value and started from the previous solution. A value that does not converge
is approached in up to `max_halvings` smaller steps, and a step whose
separation falls below `max_drop` times the previous one is treated as a
failure (a jump toward the merged branch). The sweep stops at the first value
that cannot be reached; near a critical pH, trace the remaining part with
`trace_binodal!` at fixed pH.

`points` holds `(pSpecies, alpha_species, beta_species, alpha_beads,
beta_beads, P_alpha, P_beta, PsiG, separation)` for every accepted value
(including the intermediate ones).
"""
function trace_pSpecies!(
    dataset::Dict,
    species::String,
    values::AbstractVector{<:Real};
    filename::Union{Nothing,String} = "coexistence_pSpecies.csv",
    max_halvings::Int = 6,
    max_drop::Float64 = 0.3,
    verbose::Int = 1,
)
    data = deepcopy(dataset)
    idx = findfirst(e -> String(e["sequence"]) == species, data["species"])
    idx === nothing && error("Species `$species` is not in the input.")
    haskey(data["species"][idx], "pSpecies") || error("Species `$species` has no `pSpecies` in the input.")

    build(v) = begin
        data["species"][idx]["pSpecies"] = Float64(v)
        setup_phase_equilibria(data)
    end

    peq = build(values[1])
    find_coexistence!(peq; verbose = verbose)

    nspecies = length(peq.alpha.bulk.rho.species)
    nbeads   = length(peq.alpha.bulk.rho.beads)
    points = NamedTuple[]
    io = filename === nothing ? nothing : open(filename, "w")
    io === nothing || println(io, pspecies_header(nspecies, nbeads))

    record!(p, v) = begin
        pt = (
            pSpecies      = Float64(v),
            niters        = p.work.iter,
            alpha_species = copy(p.alpha.bulk.rho.species),
            beta_species  = copy(p.beta.bulk.rho.species),
            alpha_beads   = copy(p.alpha.bulk.rho.beads),
            beta_beads    = copy(p.beta.bulk.rho.beads),
            P_alpha       = p.alpha.bulk.Pressure[1],
            P_beta        = p.beta.bulk.Pressure[1],
            PsiG          = galvani_potential(p),
            separation    = phase_separation(p),
        )
        push!(points, pt)
        if io !== nothing
            println(io, join(Any[length(points) - 1, pt.pSpecies, pt.niters, pt.alpha_species..., pt.beta_species...,
                                 pt.alpha_beads..., pt.beta_beads..., pt.P_alpha, pt.P_beta, pt.PsiG, pt.separation], ","))
            flush(io)
        end
        verbose >= 1 && @printf("pSpecies %-8.4f  Newton = %2d  separation = %.4f\n", v, p.work.iter, pt.separation)
    end

    try
        record!(peq, values[1])
        current = Float64(values[1])
        for v in values[2:end]
            target = Float64(v)
            halvings = 0
            while current != target
                trial = halvings == 0 ? target : current + (target - current) / 2.0^halvings
                new = build(trial)
                transfer_state!(new, peq)
                sep_prev = phase_separation(peq)
                ok = try
                    solve_phase_equilibria!(new; homotopy = false)
                    # reject a jump toward the merged (trivial) branch
                    new.work.converged && !new.work.trivial &&
                        phase_separation(new) >= max_drop * sep_prev
                catch err
                    err isa InterruptException && rethrow()
                    false
                end
                if ok
                    peq = new
                    current = trial
                    record!(peq, current)
                    halvings = max(halvings - 1, 0)
                else
                    halvings += 1
                    if halvings > max_halvings
                        verbose >= 1 && println("stopping: no two-phase solution reached at pSpecies = $target (last value $current)")
                        return points
                    end
                end
            end
        end
    finally
        io === nothing || close(io)
    end

    return points
end
