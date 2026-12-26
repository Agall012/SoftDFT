# ============================================================
# Shared-variable transforms
# ============================================================

@inline function logistic(η::Real)
    if η >= 0
        z = exp(-η)
        return 1.0 / (1.0 + z)
    else
        z = exp(η)
        return z / (1.0 + z)
    end
end

@inline function pack_shared_unknown(sym::Symbol, value::Real)
    if sym == :w_lever
        w = min(max(Float64(value), 1e-12), 1.0 - 1e-12)
        return Float64(value) #log(w / (1.0 - w))
    elseif sym == :rho_mid
        return log(max(Float64(value), 1e-100))
    else
        return Float64(value)
    end
end

@inline function unpack_shared_unknown(sym::Symbol, value::Real)
    if sym == :w_lever
        return Float64(value)
    elseif sym == :rho_mid
        return exp(Float64(value))
    else
        return Float64(value)
    end
end

# ============================================================
# Unknown pack / unpack
# ============================================================

function check_phase_equilibria_unknowns(peq::PhaseEquilibria)
    expected = n_unknowns(peq.problem)
    actual   = length(peq.work.x)

    expected == actual || error(
        "Mismatch between expected number of unknowns ($expected) and length(work.x) ($actual)."
    )

    return nothing
end

function apply_phase_equilibria_fixed_densities!(peq::PhaseEquilibria)
    for eq in peq.problem.equations
        if eq isa FixedDensityAlpha
            i = species_index(peq.alpha.molsys, eq.species)
            peq.alpha.bulk.rho.species[i] = eq.value[1]

        elseif eq isa FixedDensityBeta
            i = species_index(peq.beta.molsys, eq.species)
            peq.beta.bulk.rho.species[i] = eq.value[1]
        end
    end

    return nothing
end

function unpack_phase_equilibria_unknowns!(
    peq::PhaseEquilibria,
    x::AbstractVector = peq.work.x
)
    check_phase_equilibria_unknowns(peq)

    length(x) == n_unknowns(peq.problem) || error(
        "Input x has length $(length(x)) but expected $(n_unknowns(peq.problem))."
    )

    k = 1

    for s in peq.problem.alpha_explicit_species
        i = species_index(peq.alpha.molsys, s)
        peq.alpha.bulk.rho.species[i] = exp(x[k])
        k += 1
    end

    for s in peq.problem.beta_explicit_species
        i = species_index(peq.beta.molsys, s)
        peq.beta.bulk.rho.species[i] = exp(x[k])
        k += 1
    end

    for s in peq.problem.shared_unknowns
        haskey(peq.work.shared, s) || error("Shared unknown `$s` not found in work.shared.")
        peq.work.shared[s][1] = unpack_shared_unknown(s, x[k])
        k += 1
    end

    apply_phase_equilibria_fixed_densities!(peq)

    for s in peq.problem.shared_unknowns
        val = peq.work.shared[s][1]

        if s == :PsiG
            peq.alpha.bulk.Psi[1] = val
        elseif s == :w_lever
            # apply lever rule quantity
        end
    end
    
    return nothing
end

function pack_phase_equilibria_unknowns!(peq::PhaseEquilibria)
    check_phase_equilibria_unknowns(peq)

    x = peq.work.x
    k = 1

    for s in peq.problem.alpha_explicit_species
        i = species_index(peq.alpha.molsys, s)
        x[k] = log(peq.alpha.bulk.rho.species[i])
        k += 1
    end

    for s in peq.problem.beta_explicit_species
        i = species_index(peq.beta.molsys, s)
        x[k] = log(peq.beta.bulk.rho.species[i])
        k += 1
    end

    for s in peq.problem.shared_unknowns
        haskey(peq.work.shared, s) || error("Shared unknown `$s` not found in work.shared.")
        x[k] = pack_shared_unknown(s, peq.work.shared[s][1])
        k += 1
    end

    return nothing
end