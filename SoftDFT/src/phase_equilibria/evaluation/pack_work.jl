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
        return Float64(value)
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

"""
    alpha_potential_zero(peq) -> Bool

Which phase is at zero electrostatic potential. By default the beta phase is
(`PsiG` is the potential of alpha); with `phase_equilibria.numerics.alpha_potential_zero:
true` the alpha phase is, and beta is at `-PsiG`. `PsiG = ψ_alpha - ψ_beta` either
way. The choice matters when a species has an imposed (electro)chemical
potential, e.g. pH: the pH then holds in the phase at zero potential. The
original Fortran coacervation code put the polymer-rich phase at zero potential.
"""
alpha_potential_zero(peq) = get(peq.numerics, "alpha_potential_zero", 0.0) != 0.0

"""
    apply_galvani!(peq, PsiG)

Set the electrostatic potentials of both phases from the Galvani potential
`PsiG = ψ_alpha - ψ_beta` (see `alpha_potential_zero`).
"""
function apply_galvani!(peq, val::Real)
    if alpha_potential_zero(peq)
        peq.alpha.bulk.Psi[1] = 0.0
        peq.beta.bulk.Psi[1]  = -val
    else
        peq.alpha.bulk.Psi[1] = val
        peq.beta.bulk.Psi[1]  = 0.0
    end
    return nothing
end

galvani_potential(peq) = peq.alpha.bulk.Psi[1] - peq.beta.bulk.Psi[1]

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
            apply_galvani!(peq, val)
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
        x[k] = log(max(peq.alpha.bulk.rho.species[i], floatmin(Float64)))
        k += 1
    end

    for s in peq.problem.beta_explicit_species
        i = species_index(peq.beta.molsys, s)
        x[k] = log(max(peq.beta.bulk.rho.species[i], floatmin(Float64)))
        k += 1
    end

    for s in peq.problem.shared_unknowns
        haskey(peq.work.shared, s) || error("Shared unknown `$s` not found in work.shared.")
        x[k] = pack_shared_unknown(s, peq.work.shared[s][1])
        k += 1
    end

    return nothing
end