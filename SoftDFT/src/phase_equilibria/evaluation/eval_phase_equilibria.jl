# ============================================================
# Residual evaluation
# ============================================================
# include("pack_work.jl")
"""
    eval_phase_equilibria_residual!(peq)

Evaluate the phase-equilibrium residual vector using the currently stored unknown vector
`peq.work.x`.

This routine:
1. Unpacks the unknown vector into the two bulk phases
2. Solves each bulk phase via `solve_iLST!`
3. Evaluates each explicit phase-equilibrium equation in `peq.problem.equations`
"""

function eval_phase_equilibria_residual!(peq::PhaseEquilibria)
    unpack_phase_equilibria_unknowns!(peq)

    solver_bulkstate(peq.alpha.molsys, peq.alpha.bulk)
    solver_bulkstate(peq.beta.molsys, peq.beta.bulk)

    @unpack valences = peq.alpha.molsys.properties.monomers
    peq.alpha.bulk.net_charge[1] = sum(@. @~ peq.alpha.bulk.rho.beads * valences)
    peq.beta.bulk.net_charge[1]  = sum(@. @~ peq.beta.bulk.rho.beads * valences)

    eval_bulk_pressure(peq.alpha.molsys, peq.alpha.bulk)
    eval_bulk_pressure(peq.beta.molsys, peq.beta.bulk)

    R = peq.work.residual

    length(R) == n_residuals(peq.problem) || error(
        "Residual vector length mismatch: got $(length(R)), expected $(n_residuals(peq.problem))."
    )

    k = 1

    for eq in peq.problem.equations

        if eq isa MuEqual
            i = species_index(peq.alpha.molsys, eq.species)
            R[k] = peq.alpha.bulk.mu_species[i] - peq.beta.bulk.mu_species[i]
            k += 1

        elseif eq isa MuFixedAlpha
            i = species_index(peq.alpha.molsys, eq.species)
            R[k] = peq.alpha.bulk.mu_species[i] - eq.target
            k += 1

        elseif eq isa MuFixedBeta
            i = species_index(peq.beta.molsys, eq.species)
            R[k] = peq.beta.bulk.mu_species[i] - eq.target
            k += 1

        elseif eq isa PressureEqual
            R[k] = peq.alpha.bulk.Pressure[1] - peq.beta.bulk.Pressure[1]
            k += 1

        elseif eq isa ChargeNeutralityAlpha
            R[k] = peq.alpha.bulk.net_charge[1]
            k += 1

        elseif eq isa ChargeNeutralityBeta
            R[k] = peq.beta.bulk.net_charge[1]
            k += 1

        elseif eq isa LeverRule
            iα = species_index(peq.alpha.molsys, eq.species)
            iβ = species_index(peq.beta.molsys,  eq.species)
            haskey(peq.work.shared, eq.lever_symbol) || error(
                "Lever symbol `$(eq.lever_symbol)` not found in work.shared."
            )
            w = peq.work.shared[eq.lever_symbol][1]

            R[k] = w * peq.alpha.bulk.rho.species[iα] +
                (1.0 - w) * peq.beta.bulk.rho.species[iβ] -
                eq.total_density[1]
            k += 1
        elseif eq isa EqualOverallTotals
            i1α = species_index(peq.alpha.molsys, eq.species1)
            i1β = species_index(peq.beta.molsys,  eq.species1)
            i2α = species_index(peq.alpha.molsys, eq.species2)
            i2β = species_index(peq.beta.molsys,  eq.species2)

            R[k] = peq.alpha.bulk.rho.species[i1α] +
                peq.beta.bulk.rho.species[i1β] -
                peq.alpha.bulk.rho.species[i2α] -
                peq.beta.bulk.rho.species[i2β]

            k += 1
        elseif eq isa FixedDensityAlpha
            # enforced directly in unpack/apply_phase_equilibria_fixed_densities!
            nothing

        elseif eq isa FixedDensityBeta
            # enforced directly in unpack/apply_phase_equilibria_fixed_densities!
            nothing
        elseif eq isa MidpointDensity
            iα = species_index(peq.alpha.molsys, eq.species)
            iβ = species_index(peq.beta.molsys,  eq.species)

            ρα = peq.alpha.bulk.rho.species[iα]
            ρβ = peq.beta.bulk.rho.species[iβ]

            ρmid = get_shared_unknown_value(peq, eq.symbol)

            R[k] = (ρα + ρβ) - 2.0 * ρmid

            k += 1
        elseif eq isa MidpointRatio
            iα = species_index(peq.alpha.molsys, eq.species_num)
            iβ = species_index(peq.beta.molsys,  eq.species_num)

            ρα = peq.alpha.bulk.rho.species[iα]
            ρβ = peq.beta.bulk.rho.species[iβ]

            ρmid = get_shared_unknown_value(peq, eq.symbol)

            R[k] = (ρα + ρβ) - 2.0 * eq.ratio[1] * ρmid

            k += 1
        else
            error("Unknown phase-equilibrium equation type: $(typeof(eq))")
        end
    end

    (k - 1) == length(R) || error(
        "Filled $(k - 1) residual entries, but residual vector has length $(length(R))."
    )
    
    return nothing
end



@inline function species_density_in_phase(peq::PhaseEquilibria, phase::Symbol, species::String)
    if phase == :alpha
        i = species_index(peq.alpha.molsys, species)
        return peq.alpha.bulk.rho.species[i]
    elseif phase == :beta
        i = species_index(peq.beta.molsys, species)
        return peq.beta.bulk.rho.species[i]
    else
        error("Unknown phase: $phase")
    end
end

@inline function get_shared_unknown_value(peq::PhaseEquilibria, sym::Symbol)
    nα = length(peq.problem.alpha_explicit_species)
    nβ = length(peq.problem.beta_explicit_species)
    shared_start = nα + nβ + 1

    for (j, s) in enumerate(peq.problem.shared_unknowns)
        if s == sym
            return unpack_shared_unknown(sym, peq.work.x[shared_start + j - 1])
        end
    end

    error("Shared unknown `$sym` not found.")
end