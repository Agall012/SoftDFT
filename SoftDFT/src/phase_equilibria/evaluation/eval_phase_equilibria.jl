# ============================================================
# Residual evaluation
# ============================================================

# Settings for the bulk (iLST) solve inside every residual evaluation.
# The iteration cap turns a bulk state that cannot be solved (for example a
# trial step with an unphysical packing fraction) into an error that the line
# search can recover from, instead of an endless loop.
const PEQ_BULK_MAX_ITERS = 20_000
# Tighter than the iLST default (1e-10) so that finite-difference Jacobians and
# the residual floor near a critical point are not limited by the bulk solve.
const PEQ_BULK_TOLE = 1e-12
const PEQ_BULK_ERROR_FILE = joinpath(tempdir(), "softdft_phase_equilibria_bulk_log.txt")

"""
    solve_phase_bulk!(phase)

Solve the bulk (iLST) state of one phase at its current species densities,
then update its net charge and pressure. Throws a `DomainError` when the
densities are not finite or the bulk solve does not converge, so that callers
can reject the trial point.
"""
function solve_phase_bulk!(phase)
    rho = phase.bulk.rho.species
    all(isfinite, rho) || throw(DomainError(rho, "non-finite species densities"))

    iters = solver_bulkstate(
        phase.molsys, phase.bulk;
        numerics_override = Dict{String, Float64}("max_iters" => PEQ_BULK_MAX_ITERS, "tole" => PEQ_BULK_TOLE),
        error_file = PEQ_BULK_ERROR_FILE,
    )

    if iters >= PEQ_BULK_MAX_ITERS ||
       !all(isfinite, phase.bulk.mu_species) || !all(isfinite, phase.bulk.mu_ex)
        throw(DomainError(rho, "bulk state did not converge at these densities"))
    end

    @unpack valences = phase.molsys.properties.monomers
    phase.bulk.net_charge[1] = sum(@. @~ phase.bulk.rho.beads * valences)

    eval_bulk_pressure(phase.molsys, phase.bulk)
    isfinite(phase.bulk.Pressure[1]) ||
        throw(DomainError(rho, "non-finite pressure"))

    return nothing
end

"""
    eval_phase_equilibria_residual!(peq)

Evaluate the phase-equilibrium residual vector using the currently stored unknown
vector `peq.work.x`.

This routine:
1. Unpacks the unknown vector into the two bulk phases
2. Solves each bulk phase (`solve_phase_bulk!`)
3. Evaluates each explicit phase-equilibrium equation in `peq.problem.equations`
4. Updates `peq.work.scales`, the magnitude used to make each equation dimensionless

The residual stored in `peq.work.residual` is unscaled; `scaled_residual` divides it
by `peq.work.scales`.
"""
function eval_phase_equilibria_residual!(peq::PhaseEquilibria)
    unpack_phase_equilibria_unknowns!(peq)

    solve_phase_bulk!(peq.alpha)
    solve_phase_bulk!(peq.beta)

    R = peq.work.residual
    scales = peq.work.scales

    length(R) == n_residuals(peq.problem) || error(
        "Residual vector length mismatch: got $(length(R)), expected $(n_residuals(peq.problem))."
    )
    length(scales) == length(R) || resize!(scales, length(R))

    αb = peq.alpha.bulk
    βb = peq.beta.bulk
    @unpack valences = peq.alpha.molsys.properties.monomers

    # Typical magnitudes used for scaling
    ρtot_α = sum(αb.rho.species)
    ρtot_β = sum(βb.rho.species)
    ρtot   = max(0.5 * (ρtot_α + ρtot_β), 1e-300)
    qα     = max(sum(@. @~ abs(αb.rho.beads * valences)), 1e-300)
    qβ     = max(sum(@. @~ abs(βb.rho.beads * valences)), 1e-300)

    k = 1

    for eq in peq.problem.equations

        if eq isa MuEqual
            i = species_index(peq.alpha.molsys, eq.species)
            R[k] = αb.mu_species[i] - βb.mu_species[i]
            scales[k] = 1.0
            k += 1

        elseif eq isa MuFixedAlpha
            i = species_index(peq.alpha.molsys, eq.species)
            R[k] = αb.mu_species[i] - eq.target
            scales[k] = 1.0
            k += 1

        elseif eq isa MuFixedBeta
            i = species_index(peq.beta.molsys, eq.species)
            R[k] = βb.mu_species[i] - eq.target
            scales[k] = 1.0
            k += 1

        elseif eq isa PressureEqual
            # βP has units of number density: compare it with the mean density
            R[k] = αb.Pressure[1] - βb.Pressure[1]
            scales[k] = ρtot
            k += 1

        elseif eq isa ChargeNeutralityAlpha
            R[k] = αb.net_charge[1]
            scales[k] = qα
            k += 1

        elseif eq isa ChargeNeutralityBeta
            R[k] = βb.net_charge[1]
            scales[k] = qβ
            k += 1

        elseif eq isa LeverRule
            iα = species_index(peq.alpha.molsys, eq.species)
            iβ = species_index(peq.beta.molsys,  eq.species)
            haskey(peq.work.shared, eq.lever_symbol) || error(
                "Lever symbol `$(eq.lever_symbol)` not found in work.shared."
            )
            w = peq.work.shared[eq.lever_symbol][1]

            R[k] = w * αb.rho.species[iα] + (1.0 - w) * βb.rho.species[iβ] -
                   eq.total_density[1]
            scales[k] = max(abs(eq.total_density[1]), 1e-300)
            k += 1

        elseif eq isa EqualOverallTotals
            i1 = species_index(peq.alpha.molsys, eq.species1)
            i2 = species_index(peq.alpha.molsys, eq.species2)

            t1 = αb.rho.species[i1] + βb.rho.species[i1]
            t2 = αb.rho.species[i2] + βb.rho.species[i2]
            R[k] = t1 - t2
            scales[k] = max(0.5 * (t1 + t2), 1e-300)
            k += 1

        elseif eq isa FixedDensityAlpha || eq isa FixedDensityBeta
            # enforced directly in unpack/apply_phase_equilibria_fixed_densities!
            nothing

        elseif eq isa MidpointDensity
            i = species_index(peq.alpha.molsys, eq.species)
            ρmid = get_shared_unknown_value(peq, eq.symbol)

            R[k] = (αb.rho.species[i] + βb.rho.species[i]) - 2.0 * ρmid
            scales[k] = max(2.0 * ρmid, 1e-300)
            k += 1

        elseif eq isa MidpointRatio
            i = species_index(peq.alpha.molsys, eq.species_num)
            ρmid = get_shared_unknown_value(peq, eq.symbol)

            R[k] = (αb.rho.species[i] + βb.rho.species[i]) - 2.0 * eq.ratio[1] * ρmid
            scales[k] = max(abs(2.0 * eq.ratio[1] * ρmid), 1e-300)
            k += 1

        elseif eq isa LogSeparation
            i = species_index(peq.alpha.molsys, eq.species)
            R[k] = log(αb.rho.species[i]) - log(βb.rho.species[i]) - eq.target[1]
            scales[k] = 1.0
            k += 1

        else
            error("Unknown phase-equilibrium equation type: $(typeof(eq))")
        end
    end

    (k - 1) == length(R) || error(
        "Filled $(k - 1) residual entries, but residual vector has length $(length(R))."
    )

    all(isfinite, R) || throw(DomainError(R, "non-finite phase-equilibrium residual"))

    return nothing
end

"""
    scaled_residual(peq) -> Vector{Float64}

Residual divided by its scale, after the last `eval_phase_equilibria_residual!`.
"""
scaled_residual(peq::PhaseEquilibria) = peq.work.residual ./ peq.work.scales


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

"""
    phase_separation(peq) -> Float64

Largest `|ln ρᵅ - ln ρᵝ|` over species that are explicit unknowns in both
phases. Zero (to round-off) means the two phases are the same state.
"""
function phase_separation(peq::PhaseEquilibria)
    Δ = 0.0
    for s in peq.problem.alpha_explicit_species
        s in peq.problem.beta_explicit_species || continue
        i = species_index(peq.alpha.molsys, s)
        ρα = peq.alpha.bulk.rho.species[i]
        ρβ = peq.beta.bulk.rho.species[i]
        (ρα > 0 && ρβ > 0) || continue
        Δ = max(Δ, abs(log(ρα) - log(ρβ)))
    end
    return Δ
end

"""
    order_parameter_species(peq) -> String

The species whose log-density differs most between the phases among the
explicit unknowns of both phases: the natural order parameter for tracing a
binodal toward its critical point.
"""
function order_parameter_species(peq::PhaseEquilibria)
    best = ""
    Δbest = -1.0
    for s in peq.problem.alpha_explicit_species
        s in peq.problem.beta_explicit_species || continue
        i = species_index(peq.alpha.molsys, s)
        ρα = peq.alpha.bulk.rho.species[i]
        ρβ = peq.beta.bulk.rho.species[i]
        (ρα > 0 && ρβ > 0) || continue
        Δ = abs(log(ρα) - log(ρβ))
        if Δ > Δbest
            Δbest = Δ
            best = s
        end
    end
    isempty(best) && error("No species is an explicit unknown in both phases.")
    return best
end
