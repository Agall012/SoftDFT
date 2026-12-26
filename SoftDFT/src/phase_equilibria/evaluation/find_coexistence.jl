# ============================================================
# Finding a two-phase solution
# ============================================================


"""
    split_along_instability!(peq, ρ_feed, Δ, sep_species) -> Bool

Initial guess for a two-phase solution built from a homogeneous feed
`ρ_feed` (species densities): if the feed is unstable, the phases are placed
symmetrically along the softest mode v of `stability_analysis`,
ρᵅ = ρ_feed exp(+Δ v/2), ρᵝ = ρ_feed exp(-Δ v/2), with v scaled so that the
order-parameter species moves by exactly Δ in ln ρ. Otherwise only the
order-parameter species is split. Returns whether the feed was unstable.
"""
function split_along_instability!(peq::PhaseEquilibria, ρ_feed::Vector{Float64}, Δ::Float64, sep_species::String)
    isep = species_index(peq.alpha.molsys, sep_species)
    phase = peq.beta
    psi_keep = phase.bulk.Psi[1]
    phase.bulk.rho.species .= ρ_feed
    phase.bulk.Psi[1] = 0.0

    v = zeros(length(ρ_feed))
    unstable = false
    try
        r = stability_analysis(phase)
        if r.lambda_min < 0 && abs(r.direction[isep]) > 1e-8
            v .= r.direction ./ r.direction[isep]
            unstable = true
        end
    catch err
        err isa InterruptException && rethrow()
    end
    unstable || (v[isep] = 1.0)
    phase.bulk.Psi[1] = psi_keep

    peq.alpha.bulk.rho.species .= ρ_feed .* exp.(+0.5 * Δ .* v)
    peq.beta.bulk.rho.species  .= ρ_feed .* exp.(-0.5 * Δ .* v)
    peq.alpha.bulk.Psi[1] = 0.0

    # shared unknowns consistent with the new densities
    for eq in peq.problem.equations
        if eq isa MidpointDensity && haskey(peq.work.shared, eq.symbol)
            i = species_index(peq.alpha.molsys, eq.species)
            peq.work.shared[eq.symbol][1] = 0.5 * (peq.alpha.bulk.rho.species[i] + peq.beta.bulk.rho.species[i])
        end
    end
    haskey(peq.work.shared, :PsiG) && (peq.work.shared[:PsiG][1] = 0.0)
    return unstable
end

"""
    find_coexistence!(peq; separations = [3.0, 1.0, 6.0, 0.5], verbose = 1) -> peq

Find a non-trivial two-phase solution of `peq` at its input conditions.

1. Newton from the initial guess (the `phase_bias` initialization).
2. If that fails or returns the trivial solution ρᵅ = ρᵝ, the feed (the mean
   of the two initial phases) is split by `descent_flash!` when it is unstable,
   and Newton is restarted from the split.
3. Otherwise, if the problem has one fixed-density equation (the control), the fixed density is released and
   the separation `ln ρᵅ - ln ρᵝ` of the order-parameter species is fixed
   instead, trying each value in `separations` in turn. A nonzero separation
   cannot be satisfied by the trivial solution. The initial guess for each try
   splits the feed (the mean of the two initial phases) along its unstable
   mode from `stability_analysis` (`split_along_instability!`).
4. The control density is then walked back to its input value in steps of the
   log density, each step solved from the previous one.

Throws an error that says which stage failed if no two-phase solution is found
(for example when the input conditions lie beyond the critical point).
"""
function find_coexistence!(
    peq::PhaseEquilibria;
    separations::Vector{Float64} = [1.0, 2.0, 0.5, 4.0],
    max_homotopy_steps::Int = 400,
    verbose::Int = Int(get(peq.numerics, "verbose", 1.0)),
)
    start = snapshot_phase_equilibria(peq)
    pack_phase_equilibria_unknowns!(peq)

    solve_phase_equilibria!(peq; throw_on_failure = false)
    if peq.work.converged && !peq.work.trivial
        verbose >= 1 && @printf("two-phase solution found directly (%d Newton iterations, separation %.3f)\n",
                                peq.work.iter, phase_separation(peq))
        return peq
    end

    reason = peq.work.converged ? "it converged to the trivial solution (both phases equal)" :
                                  "Newton did not converge from the initial guess"
    nfixed = count(eq -> eq isa FixedDensityAlpha || eq isa FixedDensityBeta, peq.problem.equations)
    nfixed == 1 || error("No two-phase solution: $reason, and the separation homotopy needs exactly one fixed-density species (found $nfixed).")

    verbose >= 1 && println("direct solve failed ($reason); trying the separation homotopy")

    species, phase, target = get_fixed_density_info(peq)

    # Order-parameter species from the initial guess
    restore_phase_equilibria!(peq, start)
    sep_species = order_parameter_species(peq)
    sgn = sign(signed_separation(peq, sep_species))
    sgn == 0 && (sgn = 1.0)

    ρ_feed = 0.5 .* (start.alpha.species .+ start.beta.species)

    found = false

    # (a) free-energy descent from the feed, when the feed is unstable
    restore_phase_equilibria!(peq, start)
    flash = descent_flash!(peq, ρ_feed; verbose = verbose)
    if flash !== nothing
        peq.alpha.bulk.rho.species .= flash.alpha
        peq.beta.bulk.rho.species  .= flash.beta
        haskey(peq.work.shared, :PsiG) && (peq.work.shared[:PsiG][1] = flash.PsiG)
        peq.alpha.bulk.Psi[1] = flash.PsiG
        for eq in peq.problem.equations
            if eq isa MidpointDensity && haskey(peq.work.shared, eq.symbol)
                i = species_index(peq.alpha.molsys, eq.species)
                peq.work.shared[eq.symbol][1] = 0.5 * (flash.alpha[i] + flash.beta[i])
            end
        end
        c0 = species_density_in_phase(peq, phase, species)
        set_control!(peq, species, phase, c0)
        pack_phase_equilibria_unknowns!(peq)
        solve_phase_equilibria!(peq; throw_on_failure = false)
        if peq.work.converged && !peq.work.trivial
            verbose >= 1 && @printf("  descent flash solved: %s in %s = %.6e (target %.6e)\n", species, phase, c0, target)
            found = true
        end
    end

    # (b) separation homotopy
    for Δ in (found ? Float64[] : separations)
        restore_phase_equilibria!(peq, start)
        unstable = split_along_instability!(peq, ρ_feed, sgn * Δ, sep_species)
        verbose >= 1 && Δ == separations[1] &&
            println("  feed is ", unstable ? "unstable: splitting along its softest mode" : "locally stable: splitting the order parameter only")
        peqS = with_separation_control(peq, species, phase, sep_species, sgn * Δ)
        solve_phase_equilibria!(peqS; throw_on_failure = false)
        if peqS.work.converged && species_density_in_phase(peqS, phase, species) > 0
            verbose >= 1 && @printf("  separation %.2f solved: %s in %s = %.6e (target %.6e)\n",
                                    Δ, species, phase, species_density_in_phase(peqS, phase, species), target)
            found = true
            break
        end
    end
    found || error("No two-phase solution: $reason; the free-energy descent and the separation homotopy (separations $(separations)) did not find one.")

    # Walk the control density from its current value to the target in ln ρ
    current = species_density_in_phase(peq, phase, species)
    set_control!(peq, species, phase, current)
    pack_phase_equilibria_unknowns!(peq)
    solve_phase_equilibria!(peq)

    lc, lt = log(current), log(target)
    step = clamp(lt - lc, -1.0, 1.0)
    nsteps = 0
    while abs(lt - lc) > 1e-12
        nsteps += 1
        nsteps > max_homotopy_steps && error("Separation homotopy: too many steps walking $species to its input density.")
        trial = abs(lt - lc) <= abs(step) ? lt : lc + step
        snap = snapshot_phase_equilibria(peq)
        set_control!(peq, species, phase, exp(trial))
        ok = try
            solve_phase_equilibria!(peq)
            !peq.work.trivial
        catch err
            err isa InterruptException && rethrow()
            false
        end
        if ok
            lc = trial
            peq.work.iter <= 4 && (step *= 1.5)
        else
            set_control!(peq, species, phase, exp(lc))
            restore_phase_equilibria!(peq, snap)
            step *= 0.5
            abs(step) < 1e-6 && error(
                "No two-phase solution at $species = $target in $phase: the walk from the homotopy " *
                "solution stopped at $(exp(lc)). The input conditions may lie beyond the critical point."
            )
        end
    end

    verbose >= 1 && @printf("two-phase solution found by homotopy (separation %.3f)\n", phase_separation(peq))
    return peq
end

# ============================================================
# Free-energy descent flash
# ============================================================

function phase_state!(phase, ρ::AbstractVector)
    phase.bulk.rho.species .= ρ
    phase.bulk.Psi[1] = 0.0
    solve_phase_bulk!(phase)
    μ = copy(phase.bulk.mu_species)
    P = phase.bulk.Pressure[1]
    f = sum(ρ .* μ) - P          # Helmholtz free energy density (kT units)
    return μ, P, f, phase.bulk.net_charge[1]
end

"""
    descent_flash!(peq, ρ_feed; split = 0.5, max_iter = 2000, tol = 1e-4, verbose = 0)
        -> NamedTuple or nothing

Split a homogeneous feed `ρ_feed` (species densities, unit total volume) into two
phases by lowering the total free energy, starting from a small split along the
softest mode of the feed. Each step moves particles of every exchanged species
between the phases against its chemical-potential difference, moves volume
against the pressure difference, and relaxes species with an imposed chemical
potential (pSpecies) toward their target. A Lagrange multiplier keeps phase α
electroneutral. The step length is accepted only when the free energy
(semi-grand for pSpecies) decreases, so the descent moves away from the
trivial solution, which is a saddle point inside the spinodal, rather than
being attracted to it as Newton is.

Returns `(alpha, beta, PsiG, w, iterations)` with the phase densities, the
Galvani potential and the volume fraction of α once the gradients are below
`tol` (a good start for Newton), or `nothing` if the feed does not split.
"""
function descent_flash!(
    peq::PhaseEquilibria,
    ρ_feed::Vector{Float64};
    split::Float64 = 0.5,
    max_iter::Int = 2000,
    tol::Float64 = 1e-4,
    verbose::Int = 0,
)
    α, β = peq.alpha, peq.beta
    snapα, snapβ = snapshot_phase(α), snapshot_phase(β)
    pS = α.molsys.properties.species.input_pSpecies
    targets = [isnan(p) ? NaN : target_mu_from_pSpecies(p, α.molsys) for p in pS]
    isp = .!isnan.(pS)

    # species charges from the bead valences (exact for chains without
    # charge regulation; used only to steer the neutrality multiplier)
    zs = species_valences(α)

    n = length(ρ_feed)
    used = ρ_feed .> 0

    # softest mode of the feed
    β.bulk.rho.species .= ρ_feed
    β.bulk.Psi[1] = 0.0
    v = zeros(n)
    try
        r = stability_analysis(β)
        r.lambda_min < 0 || (restore_phase!(α, snapα); restore_phase!(β, snapβ); return nothing)
        v .= r.direction
    catch err
        err isa InterruptException && rethrow()
        restore_phase!(α, snapα); restore_phase!(β, snapβ)
        return nothing
    end

    # initial split at w = 1/2 that conserves every exchanged species
    w = 0.5
    s = @. 1.0 / (1.0 + exp(-split * v))
    Nα = ρ_feed .* s
    Nβ = ρ_feed .- Nα
    for i in 1:n
        if isp[i]
            Nα[i] = w * ρ_feed[i]
            Nβ[i] = (1 - w) * ρ_feed[i]
        end
    end

    Ω(μα, Pα, fα, μβ, Pβ, fβ, Nα, Nβ, w) = begin
        val = w * fα + (1 - w) * fβ
        for i in 1:n
            isp[i] && (val -= targets[i] * (Nα[i] + Nβ[i]))
        end
        val
    end

    local μα, Pα, fα, Qα, μβ, Pβ, fβ, Qβ
    try
        μα, Pα, fα, Qα = phase_state!(α, Nα ./ w)
        μβ, Pβ, fβ, Qβ = phase_state!(β, Nβ ./ (1 - w))
    catch err
        err isa InterruptException && rethrow()
        restore_phase!(α, snapα); restore_phase!(β, snapβ)
        return nothing
    end
    Ω0 = Ω(μα, Pα, fα, μβ, Pβ, fβ, Nα, Nβ, w)

    τ = 0.5
    ψ = 0.0
    iters = 0
    converged = false
    dNα = zeros(n); dNβ = zeros(n)

    for it in 1:max_iter
        iters = it
        # mobilities (ideal-mixture metric, so that τ = 1 is close to a Newton step)
        mob = zeros(n)
        for i in 1:n
            used[i] || continue
            mob[i] = isp[i] ? 0.0 : Nα[i] * Nβ[i] / max(Nα[i] + Nβ[i], 1e-300)
        end
        # neutrality multiplier for α
        a = zeros(n)
        for i in 1:n
            used[i] || continue
            a[i] = isp[i] ? 0.0 : (μα[i] - μβ[i])
        end
        num = Qα; den = 0.0
        for i in 1:n
            used[i] || continue
            if isp[i]
                num -= zs[i] * Nα[i] * (μα[i] - targets[i])
                den += zs[i]^2 * Nα[i]
            else
                num -= zs[i] * mob[i] * a[i]
                den += zs[i]^2 * mob[i]
            end
        end
        ψ = den > 0 ? num / den : 0.0

        gmax = 0.0
        for i in 1:n
            used[i] || continue
            if isp[i]
                gα = μα[i] + zs[i] * ψ - targets[i]
                gβ = μβ[i] - targets[i]
                dNα[i] = -Nα[i] * gα
                dNβ[i] = -Nβ[i] * gβ
                gmax = max(gmax, abs(gα), abs(gβ))
            else
                g = a[i] + zs[i] * ψ
                dNα[i] = -mob[i] * g
                dNβ[i] = -dNα[i]
                gmax = max(gmax, abs(g))
            end
        end
        ρ̄ = 0.5 * (sum(Nα) / w + sum(Nβ) / (1 - w))
        mV = 1.0 / (sum(Nα) / w^2 + sum(Nβ) / (1 - w)^2)
        dw = mV * (Pα - Pβ)
        gmax = max(gmax, abs(Pα - Pβ) / max(ρ̄, 1e-300))

        if gmax < tol
            converged = true
            break
        end

        # cap the step: no amount may drop by more than half, w stays in (0.02, 0.98)
        τmax = 1.0
        for i in 1:n
            used[i] || continue
            dNα[i] < 0 && (τmax = min(τmax, 0.5 * Nα[i] / -dNα[i]))
            dNβ[i] < 0 && (τmax = min(τmax, 0.5 * Nβ[i] / -dNβ[i]))
        end
        if dw > 0
            τmax = min(τmax, 0.5 * (0.98 - w) / dw)
        elseif dw < 0
            τmax = min(τmax, 0.5 * (w - 0.02) / -dw)
        end
        τ = min(τ, τmax)

        accepted = false
        for bt in 1:30
            Nα_t = Nα .+ τ .* dNα
            Nβ_t = Nβ .+ τ .* dNβ
            w_t  = w + τ * dw
            ok = all(Nα_t[used] .> 0) && all(Nβ_t[used] .> 0) && 0 < w_t < 1
            if ok
                try
                    μα_t, Pα_t, fα_t, Qα_t = phase_state!(α, Nα_t ./ w_t)
                    μβ_t, Pβ_t, fβ_t, Qβ_t = phase_state!(β, Nβ_t ./ (1 - w_t))
                    Ωt = Ω(μα_t, Pα_t, fα_t, μβ_t, Pβ_t, fβ_t, Nα_t, Nβ_t, w_t)
                    # the charge relaxation can raise Ω slightly: allow it while α is charged
                    if Ωt <= Ω0 + 1e-12 * abs(Ω0) || abs(Qα_t) < 0.5 * abs(Qα)
                        Nα, Nβ, w = Nα_t, Nβ_t, w_t
                        μα, Pα, fα, Qα = μα_t, Pα_t, fα_t, Qα_t
                        μβ, Pβ, fβ, Qβ = μβ_t, Pβ_t, fβ_t, Qβ_t
                        Ω0 = Ωt
                        accepted = true
                    end
                catch err
                    err isa InterruptException && rethrow()
                end
            end
            accepted && break
            τ *= 0.5
            τ < 1e-12 && break
        end
        accepted || break
        τ = min(1.0, 1.5 * τ)

        verbose >= 3 && @printf("  descent %4d  Ω = %.12e  g = %.3e  w = %.4f  τ = %.2e  lnρα/ρβ = %s\n", it, Ω0, gmax, w, τ,
                                string(round.(log.(Nα[used] ./ w) .- log.(Nβ[used] ./ (1 - w)); digits = 4)))
        verbose == 2 && it % 25 == 0 &&
            @printf("  descent %4d  Ω = %.10e  gradient = %.3e  w = %.3f  τ = %.2e\n", it, Ω0, gmax, w, τ)
    end

    ρα = Nα ./ w
    ρβ = Nβ ./ (1 - w)
    restore_phase!(α, snapα); restore_phase!(β, snapβ)

    sep = maximum(abs.(log.(ρα[used]) .- log.(ρβ[used])); init = 0.0)
    verbose >= 1 && @printf("descent flash: %d steps, %s, separation %.3f, w = %.3f\n",
                            iters, converged ? "converged" : "stopped", sep, w)
    sep < 1e-3 && return nothing
    return (alpha = ρα, beta = ρβ, PsiG = ψ, w = w, iterations = iters, converged = converged)
end

"""
    species_valences(phase) -> Vector{Float64}

Net charge of one molecule of each species from its bead valences, counting
each segment in the first state of its state family (used only as a guide).
"""
function species_valences(phase)
    props = phase.molsys.properties
    valences = props.monomers[:valences]
    zs = zeros(length(props.species.species))
    # charge per molecule from the bulk bead densities of a single-species probe
    for (u, _) in enumerate(props.species.species)
        rho = phase.bulk.rho
        keep = copy(rho.species); keep_mu = copy(phase.bulk.mu_ex); keep_lng = copy(phase.bulk.lng)
        try
            rho.species .= 0.0
            rho.species[u] = 1e-8
            phase.bulk.Psi[1] = 0.0
            eval_bulk_density!(phase.molsys, phase.bulk)
            zs[u] = sum(rho.beads .* valences) / 1e-8
        catch err
            err isa InterruptException && rethrow()
        finally
            rho.species .= keep
            phase.bulk.mu_ex .= keep_mu
            phase.bulk.lng .= keep_lng
        end
    end
    return zs
end
