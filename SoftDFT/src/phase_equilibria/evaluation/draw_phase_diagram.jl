# ============================================================
# Binodal tracing
# ============================================================
#
# A binodal is traced in two stages.
#
# 1. Control stage. The density of the one species fixed in one phase (for
#    example the salt in the supernatant) is the control variable. It is stepped
#    with an adaptive step: the step grows after easy solves, shrinks after hard
#    ones and is halved, from the last accepted state, after a failure. A step
#    is rejected when the solve does not converge, collapses onto the trivial
#    solution ρᵅ = ρᵝ, or swaps the two phases.
#
# 2. Separation stage. Near a critical point dρ/dc diverges and the trivial
#    branch comes arbitrarily close, so the control variable is a poor
#    parameter. The fixed density is released and the order parameter
#    Δ = ln ρᵅ(s) - ln ρᵝ(s) of the species s that differs most between the
#    phases is fixed instead (`LogSeparation`). Δ is reduced geometrically
#    toward zero. Δ ≠ 0 excludes the trivial solution by construction, and the
#    solution depends smoothly on Δ through the critical point.
#
# The critical point is estimated from the separation stage by extrapolating
# to Δ = 0 with the mean-field expansion (see `estimate_critical_point`).

# ------------------------------------------------------------
# Fixed-density control helpers
# ------------------------------------------------------------

function set_fixed_density_alpha!(peq::PhaseEquilibria, species::String, value::Float64)
    found = false
    for eq in peq.problem.equations
        if eq isa FixedDensityAlpha && eq.species == species
            eq.value[1] = value
            found = true
        end
    end
    found || error("No FixedDensityAlpha equation found for species $species")
    return nothing
end

function set_fixed_density_beta!(peq::PhaseEquilibria, species::String, value::Float64)
    found = false
    for eq in peq.problem.equations
        if eq isa FixedDensityBeta && eq.species == species
            eq.value[1] = value
            found = true
        end
    end
    found || error("No FixedDensityBeta equation found for species $species")
    return nothing
end

function get_fixed_density_equation(peq::PhaseEquilibria)
    eqs = [eq for eq in peq.problem.equations if eq isa FixedDensityAlpha || eq isa FixedDensityBeta]

    length(eqs) == 1 || error(
        "Expected exactly one fixed-density equation, found $(length(eqs))."
    )

    return eqs[1]
end

get_fixed_phase(::FixedDensityAlpha) = :alpha
get_fixed_phase(::FixedDensityBeta)  = :beta
get_fixed_phase(peq::PhaseEquilibria) = get_fixed_phase(get_fixed_density_equation(peq))

function get_fixed_density_info(peq::PhaseEquilibria)
    eq = get_fixed_density_equation(peq)
    return eq.species, get_fixed_phase(eq), eq.value[1]
end

function set_control!(peq::PhaseEquilibria, species::String, phase::Symbol, value::Float64)
    if phase == :alpha
        set_fixed_density_alpha!(peq, species, value)
    elseif phase == :beta
        set_fixed_density_beta!(peq, species, value)
    else
        error("phase must be :alpha or :beta")
    end
end

"""
    signed_separation(peq, species) -> Float64

`ln ρᵅ(species) - ln ρᵝ(species)` at the current state.
"""
function signed_separation(peq::PhaseEquilibria, species::String)
    i = species_index(peq.alpha.molsys, species)
    return log(peq.alpha.bulk.rho.species[i]) - log(peq.beta.bulk.rho.species[i])
end

"""
    with_separation_control(peq, control_species, control_phase, sep_species, target)

A `PhaseEquilibria` that shares the phases of `peq`, in which the fixed density of
`control_species` in `control_phase` is released (it becomes an explicit unknown)
and `ln ρᵅ(sep_species) - ln ρᵝ(sep_species) = target` is imposed instead.
"""
function with_separation_control(
    peq::PhaseEquilibria,
    control_species::String,
    control_phase::Symbol,
    sep_species::String,
    target::Float64,
)
    old = peq.problem
    equations = AbstractPhaseEquation[]
    for eq in old.equations
        if control_phase == :alpha && eq isa FixedDensityAlpha && eq.species == control_species
            continue
        elseif control_phase == :beta && eq isa FixedDensityBeta && eq.species == control_species
            continue
        end
        push!(equations, eq)
    end
    push!(equations, LogSeparation(sep_species, [target]))

    αexp = copy(old.alpha_explicit_species)
    βexp = copy(old.beta_explicit_species)
    if control_phase == :alpha
        control_species in αexp || push!(αexp, control_species)
    else
        control_species in βexp || push!(βexp, control_species)
    end

    problem = PhaseEquilibriaProblem(old.coexistence_type, αexp, βexp, copy(old.shared_unknowns), equations)
    check_phase_equilibria_problem(problem)

    work = PhaseEquilibriaWork(
        zeros(n_unknowns(problem)),
        zeros(n_residuals(problem)),
        peq.work.shared,          # same physical shared unknowns
        false,
        0,
    )

    new_peq = PhaseEquilibria(peq.alpha, peq.beta, peq.numerics, problem, work)
    pack_phase_equilibria_unknowns!(new_peq)
    return new_peq
end

"""
    peq_snapshot_separation(snap, peq)

`phase_separation` evaluated from the species densities stored in a snapshot.
"""
function peq_snapshot_separation(snap, peq::PhaseEquilibria)
    return (alpha_species = snap.alpha.species, beta_species = snap.beta.species, problem = peq.problem, molsys = peq.alpha.molsys)
end

function phase_separation(s::NamedTuple)
    Δ = 0.0
    for sp in s.problem.alpha_explicit_species
        sp in s.problem.beta_explicit_species || continue
        i = species_index(s.molsys, sp)
        ρα, ρβ = s.alpha_species[i], s.beta_species[i]
        (ρα > 0 && ρβ > 0) || continue
        Δ = max(Δ, abs(log(ρα) - log(ρβ)))
    end
    return Δ
end

function set_separation_target!(peq::PhaseEquilibria, value::Float64)
    for eq in peq.problem.equations
        if eq isa LogSeparation
            eq.target[1] = value
            return nothing
        end
    end
    error("No LogSeparation equation in this problem.")
end

# ------------------------------------------------------------
# Records and output
# ------------------------------------------------------------

function binodal_point(peq::PhaseEquilibria, control::Float64, separation::Float64, mode::Symbol)
    return (
        control       = control,
        separation    = separation,
        mode          = mode,
        niters        = peq.work.iter,
        alpha_species = copy(peq.alpha.bulk.rho.species),
        beta_species  = copy(peq.beta.bulk.rho.species),
        alpha_beads   = copy(peq.alpha.bulk.rho.beads),
        beta_beads    = copy(peq.beta.bulk.rho.beads),
        P_alpha       = peq.alpha.bulk.Pressure[1],
        P_beta        = peq.beta.bulk.Pressure[1],
        PsiG          = galvani_potential(peq),
        x             = copy(peq.work.x),
    )
end

function binodal_header(nspecies::Int, nbeads::Int)
    cols = ["step", "control", "ds", "niters"]
    for i in 1:nspecies; push!(cols, "alpha_species_$i"); end
    for i in 1:nspecies; push!(cols, "beta_species_$i");  end
    for i in 1:nbeads;   push!(cols, "alpha_beads_$i");   end
    for i in 1:nbeads;   push!(cols, "beta_beads_$i");    end
    push!(cols, "species_norm_diff", "beads_norm_diff", "P_alpha", "P_beta", "PsiG",
          "separation", "mode")
    return join(cols, ",")
end

function binodal_row(step::Int, ds::Float64, p)
    row = Any[
        step, p.control, ds, p.niters,
        p.alpha_species..., p.beta_species..., p.alpha_beads..., p.beta_beads...,
        norm(p.alpha_species .- p.beta_species), norm(p.alpha_beads .- p.beta_beads),
        p.P_alpha, p.P_beta, p.PsiG, p.separation, p.mode,
    ]
    return join(row, ",")
end

# ------------------------------------------------------------
# Predictors
# ------------------------------------------------------------

"""
    extrapolate!(x_pred, params, xs, p_next)

Lagrange extrapolation of the unknown vectors `xs` (taken at parameters `params`)
to `p_next`: constant with one point, linear with two, quadratic with three or more
(the last three are used).
"""
function extrapolate!(x_pred, params::Vector{Float64}, xs::Vector{Vector{Float64}}, p_next::Float64)
    n = length(params)
    if n == 1
        x_pred .= xs[end]
    elseif n == 2 || abs(params[end] - params[end-2]) < 1e-14 || abs(params[end-1] - params[end-2]) < 1e-14
        p0, p1 = params[end-1], params[end]
        abs(p1 - p0) < 1e-14 && (x_pred .= xs[end]; return x_pred)
        t = (p_next - p1) / (p1 - p0)
        @. x_pred = xs[end] + t * (xs[end] - xs[end-1])
    else
        c0, c1, c2 = params[end-2], params[end-1], params[end]
        ℓ0 = ((p_next - c1) * (p_next - c2)) / ((c0 - c1) * (c0 - c2))
        ℓ1 = ((p_next - c0) * (p_next - c2)) / ((c1 - c0) * (c1 - c2))
        ℓ2 = ((p_next - c0) * (p_next - c1)) / ((c2 - c0) * (c2 - c1))
        @. x_pred = ℓ0 * xs[end-2] + ℓ1 * xs[end-1] + ℓ2 * xs[end]
    end
    return x_pred
end

# ------------------------------------------------------------
# Critical point
# ------------------------------------------------------------

"""
    estimate_critical_point(points; npoints = 5) -> NamedTuple or nothing

Extrapolate the separation-stage points with the smallest |Δ| to Δ = 0 using
the mean-field expansion about a critical point:

- the control is a density in one phase, so it has a term linear in the signed
  separation: `control = c_c + a Δ + b Δ²`;
- the mean density of each species, (ρᵅ + ρᵝ)/2, is even in Δ:
  `ρ̄ = ρ_c + b' Δ²`.

Returns `(control, slope, curvature, species, separation_min, npoints, residual)`,
or `nothing` with fewer than three separation-stage points.
"""
function estimate_critical_point(points; npoints::Int = 5)
    sel = [p for p in points if p.mode == :separation]
    length(sel) < 3 && return nothing
    sort!(sel, by = p -> abs(p.separation))
    sel = sel[1:min(npoints, length(sel))]

    Δ = [p.separation for p in sel]
    A3 = hcat(ones(length(sel)), Δ, Δ .^ 2)
    A2 = hcat(ones(length(sel)), Δ .^ 2)

    c = [p.control for p in sel]
    coef_c = A3 \ c
    resid = maximum(abs, A3 * coef_c .- c)

    nspecies = length(sel[1].alpha_species)
    ρc = zeros(nspecies)
    for i in 1:nspecies
        m = [0.5 * (p.alpha_species[i] + p.beta_species[i]) for p in sel]
        ρc[i] = (A2 \ m)[1]
    end

    return (
        control        = coef_c[1],
        slope          = coef_c[2],
        curvature      = coef_c[3],
        species        = ρc,
        separation_min = abs(sel[1].separation),
        npoints        = length(sel),
        residual       = resid,
    )
end

function write_critical_point(filename::String, cp, species_names)
    open(filename, "w") do io
        println(io, "quantity,value")
        println(io, "control_critical,", cp.control)
        println(io, "slope_dcontrol_dDelta,", cp.slope)
        println(io, "curvature_dcontrol_dDelta2,", cp.curvature)
        println(io, "smallest_separation_used,", cp.separation_min)
        println(io, "points_in_fit,", cp.npoints)
        println(io, "fit_max_residual,", cp.residual)
        for (i, s) in enumerate(species_names)
            println(io, "rho_critical_", i, ",", cp.species[i], ",", s)
        end
    end
end

critical_filename(filename::String) = begin
    base, ext = splitext(filename)
    base * "_critical" * (isempty(ext) ? ".csv" : ext)
end

# ------------------------------------------------------------
# Main tracer
# ------------------------------------------------------------

"""
    trace_binodal!(peq; kwargs...) -> (points, critical, peq_final)

Trace the binodal of a converged two-phase solution `peq` that has exactly one
fixed-density equation (the control). See the comment at the top of this file
for the two stages.

Keywords:
- `ds = 1e-3`: first step of the control density (its sign sets the direction)
- `nsteps = 200`: largest number of accepted points in each stage
- `mode = :auto`: `:auto` (control stage, then separation stage near the
  critical point), `:control` (control stage only, the old behaviour) or
  `:separation` (separation stage only)
- `ds_min = 1e-7`, `ds_max = 5e-2`: bounds on |ds|
- `separation_switch = 1.0`: in `:auto`, switch to the separation stage once
  `phase_separation(peq)` falls below this value, or when |ds| < `ds_min`
- `separation_min = 1e-2`: stop the separation stage at this |Δ|
- `separation_ratio = 0.7`: first ratio Δₖ₊₁/Δₖ (adapted between 0.4 and 0.98)
- `filename = "binodal.csv"`: CSV output; `nothing` writes no files. The
  critical-point estimate goes to `<name>_critical.csv`.
- `solve_fun!`: solver called at each step (default: `solve_phase_equilibria!`
  without the residual homotopy)
- `max_drop = 0.3`: reject a control step whose separation falls below
  `max_drop` times the previous one (a jump toward the trivial branch)
- `verbose = 1`

`points` is a vector of named tuples (control, separation, mode, niters,
species and bead densities of both phases, pressures, PsiG, x). `critical` is
the estimate from `estimate_critical_point` or `nothing`. `peq_final` is the
problem object of the last stage (it shares its phases with `peq`).
"""
function trace_binodal!(
    peq::PhaseEquilibria;
    ds::Float64               = 1e-3,
    nsteps::Int               = 200,
    mode::Symbol              = :auto,
    ds_min::Float64           = 1e-7,
    ds_max::Float64           = 5e-2,
    separation_switch::Float64 = 1.0,
    separation_min::Float64   = 1e-2,
    separation_ratio::Float64 = 0.7,
    filename::Union{Nothing,String} = "binodal.csv",
    solve_fun!                = nothing,
    max_drop::Float64         = 0.3,
    verbose::Int              = 1,
)
    # Continuation steps start from a predictor, so the residual homotopy (meant
    # for poor initial guesses) is switched off: a step that Newton cannot solve
    # is rejected and retried with a smaller step instead.
    custom_solver = solve_fun! !== nothing
    solve_fun! === nothing && (solve_fun! = p -> solve_phase_equilibria!(p; homotopy = false))
    # Near the critical point the two phases differ by O(Δ²) in most quantities,
    # so the separation stage solves to at least 1e-8.
    tol_sep = min(peq_option(peq, "tol", 1e-8), 1e-8)
    solve_sep! = custom_solver ? solve_fun! :
                 (p -> solve_phase_equilibria!(p; homotopy = false, tol = tol_sep))
    mode in (:auto, :control, :separation) || error("mode must be :auto, :control or :separation")

    species, phase, start_value = get_fixed_density_info(peq)
    nspecies = length(peq.alpha.bulk.rho.species)
    nbeads   = length(peq.alpha.bulk.rho.beads)
    species_names = peq.alpha.molsys.properties.species.species

    # Make sure the starting point is a converged, non-trivial solution
    if !peq.work.converged
        solve_fun!(peq)
    end
    peq.work.trivial && error(
        "The starting point is the trivial solution (both phases equal). " *
        "Use `find_coexistence!` to locate a two-phase solution first."
    )

    points = NamedTuple[]
    io = filename === nothing ? nothing : open(filename, "w")
    io === nothing || (println(io, binodal_header(nspecies, nbeads)); flush(io))

    record!(p, step, dsv) = begin
        push!(points, p)
        if io !== nothing
            println(io, binodal_row(step, dsv, p))
            flush(io)
        end
    end

    sep_species = order_parameter_species(peq)
    sign0 = sign(signed_separation(peq, sep_species))

    critical = nothing
    peq_final = peq

    try
        pack_phase_equilibria_unknowns!(peq)
        record!(binodal_point(peq, start_value, signed_separation(peq, sep_species), :control), 0, ds)
        step = 0

        # ---------------- control stage ----------------
        if mode != :separation
            cs = [start_value]
            xs = [copy(peq.work.x)]
            control = start_value
            x_pred = similar(peq.work.x)
            accepted = 0

            while accepted < nsteps
                if mode == :auto && phase_separation(peq) < separation_switch
                    verbose >= 1 && println("separation below $separation_switch: switching to the separation stage")
                    break
                end

                control_trial = control + ds
                if control_trial <= 0.0
                    ds = -0.5 * control
                    abs(ds) < ds_min && break
                    continue
                end

                snap = snapshot_phase_equilibria(peq)
                set_control!(peq, species, phase, control_trial)
                extrapolate!(x_pred, cs, xs, control_trial)
                peq.work.x .= x_pred
                unpack_phase_equilibria_unknowns!(peq)

                sep_prev = phase_separation(peq_snapshot_separation(snap, peq))
                ok = try
                    solve_fun!(peq)
                    peq.work.converged && !peq.work.trivial &&
                        sign(signed_separation(peq, sep_species)) == sign0 &&
                        phase_separation(peq) >= max_drop * sep_prev
                catch err
                    err isa InterruptException && rethrow()
                    false
                end

                if !ok
                    set_control!(peq, species, phase, control)
                    restore_phase_equilibria!(peq, snap)
                    pack_phase_equilibria_unknowns!(peq)
                    ds *= 0.5
                    verbose >= 1 && println("  control step rejected at control = $control_trial; ds -> $ds")
                    if abs(ds) < ds_min
                        verbose >= 1 && println("ds fell below ds_min = $ds_min")
                        break
                    end
                    continue
                end

                accepted += 1
                step += 1
                control = control_trial
                pack_phase_equilibria_unknowns!(peq)
                push!(cs, control); push!(xs, copy(peq.work.x))
                length(cs) > 3 && (popfirst!(cs); popfirst!(xs))

                p = binodal_point(peq, control, signed_separation(peq, sep_species), :control)
                record!(p, step, ds)
                verbose >= 1 && @printf("step %4d  control = %.6e  ds = %.2e  Newton = %2d  separation = %.4f\n",
                                        step, control, ds, peq.work.iter, abs(p.separation))

                update_lever_rule_totals!(peq)

                niters = peq.work.iter
                if niters <= 3
                    ds = sign(ds) * min(1.5 * abs(ds), ds_max)
                elseif niters >= 8
                    ds *= 0.6
                end
            end
        end

        # ---------------- separation stage ----------------
        if mode != :control
            sep_species = order_parameter_species(peq)
            Δ = signed_separation(peq, sep_species)
            peqS = with_separation_control(peq, species, phase, sep_species, Δ)
            solve_sep!(peqS)
            peq_final = peqS

            ctrl_value() = species_density_in_phase(peqS, phase, species)

            Δs = [Δ]
            xs = [copy(peqS.work.x)]
            x_pred = similar(peqS.work.x)
            r = separation_ratio
            accepted = 0

            while abs(Δ) > separation_min && accepted < nsteps
                Δ_trial = Δ * r
                abs(Δ_trial) < separation_min && (Δ_trial = sign(Δ) * separation_min)

                snap = snapshot_phase_equilibria(peqS)
                set_separation_target!(peqS, Δ_trial)
                extrapolate!(x_pred, Δs, xs, Δ_trial)
                peqS.work.x .= x_pred
                unpack_phase_equilibria_unknowns!(peqS)

                ok = try
                    solve_sep!(peqS)
                    peqS.work.converged && ctrl_value() > 0.0
                catch err
                    err isa InterruptException && rethrow()
                    false
                end

                if !ok
                    set_separation_target!(peqS, Δ)
                    restore_phase_equilibria!(peqS, snap)
                    pack_phase_equilibria_unknowns!(peqS)
                    r = 1.0 - 0.5 * (1.0 - r)
                    verbose >= 1 && println("  separation step rejected at Δ = $Δ_trial; ratio -> $r")
                    if r > 0.98
                        verbose >= 1 && println("separation steps became too small; stopping")
                        break
                    end
                    continue
                end

                accepted += 1
                step += 1
                Δ = Δ_trial
                pack_phase_equilibria_unknowns!(peqS)
                push!(Δs, Δ); push!(xs, copy(peqS.work.x))
                length(Δs) > 3 && (popfirst!(Δs); popfirst!(xs))

                p = binodal_point(peqS, ctrl_value(), Δ, :separation)
                record!(p, step, NaN)
                verbose >= 1 && @printf("step %4d  control = %.6e  separation = %.4e  Newton = %2d\n",
                                        step, p.control, abs(Δ), peqS.work.iter)

                niters = peqS.work.iter
                if niters <= 3
                    r = max(0.4, 1.0 - 1.5 * (1.0 - r))
                elseif niters >= 8
                    r = 1.0 - 0.6 * (1.0 - r)
                end
            end

            critical = estimate_critical_point(points)

            # leave the caller's problem consistent with the last state
            set_control!(peq, species, phase, ctrl_value())
            pack_phase_equilibria_unknowns!(peq)

            if critical !== nothing
                verbose >= 1 && @printf("critical point estimate: control = %.6e (from %d points, smallest separation %.2e)\n",
                                        critical.control, critical.npoints, critical.separation_min)
                filename === nothing || write_critical_point(critical_filename(filename), critical, species_names)
            end
        end
    finally
        io === nothing || close(io)
    end

    return (points = points, critical = critical, peq_final = peq_final)
end

"""
    continue_binodal!(peq; ds, nsteps, solve_fun!, filename = "binodal.csv", kwargs...) -> history

Trace the binodal from the converged solution `peq` and write it to `filename`.
Kept for existing scripts: it calls `trace_binodal!` (default `mode = :auto`,
which continues through the approach to the critical point) and returns the
vector of points. `trivial_tol` and `max_step_retries` are accepted for
compatibility; the trivial-solution test now uses `peq.work.trivial`.
"""
function continue_binodal!(
    peq::PhaseEquilibria;
    ds::Float64,
    nsteps::Int,
    solve_fun! = nothing,
    filename::String = "binodal.csv",
    ds_min::Float64 = 1e-7,
    ds_max::Float64 = 5e-2,
    trivial_tol::Float64 = 1e-6,
    max_step_retries::Int = 8,
    kwargs...,
)
    result = trace_binodal!(
        peq;
        ds = ds, nsteps = nsteps, solve_fun! = solve_fun!, filename = filename,
        ds_min = ds_min, ds_max = ds_max, kwargs...,
    )
    return result.points
end

function update_lever_rule_totals!(peq)

    # --- group LeverRule equations by lever_symbol ---
    groups = Dict{Symbol, Vector{LeverRule}}()

    for eq in peq.problem.equations
        eq isa LeverRule || continue
        push!(get!(groups, eq.lever_symbol, LeverRule[]), eq)
    end

    isempty(groups) && return nothing

    # --- process each group independently ---
    for (lever_symbol, eqs) in groups

        # choose reference equation
        ref_eq = first(eqs)
        ref_species = ref_eq.species
        ref_total   = ref_eq.total_density[1]

        # safety check
        abs(ref_total) < 1e-14 && continue

        # --- compute ratios from CURRENT totals ---
        ratios = Dict{String, Float64}()
        for eq in eqs
            ratios[eq.species] = eq.total_density[1] / ref_total
        end

        # --- compute midpoint for reference species ---
        iα = species_index(peq.alpha.molsys, ref_species)
        iβ = species_index(peq.beta.molsys,  ref_species)

        ρα = peq.alpha.bulk.rho.species[iα]
        ρβ = peq.beta.bulk.rho.species[iβ]

        ref_total_new = 0.5 * (ρα + ρβ)

        # --- update all totals preserving ratios ---
        for eq in eqs
            eq.total_density[1] = ratios[eq.species] * ref_total_new
        end
    end

    return nothing
end
