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

function continue_binodal!(
    peq::PhaseEquilibria;
    ds::Float64,
    nsteps::Int,
    solve_fun!,
    filename::String = "binodal.csv",
    ds_min::Float64 = 1e-5,
    ds_max::Float64 = 5e-2,
    trivial_tol::Float64 = 1e-6,
    max_step_retries::Int = 8,
)

    history = NamedTuple[]

    nspecies = length(peq.alpha.bulk.rho.species)
    nbeads   = length(peq.alpha.bulk.rho.beads)
    nα       = length(peq.problem.alpha_explicit_species)
    nβ       = length(peq.problem.beta_explicit_species)

    species, phase, start_value = get_fixed_density_info(peq)

    function write_header(io)
        cols = ["step", "control", "ds", "niters"]

        for i in 1:nspecies
            push!(cols, "alpha_species_$i")
        end
        for i in 1:nspecies
            push!(cols, "beta_species_$i")
        end
        for i in 1:nbeads
            push!(cols, "alpha_beads_$i")
        end
        for i in 1:nbeads
            push!(cols, "beta_beads_$i")
        end

        push!(cols, "species_norm_diff", "beads_norm_diff", "P_alpha", "P_beta", "PsiG")

        println(io, join(cols, ","))
    end

    function write_entry(io, step, control, ds, niters, peq)
        αs = peq.alpha.bulk.rho.species
        βs = peq.beta.bulk.rho.species
        αb = peq.alpha.bulk.rho.beads
        βb = peq.beta.bulk.rho.beads

        species_norm_diff = norm(αs .- βs)
        beads_norm_diff   = norm(αb .- βb)

        Pα = peq.alpha.bulk.Pressure[1]
        Pβ = peq.beta.bulk.Pressure[1]

        PsiG = peq.alpha.bulk.Psi[1]
        
        row = Any[
            step, control, ds, niters,
            αs..., βs..., αb..., βb...,
            species_norm_diff, beads_norm_diff, Pα, Pβ, PsiG
        ]

        println(io, join(row, ","))
    end

    function predict_next_x!(x_pred, history, control_next)
        nhist = length(history)

        if nhist == 0
            error("History is empty.")
        elseif nhist == 1
            x_pred .= history[end].x
            return
        elseif nhist == 2
            c_prev = history[end-1].control
            c_curr = history[end].control
            x_prev = history[end-1].x
            x_curr = history[end].x

            Δc = c_curr - c_prev

            if abs(Δc) < 1e-14
                x_pred .= x_curr
            else
                scale = (control_next - c_curr) / Δc
                x_pred .= x_curr .+ scale .* (x_curr .- x_prev)
            end
            return
        end

        # Use the last three points for quadratic prediction
        c0 = history[end-2].control
        c1 = history[end-1].control
        c2 = history[end].control

        x0 = history[end-2].x
        x1 = history[end-1].x
        x2 = history[end].x

        # Guard against repeated controls
        abs(c1 - c0) > 1e-14 || error("Repeated control values in quadratic predictor.")
        abs(c2 - c1) > 1e-14 || error("Repeated control values in quadratic predictor.")
        abs(c2 - c0) > 1e-14 || error("Repeated control values in quadratic predictor.")

        ℓ0 = ((control_next - c1) * (control_next - c2)) / ((c0 - c1) * (c0 - c2))
        ℓ1 = ((control_next - c0) * (control_next - c2)) / ((c1 - c0) * (c1 - c2))
        ℓ2 = ((control_next - c0) * (control_next - c1)) / ((c2 - c0) * (c2 - c1))

        @. x_pred = ℓ0 * x0 + ℓ1 * x1 + ℓ2 * x2

        return
    end

    function project_predictor!(x)
        # for k in 1:(nα + nβ)
        #     x[k] = max(x[k], 1e-20)
        # end
        return nothing
    end

    function set_control!(peq, species, phase, control)
        if phase == :alpha
            set_fixed_density_alpha!(peq, species, control)
        elseif phase == :beta
            set_fixed_density_beta!(peq, species, control)
        else
            error("phase must be :alpha or :beta")
        end
    end

    stop_now = false
    open(filename, "w") do io
        write_header(io)
        flush(io)

        # Assume initial point is already converged
        pack_phase_equilibria_unknowns!(peq)

        push!(history, (
            control = start_value,
            alpha_species = copy(peq.alpha.bulk.rho.species),
            beta_species  = copy(peq.beta.bulk.rho.species),
            alpha_beads   = copy(peq.alpha.bulk.rho.beads),
            beta_beads    = copy(peq.beta.bulk.rho.beads),
            x = copy(peq.work.x),
        ))

        write_entry(io, 0, start_value, ds, peq.work.iter, peq)
        flush(io)

        control = start_value
        counter = 0
        for step in 1:nsteps
            step_success = false
            retry_count = 0

            while !step_success
                retry_count += 1
                retry_count > max_step_retries && error("Step $step failed too many times.")

                control_trial = control + ds

                set_control!(peq, species, phase, control_trial)

                predict_next_x!(peq.work.x, history, control_trial)
                project_predictor!(peq.work.x)
                unpack_phase_equilibria_unknowns!(peq, peq.work.x)

                success = try
                    solve_fun!(peq)
                    true
                catch err
                    println("Step $step failed at control = $control_trial with ds = $ds")
                    false
                end

                if !success
                    counter += 1
                    ds *= 0.25
                    # ds < ds_min && println("Step size fell below ds_min.")
                    println("Reducing ds to $ds and retrying.")

                    if ds < ds_min || counter > 5
                        println("Stopping: ds fell below ds_min near the critical/trivial branch.")
                        stop_now = true
                        break
                    else
                        continue
                    end
                end

                niters = peq.work.iter

                species_sep = peq.alpha.bulk.rho.species .- peq.beta.bulk.rho.species
                beads_sep   = peq.alpha.bulk.rho.beads   .- peq.beta.bulk.rho.beads

                # If phases collapse too much, treat this as an overstep toward the trivial branch.
                if norm(species_sep) < trivial_tol || norm(beads_sep) < trivial_tol
                    counter += 1
                    println("Step $step got too close to the merged/trivial branch; reducing step size.")
                    println("species separation = $species_sep")
                    println("beads separation   = $beads_sep")
                    println("Reducing ds from $ds to $(0.25*ds) and retrying.")

                    ds *= 0.25

                    if ds < ds_min || counter > 5
                        println("Stopping: ds fell below ds_min near the critical/trivial branch.")
                        stop_now = true
                        break
                    end

                    continue
                end

                pack_phase_equilibria_unknowns!(peq)

                push!(history, (
                    control = control_trial,
                    alpha_species = copy(peq.alpha.bulk.rho.species),
                    beta_species  = copy(peq.beta.bulk.rho.species),
                    alpha_beads   = copy(peq.alpha.bulk.rho.beads),
                    beta_beads    = copy(peq.beta.bulk.rho.beads),
                    x = copy(peq.work.x),
                ))

                write_entry(io, step, control_trial, ds, niters, peq)
                flush(io)

                println("step $step converged, control = $control_trial, ds = $ds, niters = $niters")

                # Update the total density to be approximately w_lever = 0.5
                update_lever_rule_totals!(peq)


                # Adaptive step control based on Newton iterations
                # if niters <= 4
                #     ds = min(1.2 * ds, ds_max)
                # elseif niters >= 12
                #     ds = max(0.5 * ds, ds_min)
                # end

                control = control_trial
                step_success = true
            end

            stop_now && break
        end
    end

    return history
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