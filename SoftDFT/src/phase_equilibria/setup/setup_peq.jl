# ============================================================
# Helpers
# ============================================================

function species_phase_role(entry::Dict, phase::String)
    return String(get(entry, phase, "explicit"))
end

function target_mu_from_pSpecies(pSpecies::Float64, molsys::MolecularSystem)
    unit_conv = concentration_to_density(1.0, molsys.constants)
    return -pSpecies * log(10.0) + log(unit_conv)
end

function check_species_exists(alpha, species::String)
    species_names = alpha.molsys.properties.species.species
    species in species_names || error("Species `$species` not found in molecular system.")
    return nothing
end

function parse_symbol_vector(x)
    return [Symbol(v) for v in x]
end

function species_init_bias(entry::Dict)
    return String(get(entry, "phase_bias", "symmetric"))
end

function apply_phase_initialization_bias!(dataset::Dict, alpha, beta)
    species_data = dataset["species"]

    for entry in species_data
        seq = String(entry["sequence"])
        bias = species_init_bias(entry)

        alpha_role = species_phase_role(entry, "alpha")
        beta_role  = species_phase_role(entry, "beta")

        i = species_index(alpha.molsys, seq)

        nseg = length(alpha.molsys.configurations[i].sequence)
        ρ_hi = 0.1 / nseg
        ρ_lo = 1e-20 / nseg

        # Start from whatever is already present
        ρα = alpha.bulk.rho.species[i]
        ρβ = beta.bulk.rho.species[i]

        if bias == "alpha_rich"
            if alpha_role != "fixed"
                ρα = ρ_hi
            end
            if beta_role != "fixed"
                ρβ = ρ_lo
            end

        elseif bias == "beta_rich"
            if alpha_role != "fixed"
                ρα = ρ_lo
            end
            if beta_role != "fixed"
                ρβ = ρ_hi
            end

        elseif bias == "fixed" || bias == "symmetric"
            # leave both sides as they are

        else
            error("Unknown phase_bias `$bias` for species `$seq`.")
        end

        alpha.bulk.rho.species[i] = ρα
        beta.bulk.rho.species[i]  = ρβ
    end

    return nothing
end

# ============================================================
# Species-equation builder
# ============================================================

function get_species_density(entry::Dict, seq::String)
    if haskey(entry, "density")
        return Float64(entry["density"])
    elseif haskey(entry, "concentration")
        return Float64(entry["concentration"])
    else
        error("Species `$seq` is missing both `density` and `concentration`.")
    end
end

function get_phase_fixed_value(entry::Dict, seq::String, phase::String)
    phase_key = phase * "_value"

    if haskey(entry, phase_key)
        return Float64(entry[phase_key])
    elseif haskey(entry, "density")
        return Float64(entry["density"])
    elseif haskey(entry, "concentration")
        return Float64(entry["concentration"])
    else
        error("Species `$seq` missing `$phase_key`, `density`, and `concentration`.")
    end
end

function build_species_phase_equations(entry::Dict, i::Int, alpha)
    seq = String(entry["sequence"])
    equations = AbstractPhaseEquation[]

    input_pSpecies = alpha.molsys.properties.species.input_pSpecies
    pSpecies_i = input_pSpecies[i]

    alpha_role = species_phase_role(entry, "alpha")
    beta_role  = species_phase_role(entry, "beta")

    # --------------------------------------------------------
    # pSpecies-defined species:
    # these automatically get fixed chemical-potential equations
    # and do NOT get default MuEqual
    # --------------------------------------------------------
    if !isnan(pSpecies_i)
        target = target_mu_from_pSpecies(pSpecies_i, alpha.molsys)
        push!(equations, MuFixedAlpha(seq, target))
        push!(equations, MuFixedBeta(seq, target))
        return equations
    end

    # --------------------------------------------------------
    # Fixed-density overrides
    # --------------------------------------------------------
    alpha_fixed = false
    beta_fixed  = false

    if alpha_role == "fixed"
        value = get_phase_fixed_value(entry, seq, "alpha")
        push!(equations, FixedDensityAlpha(seq, [value]))
        alpha_fixed = true

    elseif alpha_role != "explicit"
        error("Unknown alpha role `$alpha_role` for species `$seq`.")
    end

    if beta_role == "fixed"
        value = get_phase_fixed_value(entry, seq, "beta")
        push!(equations, FixedDensityBeta(seq, [value]))
        beta_fixed = true

    elseif beta_role != "explicit"
        error("Unknown beta role `$beta_role` for species `$seq`.")
    end

    # --------------------------------------------------------
    # Default thermodynamic condition:
    # mu equal unless both phases are fixed
    # --------------------------------------------------------
    if !(alpha_fixed && beta_fixed)
        push!(equations, MuEqual(seq))
    end

    return equations
end

# ============================================================
# Main phase-equilibria problem setup
# ============================================================

function setup_phase_equilibria_problem(dataset::Dict, alpha, beta)
    haskey(dataset, "species") || error("Input file is missing `species` section.")

    species_data = dataset["species"]
    peq_data = get(dataset, "phase_equilibria", Dict{Any,Any}())

    coexistence_type = Symbol(get(peq_data, "type", "two_phase"))
    shared_unknowns  = parse_symbol_vector(get(peq_data, "shared_unknowns", Any[]))

    alpha_explicit_species = String[]
    beta_explicit_species  = String[]
    equations = AbstractPhaseEquation[]
    midpoint_species   = String[]
    midpoint_densities = Float64[]

    for (i, entry) in enumerate(species_data)
        seq = String(entry["sequence"])
        check_species_exists(alpha, seq)

        alpha_role = species_phase_role(entry, "alpha")
        beta_role  = species_phase_role(entry, "beta")

        # ----------------------------------------------------
        # Unknown specification
        # default is explicit unless told otherwise
        # ----------------------------------------------------
        if alpha_role == "explicit"
            push!(alpha_explicit_species, seq)
        elseif alpha_role == "fixed"
            # no alpha unknown
        else
            error("Unknown alpha role `$alpha_role` for species `$seq`.")
        end

        if beta_role == "explicit"
            push!(beta_explicit_species, seq)
        elseif beta_role == "fixed"
            # no beta unknown
        else
            error("Unknown beta role `$beta_role` for species `$seq`.")
        end

        # ----------------------------------------------------
        # Species equations
        # ----------------------------------------------------
        append!(equations, build_species_phase_equations(entry, i, alpha))

        # ----------------------------------------------------
        # Optional lever rule
        # Uses species density as total density by default
        # ----------------------------------------------------
        if get(entry, "lever_rule", false)
            haskey(entry, "density") || error(
                "Species `$seq` needs `density` to define lever-rule total density."
            )

            total_density = Float64(entry["density"])

            lever_symbol = haskey(entry, "lever_symbol") ?
                           Symbol(entry["lever_symbol"]) :
                           :w_lever

            push!(equations, LeverRule(seq, [total_density], lever_symbol))
        end

        # ----------------------------------------------------
        # Optional midpoint rule
        # Uses input densities to define midpoint composition ratios
        # ----------------------------------------------------
        if get(entry, "midpoint_rule", false)
            haskey(entry, "density") || error(
                "Species `$seq` needs `density` to define midpoint-rule composition."
            )

            push!(midpoint_species, seq)
            push!(midpoint_densities, Float64(entry["density"]))
        end
    end


    # ----------------------------------------------------
    # Build midpoint-ratio constraints from flagged species
    # First species is used as the denominator/reference
    # ----------------------------------------------------
    if !isempty(midpoint_species)
        midpoint_symbol = :rho_mid
        push!(shared_unknowns, midpoint_symbol)

        species_ref = midpoint_species[1]
        density_ref = midpoint_densities[1]

        abs(density_ref) > 0 || error(
            "Cannot define midpoint ratios because reference density for `$species_ref` is zero."
        )

        push!(equations, MidpointDensity(species_ref, [density_ref], midpoint_symbol))

        for j in 2:length(midpoint_species)
            species_num = midpoint_species[j]
            density_num = midpoint_densities[j]
            ratio = [density_num / density_ref]

            push!(equations, MidpointRatio(species_num, ratio, midpoint_symbol))
        end
    end
    
    # --------------------------------------------------------
    # Optional overall constraints (replace lever rule idea)
    # --------------------------------------------------------
    pairs = get(peq_data, "equal_overall_totals", Any[])

    for pair in pairs
        length(pair) == 2 || error("Each `equal_overall_totals` entry must have 2 species.")

        s1 = String(pair[1])
        s2 = String(pair[2])

        push!(equations, EqualOverallTotals(s1, s2))
    end

    # --------------------------------------------------------
    # Global equations
    # --------------------------------------------------------
    if get(peq_data, "pressure_equal", false)
        push!(equations, PressureEqual())
    end

    if get(peq_data, "charge_neutrality_alpha", false)
        push!(equations, ChargeNeutralityAlpha())
    end

    if get(peq_data, "charge_neutrality_beta", false)
        push!(equations, ChargeNeutralityBeta())
    end

    problem = PhaseEquilibriaProblem(
        coexistence_type,
        alpha_explicit_species,
        beta_explicit_species,
        shared_unknowns,
        equations
    )

    check_phase_equilibria_problem(problem)

    return problem
end

# ============================================================
# Problem consistency check
# ============================================================

function check_phase_equilibria_problem(problem::PhaseEquilibriaProblem)
    nu = n_unknowns(problem)
    nr = n_residuals(problem)

    nu == nr || error(
        "Phase-equilibria problem is not square: n_unknowns = $nu, n_residuals = $nr."
    )

    return nothing
end
function print_unknown_labels(problem)
    k = 1
    for s in problem.alpha_explicit_species
        println("x[$k] = alpha rho($s)")
        k += 1
    end
    for s in problem.beta_explicit_species
        println("x[$k] = beta rho($s)")
        k += 1
    end
    for s in problem.shared_unknowns
        println("x[$k] = shared $s")
        k += 1
    end
end

# ============================================================
# Work setup
# ============================================================

function setup_phase_equilibria_work(problem::PhaseEquilibriaProblem)
    shared = Dict{Symbol, Vector{Float64}}()

    rho_mid_init = nothing
    for eq in problem.equations
        if eq isa MidpointDensity
            rho_mid_init = eq.value[1]
            break
        end
    end

    for s in problem.shared_unknowns
        if s == :w_lever
            shared[s] = [0.5]      # physical lever fraction
        elseif s == :PsiG
            shared[s] = [0.0]        
        elseif s == :rho_mid
            shared[s] = [rho_mid_init === nothing ? 1e-6 : rho_mid_init]
        else
            shared[s] = [0.0]
        end
    end

    return PhaseEquilibriaWork(
        zeros(n_unknowns(problem)),
        zeros(n_residuals(problem)),
        shared,
        false,
        0
    )
end


# ============================================================
# Top-level setup
# ============================================================

function parse_phase_equilibria_numerics(dataset::Dict)
    peq_data = get(dataset, "phase_equilibria", Dict{Any,Any}())
    numerics_data = get(peq_data, "numerics", Dict{Any,Any}())

    numerics = Dict{String, Float64}()
    for (k, v) in pairs(numerics_data)
        if v isa Bool
            numerics[String(k)] = v ? 1.0 : 0.0
        elseif v isa Number
            numerics[String(k)] = Float64(v)
        elseif v isa AbstractString
            # YAML reads "1e-5" without a decimal point as a string
            numerics[String(k)] = parse(Float64, v)
        else
            error("phase_equilibria numerics `$k` must be a number, got $(typeof(v)).")
        end
    end

    return numerics
end

function setup_phase_equilibria(dataset::Dict)
    alpha = setup_iLST(dataset)
    beta  = deepcopy(alpha)
    
    apply_phase_initialization_bias!(dataset, alpha, beta)

    problem = setup_phase_equilibria_problem(dataset, alpha, beta)
    work    = setup_phase_equilibria_work(problem)
    numerics = parse_phase_equilibria_numerics(dataset)

    if get(numerics, "verbose", 0.0) >= 2
        println(problem)
        println("\n=== x0 labels ===")
        print_unknown_labels(problem)
        debug_phase_equilibria_initial_state(alpha, beta, problem, work)
    end

    return PhaseEquilibria(
        alpha,
        beta,
        numerics,
        problem,
        work
    )
end

function debug_phase_equilibria_initial_state(alpha, beta, problem, work)
    println("\n=== alpha species densities ===")
    for s in problem.alpha_explicit_species
        i = species_index(alpha.molsys, s)
        println("alpha rho($s) = ", alpha.bulk.rho.species[i])
    end

    println("\n=== beta species densities ===")
    for s in problem.beta_explicit_species
        i = species_index(beta.molsys, s)
        println("beta rho($s) = ", beta.bulk.rho.species[i])
    end

    println("\n=== shared unknowns (physical values) ===")
    for s in problem.shared_unknowns
        println("$s = ", work.shared[s][1])
    end
end