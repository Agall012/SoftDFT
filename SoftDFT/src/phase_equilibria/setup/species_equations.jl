function species_equations(entry::Dict, i::Int, alpha)
    seq = String(entry["sequence"])
    equations = AbstractPhaseEquation[]

    input_pSpecies = alpha.molsys.properties.species.input_pSpecies
    pSpecies_i = input_pSpecies[i]

    alpha_role = String(get(entry, "alpha", "explicit"))
    beta_role  = String(get(entry, "beta",  "explicit"))

    # -------------------------------------------------
    # 1. pSpecies constraint replaces default mu_equal
    # -------------------------------------------------
    if !isnan(pSpecies_i)
        target = target_mu_from_pSpecies(pSpecies_i, alpha.molsys)
        push!(equations, MuFixedAlpha(seq, target))
        push!(equations, MuFixedBeta(seq, target))
        return equations
    end

    # -------------------------------------------------
    # 2. Fixed densities
    # -------------------------------------------------
    alpha_fixed = false
    beta_fixed  = false

    if alpha_role == "fixed"
        value = Float64(get(entry, "alpha_value", get(entry, "density",
                    error("Species $seq missing alpha_value or density."))))
        push!(equations, FixedDensityAlpha(seq, [value]))
        alpha_fixed = true
    end

    if beta_role == "fixed"
        value = Float64(get(entry, "beta_value", get(entry, "density",
                    error("Species $seq missing beta_value or density."))))
        push!(equations, FixedDensityBeta(seq, [value]))
        beta_fixed = true
    end

    # -------------------------------------------------
    # 3. Default chemical-potential equality
    # -------------------------------------------------
    # If both phases are fixed, do not also enforce mu_equal by default.
    if !(alpha_fixed && beta_fixed)
        push!(equations, MuEqual(seq))
    end

    return equations
end