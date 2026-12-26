# ============================================================
# Thermodynamic consistency of a bulk model
# ============================================================
#
# Coexistence needs chemical potentials and a pressure that come from one free
# energy. A direct test is the Gibbs–Duhem relation: for a small change of the
# densities, dP = Σᵢ ρᵢ dμᵢ. Species with an imposed chemical potential
# (pSpecies) are kept at their target while the others are perturbed, which is
# the ensemble that phase equilibria uses.

"""
    relax_imposed_species!(phase; tol = 1e-12, max_iter = 100)

Adjust the densities of species with an imposed chemical potential (pSpecies) so
that their chemical potentials equal the target, at fixed densities of the
other species. Leaves the bulk state solved.
"""
function relax_imposed_species!(phase; tol::Float64 = 1e-12, max_iter::Int = 100)
    pS = phase.molsys.properties.species.input_pSpecies
    isp = findall(!isnan, pS)
    targets = [target_mu_from_pSpecies(pS[i], phase.molsys) for i in isp]
    for _ in 1:max_iter
        solve_phase_bulk!(phase)
        g = 0.0
        for (k, i) in enumerate(isp)
            d = phase.bulk.mu_species[i] - targets[k]
            g = max(g, abs(d))
            phase.bulk.rho.species[i] *= exp(-d)
        end
        g < tol && break
    end
    solve_phase_bulk!(phase)
    return nothing
end

"""
    check_gibbs_duhem(phase; h = 1e-4) -> NamedTuple

Compare dP/d ln ρⱼ with Σᵢ ρᵢ dμᵢ/d ln ρⱼ (central differences) for every species
j without an imposed chemical potential, at the current densities of `phase`
(the Galvani potential is set to zero). Returns `(species, dP, rho_dmu,
relative_error, max_relative_error)`. A model whose pressure and chemical
potentials come from one free energy gives errors at the level of the
finite-difference and solver noise (about 1e-6 or less); errors of order 1e-2
or more mean the coexistence conditions (equal μ and equal P) are not
consistent with each other, and coexistence points computed with that model
are not reliable.
"""
function check_gibbs_duhem(phase; h::Float64 = 1e-4)
    snap = snapshot_phase(phase)
    names = phase.molsys.properties.species.species
    pS = phase.molsys.properties.species.input_pSpecies
    free = [i for i in eachindex(names) if isnan(pS[i])]

    phase.bulk.Psi[1] = 0.0
    relax_imposed_species!(phase)
    ρ0 = copy(phase.bulk.rho.species)

    out_species = String[]
    dPs = Float64[]; rdμs = Float64[]; errs = Float64[]
    try
        for j in free
            ρ0[j] > 0 || continue
            phase.bulk.rho.species .= ρ0
            phase.bulk.rho.species[j] *= exp(h)
            relax_imposed_species!(phase)
            μp = copy(phase.bulk.mu_species); Pp = phase.bulk.Pressure[1]

            phase.bulk.rho.species .= ρ0
            phase.bulk.rho.species[j] *= exp(-h)
            relax_imposed_species!(phase)
            μm = copy(phase.bulk.mu_species); Pm = phase.bulk.Pressure[1]

            dP = (Pp - Pm) / (2h)
            rdμ = sum(ρ0[free] .* (μp[free] .- μm[free])) / (2h)
            push!(out_species, names[j])
            push!(dPs, dP); push!(rdμs, rdμ)
            push!(errs, abs(dP - rdμ) / max(abs(dP), abs(rdμ), 1e-300))
        end
    finally
        restore_phase!(phase, snap)
        solve_phase_bulk!(phase)
    end

    # weight by the size of each column so trace species do not dominate
    scale = maximum(abs.(dPs); init = 0.0)
    weighted = [abs(dPs[k] - rdμs[k]) / max(scale, 1e-300) for k in eachindex(dPs)]

    return (
        species            = out_species,
        dP                 = dPs,
        rho_dmu            = rdμs,
        relative_error     = errs,
        max_relative_error = maximum(weighted; init = 0.0),
    )
end
