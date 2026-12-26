
function get_scmf_fields(dft_system :: IsingDFT, lambda_K, functionals)


    @unpack bulk_system, geometry, fields = dft_system
    @unpack molsys = bulk_system
    @unpack mu_ex_K, Ext, Psi, PsiC = fields.excess
    @unpack delta_muH, valences = molsys.properties.monomers

    # One-body field seen by a simulated bead: the same terms as iDFT's
    # get_onebody_potential!, including the mean electrostatic potential.
    for K in CartesianIndices(geometry.NP)
        ψ = Psi[K] + PsiC[1]
        for j in eachindex(delta_muH)
            lambda_K[K, j] = mu_ex_K[K, j] + ψ * valences[j] + Ext[K, j] + delta_muH[j]
        end
    end

    # --- Compute two-body field contributions for all functionals ---
    eval_two_body_terms!(bulk_system, fields, geometry, functionals)
end

# Base case — empty tuple
@inline function eval_two_body_terms!(
    bulk_system::IsingLST,
    fields::SpatialFields,
    geometry::CoordSystem,
    ::Tuple{}
)
    return
end

# Recursive case
@inline function eval_two_body_terms!(
    bulk_system::IsingLST,
    fields::SpatialFields,
    geometry::CoordSystem,
    functionals::Tuple
)
    eval_two_body_terms!(bulk_system, fields, geometry, functionals[1])
    eval_two_body_terms!(bulk_system, fields, geometry, Base.tail(functionals))
end
