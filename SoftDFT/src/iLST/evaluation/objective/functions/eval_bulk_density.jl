
"""
    eval_bulk_density(molsys, bulk) -> (rho1_beads, rho1_bonds)

Computes updated bead and bond densities for the bulk system by looping
over all species and dispatching to their corresponding model-specific
density evaluation routines.

Raises:
- `ErrorException` if any NaNs are detected in the resulting densities.
"""
function eval_bulk_density!(
    molsys::MolecularSystem,
    bulk::BulkState
)
 
    @. bulk.rho.beads = 0.0
    @. bulk.rho.bonds = 0.0
    
    for (u, config) in enumerate(molsys.configurations)
        species_model = config.species_model

        eval_bulk_density!(u, molsys, bulk, species_model)
    end
end

function calc_lambda(molsys, bulk)
    @unpack lambda, mu_ex, Psi = bulk
    @unpack delta_muH, valences = molsys.properties.monomers

    for j in eachindex(lambda)
        lambda[j] = mu_ex[j] + delta_muH[j] + Psi[1] * valences[j]
    end
end

include("../../../species_model/analyticalEval.jl")

"""
    eval_bulk_density(::Int, ...) for unimplemented species model

Fallback method that throws an error if no implementation exists
for the provided `species_model`.
"""
function eval_bulk_density!(
    u,
    molsys::MolecularSystem,
    bulk::BulkState,
    species_model
)
    error("No `eval_bulk_density` implementation for species model of type `$(typeof(species_model))`.")
end
