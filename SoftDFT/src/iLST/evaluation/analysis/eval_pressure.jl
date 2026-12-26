"""
    calculate_bulk_pressure(molsys, bulk::BulkState)

Computes the excess free energy and updates the bulk pressure field
in-place within `bulk`.

This function does not return anything.
"""
function eval_bulk_pressure(molsys :: MolecularSystem, bulk :: BulkState)

    rho_species = bulk.rho.species
    rho_segments = bulk.rho.segments 
    rho_beads   = bulk.rho.beads
    rho_bonds   = bulk.rho.bonds

    @unpack mu_ex, mu_ex_seg, lng = bulk

    f_ex = excess_free_energy(molsys, bulk)
    
    pair_term = 0.0
    for (u, rho_segments_u) in enumerate(rho_segments)
        for si in CartesianIndices(rho_segments_u)
            pair_term += rho_segments_u[si] * mu_ex_seg[u][si]
        end
    end

    bond_term = 0.0
    for j in axes(rho_bonds, 2)
        bond_term += (rho_bonds[1, j] + rho_bonds[2, j]) * lng[j] / 2.0
    end

    species_term = 0.0
    for model in bulk.fe_model
        species_term += pressure_species_term(molsys, bulk, model)
    end

    bulk.Pressure[1] = sum(rho_species) - f_ex +
                    sum(@. @~ rho_beads * mu_ex) + 
                    pair_term - bond_term + species_term
end