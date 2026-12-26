include("functions/eval_bulk_density.jl")

"""
    objective_bulkstate(problem_data::Tuple)

Extracts `BulkState` and `MolecularSystem` from the input tuple by type,
and computes the objective residuals for the bulk system.

This version supports generic solver interfaces that pass problem data as a tuple.

Returns:
- Residual vector tuple from `eval_residuals!`
"""
function objective_bulkstate(problem_data::Tuple)

    molsys = get_first_of_type(MolecularSystem, problem_data)
    bulk   = get_first_of_type(BulkState, problem_data)
    soln   = get_first_of_type(Tuple, problem_data)

    return objective_bulkstate(molsys, bulk, soln)
end

function objective_bulkstate(molsys :: MolecularSystem, bulk :: BulkState, solution)

    keep_mu_ex = copy(bulk.mu_ex)
    keep_lng = copy(bulk.lng)
    mix_seg = length(solution) >= 3
    keep_seg = mix_seg ? deepcopy(bulk.mu_ex_seg) : nothing

    temp1 = zeros(Float64, size(bulk.mu_ex))
    temp2 = zeros(Float64, size(bulk.lng))

    eval_bulk_density!(molsys, bulk)

    bulk_chemical_potential!(molsys, bulk)

    @. temp1 = bulk.mu_ex
    @. temp2 = bulk.lng

    @. bulk.mu_ex = keep_mu_ex
    @. bulk.lng = keep_lng

    if mix_seg
        temp3 = deepcopy(bulk.mu_ex_seg)
        for u in eachindex(keep_seg)
            @. bulk.mu_ex_seg[u] = keep_seg[u]
        end
        return temp1, temp2, temp3
    end

    # bulk.net_charge[1] = sum(@. @~ molsys.properties.species.species_charge * bulk.rho.species)

    return temp1, temp2
end


function get_first_of_type(::Type{T}, tup::Tuple) where T
    idx = findfirst(x -> x isa T, tup)
    isnothing(idx) && error("Missing item of type $(T)")
    return tup[idx]
end