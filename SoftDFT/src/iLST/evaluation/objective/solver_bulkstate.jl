"""
    solver_bulkstate(bulk_system::IsingLST)

Solves the bulk state equations for the given `IsingLST` using Anderson mixing,
adjusting the full vector of species densities until all constraints are satisfied.

This function:
- Uses the densities in `bulk.rho.species` as the solution variables.
- Calls an objective function that enforces:
  - pSpecies chemical potential constraints
  - fixed density constraints
  - chemical equilibrium of specified reactions
  - global charge neutrality (if valences are present)

Validation:
- Calls `check_bulk_residual_consistency` to ensure the number of residuals
  matches the number of adjustable variables and that all species are properly constrained.

Applies element-wise non-negativity constraints via `x -> max(x, 0.0)`.

Modifies:
- `bulk.rho.species` in place
- Updates all dependent thermodynamic fields via the objective function

Returns:
- The number of fixed-point iterations used (from `solver_function`).

Keywords:
- `numerics_override`: entries merged over the defaults (`"max_iters"`, `"tole"`, ...).
- `error_file`: where the Anderson solver logs its residual history.
"""

include("objective_bulkstate.jl")

function solver_bulkstate(
    molsys :: MolecularSystem,
    bulk :: BulkState;
    numerics_override :: Dict = Dict{String, Float64}(),
    error_file :: String = "error_log.txt",
)

    # Models such as LRmsa put a self-consistent field on the segments; it is
    # then mixed together with mu_ex and lng.
    solution_variables = any(mixes_segment_field, bulk.fe_model) ?
        (bulk.mu_ex, bulk.lng, bulk.mu_ex_seg) : (bulk.mu_ex, bulk.lng)

    problem_data = (molsys, bulk, solution_variables)
    objective_function = objective_bulkstate

    # Default solver settings; callers (e.g. phase equilibria) may override
    # entries such as "max_iters" through `numerics_override`.
    numerics = merge(
        Dict{String, Float64}(
            "mixing_max" => 0.1,
            "tole"       => 1e-10,
            "damping"    => 0.1
        ),
        numerics_override,
    )

    # Constraints (scalar functions applied element-wise within solver_function)
    constraints = (Identity, Identity, Identity)

    return solver_function(
        AndersonMixing(),
        problem_data,
        objective_function,
        solution_variables,
        numerics,
        constraints,
        error_file
    )
end