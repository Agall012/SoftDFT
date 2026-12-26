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
- Solver result (if applicable), or `nothing`
"""

include("objective_bulkstate.jl")

function solver_bulkstate(molsys :: MolecularSystem, bulk :: BulkState)

    solution_variables = (bulk.mu_ex, bulk.lng)

    problem_data = (molsys, bulk, solution_variables)
    objective_function = objective_bulkstate

    # Merge user-specified and default solver settings
    # Can be made allocation free
    numerics = merge(
        Dict(
            "mixing_max" => 0.1,
            "tole"       => 1e-10,
            "damping"    => 0.1
        )
    )

    # Constraints (scalar functions applied element-wise within solver_function)
    constraints = (Identity, Identity, Identity)

    return solver_function(
        AndersonMixing(),
        problem_data,
        objective_function,
        solution_variables,
        numerics,
        constraints
    )
end