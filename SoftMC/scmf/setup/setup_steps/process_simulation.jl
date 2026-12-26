"""
    process_simulation(dataset::Dict) -> scmfNumerics

Parse the `"simulation"` block from an input dataset and return a fully
constructed `scmfNumerics` object containing simulation control parameters.

This function merges user inputs with default values and supports both `Symbol`
and `String` keys. The `"functionals"` field can be a `String`, `Symbol`, or
`Vector` of either type.

# Input Example
    simulation:
      n_equil: 2000
      n_trial: 5000
      num_copies: 50
      p_conform: 0.1
      p_sample: 0.05
      functionals: ["TPTNmfmt", "TPTNmsa"]
      misc:
        save_interval: 100
        seed: 42

# Default Values
    n_equil     → 1000
    n_trial     → 1000
    num_copies  → 100
    p_conform   → 0.1
    p_sample    → 0.1
    functionals → Symbol[]
    misc        → Dict{String,Any}()

# Returns
An `scmfNumerics` struct:
    scmfNumerics(
        n_equil::Int,
        n_trial::Int,
        num_copies::Int,
        p_conform::Float64,
        p_sample::Float64,
        functionals::Vector{Symbol},
        misc::Dict{String,Any}
    )

# Example
```julia
dataset = Dict("simulation" => Dict(
    :n_equil => 100,
    :n_trial => 5000,
    :num_copies => 100,
    :p_conform => 0.9,
    :p_sample => 0.05,
    :functionals => ["TPTNmfmt", "TPTNmsa"]
))
numerics = process_simulation(dataset)
"""

function process_simulation(dataset::Dict)
    # --- Extract simulation block and normalize keys ---
    raw_sim = get(dataset, "simulation", Dict())
    sim = Dict{String,Any}(string(k) => v for (k,v) in raw_sim)

    # --- Helper conversion functions ---
    getnum(sim, key, default) = haskey(sim, key) ? Float64(sim[key]) : default
    getint(sim, key, default) = haskey(sim, key) ? Int(sim[key]) : default

    # --- Build parameters ---
    n_equil     = getint(sim, "n_equil", 1000)
    n_trial     = getint(sim, "n_trial", 1000)
    num_copies  = getint(sim, "num_copies", 100)
    p_conform   = getnum(sim, "p_conform", 0.1)
    p_sample    = getnum(sim, "p_sample", 0.1)

    # --- Handle "functionals" robustly ---
    function get_functionals(sim)
        if !haskey(sim, "functionals") || sim["functionals"] === nothing
            return Symbol[]
        end
        f = sim["functionals"]
        if f isa AbstractString
            return [Symbol(f)]
        elseif f isa Symbol
            return [f]
        elseif f isa AbstractVector
            return Symbol.(f)
        else
            error("Invalid type for 'functionals': $(typeof(f)). Must be String, Symbol, or Vector.")
        end
    end

    functionals = get_functionals(sim)

    # --- Handle misc dict ---
    misc = haskey(sim, "misc") ? Dict{String,Any}(sim["misc"]) : Dict{String,Any}()

    return scmfNumerics(
        n_equil,
        n_trial,
        num_copies,
        p_conform,
        p_sample,
        functionals,
        misc
    )
end
