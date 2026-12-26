using LinearAlgebra
using Printf

include("structures/PhaseEquilibria.jl")
include("setup/setup_peq.jl")
include("evaluation/solver_peq.jl")
include("evaluation/draw_phase_diagram.jl")
include("evaluation/stability.jl")
include("evaluation/find_coexistence.jl")
include("evaluation/consistency.jl")
include("evaluation/trace_pspecies.jl")

"""
    continuation_settings(dataset) -> NamedTuple

Binodal settings from the optional `phase_equilibria: continuation:` block:

```yaml
phase_equilibria:
  continuation:
    ds: 0.001            # first step of the control density
    nsteps: 200
    mode: auto           # auto, control or separation
    separation_switch: 1.0
    separation_min: 0.01
```
"""
function continuation_settings(dataset::Dict)
    peq_data = get(dataset, "phase_equilibria", Dict{Any,Any}())
    c = get(peq_data, "continuation", Dict{Any,Any}())
    c === nothing && (c = Dict{Any,Any}())
    num(key, default) = begin
        v = get(c, key, default)
        v isa AbstractString ? parse(Float64, v) : Float64(v)
    end
    return (
        enabled           = Bool(get(c, "enabled", true)),
        ds                = num("ds", 1e-3),
        nsteps            = Int(num("nsteps", 200)),
        mode              = Symbol(get(c, "mode", "auto")),
        ds_min            = num("ds_min", 1e-7),
        ds_max            = num("ds_max", 5e-2),
        separation_switch = num("separation_switch", 1.0),
        separation_min    = num("separation_min", 1e-2),
        separation_ratio  = num("separation_ratio", 0.7),
    )
end

function run_phase_equilibria(dataset::Dict, save_file::String)
    coexistence = setup_phase_equilibria(dataset)
    settings = continuation_settings(dataset)

    find_coexistence!(coexistence)

    if settings.enabled
        trace_binodal!(
            coexistence;
            ds                = settings.ds,
            nsteps            = settings.nsteps,
            mode              = settings.mode,
            ds_min            = settings.ds_min,
            ds_max            = settings.ds_max,
            separation_switch = settings.separation_switch,
            separation_min    = settings.separation_min,
            separation_ratio  = settings.separation_ratio,
            filename          = save_file,
        )
    end

    return coexistence
end

"""
    phase_equilibria(input_file[, save_file = "binodal.csv"]) -> PhaseEquilibria

Read the input, find a two-phase solution (`find_coexistence!`), then trace the
binodal from it (`trace_binodal!`) and write it to `save_file`; the
critical-point estimate goes to `<save_file>_critical.csv`. Continuation
settings come from `phase_equilibria: continuation:` in the input.
"""
phase_equilibria(input_file::String) = phase_equilibria(input_file, "binodal.csv")

function phase_equilibria(input_file::String, save_file::String)
    dataset = YAML.load_file(input_file)
    return run_phase_equilibria(dataset, save_file)
end

"""
    phase_equilibria(coexistence::PhaseEquilibria; filename = "binodal.csv", kwargs...)

Trace the binodal from an already converged `coexistence` (keywords as in `trace_binodal!`).
"""
function phase_equilibria(coexistence::PhaseEquilibria; filename::String = "binodal.csv", kwargs...)
    trace_binodal!(coexistence; filename = filename, kwargs...)
    return coexistence
end
