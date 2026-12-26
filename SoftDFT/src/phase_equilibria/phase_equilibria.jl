include("structures/PhaseEquilibria.jl")
include("setup/setup_peq.jl")
include("evaluation/solver_peq.jl")
include("evaluation/draw_phase_diagram.jl")

function phase_equilibria(input_file :: String)

    dataset = YAML.load_file(input_file)

    coexistence = setup_phase_equilibria(dataset)

    solve_phase_equilibria!(coexistence)

    continue_binodal!(
        coexistence;
        ds = 0.001,
        nsteps = 100,
        solve_fun! = solve_phase_equilibria!,
        filename = "binodal_6.0.csv",
    )

    return coexistence
end


function phase_equilibria(input_file :: String, save_file :: String)

    dataset = YAML.load_file(input_file)

    coexistence = setup_phase_equilibria(dataset)

    solve_phase_equilibria!(coexistence)

    continue_binodal!(
        coexistence;
        ds = 0.001,
        nsteps = 100,
        solve_fun! = solve_phase_equilibria!,
        filename = save_file,
    )

    return coexistence
end

function phase_equilibria(coexistence :: PhaseEquilibria)

    continue_binodal!(
        coexistence;
        ds = 0.001,
        nsteps = 100,
        solve_fun! = solve_phase_equilibria!,
        filename = "binodal_6.0.csv",
    )

    return coexistence
end
