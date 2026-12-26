struct SolverTemps{M}
    ntrials::Int
    trialed_config::NTuple{M, Matrix{Float64}}
    Weights::Vector{Float64}
    move::Vector{Float64}
    new_config::Matrix{Float64}
end

function SolverTemps(config_u::Vector{Matrix{Float64}}, ntrials::Int)
    first_config = first(config_u)
    trialed_config = ntuple(_ -> copy(first_config), ntrials)
    Weights = zeros(Float64, ntrials)
    move = zeros(Float64, 3)
    new_config = similar(first_config)

    return SolverTemps{ntrials}(ntrials, trialed_config, Weights, move, new_config)
end

function SolverTemps_empty(ntrials::Int)
    empty_matrix = Matrix{Float64}(undef, 0, 0)
    trialed_config = ntuple(_ -> empty_matrix, ntrials)
    Weights = zeros(Float64, ntrials)
    move = zeros(Float64, 3)
    new_config = empty_matrix
    return SolverTemps{ntrials}(ntrials, trialed_config, Weights, move, new_config)
end

function SolverTemps(configuration::Tuple, ntrials::Int)
    temps = map(config_u ->
        isempty(config_u) ? SolverTemps_empty(ntrials) :
                            SolverTemps(config_u, ntrials),
        configuration)
    return Tuple(temps)
end

