struct scmfNumerics
    n_equil :: Int
    n_trial :: Int
    num_copies :: Int
    p_conform :: Float64
    p_sample :: Float64
    functionals :: Vector{Symbol}
    misc :: Dict
end