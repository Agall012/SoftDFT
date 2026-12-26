using YAML
using FFTW
using LinearAlgebra
using LazyArrays
using LoopVectorization
using IterativeSolvers
using IterTools
using UnPack
using Random

# === Upstream Dependencies ===
include("../../SoftDFT/src/iDFT/iDFT.jl")  # Provides 'IsingDFT'

# === Core Components ===
include("structures/SCMF.jl")
include("setup/setup_scmf.jl")
include("routines/configurationalMC.jl")
include("evaluation/eval_scmf.jl")

"""
    SCMF(input_file::String) -> SingleChainMeanField

Construct and solve the single chain in mean field simulation
"""
function SCMF(input_file::String)
    dataset = YAML.load_file(input_file)

    # Solve bulk state (includes mol_sys and bulk_state)
    bulk_system = iLST(dataset)

    # Build geometry
    geom = geometry_system(dataset)

    # Build geometry, fields, functionals
    dft_system = setup_iDFT(dataset, bulk_system, geom)

    scmf_system = setup_scmf(dataset, dft_system)

    # Solve inhomogeneous problem
    eval_singlechainmeanfield(scmf_system)

    return scmf_system
end

function SCMF(input_file::String, old_scmf_system ::SingleChainMeanField)
    dataset = YAML.load_file(input_file)

    # Solve bulk state (includes mol_sys and bulk_state)
    bulk_system = iLST(dataset)

    # Build geometry
    geom = geometry_system(dataset)

    # Build geometry, fields, functionals
    dft_system = setup_iDFT(dataset, bulk_system, geom)

    scmf_system = setup_scmf(dataset, dft_system, old_scmf_system)

    # Solve inhomogeneous problem
    eval_singlechainmeanfield(scmf_system)

    return scmf_system
end


function SCMF(input_file::String, old_configuration :: String)
    dataset = YAML.load_file(input_file)

    # Solve bulk state (includes mol_sys and bulk_state)
    bulk_system = iLST(dataset)

    # Build geometry
    geom = geometry_system(dataset)

    # Build geometry, fields, functionals
    dft_system = setup_iDFT(dataset, bulk_system, geom)

    scmf_system = setup_scmf(dataset, dft_system, old_configuration)

    # Solve inhomogeneous problem
    eval_singlechainmeanfield(scmf_system)

    return scmf_system
end
