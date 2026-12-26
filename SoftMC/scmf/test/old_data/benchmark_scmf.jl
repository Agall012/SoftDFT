using BenchmarkTools, YAML
include("../scmf.jl")
function benchmark_SCMF(input_file::String)
    dataset = YAML.load_file(input_file)

    println("\n=== Benchmark: SCMF stages ===")

    # 1. Bulk state
    println("\n→ Step 1: iLST()")
    @btime bulk_system = iLST($dataset)

    # Solve bulk state (includes mol_sys and bulk_state)
    bulk_system = iLST(dataset)

    # 2. Geometry
    println("\n→ Step 2: geometry_system()")
    @btime geom = geometry_system($dataset)

    # Build geometry
    geom = geometry_system(dataset)

    # 3. DFT setup
    println("\n→ Step 3: setup_iDFT()")
    @btime dft_system = setup_iDFT($dataset, $bulk_system, $geom)

    # Build geometry, fields, functionals
    dft_system = setup_iDFT(dataset, bulk_system, geom)

    # 4. SCMF setup
    println("\n→ Step 4: setup_scmf()")
    @btime scmf_system = setup_scmf($dataset, $dft_system)

    scmf_system = setup_scmf(dataset, dft_system)

    # 5. SCMF solve
    println("\n→ Step 5: eval_singechainmeanfield()")
    @btime eval_singechainmeanfield($scmf_system)

    return scmf_system
end


using BenchmarkTools

function objective_scmf_bench(scmf_system)
    @unpack dft_system, lambda_K, numerics = scmf_system
    @unpack functionals, configuration = scmf_system

    # println("\n→ solver_dft")
    # @btime solver_dft($dft_system)

    # println("\n→ get_scmf_fields")
    # @btime get_scmf_fields($dft_system, $lambda_K, $functionals)

    # println("\n→ configurationalMC!")
    # @btime configurationalMC!($numerics, $dft_system, $lambda_K, $configuration, $functionals)

    println("\n→ eval_electroneutrality!")
    @btime eval_electroneutrality!($(dft_system.bulk_system), $(dft_system.geometry), $(dft_system.fields))

    # println("\n→ eval_mu_functional!")
    # @btime eval_mu_functional!($dft_system, $functionals, $configuration)
end
