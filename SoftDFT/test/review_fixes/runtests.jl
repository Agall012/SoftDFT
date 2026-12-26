# Regression tests for three bugs found in the Dec 2026 code review.
#
#   1. Grafted segments: several places read a fixed segment's grid point as
#      `coordinates[1][seg]` (element `seg` of segment 1's tuple) instead of
#      `coordinates[seg]`. Grafting any segment but the first threw a BoundsError,
#      and in 3D the grafted bead landed on the wrong grid point.
#   2. Branched chains: the child propagator gC was indexed with the child slot
#      and the parent state swapped (parent_propagators.jl, handle_fixed.jl).
#   3. SoftMC: the one-body field of simulated beads left out the mean
#      electrostatic potential (Psi + PsiC) * valence.
#
# Run from the repository root with an environment that has SoftDFT's
# dependencies (see .github/workflows/ReviewFixTests.yml):
#
#     julia --project=<env> SoftDFT/test/review_fixes/runtests.jl
#
# The reference numbers come from the Python port (python/softdft) with the
# matching switches in python/softdft/compat.py set to the fixed behaviour.

using Test
using LinearAlgebra, YAML, FFTW, LazyArrays, IterativeSolvers, UnPack, DelimitedFiles,
      Printf, IterTools, LoopVectorization

const REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))

include(joinpath(REPO, "SoftDFT", "src", "SoftDFT.jl"))
using .SoftDFT
const S = SoftDFT

# SoftMC's field routine, evaluated inside the SoftDFT module where its types live
Base.include(S, joinpath(REPO, "SoftMC", "scmf", "evaluation", "objective", "functions", "get_scmf_fields.jl"))

inputfile(name) = joinpath(@__DIR__, "inputs", name)

"Set up and solve an iDFT system without the analysis output files."
function solve(name)
    dataset = YAML.load_file(inputfile(name))
    bulk = S.iLST(dataset)
    geom = S.geometry_system(dataset)
    dft = S.setup_iDFT(dataset, bulk, geom)
    S.solver_dft(dft)
    return dft
end

"Amount per unit area of each free segment, split by state (Nseg x states)."
function segment_amounts(dft, u)
    rho = dft.fields.rho_K.segments[u]
    trapez = dft.fields.excess.trapez
    bin = prod(dft.geometry.bin_width)
    fam = dft.bulk_system.molsys.configurations[u].state_family
    amounts = zeros(length(fam), maximum(length, fam))
    for (k, states) in enumerate(fam), (i, j) in enumerate(states)
        if dft.fields.fixed[u].segments[k]
            amounts[k, i] = sum(rho[:, i, k])
        else
            amounts[k, i] = sum(rho[:, i, k] .* trapez[:, j]) * bin
        end
    end
    return amounts
end

function charged_fraction(dft, u)
    a = segment_amounts(dft, u)
    free = .!dft.fields.fixed[u].segments
    return sum(a[free, 2]) / sum(a[free, :])
end

# solver logs (error_log.txt) go to a scratch folder
cd(mktempdir())

@testset "review fixes" begin

    @testset "brush grafted by its last segment" begin
        first = solve("brush_graft_first.yaml")
        last = solve("brush_graft_last.yaml")     # threw a BoundsError before the fix

        @test last.fields.fixed[1].coordinates[5] == first.fields.fixed[1].coordinates[1]

        # every free segment holds the grafting density (the free end of the
        # first-grafted brush is off by 2e-6, a discretisation effect)
        graft = last.fields.fixed[1].density[1]
        for dft in (first, last)
            a = segment_amounts(dft, 1)
            free = .!dft.fields.fixed[1].segments
            @test all(isapprox.(sum(a[free, :], dims = 2), graft; rtol = 1e-5))
        end

        # a homopolymer brush looks the same whichever end is grafted
        # (the two grafting directions are discretised differently, so the
        # profiles agree to about 0.6%, not to solver tolerance)
        rf = first.fields.rho_K.segments[1]
        rl = last.fields.rho_K.segments[1]
        for k in 2:4
            @test maximum(abs, rf[:, :, k] .- rl[:, :, 6 - k]) < 0.02 * maximum(rf[:, :, k])
        end

        # cross-check against the Python port
        @test charged_fraction(first, 1) ≈ 0.0658594497 rtol = 1e-5
    end

    @testset "branched chain equals the same linear chain" begin
        # A(AAA)A is the linear 5-mer read in the order 5-1-2-3-4
        branched = solve("branched_slit.yaml")
        linear = solve("linear_slit.yaml")

        rb = branched.fields.rho_K.segments[1]
        rl = linear.fields.rho_K.segments[1]
        order = [5, 1, 2, 3, 4]               # linear segment k is branched segment order[k]
        scale = maximum(rl)
        for k in 1:5
            # before the fix the two differed by about 9% of the peak density
            @test maximum(abs, rb[:, :, order[k]] .- rl[:, :, k]) < 1e-8 * scale
        end

        @test charged_fraction(linear, 1) ≈ 0.5403270633 rtol = 1e-5
    end

    @testset "SoftMC field includes the electrostatic potential" begin
        dft = solve("charged_walls_salt.yaml")
        @test maximum(abs, dft.fields.excess.Psi) > 1e-3   # the walls set up a real potential

        # iDFT's one-body field
        S.get_onebody_potential!(dft.bulk_system, dft.fields)
        expected = copy(dft.fields.excess.lambda_K)

        # SoftMC's one-body field (no two-body functionals)
        lambda_K = zeros(size(expected))
        S.get_scmf_fields(dft, lambda_K, ())

        @test lambda_K ≈ expected rtol = 1e-12 atol = 1e-12
    end
end
