# Tests of the phase-equilibrium solver, binodal tracer and stability tools.
#
# Run from the repository root with an environment that has SoftDFT's
# dependencies (see .github/workflows/PhaseEquilibriaTests.yml):
#
#     julia --project=<env> SoftDFT/test/phase_equilibria/runtests.jl
#
# SoftDFT is loaded with `include` because the package does not precompile yet
# (some methods are defined twice).

using Test
using LinearAlgebra, YAML, FFTW, LazyArrays, IterativeSolvers, UnPack, DelimitedFiles,
      Printf, IterTools, LoopVectorization

include(joinpath(@__DIR__, "..", "..", "src", "SoftDFT.jl"))
using .SoftDFT
const S = SoftDFT

input(name) = YAML.load_file(joinpath(@__DIR__, "inputs", name))

# solver logs go to a scratch folder
cd(mktempdir())

@testset "phase equilibria" begin

    @testset "coacervate with charge regulation" begin
        peq = S.setup_phase_equilibria(input("coacervate_pH.yaml"))

        # Direct Newton from the phase_bias guess (the old damped solver needed 139 iterations)
        S.solve_phase_equilibria!(peq)
        @test peq.work.converged
        @test !peq.work.trivial
        @test peq.work.iter <= 15
        @test maximum(abs, S.scaled_residual(peq)) < 1e-5
        @test S.phase_separation(peq) > 5

        # Both coexisting phases are locally stable
        st = S.check_coexistence_stability(peq)
        @test st.alpha.lambda_min > 0
        @test st.beta.lambda_min > 0

        # The trace goes through the turning point of the supernatant salt and
        # reaches the critical point (the old tracer stopped at separation 0.35)
        res = S.trace_binodal!(peq; filename = nothing, verbose = 0)
        seps = [abs(p.separation) for p in res.points]
        @test minimum(seps) <= 0.0100001
        controls = [p.control for p in res.points]
        @test maximum(controls) > controls[end]          # turning point passed
        cp = res.critical
        @test cp !== nothing
        @test 0.029 < cp.control < 0.032
        @test cp.residual < 1e-6
        # at the critical point the supernatant salt equals the mean salt density
        @test isapprox(cp.control, cp.species[3]; rtol = 1e-3)

        # The critical estimate lies on the spinodal; a tie-line midpoint is unstable
        ph = peq.beta
        ph.bulk.Psi[1] = 0.0
        ph.bulk.rho.species .= cp.species
        @test abs(S.stability_analysis(ph).lambda_min) < 1e-2
        ph.bulk.rho.species .= 0.5 .* (res.points[1].alpha_species .+ res.points[1].beta_species)
        @test S.stability_analysis(ph).lambda_min < 0
    end

    @testset "salt-free polyampholyte (TPT1msa)" begin
        peq = S.setup_phase_equilibria(input("polyampholyte_tpt1msa.yaml"))
        S.find_coexistence!(peq; verbose = 0)
        @test peq.work.converged
        @test !peq.work.trivial
        @test S.phase_separation(peq) > 10

        # pressure and chemical potentials come from one free energy
        @test S.check_gibbs_duhem(peq.alpha).max_relative_error < 1e-5

        res = S.trace_binodal!(peq; filename = nothing, verbose = 0)
        cp = res.critical
        @test cp !== nothing
        @test 0.020 < cp.control < 0.023
        ph = peq.beta
        ph.bulk.Psi[1] = 0.0
        ph.bulk.rho.species .= cp.species
        @test abs(S.stability_analysis(ph).lambda_min) < 1e-2
    end

    @testset "no coexistence beyond the critical salt" begin
        d = input("polyampholyte_tpt1msa.yaml")
        for e in d["species"]
            if e["sequence"] == "c"
                delete!(e, "concentration")
                e["density"] = 0.05        # above the critical salt density (about 0.022)
            end
        end
        peq = S.setup_phase_equilibria(d)
        S.solve_phase_equilibria!(peq; throw_on_failure = false)
        # Newton may only find the trivial solution; it must be flagged as such
        @test !(peq.work.converged && !peq.work.trivial)
        @test_throws ErrorException S.find_coexistence!(peq; verbose = 0)
    end

    @testset "Gibbs-Duhem check flags an inconsistent model" begin
        # new_phase.yaml uses bimsa, whose pressure does not satisfy Gibbs-Duhem;
        # this is why that input cannot give a coexistence (the old code reported
        # the trivial solution as converged).
        peq = S.setup_phase_equilibria(input("polyampholyte_bimsa.yaml"))
        gd = S.check_gibbs_duhem(peq.alpha)
        @test gd.max_relative_error > 0.1
        @test_broken gd.max_relative_error < 1e-5
    end

    @testset "pH sweep" begin
        pts = S.trace_pSpecies!(input("coacervate_pH.yaml"), "Y", [5.5, 5.25, 5.0];
                                filename = nothing, verbose = 0)
        @test length(pts) == 3
        @test all(p -> p.separation > 1, pts)
        # the acid bead (first bead type, neutral A) grows in the dense phase as pH falls
        @test pts[1].alpha_beads[1] < pts[2].alpha_beads[1] < pts[3].alpha_beads[1]
    end

    @testset "solver internals" begin
        peq = S.setup_phase_equilibria(input("coacervate_pH.yaml"))
        S.pack_phase_equilibria_unknowns!(peq)
        snap = S.snapshot_phase_equilibria(peq)
        S.eval_phase_equilibria_residual!(peq)
        F1 = S.scaled_residual(peq)
        # the residual is a function of x only: a perturbed evaluation followed by
        # a restore gives the same value (warm-start state is restored too)
        peq.work.x .+= 0.3
        S.try_eval!(peq)
        S.restore_phase_equilibria!(peq, snap)
        S.eval_phase_equilibria_residual!(peq)
        @test maximum(abs, S.scaled_residual(peq) .- F1) < 1e-8

        # an unconverged solve throws instead of returning a stale state
        @test_throws S.PhaseEquilibriaConvergenceError S.solve_phase_equilibria!(peq; max_iter = 1, homotopy = false)
    end
end
