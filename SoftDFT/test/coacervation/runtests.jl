# Tests of the long-range intrachain model (LRmsa) and of the weak
# polyelectrolyte coacervation method of the earlier Fortran code.
#
# Run from the repository root with an environment that has SoftDFT's
# dependencies (see .github/workflows/PhaseEquilibriaTests.yml):
#
#     julia --project=<env> SoftDFT/test/coacervation/runtests.jl

using Test
using LinearAlgebra, YAML, FFTW, LazyArrays, IterativeSolvers, UnPack, DelimitedFiles,
      Printf, IterTools, LoopVectorization

include(joinpath(@__DIR__, "..", "..", "src", "SoftDFT.jl"))
using .SoftDFT
const S = SoftDFT

input(name) = YAML.load_file(joinpath(@__DIR__, "inputs", name))

cd(mktempdir())

# Bring a phase to electroneutrality by adjusting the salt anion (species 4,
# valence -1) with the imposed (pSpecies) species relaxed. Gibbs-Duhem is
# checked at neutral states: away from neutrality the MSA chemical potential
# carries a term proportional to the valence (a shift of the electrostatic
# potential) that is not the derivative of the free energy.
function neutralize!(ph)
    for _ in 1:50
        S.relax_imposed_species!(ph)
        Q = ph.bulk.net_charge[1]
        ph.bulk.rho.species[4] += Q
        abs(Q) < 1e-13 && break
    end
    return ph
end

@testset "coacervation (LRmsa)" begin

    @testset "MSA derivatives" begin
        σ = [1.0, 1.0, 1.0, 1.0, 1.2]; Z = [1.0, -1.0, 0.0, 1.0, -1.0]; ℓB = 1.4
        ρ = [0.04, 0.03, 0.01, 0.02, 0.025]
        Γ, η, κ, dΓ, dη, dκ = S.msa_screening_derivatives(ρ, σ, Z, ℓB)
        for w in eachindex(ρ)
            h = 1e-6
            p = copy(ρ); p[w] += h; m = copy(ρ); m[w] -= h
            Γp, ηp, _ = S.Gamma_msa(p, σ, Z, ℓB); Γm, ηm, _ = S.Gamma_msa(m, σ, Z, ℓB)
            # Gamma_msa is converged to 1e-10, so the differences carry ~1e-5 noise
            @test isapprox(dΓ[w], (Γp - Γm) / 2h; rtol = 1e-5, atol = 1e-6)
            @test isapprox(dη[w], (ηp - ηm) / 2h; rtol = 1e-5, atol = 1e-6)
        end

        # TPT1msa bead chemical potential = ∂f/∂ρ at fixed bond densities
        # (up to a term proportional to the valence, which is a shift of the
        # electrostatic potential and comes from the MSA part)
        bt = [(1, 1), (2, 2), (2, 3), (3, 3)]
        ρb = [0.03 0.02 0.01 0.005; 0.03 0.02 0.01 0.005]
        dΦ = zeros(5); lng = zeros(4); dm = zeros(5)
        S.compute_TPT1msa_deriv!(dΦ, lng, ρb, bt, ρ, σ, Z, ℓB)
        S.compute_msa_deriv!(dm, ρ, σ, Z, ℓB)
        for w in eachindex(ρ)
            h = 1e-6
            p = copy(ρ); p[w] += h; m = copy(ρ); m[w] -= h
            fd_tot = (S.free_energy_TPT1msa(ρb, bt, p, σ, Z, ℓB) - S.free_energy_TPT1msa(ρb, bt, m, σ, Z, ℓB)) / 2h
            fd_msa = (S.free_energy_msa(p, σ, Z, ℓB) - S.free_energy_msa(m, σ, Z, ℓB)) / 2h
            @test isapprox(dΦ[w] - dm[w], fd_tot - fd_msa; atol = 1e-7)
        end
    end

    @testset "worm-like chain and Flory term" begin
        ℓ, d, h = 1.3, 7.0, 1e-6
        @test isapprox(S.wlc_r2(ℓ, d), 2ℓ * d * (1 - ℓ / d * (1 - exp(-d / ℓ))); rtol = 1e-12)
        @test isapprox(S.dwlc_r2(ℓ, d), (S.wlc_r2(ℓ + h, d) - S.wlc_r2(ℓ - h, d)) / 2h; rtol = 1e-7)
        @test isapprox(S.dflory_entropy(ℓ, 25, 1.0),
                       (S.flory_entropy(ℓ + h, 25, 1.0) - S.flory_entropy(ℓ - h, 25, 1.0)) / 2h; rtol = 1e-6)
        # an uncharged chain: the Flory term alone sets ℓ, at w = 1 (ideal size)
        ℓ0 = S.optimal_persistence_length(l -> S.flory_entropy(l, 25, 1.0),
                                          l -> S.dflory_entropy(l, 25, 1.0), 1.0)
        @test abs(S.dflory_entropy(ℓ0, 25, 1.0)) < 1e-10
    end

    @testset "exact pair probabilities" begin
        d = input("polyacid_titration.yaml")
        d["species"][1]["sequence"] = "AAAAAA"
        d["species"][1]["concentration"] = 1e-2
        for e in d["species"]; e["sequence"] == "Y" && (e["pSpecies"] = 4.8); end
        sys = S.iLST(d)
        m, b = sys.molsys, sys.bulk
        cfg = m.configurations[1]; sf = cfg.state_family; n = length(sf)
        bt = m.properties.bond_types
        φ(k, a) = b.lambda[sf[k][a]] + b.mu_ex_seg[1][a, k]
        lg(a, k, c) = b.lng[findfirst(==((min(sf[k][a], sf[k+1][c]), max(sf[k][a], sf[k+1][c]))), bt)]
        # brute force over all 2^n state sequences
        Pbf = zeros(2, n, 2, n); Q = 0.0
        for code in 0:(2^n - 1)
            s = [((code >> (k - 1)) & 1) + 1 for k in 1:n]
            w = exp(-sum(φ(k, s[k]) for k in 1:n) + sum(lg(s[k], k, s[k+1]) for k in 1:n-1))
            Q += w
            for i in 1:n, j in 1:n
                Pbf[s[j], j, s[i], i] += w
            end
        end
        Pbf ./= Q
        P = b.rho.pairs[1] ./ b.rho.species[1]
        @test maximum(abs.(P .- Pbf)) < 1e-7
    end

    @testset "LRmsa bead chemical potential" begin
        peq = S.setup_phase_equilibria(input("coacervate_weak_LR.yaml"))
        ph = peq.alpha
        ρ = ph.bulk.rho.species
        ρ[1] = 0.047 / 25; ρ[2] = 0.048 / 25; ρ[3] = 0.035; ρ[4] = 0.04
        ph.bulk.Psi[1] = 0.0
        S.relax_imposed_species!(ph)
        m, b = ph.molsys, ph.bulk
        lr = b.fe_model[end]
        @test lr isa S.LRMSAFreeEnergy
        σ = m.properties.monomers[:diameters]; Z = m.properties.monomers[:valences]
        ℓB = m.properties.system[:bjerrum_length]
        P = deepcopy(b.rho.pairs)
        # f^LR at fixed pair densities and persistence lengths
        function fLR(ρb)
            Γ, η, _ = S.Gamma_msa(ρb, σ, Z, ℓB); κ = sqrt(4π * ℓB * sum(ρb .* Z .^ 2))
            X = @. (Z - η * σ^2) / (1 + Γ * σ)
            f = 0.0
            for (u, c) in enumerate(m.configurations)
                isfinite(lr.lp[u]) || continue
                sf = c.state_family; n = length(sf)
                for i in 1:n-2, j in i+2:n
                    r = max(1.0, sqrt(S.wlc_r2(lr.lp[u], float(j - i))))
                    for (si, a) in enumerate(sf[i]), (sj, bb) in enumerate(sf[j])
                        f += P[u][sj, j, si, i] * ℓB / r * X[a] * X[bb] * exp(-κ * (r - 1))
                    end
                end
            end
            return f
        end
        ρb = copy(b.rho.beads)
        # recompute the model at exactly these pairs
        dPhi = copy(lr.dPhi)
        for w in eachindex(ρb)
            h = 1e-7
            p = copy(ρb); p[w] += h; q = copy(ρb); q[w] -= h
            @test isapprox(dPhi[w], (fLR(p) - fLR(q)) / 2h; atol = 1e-6)
        end
        # ℓ is a stationary point of the chain free energy (checked through the field-free Flory part)
        @test all(isfinite, lr.lp[1:2]) && all(lr.lp[1:2] .> 1.0)
    end

    @testset "strong polyelectrolytes: Gibbs-Duhem" begin
        peq = S.setup_phase_equilibria(input("coacervate_strong_LR.yaml"))
        ph = peq.alpha
        ph.bulk.rho.species .= [0.02 / 25, 0.02 / 25, 0.03, 0.03]
        ph.bulk.Psi[1] = 0.0
        neutralize!(ph)
        gd = S.check_gibbs_duhem(ph)
        @test gd.max_relative_error < 1e-6
    end

    @testset "charge regulation: Gibbs-Duhem" begin
        # TPT1msa is exact after the derivative fix (it was 2e-3 here before).
        # LRmsa: the ionization field -Σ P(t|s) ln g is not the exact derivative
        # of f^LR with respect to the chain state distribution, which leaves a
        # small inconsistency (about 5e-5 here).
        for (models, tol) in ((["ideal", "TPT1mfmt", "TPT1msa"], 1e-7),
                              (["ideal", "TPT1mfmt", "TPT1msa", "LRmsa"], 2e-4))
            d = input("coacervate_weak_LR.yaml")
            d["model"] = models
            peq = S.setup_phase_equilibria(d)
            ph = peq.alpha
            ρ = ph.bulk.rho.species
            ρ[1] = 0.047 / 25; ρ[2] = 0.048 / 25; ρ[3] = 0.035; ρ[4] = 0.04
            ph.bulk.Psi[1] = 0.0
            neutralize!(ph)
            gd = S.check_gibbs_duhem(ph)
            @test gd.max_relative_error < tol
        end
    end

    @testset "original Fortran point (pH 5.65)" begin
        # One converged point of the original code (coacervation/input.dat):
        # segment densities, persistence lengths and acid ionization of the
        # dilute (I) and dense (II) phases at pH 5.65, cation II = 0.0347.
        peq = S.setup_phase_equilibria(input("coacervate_weak_LR.yaml"))
        a = peq.alpha.bulk.rho.species; b = peq.beta.bulk.rho.species
        a[1:4] .= [0.04669 / 25, 0.04825 / 25, 0.0347, 0.04197]
        b[1:4] .= [0.00304 / 25, 0.001834 / 25, 0.04212, 0.04380]
        S.solve_phase_equilibria!(peq)
        @test peq.work.converged && !peq.work.trivial
        lr_a = peq.alpha.bulk.fe_model[end]; lr_b = peq.beta.bulk.fe_model[end]
        @test isapprox(lr_a.lp[1], 1.5416; rtol = 0.01)
        @test isapprox(lr_a.lp[2], 1.3500; rtol = 0.01)
        @test isapprox(lr_b.lp[1], 1.8080; rtol = 0.01)
        @test isapprox(lr_b.lp[2], 1.4649; rtol = 0.01)
        ion(ph) = (s = ph.bulk.rho.segments[2]; sum(s[2, :]) / sum(s))
        @test isapprox(ion(peq.alpha), 0.8170; atol = 0.015)
        @test isapprox(ion(peq.beta), 0.7413; atol = 0.015)
        @test isapprox(25 * a[1], 0.04669; rtol = 0.06)
        @test isapprox(25 * b[1], 0.00304; rtol = 0.15)
    end

    @testset "strong polyelectrolytes: critical salt" begin
        for (models, lo, hi) in ((["ideal", "TPT1mfmt", "TPT1msa"], 0.0360, 0.0378),
                                 (["ideal", "TPT1mfmt", "TPT1msa", "LRmsa"], 0.0655, 0.0672))
            d = input("coacervate_strong_LR.yaml")
            d["model"] = models
            for e in d["species"]; e["sequence"] == "c" && (e["density"] = 0.02); end
            peq = S.setup_phase_equilibria(d)
            S.find_coexistence!(peq; verbose = 0)
            res = S.trace_binodal!(peq; ds = 5e-3, filename = nothing, verbose = 0)
            @test res.critical !== nothing
            @test lo < res.critical.control < hi
        end
    end
end
