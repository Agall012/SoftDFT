# Weak polyelectrolyte complex coacervation with SoftDFT (iLST + LRmsa).
#
# Recomputes the results of the earlier Fortran coacervation code:
#
#   strong   binodals of a strong polycation/polyanion pair (M = 25), with all
#            intrachain pairs (LRmsa) and with bonded neighbours only
#   twobody  two-body intrachain energy of an end segment against salt
#   titration titration of a single weak polyacid (M = 25, pKa 4.756, 1 mM salt)
#   weak     binodals of a strong polycation + weak polyacid coacervate at
#            fixed pH, with the persistence length and ionization of both phases
#
# Run from the repository root with an environment that has SoftDFT's
# dependencies (see .github/workflows/PhaseEquilibriaTests.yml):
#
#     julia --project=<env> validation/coacervation/run_coacervation.jl [out_dir] [parts...]
#
# `parts` is any of strong, twobody, titration, weak (default: all). The weak
# binodals take several minutes per pH; run the parts in separate processes to
# use more cores. Plot with validation/coacervation/plot_coacervation.py.

using LinearAlgebra, YAML, FFTW, LazyArrays, IterativeSolvers, UnPack, DelimitedFiles,
      Printf, IterTools, LoopVectorization

include(joinpath(@__DIR__, "..", "..", "SoftDFT", "src", "SoftDFT.jl"))
using .SoftDFT
const S = SoftDFT

const INPUTS = joinpath(@__DIR__, "..", "..", "SoftDFT", "test", "coacervation", "inputs")
input(name) = YAML.load_file(joinpath(INPUTS, name))

const NN_MODEL = ["ideal", "TPT1mfmt", "TPT1msa"]                 # bonded neighbours only
const WEAK_PH = [4.75, 5.2, 5.75, 8.0]                            # binodal ends at α ≈ 0.4, 0.6, 0.8, 1

out_dir = length(ARGS) >= 1 ? abspath(ARGS[1]) : joinpath(@__DIR__, "data")
parts = length(ARGS) >= 2 ? ARGS[2:end] : ["strong", "twobody", "titration", "weak"]
mkpath(out_dir)
logdir = mktempdir()          # solver logs
cd(logdir)

# ---------------------------------------------------------------------------
# Strong polycation / polyanion binodals; control: salt cation of the
# polymer-poor phase
# ---------------------------------------------------------------------------
function run_strong(model)
    d = input("coacervate_strong_LR.yaml")
    model == "NN" && (d["model"] = NN_MODEL)
    for e in d["species"]
        e["sequence"] == "c" && (e["density"] = 0.004)
    end
    peq = S.setup_phase_equilibria(d)
    S.find_coexistence!(peq; verbose = 0)
    res = S.trace_binodal!(peq; ds = 1e-3, ds_max = 2e-3,
                           filename = joinpath(out_dir, "strong_$(model).csv"), verbose = 0)
    @printf("strong %s: critical salt density %.5f\n", model, res.critical.control)
end

# ---------------------------------------------------------------------------
# Two-body energy of segment 1 with segments 2..M and with segment 2 only
# ---------------------------------------------------------------------------
function run_twobody()
    open(joinpath(out_dir, "twobody.csv"), "w") do io
        println(io, "ionic_strength_M,lp,seg1_all,seg1_neighbour")
        for lI in range(-4, 0; length = 33)
            I = 10^lI
            d = input("polycation_salt.yaml")
            for e in d["species"]
                e["sequence"] in ("c", "a") && (e["concentration"] = I)
            end
            sys = S.iLST(d); m = sys.molsys; b = sys.bulk
            σ = m.properties.monomers[:diameters]; Z = m.properties.monomers[:valences]
            ℓB = m.properties.system[:bjerrum_length]
            ρ = b.rho.beads
            Γ, η, _ = S.Gamma_msa(ρ, σ, Z, ℓB); κ = sqrt(4π * ℓB * sum(ρ .* Z .^ 2))
            k = m.configurations[1].state_family[1][1]
            X = (Z[k] - η * σ[k]^2) / (1 + Γ * σ[k])
            ℓ = b.fe_model[end].lp[1]
            nb = ℓB * X^2                                   # segment 2, at contact
            all = nb
            for j in 3:25
                r = max(1.0, sqrt(S.wlc_r2(ℓ, float(j - 1))))
                all += ℓB / r * X^2 * exp(-κ * (r - 1))
            end
            println(io, I, ",", ℓ, ",", all, ",", nb)
        end
    end
    println("twobody: done")
end

# ---------------------------------------------------------------------------
# Titration of a single weak polyacid
# ---------------------------------------------------------------------------
function run_titration(model)
    open(joinpath(out_dir, "titration_$(model).csv"), "w") do io
        println(io, "pH,alpha," * join(["alpha_seg$k" for k in 1:25], ",") * ",lp")
        for pH in 3.0:0.1:11.0
            d = input("polyacid_titration.yaml")
            for e in d["species"]
                e["sequence"] == "Y" && (e["pSpecies"] = pH)
            end
            model == "NN" && (d["model"] = NN_MODEL)
            sys = S.iLST(d)
            m = sys.molsys; b = sys.bulk
            seg = b.rho.segments[1]; ρ = b.rho.species[1]
            val = m.properties.monomers[:valences]
            sf = m.configurations[1].state_family[1]
            k = findfirst(i -> val[i] < 0, sf)
            αs = seg[k, :] ./ ρ
            lp = model == "LR" ? b.fe_model[end].lp[1] : NaN
            println(io, pH, ",", sum(αs) / 25, ",", join(αs, ","), ",", lp)
        end
    end
    println("titration $model: done")
end

# ---------------------------------------------------------------------------
# Strong polycation + weak polyacid at fixed pH. Control: salt cation of the
# polymer-rich phase, raised up to its largest value on the binodal (the end of
# the original scan). Afterwards each phase is re-solved to record its
# persistence lengths and degree of ionization.
# ---------------------------------------------------------------------------
function run_weak(pH)
    d = input("coacervate_weak_LR.yaml")
    for e in d["species"]
        s = e["sequence"]
        length(s) == 25 && (e["density"] = 0.001)      # equal midpoint segment densities 0.025
        s == "c" && (e["density"] = 0.005)
        s == "Y" && (e["pSpecies"] = pH)
    end
    peq = S.setup_phase_equilibria(d)
    S.find_coexistence!(peq; verbose = 0)
    # near the largest dense-phase salt a step that overshoots it cannot
    # converge: keep failed Newton solves short and stop at a small step
    peq.numerics["max_iter"] = 60.0
    res = S.trace_binodal!(peq; ds = 1e-3, ds_max = 4e-3, ds_min = 1e-5, mode = :control,
                           filename = nothing, verbose = 0)

    open(joinpath(out_dir, "weak_pH$(pH).csv"), "w") do io
        println(io, "control_reduced,salt_dense_M,PsiG,separation," *
                    "dense_polycation_seg,dense_polyacid_seg,dense_cation,dense_anion," *
                    "dilute_polycation_seg,dilute_polyacid_seg,dilute_cation,dilute_anion," *
                    "dense_ionization,dilute_ionization,dense_lp_polycation,dense_lp_polyacid," *
                    "dilute_lp_polycation,dilute_lp_polyacid")
        conv = S.concentration_to_density(1.0, peq.alpha.molsys.constants)
        for p in res.points
            S.apply_galvani!(peq, p.PsiG)
            vals = Dict{Symbol, Any}()
            for (k, ph, ρ) in ((:a, peq.alpha, p.alpha_species), (:b, peq.beta, p.beta_species))
                ph.bulk.rho.species .= ρ
                S.solve_phase_bulk!(ph)
                lr = ph.bulk.fe_model[end]
                val = ph.molsys.properties.monomers[:valences]
                seg = ph.bulk.rho.segments[2]
                kk = findfirst(i -> val[i] < 0, ph.molsys.configurations[2].state_family[1])
                vals[k] = (ion = sum(seg[kk, :]) / sum(seg), lp = lr.lp[1:2], ρ = ρ)
            end
            a, b = vals[:a], vals[:b]
            println(io, join(Any[p.control, p.control / conv, p.PsiG, abs(p.separation),
                                 25a.ρ[1], 25a.ρ[2], a.ρ[3], a.ρ[4], 25b.ρ[1], 25b.ρ[2], b.ρ[3], b.ρ[4],
                                 a.ion, b.ion, a.lp..., b.lp...], ","))
        end
    end
    cmax = maximum(p.control for p in res.points)
    @printf("weak pH %.2f: largest dense-phase salt %.4f M\n", pH, cmax / S.concentration_to_density(1.0, peq.alpha.molsys.constants))
end

"strong"    in parts && (run_strong("LR"); run_strong("NN"))
"twobody"   in parts && run_twobody()
"titration" in parts && (run_titration("LR"); run_titration("NN"))
for p in parts
    if startswith(p, "weak")
        pHs = p == "weak" ? WEAK_PH : [parse(Float64, split(p, "=")[2])]
        foreach(run_weak, pHs)
    end
end
