include("eval_phase_equilibria.jl")
include("pack_work.jl")



@inline logistic(x) = 1.0 / (1.0 + exp(-x))

function apply_phase_equilibria_fixed_densities!(peq::PhaseEquilibria)
    for eq in peq.problem.equations
        if eq isa FixedDensityAlpha
            i = species_index(peq.alpha.molsys, eq.species)
            peq.alpha.bulk.rho.species[i] = eq.value[1]

        elseif eq isa FixedDensityBeta
            i = species_index(peq.beta.molsys, eq.species)
            peq.beta.bulk.rho.species[i] = eq.value[1]
        end
    end

    return nothing
end


function solve_phase_equilibria!(peq::PhaseEquilibria)
    max_iter = Int(get(peq.numerics, "max_iter", 50.0))
    tol      = 1.0e-8 #get(peq.numerics, "tol", 1e-8)
    dx_fd    = get(peq.numerics, "fd_step", 1e-6)

    pack_phase_equilibria_unknowns!(peq)

    x = peq.work.x
    R = peq.work.residual
    x_trial = similar(x)

    # indices for projecting trial states
    nα = length(peq.problem.alpha_explicit_species)
    nβ = length(peq.problem.beta_explicit_species)
    nshared = length(peq.problem.shared_unknowns)

    # shared variable indices in x
    shared_start = nα + nβ + 1
    shared_index = Dict{Symbol,Int}()
    for (j, s) in enumerate(peq.problem.shared_unknowns)
        shared_index[s] = shared_start + j - 1
    end

    for iter in 1:max_iter
        peq.work.iter = iter

        eval_phase_equilibria_residual!(peq)
        Rnorm = norm(R)

        println("iter = $iter, residual norm = $Rnorm")
        println(x)
        # println(R)
        if Rnorm < tol
            peq.work.converged = true
            return peq
        end

        J = finite_difference_jacobian(peq, x, dx_fd)

        # println(x)
        # println(J)
        # Levenberg / regularized Newton
        λreg = 1e-6
        accepted = false

        # choose a damping factor (can tune this)
        amix = 0.5
        mix_max = 0.5
        α = min(amix, amix/Rnorm)    # or 1.0 if you're confident

        Δx = J \ (-R)

        x_trial .= x .+ α .* Δx

        # -------------------------------------------------
        # Enforce minimal physical constraints
        # -------------------------------------------------
        # for k in 1:(nα + nβ)
        #     x_trial[k] = max(x_trial[k], 1e-20)
        # end

        # if haskey(shared_index, :w_lever)
        #     iw = shared_index[:w_lever]
        #     x_trial[iw] = clamp(x_trial[iw], 1e-8, 1.0 - 1e-8)
        # end

        # if haskey(shared_index, :PsiG)
        #     iψ = shared_index[:PsiG]
        #     x_trial[iψ] = clamp(x_trial[iψ], -100.0, 100.0)
        # end

        # apply update
        x .= x_trial
        peq.work.x .= x

        # evaluate new residual
        eval_phase_equilibria_residual!(peq)
        update_lever_rule_totals!(peq)
    end

    peq.work.converged = false
    return peq
end

function print_active_residual_labels(problem)
    k = 1
    for eq in problem.equations
        if eq isa FixedDensityAlpha || eq isa FixedDensityBeta
            continue
        end
        println("row $k => ", typeof(eq), "   ", eq)
        k += 1
    end
end

function finite_difference_jacobian(peq::PhaseEquilibria, x::AbstractVector, h::Float64)
    n = length(x)
    J = zeros(n, n)

    x_base = copy(x)
    peq.work.x .= x_base
    eval_phase_equilibria_residual!(peq)
    R_base = copy(peq.work.residual)

    # println("BASE x = ", x_base)
    # println("BASE alpha = ", peq.alpha.bulk.rho.species)
    # println("BASE beta  = ", peq.beta.bulk.rho.species)
    # println("BASE shared = ", peq.work.shared)
    # println("BASE R = ", R_base)

    for j in 1:n
        x_pert = copy(x_base)
        x_pert[j] += h

        peq.work.x .= x_pert
        eval_phase_equilibria_residual!(peq)
        R_pert = copy(peq.work.residual)

        # println("\nPERT col $j")
        # println("x_pert = ", x_pert)
        # println("alpha = ", peq.alpha.bulk.rho.species)
        # println("beta  = ", peq.beta.bulk.rho.species)
        # println("shared = ", peq.work.shared)
        # println("R_pert = ", R_pert)
        # println("dR = ", R_pert .- R_base)

        J[:, j] .= (R_pert .- R_base) ./ h
    end

    peq.work.x .= x_base
    eval_phase_equilibria_residual!(peq)

    return J
end