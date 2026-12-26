include("eval_phase_equilibria.jl")

function solve_phase_equilibria!(peq::PhaseEquilibria)
    max_iter = Int(get(peq.numerics, "max_iter", 50.0))
    tol      = get(peq.numerics, "tol", 1e-8)
    dx_fd    = get(peq.numerics, "fd_step", 1e-6)

    pack_phase_equilibria_unknowns!(peq)

    x = peq.work.x
    R = peq.work.residual
    x_trial = similar(x)

    for iter in 1:max_iter
        peq.work.iter = iter

        eval_phase_equilibria_residual!(peq)
        Rnorm = maximum(abs.(R))

        if Rnorm < tol
            peq.work.converged = true
            return peq
        end

        J = finite_difference_jacobian(peq, x, dx_fd)
        Δx = -J \ R

        accepted = false
        λ = 1.0

        for bt in 1:12
            x_trial .= x .+ λ .* Δx

            peq.work.x .= x_trial

            ok = true
            try
                eval_phase_equilibria_residual!(peq)
            catch
                ok = false
                println("trial failed")
            end

            if ok && maximum(abs.(peq.work.residual)) < Rnorm
                x .= x_trial
                accepted = true
                break
            end
# println("iter = $iter, bt = $bt, λ = $λ")
# println("trial x = ", x_trial)
            λ *= 0.5
        end

        if !accepted
            peq.work.converged = false
            error("Line search failed to find an acceptable Newton step at iteration $iter.")
        end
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

function print_unknown_labels(problem)
    k = 1
    for s in problem.alpha_explicit_species
        println("col $k => alpha rho($s)")
        k += 1
    end
    for s in problem.beta_explicit_species
        println("col $k => beta rho($s)")
        k += 1
    end
    for s in problem.shared_unknowns
        println("col $k => shared $s")
        k += 1
    end
end
function debug_fd_columns(peq, h)
    x0 = copy(peq.work.x)

    peq.work.x .= x0
    eval_phase_equilibria_residual!(peq)
    R0 = copy(peq.work.residual)

    println("\n=== finite-difference columns ===")
    print_unknown_labels(peq.problem)

    for j in eachindex(x0)
        x1 = copy(x0)
        hj = h * max(abs(x0[j]), 1.0)
        x1[j] += hj

        peq.work.x .= x1
        eval_phase_equilibria_residual!(peq)
        dR = (peq.work.residual .- R0) ./ hj

        println("\ncol $j")
        println("max |dR| = ", maximum(abs.(dR)))
        println("dR = ", dR)
    end

    peq.work.x .= x0
    eval_phase_equilibria_residual!(peq)
end
function finite_difference_jacobian(peq::PhaseEquilibria, x::AbstractVector, h::Float64)
    n = length(x)

    peq.work.x .= x
    eval_phase_equilibria_residual!(peq)
    R_base = copy(peq.work.residual)

    m = length(R_base)
    J = zeros(m, n)

    x_base = copy(x)

    for j in 1:n
        x_pert = copy(x_base)
        x_pert[j] += h

        peq.work.x .= x_pert
        eval_phase_equilibria_residual!(peq)
        R_pert = copy(peq.work.residual)

        J[:, j] .= (R_pert .- R_base) ./ h
    end

    peq.work.x .= x_base
    eval_phase_equilibria_residual!(peq)

    return J
end

# function finite_difference_jacobian(peq::PhaseEquilibria, x::AbstractVector, h::Float64)
#     n = length(x)
#     J = zeros(n, n)

#     x_base = copy(x)
#     peq.work.x .= x_base
#     eval_phase_equilibria_residual!(peq)
#     R_base = copy(peq.work.residual)

#     for j in 1:n
#         x_pert = copy(x_base)
#         x_pert[j] += h

#         peq.work.x .= x_pert
#         eval_phase_equilibria_residual!(peq)
#         R_pert = copy(peq.work.residual)

#         J[:, j] .= (R_pert .- R_base) ./ h
#     end

#     peq.work.x .= x_base
#     eval_phase_equilibria_residual!(peq)

#     return J
# end