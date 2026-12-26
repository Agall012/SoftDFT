include("eval_phase_equilibria.jl")
include("pack_work.jl")

# ============================================================
# Phase-equilibrium Newton solver
# ============================================================
#
# Unknowns: ln ρ of the explicit species in each phase, then the shared unknowns
# (Galvani potential PsiG, ln ρ_mid, lever fraction w, ...).
#
# Each iteration:
#   1. scale every residual to O(1) (chemical potentials in kT, pressure by the
#      mean number density, charge by the total ionic density, ...);
#   2. build a finite-difference Jacobian, restoring the bulk warm start before
#      every column so that all columns are differentiated about the same state;
#   3. take a Newton step, or a Levenberg-Marquardt step when the Jacobian is
#      singular or the Newton step cannot be accepted;
#   4. cap the step (at most `max_step` in any log density, `max_step_psi` in PsiG);
#   5. backtrack until the merit function ½|F|² decreases (Armijo condition);
#      trial points whose bulk state cannot be solved are rejected, not fatal.
#
# If Newton stalls, a residual homotopy F(x) = (1 - t) F(x₀), t: 0 → 1, is
# followed from the initial guess (see `solve_phase_equilibria!`).
#
# A solve that does not reach `tol` throws `PhaseEquilibriaConvergenceError`
# (unless `throw_on_failure = false`), so callers never mistake an unconverged
# state for a coexistence point. A converged solution with ρᵅ = ρᵝ is flagged in
# `peq.work.trivial`.

"""
    PhaseEquilibriaConvergenceError(msg, iter, residual_norm)

Thrown by `solve_phase_equilibria!` when the coexistence equations are not solved.
"""
struct PhaseEquilibriaConvergenceError <: Exception
    msg           :: String
    iter          :: Int
    residual_norm :: Float64
end

Base.showerror(io::IO, e::PhaseEquilibriaConvergenceError) =
    print(io, "PhaseEquilibriaConvergenceError: ", e.msg,
          " (iteration ", e.iter, ", scaled residual ", e.residual_norm, ")")

# ------------------------------------------------------------
# State snapshots (used by the line search, the Jacobian and continuation)
# ------------------------------------------------------------

function snapshot_phase(phase)
    b = phase.bulk
    return (
        species = copy(b.rho.species),
        mu_ex   = copy(b.mu_ex),
        lng     = copy(b.lng),
        lambda  = copy(b.lambda),   # the bead densities are built from the stored λ
        Xi      = copy(b.Xi),
        Psi     = copy(b.Psi),
        mu_ex_seg = deepcopy(b.mu_ex_seg),   # segment fields (LRmsa, bimsa)
    )
end

function restore_phase!(phase, s)
    b = phase.bulk
    b.rho.species .= s.species
    b.mu_ex .= s.mu_ex
    b.lng   .= s.lng
    b.lambda .= s.lambda
    b.Xi    .= s.Xi
    b.Psi   .= s.Psi
    for u in eachindex(b.mu_ex_seg)
        b.mu_ex_seg[u] .= s.mu_ex_seg[u]
    end
    return nothing
end

"""
    snapshot_phase_equilibria(peq)

Copy of everything needed to return `peq` to its current state: the unknown vector,
the shared unknowns and the bulk warm-start fields of both phases.
"""
function snapshot_phase_equilibria(peq::PhaseEquilibria)
    return (
        x      = copy(peq.work.x),
        shared = Dict(k => copy(v) for (k, v) in peq.work.shared),
        alpha  = snapshot_phase(peq.alpha),
        beta   = snapshot_phase(peq.beta),
    )
end

function restore_phase_equilibria!(peq::PhaseEquilibria, snap)
    peq.work.x .= snap.x
    for (k, v) in snap.shared
        peq.work.shared[k] .= v
    end
    restore_phase!(peq.alpha, snap.alpha)
    restore_phase!(peq.beta,  snap.beta)
    unpack_phase_equilibria_unknowns!(peq)
    return nothing
end

restore_warm_start!(peq::PhaseEquilibria, snap) = begin
    restore_phase!(peq.alpha, snap.alpha)
    restore_phase!(peq.beta,  snap.beta)
end

# ------------------------------------------------------------
# Options
# ------------------------------------------------------------

function peq_option(peq::PhaseEquilibria, key::String, default)
    v = get(peq.numerics, key, default)
    return default isa Integer ? Int(v) : Float64(v)
end

"""
    try_eval!(peq) -> Bool

Evaluate the residual at `peq.work.x`; return `false` instead of throwing when the
trial point cannot be evaluated (unsolvable bulk state, non-finite values).
"""
function try_eval!(peq::PhaseEquilibria; verbose::Int = 0)
    try
        eval_phase_equilibria_residual!(peq)
        return true
    catch err
        err isa InterruptException && rethrow()
        verbose >= 3 && (print("    evaluation error: "); showerror(stdout, err); println())
        return false
    end
end

# ------------------------------------------------------------
# Jacobian
# ------------------------------------------------------------

"""
    finite_difference_jacobian(peq, x, h) -> J

Forward-difference Jacobian of the scaled residual with respect to `x`. The
residual scales are frozen at the base point and the bulk warm start is reset
before every column. Leaves `peq` evaluated at `x`.
"""
function finite_difference_jacobian(peq::PhaseEquilibria, x::AbstractVector, h::Float64)
    n = length(x)

    peq.work.x .= x
    eval_phase_equilibria_residual!(peq)
    scales = copy(peq.work.scales)
    F_base = peq.work.residual ./ scales
    base   = snapshot_phase_equilibria(peq)

    m = length(F_base)
    J = zeros(m, n)
    x_pert = similar(x)

    for j in 1:n
        hj = h * max(1.0, abs(x[j]))
        x_pert .= x
        x_pert[j] += hj

        restore_warm_start!(peq, base)
        peq.work.x .= x_pert
        if !try_eval!(peq)
            # one-sided difference failed: try the other side
            x_pert[j] = x[j] - hj
            restore_warm_start!(peq, base)
            peq.work.x .= x_pert
            eval_phase_equilibria_residual!(peq)
            hj = -hj
        end

        @views J[:, j] .= (peq.work.residual ./ scales .- F_base) ./ hj
    end

    restore_phase_equilibria!(peq, base)
    eval_phase_equilibria_residual!(peq)

    return J
end

# ------------------------------------------------------------
# Step computation helpers
# ------------------------------------------------------------

"""
    step_limits(peq) -> Vector{Float64}

Largest allowed change of each unknown in one Newton step.
"""
function step_limits(peq::PhaseEquilibria)
    max_step     = peq_option(peq, "max_step", 10.0)
    max_step_psi = peq_option(peq, "max_step_psi", 2.0)

    nα = length(peq.problem.alpha_explicit_species)
    nβ = length(peq.problem.beta_explicit_species)
    lim = fill(max_step, nα + nβ + length(peq.problem.shared_unknowns))
    for (j, s) in enumerate(peq.problem.shared_unknowns)
        k = nα + nβ + j
        if s == :PsiG
            lim[k] = max_step_psi
        elseif s == :w_lever
            lim[k] = 0.25
        end
    end
    return lim
end

function limit_step!(δ::AbstractVector, lim::AbstractVector)
    r = 1.0
    for k in eachindex(δ)
        a = abs(δ[k])
        a > lim[k] && (r = min(r, lim[k] / a))
    end
    r < 1.0 && (δ .*= r)
    return δ
end

function newton_direction(J::AbstractMatrix, F::AbstractVector)
    any(!isfinite, J) && return nothing
    local δ
    try
        fac = qr(J, ColumnNorm())
        rdiag = abs.(diag(fac.R))
        (isempty(rdiag) || minimum(rdiag) <= 1e-13 * maximum(rdiag)) && return nothing
        δ = -(fac \ F)
    catch
        return nothing
    end
    return all(isfinite, δ) ? δ : nothing
end

function lm_direction(J::AbstractMatrix, F::AbstractVector, μ::Float64)
    A = J' * J
    d = diag(A)
    dmax = maximum(d)
    D = Diagonal(max.(d, 1e-12 * max(dmax, 1e-300)))
    δ = -((A + μ * D) \ (J' * F))
    return all(isfinite, δ) ? δ : nothing
end

# ------------------------------------------------------------
# Newton corrector (shared by the direct solve and the homotopy)
# ------------------------------------------------------------

"""
    newton_corrector!(peq, offset; max_iter, tol, fd_step, lim, verbose) -> (ok, iters, Fmax, reason)

Newton / Levenberg-Marquardt iterations with an Armijo line search on
G(x) = F(x) - offset, where F is the scaled residual. `offset = 0` is the plain
coexistence problem; a nonzero offset is used by the residual homotopy.
On return `peq` holds the last accepted iterate.
"""
function newton_corrector!(
    peq::PhaseEquilibria,
    offset::Vector{Float64};
    max_iter::Int,
    tol::Float64,
    fd_step::Float64,
    lim::Vector{Float64},
    verbose::Int = 0,
)
    work = peq.work
    # `x` must be a separate copy: `work.x` is overwritten by every trial point.
    # (The previous line-search solver aliased the two, so each backtracking
    # trial was taken from the previous trial instead of from the iterate.)
    x = copy(work.x)
    x_trial = similar(x)

    if !try_eval!(peq; verbose = verbose)
        return (false, 0, Inf, "the starting point cannot be evaluated")
    end
    G = scaled_residual(peq) .- offset
    φ = 0.5 * dot(G, G)
    Gmax = maximum(abs, G)

    iters = 0
    while Gmax >= tol
        iters >= max_iter && return (false, iters, Gmax, "not converged after $max_iter iterations")
        iters += 1

        J = finite_difference_jacobian(peq, x, fd_step)
        start = snapshot_phase_equilibria(peq)
        # Freeze the residual scales for this iteration: the merit function of
        # the line search must be the function that J differentiates.
        s_iter = copy(work.scales)
        G = work.residual ./ s_iter .- offset
        φ = 0.5 * dot(G, G)

        accepted = false
        μ = 0.0
        for attempt in 1:6
            δ = attempt == 1 ? newton_direction(J, G) : nothing
            if δ === nothing
                μ = μ == 0.0 ? 1e-4 : 10.0 * μ
                δ = lm_direction(J, G, μ)
                δ === nothing && continue
            end
            limit_step!(δ, lim)

            λ = 1.0
            for bt in 1:20
                restore_warm_start!(peq, start)
                @. x_trial = x + λ * δ
                work.x .= x_trial
                if try_eval!(peq; verbose = verbose)
                    Gt = work.residual ./ s_iter .- offset
                    φt = 0.5 * dot(Gt, Gt)
                    verbose >= 3 && @printf("    attempt %d  λ = %.3e  ½|G|² = %.4e -> %.4e\n", attempt, λ, φ, φt)
                    if φt <= (1.0 - 2e-4 * λ) * φ
                        x .= x_trial
                        # convergence is judged with the scales of the new point
                        G = scaled_residual(peq) .- offset
                        φ = 0.5 * dot(G, G)
                        Gmax = maximum(abs, G)
                        accepted = true
                        break
                    end
                else
                    verbose >= 3 && @printf("    attempt %d  λ = %.3e  evaluation failed\n", attempt, λ)
                end
                λ *= 0.5
                λ < 1e-6 && break
            end
            accepted && break
            μ = max(μ, 1e-4)
        end

        if !accepted
            restore_phase_equilibria!(peq, start)
            try_eval!(peq)
            return (false, iters, Gmax, "no step reduced the residual")
        end
        # peq was last evaluated at the accepted trial point
        work.x .= x

        verbose >= 2 && @printf("  peq iter %3d  |G|max = %.3e  ½|G|² = %.3e\n", iters, Gmax, φ)
    end

    return (true, iters, Gmax, "")
end

# ------------------------------------------------------------
# Main solver
# ------------------------------------------------------------

"""
    solve_phase_equilibria!(peq; kwargs...) -> peq

Solve the two-phase coexistence equations of `peq` from its current state.

Newton (with line search and Levenberg-Marquardt fallback) is tried first. If it
stalls, which happens when the initial guess is far from the solution (for
example a trace density of 10⁻²⁰ in one phase), the solver switches to a
residual homotopy: it solves F(x) = (1 - t) F(x₀) while t goes from 0 to 1 in
adaptive steps, each step corrected by Newton from the previous one. This
follows the Newton flow from x₀ to the root without depending on the merit
function decreasing monotonically.

Keywords (defaults come from the `phase_equilibria: numerics:` block of the input):
- `max_iter = 100`: Newton iterations of the direct solve (and of the final corrector)
- `tol = 1e-8`: convergence on the max-norm of the scaled residual
- `fd_step = 1e-6`: relative finite-difference step
- `homotopy = true`: allow the residual homotopy fallback
- `throw_on_failure = true`: throw `PhaseEquilibriaConvergenceError` when not converged
- `trivial_tol = 1e-4`: a converged solution with `phase_separation(peq) < trivial_tol`
  is flagged as trivial (`peq.work.trivial = true`)
- `verbose = 0`: 1 prints a one-line summary, 2 every iteration, 3 every line-search trial

The YAML keys `max_step` (default 10, largest change of a log density per step)
and `max_step_psi` (default 2, largest change of PsiG per step) set the step caps.
"""
function solve_phase_equilibria!(
    peq::PhaseEquilibria;
    max_iter::Int        = peq_option(peq, "max_iter", 100),
    tol::Float64         = peq_option(peq, "tol", 1e-8),
    fd_step::Float64     = peq_option(peq, "fd_step", 1e-6),
    homotopy::Bool       = peq_option(peq, "homotopy", 1.0) > 0,
    throw_on_failure::Bool = true,
    trivial_tol::Float64 = peq_option(peq, "trivial_tol", 1e-4),
    verbose::Int         = peq_option(peq, "verbose", 0),
)
    pack_phase_equilibria_unknowns!(peq)
    work = peq.work
    lim = step_limits(peq)

    work.converged = false
    work.trivial   = false
    work.iter      = 0
    m = n_residuals(peq.problem)
    zero_offset = zeros(m)

    initial = snapshot_phase_equilibria(peq)

    # direct Newton, at most 25 iterations when the homotopy can take over
    direct_iter = homotopy ? min(max_iter, 25) : max_iter
    ok, iters, Fmax, reason = newton_corrector!(peq, zero_offset;
        max_iter = direct_iter, tol = tol, fd_step = fd_step, lim = lim, verbose = verbose)
    total = iters

    if !ok && homotopy && isfinite(Fmax)
        verbose >= 1 && println("phase equilibria: direct Newton stalled ($reason); switching to the residual homotopy")
        # The homotopy starts again from the initial guess: the stall point is
        # usually a local minimum of |F| near a singular Jacobian.
        restore_phase_equilibria!(peq, initial)
        try_eval!(peq)
        F0 = scaled_residual(peq)
        t = 0.0
        dt = 0.1
        while t < 1.0
            t_trial = min(1.0, t + dt)
            snap = snapshot_phase_equilibria(peq)
            okc, itc, _, _ = newton_corrector!(peq, (1.0 - t_trial) .* F0;
                max_iter = 8, tol = t_trial < 1.0 ? max(tol, 1e-6) : tol,
                fd_step = fd_step, lim = lim, verbose = verbose)
            total += itc
            if okc
                t = t_trial
                itc <= 3 && (dt = min(2.0 * dt, 0.5))
                verbose >= 2 && @printf("  homotopy t = %.4f (%d iterations)\n", t, itc)
            else
                restore_phase_equilibria!(peq, snap)
                dt *= 0.5
                if dt < 1e-5
                    reason = "the residual homotopy stalled at t = $t"
                    break
                end
            end
        end
        if t >= 1.0
            ok, iters, Fmax, reason = newton_corrector!(peq, zero_offset;
                max_iter = max_iter, tol = tol, fd_step = fd_step, lim = lim, verbose = verbose)
            total += iters
        else
            try_eval!(peq)
            Fmax = maximum(abs, scaled_residual(peq))
        end
    end

    work.iter = total
    work.residual_norm = Fmax
    work.converged = ok && Fmax < tol

    if work.converged
        work.trivial = phase_separation(peq) < trivial_tol
        verbose >= 1 && @printf("phase equilibria converged in %d iterations, |F|max = %.2e, separation = %.3e%s\n",
                                total, Fmax, phase_separation(peq), work.trivial ? " (trivial: phases merged)" : "")
        return peq
    end

    isempty(reason) && (reason = "not converged")
    verbose >= 1 && println("phase equilibria failed: ", reason, ", |F|max = ", Fmax)
    throw_on_failure && throw(PhaseEquilibriaConvergenceError(reason, total, Fmax))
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
