"""Newton solver (port of phase_equilibria/evaluation/solver_peq.jl).

This is the solver SoftDFT uses.  solve_phase_equalibria.jl holds an older
line-search version that is not included (``solve_phase_equalibria.py``).
"""

from __future__ import annotations

import math

import numpy as np

from ._jlformat import jprint, julia_float_str, julia_vec_str
from .draw_phase_diagram import update_lever_rule_totals
from .eval_phase_equilibria import eval_phase_equilibria_residual
from .pack_work import apply_phase_equilibria_fixed_densities, pack_phase_equilibria_unknowns
from .structures import FixedDensityAlpha, FixedDensityBeta

__all__ = ["logistic", "apply_phase_equilibria_fixed_densities", "solve_phase_equilibria",
           "print_active_residual_labels", "finite_difference_jacobian"]


def logistic(x):
    """solver_peq.jl's untyped ``logistic(x) = 1/(1+exp(-x))``.

    JULIA: pack_work.jl defines ``logistic(η::Real)`` as well; Julia keeps both
    methods and picks the ``::Real`` one for real arguments, so this one is
    never reached for numbers.  Neither is called.  The package exports
    pack_work's version under the name ``logistic``.
    """
    return 1.0 / (1.0 + math.exp(-x))


def _julia_min(a, b):
    # Julia's min propagates NaN; Python's min(0.5, nan) returns 0.5.
    if math.isnan(a) or math.isnan(b):
        return math.nan
    return min(a, b)


def _julia_int(v):
    v = float(v)
    if not v.is_integer():
        raise ValueError(f"InexactError: Int64({v})")
    return int(v)


def solve_phase_equilibria(peq):
    """Julia ``solve_phase_equilibria!``: damped Newton on the residual.

    Step rule (as in Julia): ``x += alpha * dx`` with ``J dx = -R``,
    ``alpha = min(0.5, 0.5 / |R|)``, a forward-difference Jacobian with step
    ``numerics["fd_step"]`` (default 1e-6), no line search.  After each step
    the residual is re-evaluated and ``update_lever_rule_totals`` is applied.

    Returns ``peq``.  ``peq.work.converged`` says whether ``|R|_2 < 1e-8`` was
    reached, ``peq.work.iter`` holds the iteration count and (Python only)
    ``peq.work.residual_norm`` the last residual norm.

    JULIA: the tolerance is hard-coded to 1e-8; ``numerics["tol"]`` (from the
    input) is ignored.
    JULIA: when ``max_iter`` is reached the solver returns silently with
    ``work.converged = false``; nothing is raised or printed, and
    ``continue_binodal`` does not look at the flag.
    JULIA: nothing keeps the iteration away from the trivial solution
    alpha == beta, which satisfies every MuEqual / PressureEqual row.
    JULIA: the residual rows mix scales (see eval_phase_equilibria_residual),
    and the step size uses the unweighted 2-norm.
    JULIA: the lever-rule totals are moved inside the Newton loop
    (update_lever_rule_totals), so the equations change between iterations
    when a LeverRule is present.
    """
    max_iter = _julia_int(peq.numerics.get("max_iter", 50.0))
    tol = 1.0e-8  # JULIA: get(peq.numerics, "tol", 1e-8) is commented out
    dx_fd = peq.numerics.get("fd_step", 1e-6)

    pack_phase_equilibria_unknowns(peq)

    x = peq.work.x          # alias, as in Julia
    R = peq.work.residual   # alias: finite_difference_jacobian overwrites it
    x_trial = np.empty_like(x)

    na = len(peq.problem.alpha_explicit_species)
    nb = len(peq.problem.beta_explicit_species)
    shared_start = na + nb
    shared_index = {s: shared_start + j for j, s in enumerate(peq.problem.shared_unknowns)}  # noqa: F841

    for it in range(1, max_iter + 1):
        peq.work.iter = it

        eval_phase_equilibria_residual(peq)
        Rnorm = float(np.linalg.norm(R))
        peq.work.residual_norm = Rnorm

        jprint(f"iter = {it}, residual norm = {julia_float_str(Rnorm)}")
        jprint(julia_vec_str(x))
        if Rnorm < tol:
            peq.work.converged = True
            return peq

        # finite_difference_jacobian ends with a residual evaluation at x, so R
        # below is that (re-solved) residual, not the one used for Rnorm.
        J = finite_difference_jacobian(peq, x, dx_fd)

        amix = 0.5
        alpha = _julia_min(amix, amix / Rnorm)

        dx = np.linalg.solve(J, -R)

        x_trial[:] = x + alpha * dx
        # (Julia: positivity / w_lever / PsiG clamps are commented out here.)
        x[:] = x_trial
        peq.work.x[:] = x

        eval_phase_equilibria_residual(peq)
        update_lever_rule_totals(peq)

    peq.work.converged = False
    return peq


def print_active_residual_labels(problem):
    k = 1
    for eq in problem.equations:
        if isinstance(eq, (FixedDensityAlpha, FixedDensityBeta)):
            continue
        jprint(f"row {k} => {type(eq).__name__}   {eq}")
        k += 1


def finite_difference_jacobian(peq, x, h):
    """Forward differences, column j from ``x[j] += h`` (absolute step).

    Leaves ``peq.work.x`` at ``x`` and the phases and ``peq.work.residual``
    evaluated there.  ``x`` may be ``peq.work.x`` itself.
    """
    n = len(x)
    J = np.zeros((n, n))
    x_base = np.array(x, dtype=float, copy=True)
    peq.work.x[:] = x_base
    eval_phase_equilibria_residual(peq)
    R_base = peq.work.residual.copy()
    for j in range(n):
        x_pert = x_base.copy()
        x_pert[j] += h
        peq.work.x[:] = x_pert
        eval_phase_equilibria_residual(peq)
        R_pert = peq.work.residual.copy()
        J[:, j] = (R_pert - R_base) / h
    peq.work.x[:] = x_base
    eval_phase_equilibria_residual(peq)
    return J
