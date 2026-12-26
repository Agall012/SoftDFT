"""Port of phase_equilibria/evaluation/solve_phase_equalibria.jl.

UNUSED: SoftDFT never includes this file (phase_equilibria.jl includes
solver_peq.jl, whose ``solve_phase_equilibria!`` is the one used).  It holds
an older Newton solver with a backtracking line search on the max-norm, a
rectangular forward-difference Jacobian and two debug printers.  The names
are kept as in Julia; import them from this module explicitly, e.g.
``from softdft.phase_equilibria.solve_phase_equalibria import solve_phase_equilibria``.
"""

from __future__ import annotations

import numpy as np

from ._jlformat import jprint, julia_vec_str
from .eval_phase_equilibria import eval_phase_equilibria_residual
from .pack_work import pack_phase_equilibria_unknowns
from .structures import FixedDensityAlpha, FixedDensityBeta


def solve_phase_equilibria(peq):
    """Line-search Newton (unused).  Unlike solver_peq, the tolerance is
    ``numerics["tol"]`` (default 1e-8) on max|R|, and the step is halved up to
    12 times until max|R| decreases; if no trial step is accepted it raises."""
    max_iter = int(peq.numerics.get("max_iter", 50.0))
    tol = peq.numerics.get("tol", 1e-8)
    dx_fd = peq.numerics.get("fd_step", 1e-6)

    pack_phase_equilibria_unknowns(peq)
    x = peq.work.x
    R = peq.work.residual
    x_trial = np.empty_like(x)

    for it in range(1, max_iter + 1):
        peq.work.iter = it
        eval_phase_equilibria_residual(peq)
        Rnorm = float(np.max(np.abs(R)))
        peq.work.residual_norm = Rnorm
        if Rnorm < tol:
            peq.work.converged = True
            return peq

        J = finite_difference_jacobian(peq, x, dx_fd)
        # JULIA: `-J \ R` is solved after the Jacobian's last evaluation at x.
        dx = -np.linalg.solve(J, R) if J.shape[0] == J.shape[1] else -np.linalg.lstsq(J, R, rcond=None)[0]

        accepted = False
        lam = 1.0
        for _bt in range(1, 13):
            x_trial[:] = x + lam * dx
            peq.work.x[:] = x_trial
            ok = True
            try:
                eval_phase_equilibria_residual(peq)
            except Exception:
                ok = False
                jprint("trial failed")
            if ok and float(np.max(np.abs(peq.work.residual))) < Rnorm:
                x[:] = x_trial
                accepted = True
                break
            lam *= 0.5

        if not accepted:
            peq.work.converged = False
            raise RuntimeError(f"Line search failed to find an acceptable Newton step at iteration {it}.")

    peq.work.converged = False
    return peq


def print_active_residual_labels(problem):
    k = 1
    for eq in problem.equations:
        if isinstance(eq, (FixedDensityAlpha, FixedDensityBeta)):
            continue
        jprint(f"row {k} => {type(eq).__name__}   {eq}")
        k += 1


def print_unknown_labels(problem):
    k = 1
    for s in problem.alpha_explicit_species:
        jprint(f"col {k} => alpha rho({s})")
        k += 1
    for s in problem.beta_explicit_species:
        jprint(f"col {k} => beta rho({s})")
        k += 1
    for s in problem.shared_unknowns:
        jprint(f"col {k} => shared {s}")
        k += 1


def debug_fd_columns(peq, h):
    x0 = peq.work.x.copy()
    peq.work.x[:] = x0
    eval_phase_equilibria_residual(peq)
    R0 = peq.work.residual.copy()
    jprint("\n=== finite-difference columns ===")
    print_unknown_labels(peq.problem)
    for j in range(len(x0)):
        x1 = x0.copy()
        hj = h * max(abs(x0[j]), 1.0)
        x1[j] += hj
        peq.work.x[:] = x1
        eval_phase_equilibria_residual(peq)
        dR = (peq.work.residual - R0) / hj
        jprint(f"\ncol {j + 1}")
        jprint(f"max |dR| = {np.max(np.abs(dR))}")
        jprint(f"dR = {julia_vec_str(dR)}")
    peq.work.x[:] = x0
    eval_phase_equilibria_residual(peq)


def finite_difference_jacobian(peq, x, h):
    """Rectangular (m x n) forward-difference Jacobian (unused version)."""
    n = len(x)
    peq.work.x[:] = x
    eval_phase_equilibria_residual(peq)
    R_base = peq.work.residual.copy()
    m = len(R_base)
    J = np.zeros((m, n))
    x_base = np.array(x, dtype=float, copy=True)
    for j in range(n):
        x_pert = x_base.copy()
        x_pert[j] += h
        peq.work.x[:] = x_pert
        eval_phase_equilibria_residual(peq)
        J[:, j] = (peq.work.residual - R_base) / h
    peq.work.x[:] = x_base
    eval_phase_equilibria_residual(peq)
    return J
