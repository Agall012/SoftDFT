"""Nonlinear solvers (port of NonlinearSolvers/).

Each solver takes ``problem_data`` (a tuple passed to the objective),
an ``objective_function``, a tuple of mutable ``solution_variables`` (NumPy
or CuPy arrays, or lists of arrays) that is updated in place, and a dict of
numerical options with the same keys and defaults as the Julia code.

The Julia solvers write an error log (``error_log.txt``) in the working
directory on every call.  The Python port does the same only when
``error_file`` is given, so tests and notebooks do not leave files behind.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.sparse.linalg import lsqr as _scipy_lsqr

from .. import backend as B

__all__ = [
    "AndersonMixing", "PicardMixing", "AndersonResidual", "PicardResidual",
    "solver_function", "flatten_solution", "apply_flat_solution",
    "count_total_entries", "apply_mixing", "pursuing_target", "SolverResult",
]

_EPS = np.finfo(float).eps


class AndersonMixing:
    """Fixed-point Anderson mixing with a Picard start (AndersonMixing.jl)."""


class PicardMixing:
    """Adaptive Picard mixing (PicardMixing.jl)."""


class AndersonResidual:
    """Anderson mixing on a residual f(x) = 0 (AndersonResidual.jl)."""


class PicardResidual:
    """Projected Picard step on a residual f(x) = 0 (PicardResidual.jl)."""


class SolverResult(int):
    """Iteration count (an ``int``, as Julia returns) carrying extra fields:
    ``converged`` and ``error``.  The Julia solvers return silently when they
    do not converge; check ``result.converged`` here."""

    def __new__(cls, iters, converged, error):
        obj = int.__new__(cls, iters)
        obj.converged = bool(converged)
        obj.error = float(error)
        return obj


# ---------------------------------------------------------------------------
# helpers (core/helpers/*.jl)
# ---------------------------------------------------------------------------

def _leaves(var):
    if isinstance(var, (tuple, list)):
        for v in var:
            yield from _leaves(v)
    else:
        yield var


def count_total_entries(var):
    return int(sum(int(np.size(a)) for a in _leaves(var)))


def flatten_solution(out, solution_variables):
    """Write all entries of ``solution_variables`` into the 1-D NumPy array ``out``."""
    idx = 0
    for a in _leaves(solution_variables):
        n = int(np.size(a))
        out[idx:idx + n] = B.to_numpy(a).reshape(-1)
        idx += n
    return out


def apply_flat_solution(solution_variables, X):
    """Inverse of :func:`flatten_solution`: copy ``X`` back into the arrays."""
    idx = 0
    for a in _leaves(solution_variables):
        n = int(np.size(a))
        chunk = X[idx:idx + n].reshape(np.shape(a))
        if isinstance(a, np.ndarray):
            a[...] = chunk
        else:  # CuPy array
            a[...] = B.xp.asarray(chunk)
        idx += n
    return None


def apply_mixing(previous, current, amix):
    """In place: ``previous = (1 - amix) * previous + amix * current``."""
    for p, c in zip(_leaves(previous), _leaves(current)):
        p *= (1.0 - amix)
        p += amix * c
    return previous


def pursuing_target(x, start, target, inclusive=True, check_direction=True):
    if target is None:
        return True
    lo, hi = min(start, target), max(start, target)
    in_range = (lo <= x <= hi) if inclusive else (lo < x < hi)
    if check_direction:
        return in_range and np.sign(x - start) == np.sign(target - start)
    return in_range


def lsqr_warm(A, b, x0):
    """Least squares ``min |A x - b|`` from the starting point ``x0``.

    Same algorithm and default tolerances as IterativeSolvers.jl ``lsqr!``
    (atol = btol = sqrt(eps), conlim = 1/sqrt(eps), maxiter = max(size(A))).
    """
    if A.shape[1] == 0:
        return x0
    if not np.any(b):
        # min |A x| -> x = 0 (scipy divides by |b| and would return NaN)
        return np.zeros_like(x0)
    tol = math.sqrt(_EPS)
    res = _scipy_lsqr(A, b, damp=0.0, atol=tol, btol=tol, conlim=1.0 / tol,
                      iter_lim=max(A.shape), x0=x0)
    return res[0]


def _log_open(error_file, mode):
    return open(error_file, mode) if error_file else None


# ---------------------------------------------------------------------------
# solver_function dispatch
# ---------------------------------------------------------------------------

def solver_function(solver_type, problem_data, objective_function, solution_variables,
                    numerical_details=None, constraints=None, error_file=None,
                    verbose=False):
    numerical_details = {} if numerical_details is None else numerical_details
    if isinstance(solver_type, type):
        solver_type = solver_type()
    if isinstance(solver_type, AndersonMixing):
        return _anderson_mixing(problem_data, objective_function, solution_variables,
                                numerical_details, error_file, verbose)
    if isinstance(solver_type, PicardMixing):
        return _picard_mixing(problem_data, objective_function, solution_variables,
                              numerical_details, error_file, verbose)
    if isinstance(solver_type, AndersonResidual):
        return _anderson_residual(problem_data, objective_function, solution_variables,
                                  numerical_details, error_file, verbose)
    if isinstance(solver_type, PicardResidual):
        return _picard_residual(problem_data, objective_function, solution_variables,
                                numerical_details, error_file, verbose)
    raise NotImplementedError(f"solve not implemented for solver of type {type(solver_type).__name__}")


def _anderson_mixing(problem_data, objective_function, solution_variables, nd,
                     error_file, verbose):
    n = count_total_entries(solution_variables)
    max_iters = int(nd.get("max_iters", 1000000))
    damping = nd.get("damping", 0.5)
    mix_max = nd.get("mixing_max", 1.0)
    switch_tole = nd.get("switch_tole", 1e-2)
    tole = nd.get("tole", 1e-6)
    anderm = int(nd.get("anderm", 5))

    X = np.zeros((n, anderm))
    G = np.zeros((n, anderm))
    X_k = np.zeros(n)
    G_k = np.zeros(n)
    tempX = np.zeros((n, anderm - 1))
    tempG = np.zeros((n, anderm - 1))
    lambdas = np.zeros(anderm - 1)

    err = 1.0
    it = 0
    use_picard = True
    io = _log_open(error_file, "w")
    try:
        while it < max_iters:
            it += 1
            current = objective_function(problem_data)
            col = (it - 1) % anderm
            flatten_solution(X_k, solution_variables)
            flatten_solution(G_k, current)
            G_k -= X_k
            X[:, col] = X_k
            G[:, col] = G_k
            err = max(float(np.max(np.abs(G_k))) if n else 0.0, 1e-20)
            amix = min(mix_max, damping / err)
            if io:
                io.write(f"Error is {err} at iteration {it}.\n")
            if verbose:
                print(f"\rError is {err} at iteration {it}.", end="", flush=True)

            if it < anderm or (err > switch_tole and use_picard):
                apply_mixing(solution_variables, current, amix)
            else:
                use_picard = False
                i = 0
                for j in range(anderm):
                    if j == col:
                        continue
                    tempX[:, i] = X[:, j] - X_k
                    tempG[:, i] = G[:, j] - G_k
                    i += 1
                lambdas = lsqr_warm(tempG, -G_k, lambdas)
                result = X_k + tempX @ lambdas + amix * (G_k + tempG @ lambdas)
                X_k[:] = result
                apply_flat_solution(solution_variables, X_k)
            if err < tole:
                break
    finally:
        if io:
            io.close()
        if verbose:
            print()
    return SolverResult(it, err < tole, err)


def _picard_mixing(problem_data, objective_function, solution_variables, nd,
                   error_file, verbose):
    max_iters = nd.get("max_iters", 1000000)
    damping = nd.get("damping", 0.5)
    mix_max = nd.get("mixing_max", 1.0)
    tole = nd.get("tole", 1e-6)
    n = count_total_entries(solution_variables)
    X_k = np.zeros(n)
    G_k = np.zeros(n)
    it = 0
    err = 1.0
    while it < max_iters and err > tole:
        it += 1
        current = objective_function(problem_data)
        flatten_solution(X_k, solution_variables)
        flatten_solution(G_k, current)
        # JULIA: the error is max|current|, not max|current - x| (as in PicardMixing.jl).
        err = max(float(np.max(np.abs(G_k))) if n else 0.0, 1e-20)
        amix = min(mix_max, damping / err)
        apply_mixing(solution_variables, current, amix)
        msg = f"Error is {err} at iteration {it}.\n"
        if verbose:
            print(msg)
        if error_file:
            with open(error_file, "a") as fh:
                fh.write(msg)
    if err > tole:
        raise RuntimeError(f"Solver failed to converge within {max_iters} iterations. Final error = {err}")
    return solution_variables


def _anderson_residual(problem_data, residual_function, solution_variables, nd,
                       error_file, verbose):
    n = count_total_entries(solution_variables)
    max_iters = nd.get("max_iters", 100000)
    damping = nd.get("damping", 0.01)
    mix_max = nd.get("mixing_max", 0.01)
    switch_mix = nd.get("switch_mix", 1e-1)
    tole = nd.get("tole", 1e-6)
    anderm = int(nd.get("anderm", 5))

    X = np.zeros((n, anderm))
    F = np.zeros((n, anderm))
    X_k = np.zeros(n)
    F_k = np.zeros(n)
    tempX = np.zeros((n, anderm - 1))
    tempF = np.zeros((n, anderm - 1))
    lambdas = np.zeros(anderm - 1)

    flatten_solution(X_k, solution_variables)
    flatten_solution(F_k, residual_function(problem_data))
    X[:, 0] = X_k
    F[:, 0] = F_k

    it = 0
    err = 1.0
    one_step = True
    # Julia opens error_file for writing here but never writes to it.
    io = _log_open(error_file, "w")
    try:
        while it < max_iters:
            it += 1
            apply_flat_solution(solution_variables, X_k)
            residual = residual_function(problem_data)
            flatten_solution(F_k, residual)
            err = max(float(np.max(np.abs(F_k))) if n else 0.0, 1e-20)
            amix = min(mix_max, damping / err)
            col = it % anderm
            X[:, col] = X_k
            F[:, col] = F_k
            if verbose:
                print(f"\rResidual error is {err} at iteration {it}.", end="", flush=True)

            if it == 1:
                X_k += amix * F_k
            elif it < anderm or one_step:
                # JULIA-COMPAT: prev_col is the column written two iterations
                # back, not the previous one (AndersonResidual.jl).
                prev_col = (it - 2) % anderm
                dX = X_k - X[:, prev_col]
                dF = F_k - F[:, prev_col]
                denom = float(dF @ dF)
                alpha = 0.0 if denom == 0.0 else -float(F_k @ dF) / denom
                X_k[:] = X_k + alpha * dX + amix * (F_k + alpha * dF)
            else:
                i = 0
                for j in range(anderm):
                    if j == col:
                        continue
                    tempX[:, i] = X[:, j] - X_k
                    tempF[:, i] = F[:, j] - F_k
                    i += 1
                lambdas = lsqr_warm(tempF, -F_k, lambdas)
                X_k[:] = X_k + tempX @ lambdas + amix * (F_k + tempF @ lambdas)
            if err < switch_mix:
                one_step = False
            if err < tole:
                break
    finally:
        if io:
            io.close()
        if verbose:
            print()
    return SolverResult(it, err < tole, err)


def _picard_residual(problem_data, residual_function, solution_variables, nd,
                     error_file, verbose):
    n = count_total_entries(solution_variables)
    max_iters = nd.get("max_iters", 100000)
    damping = nd.get("damping", 0.1)
    mix_max = nd.get("mixing_max", 0.1)
    tole = nd.get("tole", 1e-6)
    X_prev = np.zeros(n)
    F_prev = np.zeros(n)
    X_k = np.zeros(n)
    F_k = np.zeros(n)
    flatten_solution(X_k, solution_variables)
    flatten_solution(X_prev, solution_variables)
    flatten_solution(F_prev, residual_function(problem_data))
    err = 1.0
    it = 1
    while it <= max_iters and err > tole:
        X_orig = X_k.copy()
        apply_flat_solution(solution_variables, X_k)
        residual = residual_function(problem_data)
        flatten_solution(F_k, residual)
        err = max(float(np.max(np.abs(F_k))) if n else 0.0, 1e-20)
        amix = min(mix_max, damping / err)
        dX = X_orig - X_prev
        dF = F_k - F_prev
        numer = float(F_k @ dF)
        denom = float(dF @ dF)
        lam = 0.0 if denom == 0.0 else numer / denom
        X_k[:] = X_orig - lam * dX - amix * (F_k - lam * dF)
        if error_file:
            with open(error_file, "a") as fh:
                fh.write(f"Residual error is {err} at iteration {it}.")
        X_prev[:] = X_orig
        F_prev[:] = F_k
        it += 1
    if err > tole:
        raise RuntimeError(f"PicardResidual failed to converge after {max_iters} iterations. Final error = {err}")
    return solution_variables
