"""Unknown vector pack / unpack (port of phase_equilibria/evaluation/pack_work.jl).

Unknown vector ``x`` (0-based):
``[log rho_alpha(explicit alpha species)..., log rho_beta(explicit beta
species)..., shared unknowns...]`` with ``w_lever`` and ``PsiG`` stored as is
and ``rho_mid`` stored as its log.
"""

from __future__ import annotations

import math

import numpy as np

from .structures import FixedDensityAlpha, FixedDensityBeta, n_unknowns, species_index


def logistic(eta):
    """pack_work.jl's ``logistic(η::Real)`` (numerically stable form).

    JULIA: solver_peq.jl also defines ``logistic(x)`` (untyped, ``1/(1+exp(-x))``).
    The two are different methods; for a real argument Julia dispatches to this
    ``::Real`` one.  Neither is called anywhere.
    """
    if eta >= 0:
        z = math.exp(-eta)
        return 1.0 / (1.0 + z)
    z = math.exp(eta)
    return z / (1.0 + z)


def pack_shared_unknown(sym, value):
    if sym == "w_lever":
        # JULIA: w is clamped but unused; the logit transform is commented out.
        w = min(max(float(value), 1e-12), 1.0 - 1e-12)  # noqa: F841
        return float(value)
    if sym == "rho_mid":
        return _log(max(float(value), 1e-100))
    return float(value)


def unpack_shared_unknown(sym, value):
    if sym == "w_lever":
        return float(value)
    if sym == "rho_mid":
        return _exp(float(value))
    return float(value)


def _exp(v):
    # Julia exp overflows to Inf; math.exp raises OverflowError.
    try:
        return math.exp(v)
    except OverflowError:
        return math.inf


def _log(v):
    # Julia: log(0.0) = -Inf, log(NaN) = NaN, log(negative) throws DomainError.
    v = float(v)
    if v == 0.0:
        return -math.inf
    if math.isnan(v):
        return math.nan
    return math.log(v)  # ValueError for v < 0


def check_phase_equilibria_unknowns(peq):
    expected = n_unknowns(peq.problem)
    actual = len(peq.work.x)
    if expected != actual:
        raise ValueError(f"Mismatch between expected number of unknowns ({expected}) and length(work.x) ({actual}).")
    return None


def apply_phase_equilibria_fixed_densities(peq):
    """Julia ``apply_phase_equilibria_fixed_densities!``.

    JULIA: defined twice with the same body, in pack_work.jl and in
    solver_peq.jl; solver_peq.jl's comes last and wins.  The bodies are equal,
    so there is one Python function.
    """
    for eq in peq.problem.equations:
        if isinstance(eq, FixedDensityAlpha):
            i = species_index(peq.alpha.molsys, eq.species)
            peq.alpha.bulk.rho.species[i] = eq.value[0]
        elif isinstance(eq, FixedDensityBeta):
            i = species_index(peq.beta.molsys, eq.species)
            peq.beta.bulk.rho.species[i] = eq.value[0]
    return None


def unpack_phase_equilibria_unknowns(peq, x=None):
    """Julia ``unpack_phase_equilibria_unknowns!(peq, x = peq.work.x)``."""
    if x is None:
        x = peq.work.x
    check_phase_equilibria_unknowns(peq)
    if len(x) != n_unknowns(peq.problem):
        raise ValueError(f"Input x has length {len(x)} but expected {n_unknowns(peq.problem)}.")

    k = 0
    for s in peq.problem.alpha_explicit_species:
        i = species_index(peq.alpha.molsys, s)
        peq.alpha.bulk.rho.species[i] = _exp(x[k])
        k += 1
    for s in peq.problem.beta_explicit_species:
        i = species_index(peq.beta.molsys, s)
        peq.beta.bulk.rho.species[i] = _exp(x[k])
        k += 1
    for s in peq.problem.shared_unknowns:
        if s not in peq.work.shared:
            raise KeyError(f"Shared unknown `{s}` not found in work.shared.")
        peq.work.shared[s][0] = unpack_shared_unknown(s, x[k])
        k += 1

    apply_phase_equilibria_fixed_densities(peq)

    for s in peq.problem.shared_unknowns:
        val = peq.work.shared[s][0]
        if s == "PsiG":
            # The Galvani potential difference is applied to phase alpha; beta keeps Psi = 0.
            peq.alpha.bulk.Psi[0] = val
        elif s == "w_lever":
            pass  # apply lever rule quantity (empty in Julia)
    return None


def pack_phase_equilibria_unknowns(peq):
    """Julia ``pack_phase_equilibria_unknowns!``: write ``peq.work.x`` in place."""
    check_phase_equilibria_unknowns(peq)
    x = peq.work.x
    k = 0
    for s in peq.problem.alpha_explicit_species:
        i = species_index(peq.alpha.molsys, s)
        x[k] = _log(peq.alpha.bulk.rho.species[i])
        k += 1
    for s in peq.problem.beta_explicit_species:
        i = species_index(peq.beta.molsys, s)
        x[k] = _log(peq.beta.bulk.rho.species[i])
        k += 1
    for s in peq.problem.shared_unknowns:
        if s not in peq.work.shared:
            raise KeyError(f"Shared unknown `{s}` not found in work.shared.")
        x[k] = pack_shared_unknown(s, peq.work.shared[s][0])
        k += 1
    return None
