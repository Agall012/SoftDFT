"""Phase-equilibria data structures (port of phase_equilibria/structures/).

* ``PhaseEquations.jl``  -> the equation classes (``AbstractPhaseEquation`` ...)
* ``PhaseProblem.jl``    -> :class:`PhaseEquilibriaProblem`, ``n_unknowns``,
  ``n_residuals``, ``species_index``
* ``PhaseWork.jl``       -> :class:`PhaseEquilibriaWork`
* ``PhaseEquilibria.jl`` -> :class:`PhaseEquilibria`

Julia symbols (``:w_lever``, ``:PsiG``, ``:rho_mid``) are plain strings here.
Fields that Julia stores as one-element ``Vector{Float64}`` so they can be
changed in place (``total_density``, ``value``, ``ratio``) are one-element
Python lists, changed in place the same way (``eq.value[0] = v``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ============================================================
# Phase-equilibrium equation definitions (PhaseEquations.jl)
# ============================================================

class AbstractPhaseEquation:
    pass


@dataclass
class EqualOverallTotals(AbstractPhaseEquation):
    species1: str
    species2: str


@dataclass
class MuEqual(AbstractPhaseEquation):
    """mu^alpha(species) - mu^beta(species) = 0"""
    species: str


@dataclass
class MuFixedAlpha(AbstractPhaseEquation):
    """mu^alpha(species) - target = 0 (imposed pH / pOH / reservoir)."""
    species: str
    target: float


@dataclass
class MuFixedBeta(AbstractPhaseEquation):
    """mu^beta(species) - target = 0 (imposed pH / pOH / reservoir)."""
    species: str
    target: float


@dataclass
class PressureEqual(AbstractPhaseEquation):
    """P^alpha - P^beta = 0"""


@dataclass
class ChargeNeutralityAlpha(AbstractPhaseEquation):
    """Q^alpha = 0"""


@dataclass
class ChargeNeutralityBeta(AbstractPhaseEquation):
    """Q^beta = 0"""


@dataclass
class LeverRule(AbstractPhaseEquation):
    """w * rho^alpha(species) + (1 - w) * rho^beta(species) - total_density = 0;
    ``lever_symbol`` names the shared unknown holding w (e.g. ``"w_lever"``)."""
    species: str
    total_density: list
    lever_symbol: str


@dataclass
class FixedDensityAlpha(AbstractPhaseEquation):
    """rho^alpha(species) = value (imposed directly, no residual row)."""
    species: str
    value: list


@dataclass
class FixedDensityBeta(AbstractPhaseEquation):
    """rho^beta(species) = value (imposed directly, no residual row)."""
    species: str
    value: list


@dataclass
class MidpointDensity(AbstractPhaseEquation):
    species: str
    value: list
    symbol: str


@dataclass
class MidpointRatio(AbstractPhaseEquation):
    species_num: str
    ratio: list
    symbol: str


# ============================================================
# Phase-equilibrium problem definition (PhaseProblem.jl)
# ============================================================

@dataclass
class PhaseEquilibriaProblem:
    """Unknowns and equations of a phase-equilibrium problem.

    ``coexistence_type`` (Julia Symbol, e.g. ``"two_phase"``),
    ``alpha_explicit_species`` / ``beta_explicit_species`` (species whose
    densities are unknowns in each phase), ``shared_unknowns`` (e.g.
    ``["PsiG", "rho_mid"]``) and ``equations``.
    """
    coexistence_type: str
    alpha_explicit_species: list
    beta_explicit_species: list
    shared_unknowns: list
    equations: list

    def __str__(self):
        lines = ["PhaseEquilibriaProblem:",
                 f"  coexistence_type:        {self.coexistence_type}",
                 f"  alpha_explicit_species:  {self.alpha_explicit_species}",
                 f"  beta_explicit_species:   {self.beta_explicit_species}",
                 f"  shared_unknowns:         {self.shared_unknowns}",
                 "  equations:"]
        lines += [f"    - {eq}" for eq in self.equations]
        lines.append(f"  n_unknowns:              {n_unknowns(self)}")
        lines.append(f"  n_residuals:             {n_residuals(self)}")
        return "\n".join(lines)


def n_unknowns(problem):
    """Total number of unknowns."""
    return (len(problem.alpha_explicit_species) + len(problem.beta_explicit_species)
            + len(problem.shared_unknowns))


def n_residuals(problem):
    """Total number of residual equations (fixed densities have no row)."""
    n = 0
    for eq in problem.equations:
        if isinstance(eq, (FixedDensityAlpha, FixedDensityBeta)):
            continue
        n += 1
    return n


def species_index(molsys, species_name):
    """0-based index of ``species_name`` in ``molsys.properties.species.species``."""
    names = molsys.properties.species.species
    try:
        return names.index(species_name)
    except ValueError:
        raise KeyError(f"Species `{species_name}` not found in molecular system.") from None


# ============================================================
# Phase-equilibria work storage (PhaseWork.jl)
# ============================================================

@dataclass
class PhaseEquilibriaWork:
    """``x`` and ``residual`` are changed in place only (the solver keeps
    aliases to them, as Julia does).  ``residual_norm`` is a Python addition:
    the 2-norm of the residual at the last convergence check of
    ``solve_phase_equilibria`` (NaN before the first solve)."""
    x: np.ndarray
    residual: np.ndarray
    shared: dict
    converged: bool = False
    iter: int = 0
    residual_norm: float = float("nan")

    def __str__(self):
        return ("PhaseEquilibriaWork:\n"
                f"  n_unknowns:  {len(self.x)}\n"
                f"  n_residuals: {len(self.residual)}\n"
                f"  shared keys: {list(self.shared.keys())}\n"
                f"  converged:   {self.converged}\n"
                f"  iter:        {self.iter}")


# ============================================================
# Phase-equilibria container (PhaseEquilibria.jl)
# ============================================================

@dataclass
class PhaseEquilibria:
    """Two bulk phases (``alpha``, ``beta``: :class:`softdft.ilst.IsingLST`),
    the ``numerics`` dict, the ``problem`` and the ``work`` storage."""
    alpha: object
    beta: object
    numerics: dict
    problem: PhaseEquilibriaProblem
    work: PhaseEquilibriaWork
