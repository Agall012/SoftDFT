"""Residual evaluation (port of phase_equilibria/evaluation/eval_phase_equilibria.jl)."""

from __future__ import annotations

import numpy as np

from ..ilst import eval_bulk_pressure, solver_bulkstate
from .pack_work import unpack_phase_equilibria_unknowns, unpack_shared_unknown
from .structures import (ChargeNeutralityAlpha, ChargeNeutralityBeta, EqualOverallTotals,
                         FixedDensityAlpha, FixedDensityBeta, LeverRule, MidpointDensity,
                         MidpointRatio, MuEqual, MuFixedAlpha, MuFixedBeta, PressureEqual,
                         n_residuals, species_index)


def eval_phase_equilibria_residual(peq):
    """Julia ``eval_phase_equilibria_residual!``.

    1. unpack ``peq.work.x`` into the two bulk phases,
    2. solve each bulk phase with ``solver_bulkstate`` (warm start from the
       phases' current ``mu_ex`` and ``lng``),
    3. fill ``peq.work.residual`` in place, one row per equation.

    JULIA: the rows mix scales (chemical potentials in kT, pressures and net
    charges in sigma^-3, densities of order 1e-3 or below) and are not
    weighted, so the 2-norm used by the solver is dominated by the mu rows.

    JULIA: the bulk solver's convergence is not checked; ``solver_bulkstate``
    returns its iteration count and the residual uses whatever state it
    reached.  In Julia every call also rewrites ``error_log.txt`` in the
    working directory; the Python bulk solver writes a log only when
    ``error_file`` is given, and none is given here.
    """
    unpack_phase_equilibria_unknowns(peq)

    solver_bulkstate(peq.alpha.molsys, peq.alpha.bulk)
    solver_bulkstate(peq.beta.molsys, peq.beta.bulk)

    valences = peq.alpha.molsys.properties.monomers["valences"]
    peq.alpha.bulk.net_charge[0] = float(np.sum(peq.alpha.bulk.rho.beads * valences))
    peq.beta.bulk.net_charge[0] = float(np.sum(peq.beta.bulk.rho.beads * valences))

    eval_bulk_pressure(peq.alpha.molsys, peq.alpha.bulk)
    eval_bulk_pressure(peq.beta.molsys, peq.beta.bulk)

    R = peq.work.residual
    if len(R) != n_residuals(peq.problem):
        raise ValueError(f"Residual vector length mismatch: got {len(R)}, expected {n_residuals(peq.problem)}.")

    a, b = peq.alpha, peq.beta
    k = 0
    for eq in peq.problem.equations:
        if isinstance(eq, MuEqual):
            i = species_index(a.molsys, eq.species)
            R[k] = a.bulk.mu_species[i] - b.bulk.mu_species[i]
            k += 1
        elif isinstance(eq, MuFixedAlpha):
            i = species_index(a.molsys, eq.species)
            R[k] = a.bulk.mu_species[i] - eq.target
            k += 1
        elif isinstance(eq, MuFixedBeta):
            i = species_index(b.molsys, eq.species)
            R[k] = b.bulk.mu_species[i] - eq.target
            k += 1
        elif isinstance(eq, PressureEqual):
            R[k] = a.bulk.Pressure[0] - b.bulk.Pressure[0]
            k += 1
        elif isinstance(eq, ChargeNeutralityAlpha):
            R[k] = a.bulk.net_charge[0]
            k += 1
        elif isinstance(eq, ChargeNeutralityBeta):
            R[k] = b.bulk.net_charge[0]
            k += 1
        elif isinstance(eq, LeverRule):
            ia = species_index(a.molsys, eq.species)
            ib = species_index(b.molsys, eq.species)
            if eq.lever_symbol not in peq.work.shared:
                raise KeyError(f"Lever symbol `{eq.lever_symbol}` not found in work.shared.")
            w = peq.work.shared[eq.lever_symbol][0]
            R[k] = (w * a.bulk.rho.species[ia] + (1.0 - w) * b.bulk.rho.species[ib]
                    - eq.total_density[0])
            k += 1
        elif isinstance(eq, EqualOverallTotals):
            i1a = species_index(a.molsys, eq.species1)
            i1b = species_index(b.molsys, eq.species1)
            i2a = species_index(a.molsys, eq.species2)
            i2b = species_index(b.molsys, eq.species2)
            R[k] = (a.bulk.rho.species[i1a] + b.bulk.rho.species[i1b]
                    - a.bulk.rho.species[i2a] - b.bulk.rho.species[i2b])
            k += 1
        elif isinstance(eq, (FixedDensityAlpha, FixedDensityBeta)):
            pass  # enforced directly in unpack / apply_phase_equilibria_fixed_densities
        elif isinstance(eq, MidpointDensity):
            ia = species_index(a.molsys, eq.species)
            ib = species_index(b.molsys, eq.species)
            rmid = get_shared_unknown_value(peq, eq.symbol)
            R[k] = (a.bulk.rho.species[ia] + b.bulk.rho.species[ib]) - 2.0 * rmid
            k += 1
        elif isinstance(eq, MidpointRatio):
            ia = species_index(a.molsys, eq.species_num)
            ib = species_index(b.molsys, eq.species_num)
            rmid = get_shared_unknown_value(peq, eq.symbol)
            R[k] = (a.bulk.rho.species[ia] + b.bulk.rho.species[ib]) - 2.0 * eq.ratio[0] * rmid
            k += 1
        else:
            raise TypeError(f"Unknown phase-equilibrium equation type: {type(eq).__name__}")

    if k != len(R):
        raise ValueError(f"Filled {k} residual entries, but residual vector has length {len(R)}.")
    return None


def species_density_in_phase(peq, phase, species):
    if phase == "alpha":
        return peq.alpha.bulk.rho.species[species_index(peq.alpha.molsys, species)]
    if phase == "beta":
        return peq.beta.bulk.rho.species[species_index(peq.beta.molsys, species)]
    raise ValueError(f"Unknown phase: {phase}")


def get_shared_unknown_value(peq, sym):
    na = len(peq.problem.alpha_explicit_species)
    nb = len(peq.problem.beta_explicit_species)
    shared_start = na + nb
    for j, s in enumerate(peq.problem.shared_unknowns):
        if s == sym:
            return unpack_shared_unknown(sym, peq.work.x[shared_start + j])
    raise KeyError(f"Shared unknown `{sym}` not found.")
