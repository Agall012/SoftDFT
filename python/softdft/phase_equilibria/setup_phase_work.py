"""Port of phase_equilibria/setup/setup_phase_work.jl.

UNUSED: SoftDFT never includes setup_phase_work.jl, so Julia uses the
``setup_phase_equilibria_work`` in setup_peq.jl (``setup_peq.py`` here).  This
older version starts every shared unknown at 0.0 (also ``w_lever`` and
``rho_mid``).  Kept only so the two Julia files have a Python counterpart.
"""

from __future__ import annotations

import numpy as np

from .structures import PhaseEquilibriaWork, n_residuals, n_unknowns


def setup_phase_equilibria_work(problem):
    shared = {s: [0.0] for s in problem.shared_unknowns}
    return PhaseEquilibriaWork(np.zeros(n_unknowns(problem)), np.zeros(n_residuals(problem)),
                               shared, False, 0)
