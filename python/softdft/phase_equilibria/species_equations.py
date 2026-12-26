"""Port of phase_equilibria/setup/species_equations.jl.

UNUSED: SoftDFT never includes species_equations.jl; setup uses
``build_species_phase_equations`` in setup_peq.jl (``setup_peq.py`` here).
"""

from __future__ import annotations

import math

from .setup_peq import target_mu_from_pSpecies
from .structures import MuEqual, MuFixedAlpha, MuFixedBeta


def species_equations(entry, i, alpha):
    seq = str(entry["sequence"])
    equations = []
    pSpecies_i = alpha.molsys.properties.species.input_pSpecies[i]
    alpha_role = str(entry.get("alpha", "explicit"))
    beta_role = str(entry.get("beta", "explicit"))

    if not math.isnan(pSpecies_i):
        target = target_mu_from_pSpecies(pSpecies_i, alpha.molsys)
        equations.append(MuFixedAlpha(seq, target))
        equations.append(MuFixedBeta(seq, target))
        return equations

    alpha_fixed = beta_fixed = False
    if alpha_role == "fixed":
        # JULIA: `get(entry, "alpha_value", get(entry, "density", error(...)))`
        # evaluates error(...) before calling get, so a fixed role always throws.
        raise RuntimeError(f"Species {seq} missing alpha_value or density.")
    if beta_role == "fixed":
        # JULIA: same eager error(...) as above.
        raise RuntimeError(f"Species {seq} missing beta_value or density.")

    if not (alpha_fixed and beta_fixed):
        equations.append(MuEqual(seq))
    return equations
