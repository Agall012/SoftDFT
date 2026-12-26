"""Problem and work setup (port of phase_equilibria/setup/setup_peq.jl).

``setup_phase_equilibria(dataset)`` builds phase alpha with ``setup_iLST``,
copies it to phase beta, applies the ``phase_bias`` initial densities and
builds the unknowns, the equations and the work storage.

Indices are 0-based: ``i`` in ``build_species_phase_equations(entry, i, alpha)``
is the 0-based position of the entry in ``dataset["species"]``.
"""

from __future__ import annotations

import copy
import math

import numpy as np

from ..ilst import setup_iLST
from ..molecular_system.setup import concentration_to_density
from ._jlformat import jprint, julia_str
from .structures import (ChargeNeutralityAlpha, ChargeNeutralityBeta, EqualOverallTotals,
                         FixedDensityAlpha, FixedDensityBeta, LeverRule, MidpointDensity,
                         MidpointRatio, MuEqual, MuFixedAlpha, MuFixedBeta, PhaseEquilibria,
                         PhaseEquilibriaProblem, PhaseEquilibriaWork, PressureEqual,
                         n_residuals, n_unknowns, species_index)


# ============================================================
# Helpers
# ============================================================

def species_phase_role(entry, phase):
    return str(entry.get(phase, "explicit"))


def target_mu_from_pSpecies(pSpecies, molsys):
    unit_conv = concentration_to_density(1.0, molsys.constants)
    return float(-pSpecies * math.log(10.0) + math.log(unit_conv))


def check_species_exists(alpha, species):
    names = alpha.molsys.properties.species.species
    if species not in names:
        raise KeyError(f"Species `{species}` not found in molecular system.")
    return None


def parse_symbol_vector(x):
    return [str(v) for v in x]


def species_init_bias(entry):
    return str(entry.get("phase_bias", "symmetric"))


def apply_phase_initialization_bias(dataset, alpha, beta):
    """Julia ``apply_phase_initialization_bias!``."""
    for entry in dataset["species"]:
        seq = str(entry["sequence"])
        bias = species_init_bias(entry)
        alpha_role = species_phase_role(entry, "alpha")
        beta_role = species_phase_role(entry, "beta")
        i = species_index(alpha.molsys, seq)

        nseg = len(alpha.molsys.configurations[i].sequence)
        rho_hi = 0.1 / nseg
        rho_lo = 1e-20 / nseg

        ra = alpha.bulk.rho.species[i]
        rb = beta.bulk.rho.species[i]

        if bias == "alpha_rich":
            if alpha_role != "fixed":
                ra = rho_hi
            if beta_role != "fixed":
                rb = rho_lo
        elif bias == "beta_rich":
            if alpha_role != "fixed":
                ra = rho_lo
            if beta_role != "fixed":
                rb = rho_hi
        elif bias in ("fixed", "symmetric"):
            pass
        else:
            raise ValueError(f"Unknown phase_bias `{bias}` for species `{seq}`.")

        # JULIA: only rho.species changes; segments, pairs, beads and bonds keep the
        # setup_iLST values until the first bulk solve recomputes them.
        alpha.bulk.rho.species[i] = ra
        beta.bulk.rho.species[i] = rb
    return None


# ============================================================
# Species-equation builder
# ============================================================

def get_species_density(entry, seq):
    if "density" in entry:
        return float(entry["density"])
    if "concentration" in entry:
        return float(entry["concentration"])
    raise ValueError(f"Species `{seq}` is missing both `density` and `concentration`.")


def get_phase_fixed_value(entry, seq, phase):
    key = phase + "_value"
    if key in entry:
        return float(entry[key])
    if "density" in entry:
        return float(entry["density"])
    if "concentration" in entry:
        # JULIA: a `concentration` (mol/L) is used as the fixed number density
        # without concentration_to_density, while setup_iLST converts it.
        return float(entry["concentration"])
    raise ValueError(f"Species `{seq}` missing `{key}`, `density`, and `concentration`.")


def build_species_phase_equations(entry, i, alpha):
    seq = str(entry["sequence"])
    equations = []
    pSpecies_i = alpha.molsys.properties.species.input_pSpecies[i]
    alpha_role = species_phase_role(entry, "alpha")
    beta_role = species_phase_role(entry, "beta")

    # pSpecies-defined species get fixed-mu equations and no MuEqual
    if not math.isnan(pSpecies_i):
        target = target_mu_from_pSpecies(pSpecies_i, alpha.molsys)
        equations.append(MuFixedAlpha(seq, target))
        equations.append(MuFixedBeta(seq, target))
        return equations

    alpha_fixed = beta_fixed = False
    if alpha_role == "fixed":
        equations.append(FixedDensityAlpha(seq, [get_phase_fixed_value(entry, seq, "alpha")]))
        alpha_fixed = True
    elif alpha_role != "explicit":
        raise ValueError(f"Unknown alpha role `{alpha_role}` for species `{seq}`.")

    if beta_role == "fixed":
        equations.append(FixedDensityBeta(seq, [get_phase_fixed_value(entry, seq, "beta")]))
        beta_fixed = True
    elif beta_role != "explicit":
        raise ValueError(f"Unknown beta role `{beta_role}` for species `{seq}`.")

    if not (alpha_fixed and beta_fixed):
        equations.append(MuEqual(seq))
    return equations


# ============================================================
# Main phase-equilibria problem setup
# ============================================================

def setup_phase_equilibria_problem(dataset, alpha, beta):
    if "species" not in dataset:
        raise ValueError("Input file is missing `species` section.")
    species_data = dataset["species"]
    peq_data = dataset.get("phase_equilibria", {}) or {}

    coexistence_type = str(peq_data.get("type", "two_phase"))
    shared_unknowns = parse_symbol_vector(peq_data.get("shared_unknowns", []) or [])

    alpha_explicit_species = []
    beta_explicit_species = []
    equations = []
    midpoint_species = []
    midpoint_densities = []

    for i, entry in enumerate(species_data):
        seq = str(entry["sequence"])
        check_species_exists(alpha, seq)
        alpha_role = species_phase_role(entry, "alpha")
        beta_role = species_phase_role(entry, "beta")

        if alpha_role == "explicit":
            alpha_explicit_species.append(seq)
        elif alpha_role != "fixed":
            raise ValueError(f"Unknown alpha role `{alpha_role}` for species `{seq}`.")

        if beta_role == "explicit":
            beta_explicit_species.append(seq)
        elif beta_role != "fixed":
            raise ValueError(f"Unknown beta role `{beta_role}` for species `{seq}`.")

        # JULIA: `i` is the position in the input list and is used to index
        # molsys input_pSpecies, i.e. the molsys species order is assumed to be the
        # input order.
        equations.extend(build_species_phase_equations(entry, i, alpha))

        if entry.get("lever_rule", False):
            if "density" not in entry:
                raise ValueError(f"Species `{seq}` needs `density` to define lever-rule total density.")
            total_density = float(entry["density"])
            lever_symbol = str(entry["lever_symbol"]) if "lever_symbol" in entry else "w_lever"
            # JULIA: the lever symbol is not added to shared_unknowns here; the
            # input must list it under phase_equilibria.shared_unknowns.
            equations.append(LeverRule(seq, [total_density], lever_symbol))

        if entry.get("midpoint_rule", False):
            if "density" not in entry:
                raise ValueError(f"Species `{seq}` needs `density` to define midpoint-rule composition.")
            midpoint_species.append(seq)
            midpoint_densities.append(float(entry["density"]))

    # Midpoint-ratio constraints; the first flagged species is the reference
    if midpoint_species:
        midpoint_symbol = "rho_mid"
        shared_unknowns.append(midpoint_symbol)
        species_ref = midpoint_species[0]
        density_ref = midpoint_densities[0]
        if not abs(density_ref) > 0:
            raise ValueError(f"Cannot define midpoint ratios because reference density for `{species_ref}` is zero.")
        # JULIA: the input `density` is a segment density (setup_iLST stores
        # density / nseg in rho.species), but the midpoint equations act on
        # rho.species.  The reference value only seeds rho_mid; the ratios are
        # segment-density ratios applied to chain densities, which differ when
        # the flagged chains have different lengths.
        equations.append(MidpointDensity(species_ref, [density_ref], midpoint_symbol))
        for j in range(1, len(midpoint_species)):
            equations.append(MidpointRatio(midpoint_species[j],
                                           [midpoint_densities[j] / density_ref],
                                           midpoint_symbol))

    for pair in peq_data.get("equal_overall_totals", []) or []:
        if len(pair) != 2:
            raise ValueError("Each `equal_overall_totals` entry must have 2 species.")
        equations.append(EqualOverallTotals(str(pair[0]), str(pair[1])))

    if peq_data.get("pressure_equal", False):
        equations.append(PressureEqual())
    if peq_data.get("charge_neutrality_alpha", False):
        equations.append(ChargeNeutralityAlpha())
    if peq_data.get("charge_neutrality_beta", False):
        equations.append(ChargeNeutralityBeta())

    problem = PhaseEquilibriaProblem(coexistence_type, alpha_explicit_species,
                                     beta_explicit_species, shared_unknowns, equations)
    jprint(equations)
    jprint(alpha_explicit_species)
    jprint(beta_explicit_species)
    check_phase_equilibria_problem(problem)
    return problem


def check_phase_equilibria_problem(problem):
    nu = n_unknowns(problem)
    nr = n_residuals(problem)
    if nu != nr:
        raise ValueError(f"Phase-equilibria problem is not square: n_unknowns = {nu}, n_residuals = {nr}.")
    return None


def print_unknown_labels(problem):
    """Labels printed 1-based, as in Julia (``x[1] = alpha rho(...)``)."""
    k = 1
    for s in problem.alpha_explicit_species:
        jprint(f"x[{k}] = alpha rho({s})")
        k += 1
    for s in problem.beta_explicit_species:
        jprint(f"x[{k}] = beta rho({s})")
        k += 1
    for s in problem.shared_unknowns:
        jprint(f"x[{k}] = shared {s}")
        k += 1


# ============================================================
# Work setup
# ============================================================

def setup_phase_equilibria_work(problem):
    """The definition in setup_peq.jl (the one Julia uses; setup_phase_work.jl
    holds an older one that SoftDFT never includes, see ``setup_phase_work``)."""
    shared = {}
    rho_mid_init = None
    for eq in problem.equations:
        if isinstance(eq, MidpointDensity):
            rho_mid_init = eq.value[0]
            break
    for s in problem.shared_unknowns:
        if s == "w_lever":
            shared[s] = [0.5]
        elif s == "PsiG":
            shared[s] = [0.0]
        elif s == "rho_mid":
            shared[s] = [1e-6 if rho_mid_init is None else rho_mid_init]
        else:
            shared[s] = [0.0]
    return PhaseEquilibriaWork(np.zeros(n_unknowns(problem)), np.zeros(n_residuals(problem)),
                               shared, False, 0)


# ============================================================
# Top-level setup
# ============================================================

def parse_phase_equilibria_numerics(dataset):
    peq_data = dataset.get("phase_equilibria", {}) or {}
    numerics_data = peq_data.get("numerics", {}) or {}
    return {str(k): float(v) for k, v in numerics_data.items()}


def setup_phase_equilibria(dataset):
    alpha = setup_iLST(dataset)
    beta = copy.deepcopy(alpha)

    apply_phase_initialization_bias(dataset, alpha, beta)

    problem = setup_phase_equilibria_problem(dataset, alpha, beta)
    work = setup_phase_equilibria_work(problem)
    numerics = parse_phase_equilibria_numerics(dataset)

    jprint("\n=== x0 labels ===")
    print_unknown_labels(problem)
    debug_phase_equilibria_initial_state(alpha, beta, problem, work)
    return PhaseEquilibria(alpha, beta, numerics, problem, work)


def debug_phase_equilibria_initial_state(alpha, beta, problem, work):
    jprint("\n=== alpha species densities ===")
    for s in problem.alpha_explicit_species:
        i = species_index(alpha.molsys, s)
        jprint(f"alpha rho({s}) = {julia_str(alpha.bulk.rho.species[i])}")
    jprint("\n=== beta species densities ===")
    for s in problem.beta_explicit_species:
        i = species_index(beta.molsys, s)
        jprint(f"beta rho({s}) = {julia_str(beta.bulk.rho.species[i])}")
    jprint("\n=== shared unknowns (physical values) ===")
    for s in problem.shared_unknowns:
        jprint(f"{s} = {julia_str(work.shared[s][0])}")
