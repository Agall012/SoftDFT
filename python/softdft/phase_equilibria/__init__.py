"""Two-phase bulk coexistence and binodal tracing (port of SoftDFT/src/phase_equilibria/).

``phase_equilibria(input)`` sets up two iLST bulk phases from a YAML input,
solves the coexistence conditions with a damped Newton method and traces the
binodal by natural-parameter continuation in the one fixed density, writing
``binodal_6.0.csv`` (or ``save_file``) in Julia's CSV format.

Module map (Julia file -> Python module):

=================================================  ==========================
structures/PhaseEquations.jl, PhaseProblem.jl,     ``structures``
PhaseWork.jl, PhaseEquilibria.jl
setup/setup_peq.jl                                 ``setup_peq``
setup/setup_phase_work.jl (not included in Julia)  ``setup_phase_work``
setup/species_equations.jl (not included)          ``species_equations``
evaluation/eval_phase_equilibria.jl                ``eval_phase_equilibria``
evaluation/pack_work.jl                            ``pack_work``
evaluation/solver_peq.jl                           ``solver_peq``
evaluation/solve_phase_equalibria.jl (not incl.)   ``solve_phase_equalibria``
evaluation/draw_phase_diagram.jl                   ``draw_phase_diagram``
phase_equilibria.jl                                this file
=================================================  ==========================

Julia's ``f!`` names drop the ``!`` (``solve_phase_equilibria!`` ->
``solve_phase_equilibria``).  Where Julia defines a function in two included
files, the package exports the definition Julia uses (see the docstrings of
``apply_phase_equilibria_fixed_densities``, ``logistic`` and
``setup_phase_equilibria_work``).  Call ``set_verbose(False)`` (``from
softdft.phase_equilibria import set_verbose``) to silence the progress output
that Julia prints.  As with ``molecular_system``, the top-level name
``softdft.phase_equilibria`` is the function; import from the subpackage for
everything else.
"""

from __future__ import annotations

from ..yaml_io import load_yaml
from . import _jlformat
from ._jlformat import julia_float_str, julia_str
from .draw_phase_diagram import (binodal_header, binodal_row, continue_binodal,
                                 get_fixed_density_equation, get_fixed_density_info,
                                 get_fixed_phase, predict_next_x, set_fixed_density_alpha,
                                 set_fixed_density_beta, update_lever_rule_totals)
from .eval_phase_equilibria import (eval_phase_equilibria_residual, get_shared_unknown_value,
                                    species_density_in_phase)
from .pack_work import (apply_phase_equilibria_fixed_densities, check_phase_equilibria_unknowns,
                        logistic, pack_phase_equilibria_unknowns, pack_shared_unknown,
                        unpack_phase_equilibria_unknowns, unpack_shared_unknown)
from .setup_peq import (apply_phase_initialization_bias, build_species_phase_equations,
                        check_phase_equilibria_problem, check_species_exists,
                        debug_phase_equilibria_initial_state, get_phase_fixed_value,
                        get_species_density, parse_phase_equilibria_numerics,
                        parse_symbol_vector, print_unknown_labels, setup_phase_equilibria,
                        setup_phase_equilibria_problem, setup_phase_equilibria_work,
                        species_init_bias, species_phase_role, target_mu_from_pSpecies)
from .solver_peq import (finite_difference_jacobian, print_active_residual_labels,
                         solve_phase_equilibria)
from .structures import (AbstractPhaseEquation, ChargeNeutralityAlpha, ChargeNeutralityBeta,
                         EqualOverallTotals, FixedDensityAlpha, FixedDensityBeta, LeverRule,
                         MidpointDensity, MidpointRatio, MuEqual, MuFixedAlpha, MuFixedBeta,
                         PhaseEquilibria, PhaseEquilibriaProblem, PhaseEquilibriaWork,
                         PressureEqual, n_residuals, n_unknowns, species_index)

#: Julia's phase_equilibria() hard-codes these.
DEFAULT_DS = 0.001
DEFAULT_NSTEPS = 100
DEFAULT_FILENAME = "binodal_6.0.csv"


def set_verbose(flag: bool):
    """Turn the Julia-style progress printing on or off."""
    _jlformat.VERBOSE = bool(flag)


def phase_equilibria(source, save_file=None):
    """Julia's three ``phase_equilibria`` methods.

    * ``phase_equilibria(input_file)``: load the YAML, set up, solve the first
      point, trace the binodal into ``binodal_6.0.csv``.
    * ``phase_equilibria(input_file, save_file)``: the same, writing ``save_file``.
    * ``phase_equilibria(coexistence)``: trace from an already solved
      :class:`PhaseEquilibria` into ``binodal_6.0.csv``.

    ``source`` may also be an already loaded input ``dict`` (Python addition).
    Returns the :class:`PhaseEquilibria`.

    JULIA: ``ds = 0.001``, ``nsteps = 100`` and the output name
    ``binodal_6.0.csv`` are hard-coded, whatever the input file says.
    JULIA: the result of the first solve is not checked; a non-converged first
    point is written as step 0 (check ``coexistence.work.converged``).
    """
    if isinstance(source, PhaseEquilibria):
        # Julia's PhaseEquilibria method takes no save file and always writes
        # binodal_6.0.csv; save_file here is a Python addition.
        filename = DEFAULT_FILENAME if save_file is None else save_file
        continue_binodal(source, ds=DEFAULT_DS, nsteps=DEFAULT_NSTEPS,
                         solve_fun=solve_phase_equilibria, filename=filename)
        return source

    dataset = load_yaml(source) if isinstance(source, str) else source
    coexistence = setup_phase_equilibria(dataset)
    solve_phase_equilibria(coexistence)
    continue_binodal(coexistence, ds=DEFAULT_DS, nsteps=DEFAULT_NSTEPS,
                     solve_fun=solve_phase_equilibria,
                     filename=DEFAULT_FILENAME if save_file is None else save_file)
    return coexistence


__all__ = [
    "phase_equilibria", "set_verbose", "julia_str", "julia_float_str",
    "setup_phase_equilibria", "setup_phase_equilibria_problem", "setup_phase_equilibria_work",
    "parse_phase_equilibria_numerics", "apply_phase_initialization_bias",
    "build_species_phase_equations", "check_phase_equilibria_problem", "check_species_exists",
    "debug_phase_equilibria_initial_state", "get_phase_fixed_value", "get_species_density",
    "parse_symbol_vector", "print_unknown_labels", "species_init_bias", "species_phase_role",
    "target_mu_from_pSpecies",
    "solve_phase_equilibria", "finite_difference_jacobian", "print_active_residual_labels",
    "eval_phase_equilibria_residual", "get_shared_unknown_value", "species_density_in_phase",
    "apply_phase_equilibria_fixed_densities", "check_phase_equilibria_unknowns", "logistic",
    "pack_phase_equilibria_unknowns", "unpack_phase_equilibria_unknowns",
    "pack_shared_unknown", "unpack_shared_unknown",
    "continue_binodal", "update_lever_rule_totals", "predict_next_x", "binodal_header",
    "binodal_row", "get_fixed_density_equation", "get_fixed_density_info", "get_fixed_phase",
    "set_fixed_density_alpha", "set_fixed_density_beta",
    "AbstractPhaseEquation", "EqualOverallTotals", "MuEqual", "MuFixedAlpha", "MuFixedBeta",
    "PressureEqual", "ChargeNeutralityAlpha", "ChargeNeutralityBeta", "LeverRule",
    "FixedDensityAlpha", "FixedDensityBeta", "MidpointDensity", "MidpointRatio",
    "PhaseEquilibriaProblem", "PhaseEquilibriaWork", "PhaseEquilibria",
    "n_unknowns", "n_residuals", "species_index",
]
