"""Pseudo-arclength continuation of iDFT solutions
(port of NonlinearSolvers/continuation/new_continuation.jl).

The Julia file is ported function by function with the same algorithm, step
control, defaults, printed diagnostics, directory names and CSV format:

* :class:`ContinuationParameter`, :class:`ContinuationResults`
* :func:`get_dft_solution_variables`, :func:`copy_dft_solution`
* :func:`flatten_continuation_state`, :func:`apply_continuation_state`
* :func:`solve_continuation_point`, :func:`initialize_continuation`
* :func:`make_salt_parameter`
* :func:`predict_continuation_state`, :func:`initialize_pac_guess`,
  :func:`objective_pac`, :func:`solve_pac_step`
* :func:`record_continuation_result`, :func:`initialize_continuation_results`,
  :func:`run_pac_continuation`, :func:`write_continuation_summary`
* :func:`update_dft_state` -- the Julia version in new_continuation.jl is the
  same three calls as ``softdft.idft.core.update_dft_state``, which is reused.

The continuation state is ``X = [mu_ex_K, lng_K, Psi, PsiC, lambda]``,
flattened with :func:`softdft.solvers.flatten_solution`.  Because Python
arrays store the non-spatial indices reversed (see PORTING.md), the
row-major flattening visits the entries in the same order as Julia's
column-major one, so ``X`` matches Julia's vector element by element.

Usage, as in Julia::

    p = make_salt_parameter(dataset)
    cont = initialize_continuation(dataset, p, parameter_step=0.05)
    tracker = run_pac_continuation(dataset, p, cont, nsteps=5)

Python additions (not in Julia), see the PORTING.md section "Continuation":

* :func:`make_ph_parameter` -- a :class:`ContinuationParameter` for the pH
  (``pSpecies`` of the proton species), in the style of make_salt_parameter.
* :func:`ph_titration` -- natural-parameter continuation over a list of pH
  values, warm-starting each point from the previous converged fields, that
  writes ``summary_brush_alpha.csv`` (``step,pH,brush_height,alpha``) as read
  by ``validation/scripts/compare_titration.py``.
* :func:`charged_state_fraction` -- the alpha written by ph_titration.
* ``verbose=`` switches on the printing functions (default ``True``, which
  prints what Julia prints).

Differences from Julia:

* Julia's solvers write ``error_log.txt`` in the working directory on every
  call; here only when ``error_file=`` is given (as in softdft.solvers).
* The solvers return a ``SolverResult``; a point or PAC step whose solver
  did not converge gives a ``RuntimeWarning`` (Julia carries on silently,
  and so does this port apart from the warning).  The PAC solver result is
  stored as ``system.pac_solver_result``.
* ``record_continuation_result`` writes into the step directory through
  ``call_analysis(directory=...)`` instead of ``cd``.
* Parameter names are strings (Julia: ``Symbol``); records are
  :class:`ContinuationRecord` objects (Julia: ``NamedTuple``).

Behaviour kept from Julia that users should know about: the PAC corrector
solves the augmented problem by fixed-point (Picard, then Anderson) mixing,
with lambda updated from the arclength condition divided by the tangent's
lambda component.  When the fields change much more than lambda (small
``tangent[-1]``, e.g. ``Psi`` next to charged walls), that update is very
stiff: on python/tests/data/salt_1d.yaml (1D copy of SoftDFT/input.yaml,
walls charged +-0.1) the corrector cycles at an error of about 45 with the
input's mixing (damping 0.05, mixing_max 0.1) and needed mixing_max 5e-4 and
about 1800 iterations to converge.  Without the charged walls it converges
in about 15 iterations.  This port does not change the algorithm.

Not ported: the legacy ``pac_continuation`` in objective_pac.jl and
objective_pac_graft.jl.  Those files are commented out of Julia's includes
(NonlinearSolvers/continuation/Continuation.jl) and do not match the current
``objective_dft``.  Note that ``validation/README.md`` ("Running one
comparison") and the docstring of ``validation/scripts/compare_titration.py``
still tell readers to call ``pac_continuation``, which does not exist in
current Julia; in Python, :func:`ph_titration` writes the file that
compare_titration.py reads.
"""

from __future__ import annotations

import copy
import math
import os
import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .geometry import geometry_system
from .idft.analysis import brush_height, call_analysis, jl_float
from .idft.core import objective_dft, setup_iDFT, solver_dft
from .idft.core import update_dft_state as _update_dft_state
from .ilst import iLST
from .solvers import (AndersonMixing, apply_flat_solution, count_total_entries,
                      flatten_solution, solver_function)
from .yaml_io import load_yaml

__all__ = [
    "ContinuationParameter", "ContinuationResults", "ContinuationRecord",
    "get_dft_solution_variables", "copy_dft_solution",
    "flatten_continuation_state", "apply_continuation_state",
    "solve_continuation_point", "initialize_continuation", "make_salt_parameter",
    "predict_continuation_state", "initialize_pac_guess", "objective_pac",
    "solve_pac_step", "record_continuation_result", "initialize_continuation_results",
    "run_pac_continuation", "write_continuation_summary", "update_dft_state",
    "make_ph_parameter", "ph_titration", "charged_state_fraction", "TitrationResult",
]


def _say(verbose, *parts):
    if verbose:
        print(*parts)


def _jl(x):
    """Julia string interpolation of a number."""
    if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
        return str(int(x))
    return jl_float(x)


def _warn_unconverged(res, what):
    if res is not None and not getattr(res, "converged", True):
        warnings.warn(f"{what}: solver stopped after {int(res)} iterations with error "
                      f"{res.error:.3e} (not converged).", RuntimeWarning, stacklevel=3)


# ============================================================
# Generic continuation parameter
# ============================================================

@dataclass
class ContinuationParameter:
    name: str
    getter: Callable
    setter: Callable      # Julia: setter!
    lower: float
    upper: float


@dataclass
class ContinuationRecord:
    step: int
    lambda_: float        # Julia: lambda
    pac_residual: float
    step_norm: float
    tangent_lambda: float
    directory: str


@dataclass
class ContinuationResults:
    directory: str
    records: list = field(default_factory=list)


# ============================================================
# Model-specific adapter: which arrays are continuation solution variables
# ============================================================

def get_dft_solution_variables(dft_system):
    ex = dft_system.fields.excess
    return (ex.mu_ex_K, ex.lng_K, ex.Psi, ex.PsiC)


def copy_dft_solution(new_system, old_system):
    """Copy the solution variables of ``old_system`` into ``new_system``
    (copy_dft_solution! in Julia)."""
    new_vars = get_dft_solution_variables(new_system)
    old_vars = get_dft_solution_variables(old_system)
    if len(new_vars) != len(old_vars):
        raise ValueError("Number of solution-variable blocks changed.")
    for new, old in zip(new_vars, old_vars):
        if tuple(np.shape(new)) != tuple(np.shape(old)):
            raise ValueError(f"Solution-variable size mismatch: {tuple(np.shape(old))} -> {tuple(np.shape(new))}")
        new[...] = old
    return None


# ============================================================
# X = [solution variables ; lambda]
# ============================================================

def flatten_continuation_state(X, solution_variables, lam):
    n_fields = len(X) - 1
    temp = np.zeros(n_fields)
    flatten_solution(temp, solution_variables)
    X[:n_fields] = temp
    X[-1] = lam
    return None


def apply_continuation_state(solution_variables, lam_ref, X):
    """``lam_ref`` is a one-element array (Julia: a ``Ref``)."""
    n_fields = len(X) - 1
    temp = np.array(X[:n_fields], dtype=float)
    apply_flat_solution(solution_variables, temp)
    lam_ref[0] = X[-1]
    return None


def update_dft_state(dft_system):
    """Densities and their transforms from the current fields
    (update_dft_state! in new_continuation.jl; identical to the iDFT one)."""
    return _update_dft_state(dft_system)


def _build_system(dataset, parameter, lam):
    data = copy.deepcopy(dataset)
    parameter.setter(data, lam)
    bulk_system = iLST(data)
    geometry = geometry_system(data)
    return data, setup_iDFT(data, bulk_system, geometry)


# ============================================================
# Solve ordinary DFT problem at one continuation value
# ============================================================

def solve_continuation_point(dataset, parameter, lam, restart=None, error_file=None):
    data, dft_system = _build_system(dataset, parameter, lam)
    if restart is not None:
        copy_dft_solution(dft_system, restart)
    res = solver_dft(dft_system, error_file=error_file)
    _warn_unconverged(res, f"{parameter.name} = {_jl(lam)}")
    update_dft_state(dft_system)
    return data, dft_system


# ============================================================
# Initialize continuation using two ordinary converged points
# ============================================================

def initialize_continuation(dataset, parameter, lambda0=None, parameter_step=0.05,
                            direction=1, verbose=True):
    """Two converged points ``lambda0`` and ``lambda0 + direction*parameter_step``
    (clamped to the parameter range) and the normalised secant between them.

    Returns a dict with the keys of Julia's NamedTuple (``"λ0"`` and ``"λ1"``
    are spelled ``lambda0`` and ``lambda1``)."""
    direction = float(np.sign(direction))
    if direction == 0:
        raise ValueError("Continuation direction cannot be zero.")

    if lambda0 is None:
        lambda0 = parameter.getter(dataset)
    if not (parameter.lower <= lambda0 <= parameter.upper):
        raise ValueError(f"Initial continuation value {_jl(lambda0)} is outside "
                         f"[{_jl(parameter.lower)}, {_jl(parameter.upper)}].")

    lambda1 = lambda0 + direction * parameter_step
    lambda1 = min(max(lambda1, parameter.lower), parameter.upper)
    if lambda1 == lambda0:
        raise ValueError("Cannot construct second continuation point.")

    _say(verbose)
    _say(verbose, "Initial continuation point:")
    _say(verbose, f"  {parameter.name} = {_jl(lambda0)}")
    data0, system0 = solve_continuation_point(dataset, parameter, lambda0)

    _say(verbose)
    _say(verbose, "Second continuation point:")
    _say(verbose, f"  {parameter.name} = {_jl(lambda1)}")
    data1, system1 = solve_continuation_point(dataset, parameter, lambda1, restart=system0)

    vars0 = get_dft_solution_variables(system0)
    vars1 = get_dft_solution_variables(system1)
    if len(vars0) != len(vars1):
        raise ValueError("Number of solution-variable blocks changed.")
    for x0, x1 in zip(vars0, vars1):
        if tuple(np.shape(x0)) != tuple(np.shape(x1)):
            raise ValueError(f"Solution-variable dimensions changed: {tuple(np.shape(x0))} -> {tuple(np.shape(x1))}")

    n_fields = sum(count_total_entries(v) for v in vars0)
    X0 = np.zeros(n_fields + 1)
    X1 = np.zeros(n_fields + 1)
    flatten_continuation_state(X0, vars0, lambda0)
    flatten_continuation_state(X1, vars1, lambda1)

    secant = X1 - X0
    secant_norm = float(np.linalg.norm(secant))
    if not secant_norm > 0.0:
        raise ValueError("Initial continuation states are identical.")
    tangent = secant / secant_norm
    if np.sign(tangent[-1]) != direction:
        tangent *= -1.0

    _say(verbose)
    _say(verbose, "Continuation initialization complete:")
    _say(verbose, f"  λ0          = {_jl(lambda0)}")
    _say(verbose, f"  λ1          = {_jl(lambda1)}")
    _say(verbose, f"  secant norm = {_jl(secant_norm)}")
    _say(verbose, f"  tangent λ   = {_jl(tangent[-1])}")
    _say(verbose, f"  total size  = {len(X1)}")

    return dict(X0=X0, X1=X1, tangent=tangent, secant_norm=secant_norm,
                lambda0=lambda0, lambda1=lambda1, system0=system0, system1=system1,
                data0=data0, data1=data1)


def _find_species(data, sequence):
    for i, sp in enumerate(data["species"]):
        if sp.get("sequence") == sequence:
            return i
    return None


def make_salt_parameter(dataset=None, cation_sequence="c", anion_sequence="a",
                        lower=-5.0, upper=0.0):
    """``log10`` of the salt concentration (mol/L) as continuation parameter.
    Reads and writes the ``concentration`` entries of both ions."""

    def _indices(data):
        idx_c = _find_species(data, cation_sequence)
        idx_a = _find_species(data, anion_sequence)
        if idx_c is None:
            raise ValueError(f"Could not find salt cation: {cation_sequence}")
        if idx_a is None:
            raise ValueError(f"Could not find salt anion: {anion_sequence}")
        return idx_c, idx_a

    def getter(data):
        idx_c, idx_a = _indices(data)
        # JULIA: a species given by "density" has no "concentration" key and fails here.
        c_cation = data["species"][idx_c]["concentration"]
        c_anion = data["species"][idx_a]["concentration"]
        if not math.isclose(c_cation, c_anion, rel_tol=1e-10, abs_tol=1e-14):
            raise ValueError("Salt ion concentrations are inconsistent: "
                             f"{cation_sequence} = {_jl(c_cation)}, {anion_sequence} = {_jl(c_anion)}")
        if not c_cation > 0.0:
            raise ValueError("Salt concentration must be positive for log10 continuation.")
        return math.log10(c_cation)

    def setter(data, lam):
        idx_c, idx_a = _indices(data)
        concentration = 10.0 ** lam
        data["species"][idx_c]["concentration"] = concentration
        data["species"][idx_a]["concentration"] = concentration
        return None

    return ContinuationParameter("log10_salt", getter, setter, lower, upper)


def predict_continuation_state(X0, X1, ds=None):
    secant = X1 - X0
    secant_norm = float(np.linalg.norm(secant))
    if not secant_norm > 0.0:
        raise ValueError("Cannot construct tangent from identical states.")
    tangent = secant / secant_norm
    if ds is None:
        ds = secant_norm
    X_pred = X1 + ds * tangent
    return dict(X_pred=X_pred, tangent=tangent, ds=ds)


def initialize_pac_guess(dataset, parameter, X_pred):
    lam_pred = float(X_pred[-1])
    data, dft_system = _build_system(dataset, parameter, lam_pred)
    solution_variables = get_dft_solution_variables(dft_system)
    apply_flat_solution(solution_variables, np.array(X_pred[:-1], dtype=float))
    # Mutable one-element array so solver_function can treat lambda as
    # another unknown block.
    cont_var = np.array([lam_pred])
    return dict(data=data, dft_system=dft_system, cont_var=cont_var)


def objective_pac(problem_data):
    """One fixed-point evaluation of the augmented PAC problem.

    Rebuilds the system at the current lambda (bulk solve and setup, every
    iteration, as in Julia), transfers the current iterate, evaluates
    ``objective_dft`` and updates lambda from the arclength condition
    ``t_fields . (X_out - X_k) + t_lambda (lambda - lambda_k) = ds``."""
    current_system, base_dataset, parameter, cont_var, X_k, tangent, ds = problem_data
    lam = float(cont_var[0])

    _, new_system = _build_system(base_dataset, parameter, lam)
    copy_dft_solution(new_system, current_system)

    updated_vars = objective_dft((new_system.bulk_system, new_system.geometry, new_system.fields,
                                  new_system.functionals, new_system.coulomb))

    n_fields = len(X_k) - 1
    X_out = np.zeros(n_fields)
    flatten_solution(X_out, updated_vars)

    t_fields = tangent[:-1]
    t_lambda = tangent[-1]
    if not abs(t_lambda) > 1e-12:
        raise ValueError("PAC tangent has nearly zero parameter component.")
    field_projection = float(np.dot(t_fields, X_out - X_k[:-1]))
    updated_lambda = X_k[-1] + (ds - field_projection) / t_lambda
    return (*updated_vars, np.array([updated_lambda]))


def solve_pac_step(dataset, parameter, X0, X1, ds=None, error_file=None, verbose=True):
    # predictor
    pred = predict_continuation_state(X0, X1, ds=ds)
    X_pred, tangent, ds = pred["X_pred"], pred["tangent"], pred["ds"]

    _say(verbose)
    _say(verbose, "PAC predictor:")
    _say(verbose, "  lambda current   = " + _jl(X1[-1]))
    _say(verbose, "  lambda predicted = " + _jl(X_pred[-1]))
    _say(verbose, "  ds               = " + _jl(ds))

    guess = initialize_pac_guess(dataset, parameter, X_pred)
    dft_system = guess["dft_system"]
    cont_var = guess["cont_var"]

    solution_variables = get_dft_solution_variables(dft_system)
    cont_solution = (*solution_variables, cont_var)
    problem_data = (dft_system, dataset, parameter, cont_var, X1, tangent, ds)

    res = solver_function(AndersonMixing(), problem_data, objective_pac, cont_solution,
                          dft_system.numerics, error_file=error_file)
    _warn_unconverged(res, "PAC corrector")

    corrected_vars = get_dft_solution_variables(dft_system)
    X_new = np.zeros(len(X1))
    flatten_continuation_state(X_new, corrected_vars, cont_var[0])

    _say(verbose)
    _say(verbose, "PAC corrected point:")
    _say(verbose, "  lambda = " + _jl(X_new[-1]))

    # Rebuild the physical system at the corrected parameter, copy the
    # converged PAC fields and reconstruct densities from them.
    lam_corrected = float(cont_var[0])
    final_data, final_system = _build_system(dataset, parameter, lam_corrected)
    copy_dft_solution(final_system, dft_system)
    update_dft_state(final_system)
    final_system.pac_solver_result = res

    corrected_vars = get_dft_solution_variables(final_system)
    X_new = np.zeros(len(X1))
    flatten_continuation_state(X_new, corrected_vars, lam_corrected)

    return dict(X=X_new, system=final_system, dataset=final_data, tangent=tangent, ds=ds)


def record_continuation_result(tracker, dft_system, *, step, lam, pac_residual=math.nan,
                               step_norm=math.nan, tangent_lambda=math.nan):
    """Write the iDFT analysis files of an accepted point into
    ``tracker.directory/step_%04d_lambda_%+.8f`` and store its metadata
    (record_continuation_result! in Julia)."""
    folder_name = "step_%04d_lambda_%+.8f" % (step, lam)
    step_directory = os.path.join(tracker.directory, folder_name)
    os.makedirs(step_directory, exist_ok=True)
    call_analysis(dft_system, directory=step_directory)
    tracker.records.append(ContinuationRecord(step, lam, pac_residual, step_norm,
                                              tangent_lambda, step_directory))
    return None


def initialize_continuation_results(parameter, base_directory="continuation_results"):
    directory = os.path.join(base_directory, str(parameter.name))
    os.makedirs(directory, exist_ok=True)
    return ContinuationResults(directory, [])


def run_pac_continuation(dataset, parameter, cont, nsteps=5, ds=None,
                         base_directory="continuation_results", error_file=None, verbose=True):
    """``nsteps`` PAC steps from the two points of :func:`initialize_continuation`
    (``ds`` defaults to ``cont["secant_norm"]``, as in Julia).  Every accepted
    point, the two initial ones included (steps 0 and 1), is analysed in its own
    directory, and ``continuation_summary.csv`` is written at the end."""
    if ds is None:
        ds = cont["secant_norm"]

    # Only two full continuation states are retained
    X_prev = cont["X0"].copy()
    X_curr = cont["X1"].copy()

    tracker = initialize_continuation_results(parameter, base_directory=base_directory)
    _say(verbose)
    _say(verbose, "Continuation results directory:")
    _say(verbose, tracker.directory)

    record_continuation_result(tracker, cont["system0"], step=0, lam=cont["lambda0"])
    record_continuation_result(tracker, cont["system1"], step=1, lam=cont["lambda1"],
                               step_norm=cont["secant_norm"], tangent_lambda=cont["tangent"][-1])

    for step in range(2, nsteps + 2):
        pac = solve_pac_step(dataset, parameter, X_prev, X_curr, ds=ds,
                             error_file=error_file, verbose=verbose)
        X_new = pac["X"]
        pac_residual = float(np.dot(pac["tangent"], X_new - X_curr)) - pac["ds"]
        actual_step = float(np.linalg.norm(X_new - X_curr))
        lam = float(X_new[-1])

        _say(verbose)
        _say(verbose, "========================================")
        _say(verbose, f"PAC step {step}")
        _say(verbose, "========================================")
        _say(verbose, "lambda            = " + _jl(lam))
        _say(verbose, "PAC residual      = " + _jl(pac_residual))
        _say(verbose, "actual step norm  = " + _jl(actual_step))

        record_continuation_result(tracker, pac["system"], step=step, lam=lam,
                                   pac_residual=pac_residual, step_norm=actual_step,
                                   tangent_lambda=pac["tangent"][-1])
        # Full DFT systems from old points are not retained.
        X_prev = X_curr
        X_curr = X_new

    write_continuation_summary(tracker)
    return tracker


def write_continuation_summary(tracker):
    """``continuation_summary.csv`` with Julia's number printing (``NaN``,
    ``-1.0``, ``1.0e-5``)."""
    filename = os.path.join(tracker.directory, "continuation_summary.csv")
    with open(filename, "w") as io:
        io.write("step,lambda,pac_residual,step_norm,tangent_lambda,directory\n")
        for r in tracker.records:
            io.write(",".join([_jl(r.step), _jl(r.lambda_), _jl(r.pac_residual),
                               _jl(r.step_norm), _jl(r.tangent_lambda), str(r.directory)]) + "\n")
    return None


# ============================================================
# Python additions: pH parameter and titration
# ============================================================

def _neutralisation_partners(data, proton):
    """Species paired with ``proton`` in a two-species reaction whose
    coefficients have the same sign (water autoionisation, Y + Z)."""
    out = []
    for rxn in data.get("reactions") or []:
        sp, co = list(rxn.get("species", [])), list(rxn.get("coeffs", []))
        if len(sp) == 2 and proton in sp and len(co) == 2 and co[0] * co[1] > 0:
            out.append(sp[1] if sp[0] == proton else sp[0])
    return out


def make_ph_parameter(dataset=None, species="Y", lower=0.0, upper=14.0):
    """(Python addition.)  The ``pSpecies`` of the proton species as
    continuation parameter, in the style of :func:`make_salt_parameter`.

    The setter writes ``pSpecies`` of ``species`` and removes what would
    conflict with it or go stale: a ``density``/``concentration`` entry of the
    proton species (the parser rejects both together), and an explicit
    ``pSpecies`` of its partner in a neutralisation reaction (``Y + Z``, pK
    14), which the molecular-system setup then derives from the new pH as in
    Julia's assign_delta_muH.  Everything else that depends on the pH
    (``delta_muH`` of the charge states, bulk densities) is derived by the
    setup itself when the system is rebuilt."""
    name = "pH" if species == "Y" else f"p{species}"

    def _index(data):
        idx = _find_species(data, species)
        if idx is None:
            raise ValueError(f"Could not find proton species: {species}")
        return idx

    def getter(data):
        sp = data["species"][_index(data)]
        if "pSpecies" in sp:
            return float(sp["pSpecies"])
        c = sp.get("concentration", 0.0)
        if c and c > 0.0:
            return -math.log10(c)
        raise ValueError(f"Species {species} has neither 'pSpecies' nor a positive 'concentration'.")

    def setter(data, lam):
        sp = data["species"][_index(data)]
        if sp.get("adjustable", False):
            raise ValueError(f"Species {species} is adjustable; it cannot carry a pSpecies.")
        sp.pop("density", None)
        sp.pop("concentration", None)
        sp["pSpecies"] = float(lam)
        for partner in _neutralisation_partners(data, species):
            j = _find_species(data, partner)
            if j is not None:
                data["species"][j].pop("pSpecies", None)
        return None

    return ContinuationParameter(name, getter, setter, lower, upper)


def charged_state_fraction(dft_system, species_index):
    """(Python addition.)  Average over the multistate segments of species
    ``species_index`` of the fraction of that segment in a charged state
    (nonzero valence).  For an A/B acid this equals
    ``softdft.idft.analysis.degree_of_ionization`` and the ``avg`` line of
    total_state_fractions_*.txt."""
    from . import backend as B
    cfg = dft_system.bulk_system.molsys.configurations[species_index]
    val = dft_system.bulk_system.molsys.properties.monomers["valences"]
    rho = B.to_numpy(dft_system.fields.rho_K.segments[species_index])
    vals = []
    for s, fam in enumerate(cfg.state_family):
        if len(fam) == 1:
            continue
        loc = [float(rho[s, li].sum()) for li in range(len(fam))]
        tot = sum(loc)
        q = sum(v for v, st in zip(loc, fam) if abs(val[st]) > 0.0)
        vals.append(q / tot if tot > 0 else 0.0)
    return float(np.mean(vals)) if vals else math.nan


def _polymer_index(molsys, dataset, polymer):
    names = molsys.properties.species.species
    if polymer is not None:
        if isinstance(polymer, int):
            return polymer
        return names.index(polymer)
    for i, sp in enumerate(dataset["species"]):
        if "fixed" in sp:
            return i
    for i, cfg in enumerate(molsys.configurations):
        if any(len(f) > 1 for f in cfg.state_family):
            return i
    raise ValueError("No polymer species found (no fixed segment and no multistate segment).")


@dataclass
class TitrationResult:
    """(Python addition.)  Rows of summary_brush_alpha.csv and run details."""
    rows: list            # (step, pH, brush_height, alpha)
    converged: list       # solver converged at each point
    iterations: list
    summary_file: str
    polymer: str
    system: object = None  # the last solved system


def ph_titration(input_or_path, ph_values, output_dir, species="Y", polymer=None,
                 lower=0.0, upper=14.0, drop_coul=False, write_analysis=True,
                 mark_unconverged=True, error_file=None, verbose=True):
    """(Python addition.)  iDFT at each pH of ``ph_values``, in the order given.

    Natural-parameter continuation: every point is rebuilt at its pH and
    starts from the converged fields of the previous point
    (:func:`solve_continuation_point` with ``restart=``).  PAC
    (:func:`run_pac_continuation`) is not used because it steps in arclength
    and does not land on prescribed pH values.

    Writes ``output_dir/summary_brush_alpha.csv`` with header
    ``step,pH,brush_height,alpha`` (values ``%.12g``), the format read by
    ``validation/scripts/compare_titration.py``.  ``brush_height`` is
    :func:`softdft.idft.analysis.brush_height` of the polymer (2 <z>, in the
    input's length unit) and ``alpha`` its :func:`charged_state_fraction`.
    With ``write_analysis`` each point's analysis files go to
    ``output_dir/step_%04d_lambda_%+.8f`` (as record_continuation_result) and
    ``output_dir/continuation_summary.csv`` is written as well.  With
    ``mark_unconverged``, points whose solver did not converge get ``nan``
    for brush_height and alpha (the reader drops them).

    ``drop_coul``: Julia registers no ``coul`` functional (Coulomb is always
    added through the Poisson solve), so an input whose ``model`` list holds
    ``coul`` -- e.g. validation/inputs/review_brush_*.yaml -- fails in Julia's
    iLST/iDFT setup, and by default here too.  ``drop_coul=True`` removes
    ``coul`` from the model list first, with a warning.
    """
    dataset = load_yaml(input_or_path) if isinstance(input_or_path, (str, os.PathLike)) \
        else copy.deepcopy(input_or_path)
    if drop_coul:
        models = dataset.get("model")
        mlist = [models] if isinstance(models, str) else list(models or [])
        if "coul" in mlist:
            warnings.warn("Removing 'coul' from the model list: Julia registers no 'coul' "
                          "functional (Coulomb interactions are always included through the "
                          "Poisson solve), so iLST/iDFT setup would fail on it.",
                          UserWarning, stacklevel=2)
            dataset["model"] = [m for m in mlist if m != "coul"]

    parameter = make_ph_parameter(dataset, species=species, lower=lower, upper=upper)
    ph_values = [float(p) for p in ph_values]
    for p in ph_values:
        if not (lower <= p <= upper):
            raise ValueError(f"pH {p} is outside [{lower}, {upper}].")

    os.makedirs(output_dir, exist_ok=True)
    tracker = ContinuationResults(str(output_dir), [])
    rows, conv, iters = [], [], []
    prev = None
    summary = os.path.join(str(output_dir), "summary_brush_alpha.csv")
    # Written point by point, so a long sweep keeps the points it has finished.
    sfh = open(summary, "w")
    sfh.write("step,pH,brush_height,alpha\n")
    sfh.flush()
    poly_name = None
    for step, ph in enumerate(ph_values):
        _say(verbose, f"pH titration step {step}: {parameter.name} = {_jl(ph)}")
        _, system = solve_continuation_point(dataset, parameter, ph, restart=prev,
                                             error_file=error_file)
        res = system.solver_result
        ok = bool(getattr(res, "converged", True))
        molsys = system.bulk_system.molsys
        pi = _polymer_index(molsys, dataset, polymer)
        poly_name = molsys.properties.species.species[pi]
        h = brush_height(system, filename=None).get(poly_name, math.nan)
        alpha = charged_state_fraction(system, pi)
        if mark_unconverged and not ok:
            h, alpha = math.nan, math.nan
        rows.append((step, ph, h, alpha))
        sfh.write("%d,%.12g,%.12g,%.12g\n" % (step, ph, h, alpha))
        sfh.flush()
        conv.append(ok)
        iters.append(int(res) if res is not None else 0)
        if write_analysis:
            record_continuation_result(tracker, system, step=step, lam=ph)
        prev = system

    sfh.close()
    if write_analysis:
        write_continuation_summary(tracker)
    return TitrationResult(rows, conv, iters, summary, poly_name, prev)
