"""Binodal continuation (port of phase_equilibria/evaluation/draw_phase_diagram.jl).

``continue_binodal(peq, ds=..., nsteps=..., solve_fun=..., filename=...)``
traces the binodal by stepping the one fixed density (the control) and
re-solving, and writes one CSV row per accepted point in the Julia format:

``step,control,ds,niters,alpha_species_1..N,beta_species_1..N,
alpha_beads_1..M,beta_beads_1..M,species_norm_diff,beads_norm_diff,P_alpha,P_beta,PsiG``

Column numbers are 1-based, as in Julia; species follow the input order and
beads the molecular system's monomer order.  Numbers are printed the way
Julia prints them (``1.0e-5``), so files can be compared line by line.
"""

from __future__ import annotations

import numpy as np

from ._jlformat import jprint, julia_str
from .pack_work import pack_phase_equilibria_unknowns, unpack_phase_equilibria_unknowns
from .structures import FixedDensityAlpha, FixedDensityBeta, LeverRule, species_index


def set_fixed_density_alpha(peq, species, value):
    found = False
    for eq in peq.problem.equations:
        if isinstance(eq, FixedDensityAlpha) and eq.species == species:
            eq.value[0] = value
            found = True
    if not found:
        raise KeyError(f"No FixedDensityAlpha equation found for species {species}")
    return None


def set_fixed_density_beta(peq, species, value):
    found = False
    for eq in peq.problem.equations:
        if isinstance(eq, FixedDensityBeta) and eq.species == species:
            eq.value[0] = value
            found = True
    if not found:
        raise KeyError(f"No FixedDensityBeta equation found for species {species}")
    return None


def get_fixed_density_equation(peq):
    eqs = [eq for eq in peq.problem.equations if isinstance(eq, (FixedDensityAlpha, FixedDensityBeta))]
    if len(eqs) != 1:
        raise ValueError(f"Expected exactly one fixed-density equation, found {len(eqs)}.")
    return eqs[0]


def get_fixed_phase(obj):
    """Julia's three ``get_fixed_phase`` methods: an equation or a PhaseEquilibria."""
    if isinstance(obj, FixedDensityAlpha):
        return "alpha"
    if isinstance(obj, FixedDensityBeta):
        return "beta"
    return get_fixed_phase(get_fixed_density_equation(obj))


def get_fixed_density_info(peq):
    eq = get_fixed_density_equation(peq)
    return eq.species, get_fixed_phase(eq), eq.value[0]


def binodal_header(nspecies, nbeads):
    cols = ["step", "control", "ds", "niters"]
    cols += [f"alpha_species_{i}" for i in range(1, nspecies + 1)]
    cols += [f"beta_species_{i}" for i in range(1, nspecies + 1)]
    cols += [f"alpha_beads_{i}" for i in range(1, nbeads + 1)]
    cols += [f"beta_beads_{i}" for i in range(1, nbeads + 1)]
    cols += ["species_norm_diff", "beads_norm_diff", "P_alpha", "P_beta", "PsiG"]
    return ",".join(cols)


def binodal_row(step, control, ds, niters, peq):
    a_s = peq.alpha.bulk.rho.species
    b_s = peq.beta.bulk.rho.species
    a_b = peq.alpha.bulk.rho.beads
    b_b = peq.beta.bulk.rho.beads
    row = [int(step), float(control), float(ds), int(niters),
           *map(float, a_s), *map(float, b_s), *map(float, a_b), *map(float, b_b),
           float(np.linalg.norm(a_s - b_s)), float(np.linalg.norm(a_b - b_b)),
           float(peq.alpha.bulk.Pressure[0]), float(peq.beta.bulk.Pressure[0]),
           float(peq.alpha.bulk.Psi[0])]
    return ",".join(julia_str(v) for v in row)


def predict_next_x(x_pred, history, control_next):
    """Constant (1 point), secant (2 points) or quadratic Lagrange (last 3
    points) extrapolation of x in the control; writes ``x_pred`` in place."""
    nhist = len(history)
    if nhist == 0:
        raise ValueError("History is empty.")
    if nhist == 1:
        x_pred[:] = history[-1]["x"]
        return
    if nhist == 2:
        c_prev = history[-2]["control"]
        c_curr = history[-1]["control"]
        x_prev = history[-2]["x"]
        x_curr = history[-1]["x"]
        dc = c_curr - c_prev
        if abs(dc) < 1e-14:
            x_pred[:] = x_curr
        else:
            scale = (control_next - c_curr) / dc
            x_pred[:] = x_curr + scale * (x_curr - x_prev)
        return
    c0, c1, c2 = (history[-3]["control"], history[-2]["control"], history[-1]["control"])
    x0, x1, x2 = (history[-3]["x"], history[-2]["x"], history[-1]["x"])
    if not abs(c1 - c0) > 1e-14:
        raise ValueError("Repeated control values in quadratic predictor.")
    if not abs(c2 - c1) > 1e-14:
        raise ValueError("Repeated control values in quadratic predictor.")
    if not abs(c2 - c0) > 1e-14:
        raise ValueError("Repeated control values in quadratic predictor.")
    l0 = ((control_next - c1) * (control_next - c2)) / ((c0 - c1) * (c0 - c2))
    l1 = ((control_next - c0) * (control_next - c2)) / ((c1 - c0) * (c1 - c2))
    l2 = ((control_next - c0) * (control_next - c1)) / ((c2 - c0) * (c2 - c1))
    x_pred[:] = l0 * x0 + l1 * x1 + l2 * x2


def project_predictor(x):
    # (Julia: the positivity projection is commented out.)
    return None


def _set_control(peq, species, phase, control):
    if phase == "alpha":
        set_fixed_density_alpha(peq, species, control)
    elif phase == "beta":
        set_fixed_density_beta(peq, species, control)
    else:
        raise ValueError("phase must be :alpha or :beta")


def _history_entry(peq, control):
    return {
        "control": control,
        "alpha_species": peq.alpha.bulk.rho.species.copy(),
        "beta_species": peq.beta.bulk.rho.species.copy(),
        "alpha_beads": peq.alpha.bulk.rho.beads.copy(),
        "beta_beads": peq.beta.bulk.rho.beads.copy(),
        "x": peq.work.x.copy(),
        # Python addition: whether the solve that produced this point converged.
        "converged": bool(peq.work.converged),
    }


def continue_binodal(peq, *, ds, nsteps, solve_fun, filename="binodal.csv",
                     ds_min=1e-5, ds_max=5e-2, trivial_tol=1e-6, max_step_retries=8):
    """Julia ``continue_binodal!``.  Returns the history: a list of dicts with
    the Julia NamedTuple fields (``control``, ``alpha_species``,
    ``beta_species``, ``alpha_beads``, ``beta_beads``, ``x``) plus
    ``converged`` (Python addition).

    The starting point (the current state of ``peq``) is assumed converged
    and is written as step 0 with ``niters = peq.work.iter``.

    JULIA: a step counts as successful whenever ``solve_fun`` does not raise;
    a solve that hit ``max_iter`` without converging is accepted, written to
    the file and used by the predictor (the history's ``converged`` field
    records it here).
    JULIA: natural-parameter continuation in the control density; it cannot
    go round the fold at the critical point, where the trace ends through the
    failure / trivial-branch counter.
    JULIA: ``counter`` counts failures over the whole trace and is never reset;
    more than 5 failures in total stop the trace, even if they were far apart.
    JULIA: ``ds`` only shrinks (x0.25 per failure); the adaptive growth up to
    ``ds_max`` is commented out, so ``ds_max`` is unused.
    JULIA: exceeding ``max_step_retries`` raises an error (the file keeps the
    rows written so far).
    Python: ``except Exception`` stands in for Julia's catch-all ``catch``, so
    KeyboardInterrupt is not swallowed.  Some numerical failures that throw in
    Julia (e.g. ``log`` of a negative number inside NumPy code) give NaN with
    a warning in Python instead, and are then not caught as a failed step.
    """
    history = []
    nspecies = len(peq.alpha.bulk.rho.species)
    nbeads = len(peq.alpha.bulk.rho.beads)

    species, phase, start_value = get_fixed_density_info(peq)

    stop_now = False
    with open(filename, "w") as io:
        io.write(binodal_header(nspecies, nbeads) + "\n")
        io.flush()

        # Assume the initial point is already converged
        pack_phase_equilibria_unknowns(peq)
        history.append(_history_entry(peq, start_value))
        io.write(binodal_row(0, start_value, ds, peq.work.iter, peq) + "\n")
        io.flush()

        control = start_value
        counter = 0
        for step in range(1, nsteps + 1):
            step_success = False
            retry_count = 0
            while not step_success:
                retry_count += 1
                if retry_count > max_step_retries:
                    raise RuntimeError(f"Step {step} failed too many times.")

                control_trial = control + ds
                _set_control(peq, species, phase, control_trial)

                predict_next_x(peq.work.x, history, control_trial)
                project_predictor(peq.work.x)
                unpack_phase_equilibria_unknowns(peq, peq.work.x)

                try:
                    solve_fun(peq)
                    success = True
                except Exception:
                    jprint(f"Step {step} failed at control = {julia_str(control_trial)} with ds = {julia_str(ds)}")
                    success = False

                if not success:
                    counter += 1
                    ds *= 0.25
                    jprint(f"Reducing ds to {julia_str(ds)} and retrying.")
                    if ds < ds_min or counter > 5:
                        jprint("Stopping: ds fell below ds_min near the critical/trivial branch.")
                        stop_now = True
                        break
                    continue

                niters = peq.work.iter
                species_sep = peq.alpha.bulk.rho.species - peq.beta.bulk.rho.species
                beads_sep = peq.alpha.bulk.rho.beads - peq.beta.bulk.rho.beads

                # Phases that have nearly merged count as an overstep toward the trivial branch.
                if np.linalg.norm(species_sep) < trivial_tol or np.linalg.norm(beads_sep) < trivial_tol:
                    counter += 1
                    jprint(f"Step {step} got too close to the merged/trivial branch; reducing step size.")
                    jprint(f"species separation = {species_sep}")
                    jprint(f"beads separation   = {beads_sep}")
                    jprint(f"Reducing ds from {julia_str(ds)} to {julia_str(0.25 * ds)} and retrying.")
                    ds *= 0.25
                    if ds < ds_min or counter > 5:
                        jprint("Stopping: ds fell below ds_min near the critical/trivial branch.")
                        stop_now = True
                        break
                    continue

                pack_phase_equilibria_unknowns(peq)
                history.append(_history_entry(peq, control_trial))
                io.write(binodal_row(step, control_trial, ds, niters, peq) + "\n")
                io.flush()

                jprint(f"step {step} converged, control = {julia_str(control_trial)}, "
                       f"ds = {julia_str(ds)}, niters = {niters}")

                # Move the lever-rule totals to the current midpoint (w_lever ~ 0.5)
                update_lever_rule_totals(peq)

                control = control_trial
                step_success = True

            if stop_now:
                break
    return history


def update_lever_rule_totals(peq):
    """Julia ``update_lever_rule_totals!``: for each lever symbol, reset the
    reference species' total to the alpha/beta midpoint and rescale the other
    totals of the group by their current ratios.  No-op without LeverRule."""
    groups = {}
    for eq in peq.problem.equations:
        if isinstance(eq, LeverRule):
            groups.setdefault(eq.lever_symbol, []).append(eq)
    if not groups:
        return None
    for _sym, eqs in groups.items():
        ref_eq = eqs[0]
        ref_species = ref_eq.species
        ref_total = ref_eq.total_density[0]
        if abs(ref_total) < 1e-14:
            continue
        ratios = {eq.species: eq.total_density[0] / ref_total for eq in eqs}
        ia = species_index(peq.alpha.molsys, ref_species)
        ib = species_index(peq.beta.molsys, ref_species)
        ref_total_new = 0.5 * (peq.alpha.bulk.rho.species[ia] + peq.beta.bulk.rho.species[ib])
        for eq in eqs:
            eq.total_density[0] = ratios[eq.species] * ref_total_new
    return None
