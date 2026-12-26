"""SCMF evaluation: objective, solver loop and analysis (port of
SoftMC/scmf/evaluation/).

* ``get_scmf_fields``             -> objective/functions/get_scmf_fields.jl
* ``eval_electroneutrality``      -> objective/functions/eval_electroneutrality.jl
* ``eval_mu_functional``          -> objective/functions/eval_mu_functional.jl
* ``objective_scmf``              -> objective/objective_scmf.jl
* ``solver_scmf``                 -> objective/solver_scmf.jl
* ``call_analysis``,
  ``update_excess_field``         -> analysis/analysis.jl
* ``update_spatial_structures``   -> analysis/update_spatial_structures.jl
* ``report_config``               -> analysis/report_config.jl
* ``collect_result``              -> analysis/collect_result.jl
* ``eval_singlechainmeanfield``   -> eval_scmf.jl

Where SoftMC calls iDFT functions (``solver_dft``, ``eval_rho_hat!``,
``update_spatial_structures!``, ``call_analysis``) the Python iDFT port is used.

Output files (written in the working directory, or in ``output_dir`` when
given): ``end_to_end_data.txt``, ``configuration_out.txt`` and the iDFT
analysis files, in Julia's formats (1-based bead and state numbers, Julia
float formatting).

JULIA (inherited through the iDFT port, not a SoftMC switch): the iDFT
``eval_spatial_density!`` zeroes the segment densities of *every* species,
the simulated ones included, before it recomputes the analytical ones.  So
inside each ``solver_dft`` call the simulated chains add nothing to
``rho_beads``, the Poisson equation or the iDFT functionals; they act on the
other species only through ``mu_sim_hat``.  The final ``call_analysis`` runs
``solver_dft`` after copying the averaged profiles in, so the written
``rho_segments_*`` / ``rho_beads_K`` files carry no simulated-chain density;
``scmf_system.densityfield`` holds the run average.
"""

from __future__ import annotations

import math
import os
import time
from contextlib import contextmanager

import numpy as np

from .. import backend as B
from .. import compat
from ..idft.analysis import call_analysis as idft_call_analysis
from ..idft.analysis import jl_float
from ..idft.core import _species_number_and_charge, eval_rho_hat, solver_dft
from ..ilst.structures import SimulationEval
from .moves import configurational_mc
from .setup import rebuild_profiles


@contextmanager
def _in_dir(directory):
    if directory is None:
        yield
        return
    old = os.getcwd()
    os.makedirs(directory, exist_ok=True)
    os.chdir(directory)
    try:
        yield
    finally:
        os.chdir(old)


# ---------------------------------------------------------------------------
# get_scmf_fields.jl
# ---------------------------------------------------------------------------

def get_scmf_fields(dft_system, lambda_K, functionals):
    """One-body field seen by the simulated beads, then each functional's
    two-body terms (weighted densities for the Monte Carlo energy)."""
    xp = B.xp
    bulk_system, geometry, fields = dft_system.bulk_system, dft_system.geometry, dft_system.fields
    ex = fields.excess
    mp = bulk_system.molsys.properties.monomers
    dmu = mp["delta_muH"]
    nd = len(geometry.NP)
    if compat.SOFTMC_FIELD_WITHOUT_PSI:
        # JULIA-COMPAT(SOFTMC_FIELD_WITHOUT_PSI): Julia leaves out the mean
        # electrostatic potential (Psi + PsiC) * valence that iDFT's one-body
        # field (get_onebody_potential!) includes.
        lambda_K[...] = ex.mu_ex_K + ex.Ext + xp.asarray(dmu, dtype=float).reshape((-1,) + (1,) * nd)
    else:
        psi = ex.Psi + float(ex.PsiC[0])
        val = mp["valences"]
        for j in range(len(dmu)):
            lambda_K[j] = ex.mu_ex_K[j] + psi * val[j] + ex.Ext[j] + dmu[j]
    for f in functionals:
        f.eval_two_body_terms(bulk_system, fields, geometry)


# ---------------------------------------------------------------------------
# eval_electroneutrality.jl
# ---------------------------------------------------------------------------

def eval_electroneutrality(bulk_system, geometry, fields):
    """Rescale every species without states, fixed segments or simulation by
    ``exp(-Psi1C * charge)`` so the system is neutral.  Returns ``Cstar``.

    The number of each species comes from ``idft.core._species_number_and_charge``,
    which reads a fixed segment through ``fixed_index`` (Julia's
    ``coordinates[1][seg_i]`` slot bug, JULIA-COMPAT(FIXED_COORDINATE_SLOT)).
    """
    cfgs = bulk_system.molsys.configurations
    Qtot = float(sum(geometry.total_charge))
    num, chg = _species_number_and_charge(bulk_system, geometry, fields)
    for u, cfg in enumerate(cfgs):
        num[u] /= len(cfg.sequence)
        if num[u] <= 0.0:
            chg[u] = 0.0
        else:
            chg[u] /= num[u]

    def special(u, cfg):
        return (any(len(f) > 1 for f in cfg.state_family) or any(fields.fixed[u].segments)
                or isinstance(bulk_system.bulk.evaluation[u], SimulationEval))

    for u, cfg in enumerate(cfgs):
        if special(u, cfg):
            Qtot += num[u] * chg[u]
            chg[u] = 0.0
    err = abs(Qtot + float(np.sum(num * chg)))
    tolerance = 1e-10
    max_iters = 1000
    Psi1C = 0.0
    Cstar = math.exp(-Psi1C)
    it = 1
    while err > tolerance:
        fx = Qtot
        fx1 = 0.0
        for i in range(len(chg)):
            t = (Cstar ** chg[i]) * num[i] * chg[i]
            fx += t
            fx1 -= t * chg[i]
        err = abs(fx)
        if abs(fx1) < 1e-10:
            break
        de = max(1.0, abs(fx / fx1))
        Psi1C -= fx / (fx1 * de)
        Cstar = math.exp(-Psi1C)
        it += 1
        if it > max_iters:
            break
    for u, cfg in enumerate(cfgs):
        if not special(u, cfg):
            fields.rho_K.segments[u] *= Cstar ** chg[u]
    return Cstar


# ---------------------------------------------------------------------------
# eval_mu_functional.jl
# ---------------------------------------------------------------------------

def eval_mu_functional(dft_system, configuration, functionals):
    """``mu_sim_hat = 0``, then every functional adds its part."""
    fields = dft_system.fields
    fields.fourier.mu_sim_hat[...] = 0.0
    eval_mu_functionals_add(dft_system.bulk_system, fields, dft_system.geometry, configuration,
                            functionals)


def eval_mu_functionals_add(bulk_system, fields, geometry, configuration, functionals):
    """The recursive 5-argument Julia method: adds without zeroing first."""
    for f in functionals:
        f.eval_mu_functional(bulk_system, fields, geometry, configuration)


# ---------------------------------------------------------------------------
# objective_scmf.jl and solver_scmf.jl
# ---------------------------------------------------------------------------

def objective_scmf(scmf_system, verbose_dft=False):
    s = scmf_system
    d = s.dft_system
    solver_dft(d, verbose=verbose_dft)
    get_scmf_fields(d, s.lambda_K, s.functionals)
    configurational_mc(s)
    rebuild_profiles(s.configuration, d)
    eval_electroneutrality(d.bulk_system, d.geometry, d.fields)
    eval_mu_functional(d, s.configuration, s.functionals)


def sampling_interval(p_sample):
    """Julia ``Int(1.0 / p_sample)`` (an InexactError unless it is a whole number)."""
    x = 1.0 / p_sample
    if not float(x).is_integer():
        raise ValueError(f"InexactError: Int64({x}) from 1/p_sample")
    return int(x)


def solver_scmf(scmf_system, verbose=True, verbose_dft=False):
    """Equilibration then production; averages the segment profiles over
    ``n_trial`` samples taken every ``Int(1/p_sample)`` iterations.

    JULIA: ``measure = Int(1/p_sample)`` multiplies both phases, so the run is
    ``(n_equil + n_trial) * measure`` SCMF iterations, each with a full
    ``solver_dft``.
    """
    s = scmf_system
    n_equil, n_trial, p_sample = s.numerics.n_equil, s.numerics.n_trial, s.numerics.p_sample
    with open("end_to_end_data.txt", "w") as f:
        f.write("n_iter, sum_e2\n")
        measure = sampling_interval(p_sample)
        equil_steps = n_equil * measure
        trial_steps = n_trial * measure
        for rho in s.densityfield:
            rho[...] = 0.0
        start = time.time()
        for n_iter in range(1, equil_steps + 1):
            if verbose:
                print(f"SCMF iteration {n_iter} \u2014 elapsed time: {round(time.time() - start, 2)} s")
            objective_scmf(s, verbose_dft)
            report_config(f, n_iter, s, verbose=verbose)
        k = 0
        for n_iter in range(equil_steps + 1, equil_steps + trial_steps + 1):
            if verbose:
                print(f"SCMF iteration {n_iter} \u2014 elapsed time: {round(time.time() - start, 2)} s")
            objective_scmf(s, verbose_dft)
            report_config(f, n_iter, s, verbose=verbose)
            if n_iter % measure == 0:
                k += 1
                collect_result(s)
        for rho in s.densityfield:
            rho /= n_trial
    return k


# ---------------------------------------------------------------------------
# analysis/*.jl
# ---------------------------------------------------------------------------

def collect_result(scmf_system):
    for u, rho in enumerate(scmf_system.dft_system.fields.rho_K.segments):
        scmf_system.densityfield[u] += rho


def _write_configuration(conf, filename="configuration_out.txt"):
    """``bead x y z state`` per line, bead and state 1-based as in Julia."""
    with open(filename, "w") as fh:
        for chain in conf:
            for b in range(chain.shape[0]):
                x, y, z, st = chain[b]
                fh.write(f"{b + 1} {jl_float(x)} {jl_float(y)} {jl_float(z)} {jl_float(st + 1.0)}\n")


def report_config(io, n_iter, scmf_system, verbose=True):
    """Append ``n_iter, <|R_ee|^2>, <alpha>`` to ``io`` and, every
    ``round(10/p_sample)`` iterations, rewrite ``configuration_out.txt``.

    JULIA: uses species 1's chains only (assumes species 1 is simulated).
    """
    conf = scmf_system.configuration[0]
    num_chains = len(conf)
    if num_chains == 0:
        raise IndexError("BoundsError: species 1 has no simulated chains (report_config)")
    sum_e2 = 0.0
    avg_alpha = 0.0
    for i in range(num_chains):
        for v in range(3):
            sum_e2 += (conf[i, 0, v] - conf[i, -1, v]) ** 2
        avg_alpha += float(np.sum(conf[i, :, 3] + 1.0))   # Julia's 1-based states
    sum_e2 /= num_chains
    avg_alpha = avg_alpha / num_chains / conf.shape[1] - 1.0
    io.write(f"{n_iter}, {jl_float(sum_e2)}, {jl_float(avg_alpha)}\n")
    p_sample = scmf_system.numerics.p_sample
    if n_iter % round(10.0 / p_sample) == 0:
        if verbose:
            print(num_chains)
            print(conf.shape[1])
        _write_configuration(conf)


def report_config_now(scmf_system, filename="configuration_out.txt"):
    """The one-argument Julia ``report_config(scmf_system)``."""
    _write_configuration(scmf_system.configuration[0], filename)


def update_spatial_structures(scmf_system):
    """SoftMC's version: beads = sum of the averaged segment profiles (no
    special treatment of fixed segments), segments = averaged profiles."""
    d = scmf_system.dft_system
    rK = d.fields.rho_K
    rK.beads[...] = 0.0
    for u, cfg in enumerate(d.bulk_system.molsys.configurations):
        dens = scmf_system.densityfield[u]
        for seg_i in range(len(cfg.sequence)):
            for idx_i, s in enumerate(cfg.state_family[seg_i]):
                rK.beads[s] += dens[seg_i, idx_i]
        rK.segments[u][...] = dens


def update_excess_field(scmf_system):
    d = scmf_system.dft_system
    eval_rho_hat(d.bulk_system, d.geometry, d.fields)
    # JULIA: the 5-argument method adds to mu_sim_hat without zeroing it.
    eval_mu_functionals_add(d.bulk_system, d.fields, d.geometry, scmf_system.configuration,
                            scmf_system.functionals)


def call_analysis(scmf_system, directory=None, verbose_dft=False):
    update_spatial_structures(scmf_system)
    solver_dft(scmf_system.dft_system, verbose=verbose_dft)
    update_excess_field(scmf_system)
    idft_call_analysis(scmf_system.dft_system, directory=directory)


def eval_singlechainmeanfield(scmf_system, output_dir=None, verbose=True, write_outputs=True):
    """Run the SCMF loop and the analysis (``eval_singlechainmeanfield`` in
    Julia).  Every output file goes to ``output_dir`` (default: the working
    directory, as in Julia)."""
    with _in_dir(output_dir):
        solver_scmf(scmf_system, verbose=verbose)
        if write_outputs:
            call_analysis(scmf_system)
    if verbose:
        print("inhomogeneous system solved.\n")
