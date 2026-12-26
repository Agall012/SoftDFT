"""SoftMC: single-chain-in-mean-field Monte Carlo (SCMF) coupled to iDFT
(port of SoftMC/scmf/).

``SCMF(input)`` solves the bulk state (iLST), builds the grid and the iDFT
system, sets up the simulated chains and runs the SCMF loop, as
``SCMF(input_file)`` does in Julia::

    from softdft.softmc import SCMF
    scmf = SCMF("input.yaml", seed=1)          # random start
    scmf2 = SCMF("input.yaml", old=scmf)       # restart from a run
    scmf3 = SCMF("input.yaml", old="configuration_out.txt")

Each iteration: ``solver_dft`` (iDFT with the chains' field ``mu_sim_hat``),
``get_scmf_fields`` (the one-body field ``lambda_K`` and the functionals'
weighted densities), one Monte Carlo move per chain (configurational-bias
one-bead move with probability ``p_conform``, otherwise a chemical-state
flip), ``rebuild_profiles`` (histogram of the chains),
``eval_electroneutrality`` and ``eval_mu_functional``.

Random numbers
--------------
Julia draws from its global default RNG, which cannot be reproduced in
Python.  The port uses ``numpy.random.default_rng(seed)``: pass ``seed=`` (an
int) to make a run reproducible, or leave it ``None`` (default) for a fresh
random run.  Julia and Python therefore agree statistically, not move by
move.  ``simulation.misc.seed`` in the input is read but not used, as in Julia.

Julia-compatibility switches (``softdft.compat``)
-------------------------------------------------
``SOFTMC_FIELD_WITHOUT_PSI`` (default True = Julia): the field of the
simulated beads leaves out ``(Psi + PsiC) * valence``.
``FIXED_COORDINATE_SLOT`` (default True = Julia): grafted coordinates are
read from ``coordinates[1][seg]`` (electroneutrality, the walk's start).

Module map: ``structures`` (structures/), ``setup`` (setup/),
``moves`` (routines/), ``utilities`` (routines/conformational/utilities/),
``functionals`` (functionals/), ``evaluation`` (evaluation/).
"""

from __future__ import annotations

from ..geometry import geometry_system
from ..idft.core import setup_iDFT
from ..ilst import iLST
from ..yaml_io import load_yaml
from .evaluation import (call_analysis, collect_result, eval_electroneutrality,
                         eval_mu_functional, eval_singlechainmeanfield, get_scmf_fields,
                         objective_scmf, report_config, report_config_now, sampling_interval,
                         solver_scmf, update_excess_field, update_spatial_structures)
from .functionals import (SC_FUNCTIONAL_REGISTRY, ScTPT1mfmtFunctional, ScTPT1msaFunctional,
                          ScTPTNmfmtFunctional, ScTPTNmsaFunctional, process_functionals)
from .moves import (calculate_E_LR, chemical_state_mc, configurational_mc,
                    conformation_bias_mc, move_onebead, move_onebead_eval, pick_segment,
                    rebridging)
from .setup import (generate_random_configs, initialize_configuration,
                    initialize_configuration_from_file, initialize_configuration_from_old,
                    process_ensemble, process_simulation, read_configuration_file,
                    rebuild_profiles, setup_scmf)
from .structures import ScmfNumerics, SingleChainMeanField, SolverTemps

__all__ = [
    "SCMF", "build_scmf", "setup_scmf", "eval_singlechainmeanfield", "solver_scmf",
    "objective_scmf", "get_scmf_fields", "eval_electroneutrality", "eval_mu_functional",
    "configurational_mc", "conformation_bias_mc", "chemical_state_mc", "move_onebead",
    "move_onebead_eval", "pick_segment", "rebridging", "calculate_E_LR", "process_simulation",
    "process_ensemble", "process_functionals", "initialize_configuration",
    "initialize_configuration_from_old", "initialize_configuration_from_file",
    "read_configuration_file", "generate_random_configs", "rebuild_profiles",
    "call_analysis", "update_spatial_structures", "update_excess_field", "report_config",
    "report_config_now", "collect_result", "sampling_interval", "SingleChainMeanField",
    "ScmfNumerics", "SolverTemps", "SC_FUNCTIONAL_REGISTRY", "ScTPT1mfmtFunctional",
    "ScTPTNmfmtFunctional", "ScTPT1msaFunctional", "ScTPTNmsaFunctional",
]


def build_scmf(source, old=None, seed=None, rng=None):
    """Bulk solve, geometry, iDFT setup and SCMF setup, without running."""
    dataset = load_yaml(source) if isinstance(source, str) else source
    bulk_system = iLST(dataset)
    geom = geometry_system(dataset)
    dft_system = setup_iDFT(dataset, bulk_system, geom)
    return setup_scmf(dataset, dft_system, old=old, seed=seed, rng=rng)


def SCMF(source, old=None, seed=None, rng=None, output_dir=None, verbose=True,
         write_outputs=True):
    """Construct and solve the single-chain-in-mean-field problem.

    ``source`` is a YAML path or a parsed dict.  ``old`` is ``None``, an
    earlier :class:`SingleChainMeanField` or a ``configuration_out.txt`` path
    (Julia's three ``SCMF`` methods).  ``seed``/``rng`` fix the random
    numbers; ``output_dir`` receives every output file (default: the working
    directory, as in Julia).
    """
    scmf_system = build_scmf(source, old=old, seed=seed, rng=rng)
    eval_singlechainmeanfield(scmf_system, output_dir=output_dir, verbose=verbose,
                              write_outputs=write_outputs)
    return scmf_system
