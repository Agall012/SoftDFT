"""SoftMC data structures (port of SoftMC/scmf/structures/{SCMF,Numerics,SolverTemps}.jl).

Layouts (Python port convention: non-spatial indices first, reversed with
respect to Julia, spatial axes last):

==============================  ===============================  ==============================
object                          Python                           Julia
==============================  ===============================  ==============================
one chain                       ``(MTS, 4)`` float array          ``Matrix{Float64}(4, MTS)``
                                columns x, y, z, local state
species configuration           ``(num_chains, MTS, 4)``          ``Vector{Matrix}`` of chains
                                (``num_chains = 0`` for an
                                analytical species)               (empty for analytical species)
``densityfield[u]``             ``(nseg, max_states, *NP)``       ``(NP..., max_states, nseg)``
``lambda_K``                    ``(NB, *NP)``                     ``(NP..., NB)``
==============================  ===============================  ==============================

The local state (column 3) is stored **0-based** in memory (0 = first state of
the segment's state family), following the port's index convention.  Julia
stores it 1-based (1.0, 2.0, ...); the files written and read by SoftMC
(``configuration_out.txt``) keep Julia's 1-based values, and the mean state
written to ``end_to_end_data.txt`` is computed from the 1-based values, so the
files agree with Julia's.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ScmfNumerics:
    """``scmfNumerics`` in Julia (structures/Numerics.jl)."""

    n_equil: int
    n_trial: int
    num_copies: int
    p_conform: float
    p_sample: float
    functionals: list
    misc: dict


class SolverTemps:
    """Scratch buffers of the configurational-bias moves (structures/SolverTemps.jl).

    ``trialed_config`` is ``(ntrials, MTS, 4)``, ``Weights`` ``(ntrials,)``,
    ``move`` ``(3,)`` and ``new_config`` ``(MTS, 4)``.  An analytical species
    gets empty buffers (``SolverTemps_empty`` in Julia).
    """

    def __init__(self, config_u, ntrials: int):
        self.ntrials = ntrials
        self.Weights = np.zeros(ntrials)
        self.move = np.zeros(3)
        if config_u is None or len(config_u) == 0:
            self.trialed_config = np.zeros((ntrials, 0, 0))
            self.new_config = np.zeros((0, 0))
            self.empty = True
        else:
            first = config_u[0]
            self.trialed_config = np.repeat(first[None].copy(), ntrials, axis=0)
            self.new_config = np.empty_like(first)
            self.empty = False

    @classmethod
    def for_configuration(cls, configuration, ntrials: int):
        """``SolverTemps(configuration::Tuple, ntrials)``: one per species."""
        return tuple(cls(c, ntrials) for c in configuration)


@dataclass
class SingleChainMeanField:
    """``SingleChainMeanField`` in Julia (structures/SCMF.jl).

    ``rng`` is new in Python: the NumPy generator every Monte Carlo draw uses
    (Julia uses its global default RNG).
    """

    dft_system: Any
    configuration: tuple
    densityfield: list
    lambda_K: Any
    functionals: tuple
    solver_temps: tuple
    numerics: ScmfNumerics
    rng: np.random.Generator = field(default_factory=np.random.default_rng)
