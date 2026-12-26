"""Bulk (iLST) data structures (port of iLST/structures and species_model/AbstractEvaluation.jl).

Array layouts (0-based; Julia's index order reversed):

* ``rho.segments[u][seg, state]``  (Julia ``segments[u][state, seg]``)
* ``rho.pairs[u][seg_i, state_i, seg_j, state_j]``
  (Julia ``pairs[u][state_j, seg_j, state_i, seg_i]``)
* ``rho.bonds[bond, end]`` with ``end`` 0 or 1  (Julia ``bonds[end, bond]``)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np


class AnalyticalEval:
    """Species density computed from the theory (propagators)."""


class SimulationEval:
    """Species density supplied externally (e.g. by SoftMC)."""


@dataclass
class BulkDensities:
    species: np.ndarray
    segments: list
    pairs: list
    beads: np.ndarray
    bonds: np.ndarray


class BulkState:
    """Bulk densities, chemical potentials, contact values, pressure and the
    free-energy model terms (``fe_model``, a tuple)."""

    def __init__(self, rho: BulkDensities, fe_model, evaluation, Psi=0.0):
        self.rho = rho
        self.mu_species = np.zeros(len(rho.species))
        self.lambda_ = np.zeros(len(rho.beads))
        self.mu_ex = np.zeros(len(rho.beads))
        self.mu_ex_seg = copy.deepcopy(rho.segments)
        self.lng = np.zeros(rho.bonds.shape[0])
        self.Xi = np.zeros(len(rho.species))
        self.Pressure = np.zeros(1)
        if np.isscalar(Psi):
            self.Psi = np.array([float(Psi)])
        else:
            Psi = np.asarray(Psi, dtype=float)
            if Psi.size != 1:
                raise ValueError("Psi must be a scalar or a length-1 vector.")
            self.Psi = Psi.reshape(1)
        self.fe_model = fe_model
        self.evaluation = evaluation
        self.net_charge = np.zeros(1)

    # Julia field name is `lambda`
    @property
    def lambda_values(self):
        return self.lambda_

    def __repr__(self):
        fe = ", ".join(type(m).__name__ for m in self.fe_model)
        return (f"BulkState(species={len(self.rho.species)}, beads={len(self.rho.beads)}, "
                f"Pressure={self.Pressure[0]}, Psi={self.Psi[0]}, fe_model=[{fe}])")


@dataclass
class IsingLST:
    molsys: object
    bulk: BulkState
    numerics: dict
