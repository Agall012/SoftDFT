"""iDFT data structures (port of iDFT/structures).

Python array layouts (non-spatial indices first, in reversed Julia order,
spatial axes last):

==========================  =================================  ==========================
field                        Python shape                       Julia shape
==========================  =================================  ==========================
``rho_K.beads``              ``(NB, *NP)``                      ``(NP..., NB)``
``rho_K.bonds``              ``(MB, 2, *NP)``                   ``(NP..., 2, MB)``
``rho_K.segments[u]``        ``(nseg, max_states, *NP)``        ``(NP..., max_states, nseg)``
``excess.mu_ex_K`` etc.      ``(NB, *NP)``                      ``(NP..., NB)``
``excess.lng_K``             ``(MB, 2, *NP)``                   ``(NP..., 2, MB)``
``excess.Psi``               ``NP``                             ``NP``
``fourier.*_hat``            same, with ``NP_star``             same
==========================  =================================  ==========================

Fixed (grafted) coordinates are 0-based tuples.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class DensityFields:
    beads: object
    bonds: object
    simulated: object
    segments: list


@dataclass
class ExcessFields:
    lambda_K: object
    mu_ex_K: object
    lng_K: object
    Ext: object
    trapez: object
    Psi: object
    PsiC: object


@dataclass
class FourierCache:
    rho_beads_hat: object
    mu_ex_hat: object
    mu_sim_hat: object
    rho_bonds_hat: object
    weight_bonds_hat: object
    lng_hat: object
    surf_hat: object
    filter: object       # exp(-(k/k_cut)^4), precomputed (apply_filter! in Julia)


@dataclass
class FixedSpecies:
    density: np.ndarray
    segments: list
    coordinates: list
    lambda_: np.ndarray

    @classmethod
    def empty(cls, num_segments, ndims):
        return cls(np.zeros(1), [False] * num_segments,
                   [tuple([0] * ndims) for _ in range(num_segments)], np.ones(1))


@dataclass
class SpatialFields:
    rho_K: DensityFields
    excess: ExcessFields
    fourier: FourierCache
    fixed: list


@dataclass
class IsingDFT:
    bulk_system: object
    geometry: object
    fields: SpatialFields
    functionals: tuple
    coulomb: object
    numerics: dict
    solver_result: object = field(default=None)
