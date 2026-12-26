"""Data structures describing a molecular system (port of molecular_system/structures).

Index convention: every index in the Python port is 0-based (monomer indices,
segment indices, bond-type tuples, state indices).  Julia's ``0`` meaning
"no parent" never appears; a root segment simply has an empty parent list.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ConstantsStruct:
    """Physical constants in SI units, plus the reduced length scale ``l_sc`` (m)."""

    epsilon0: float = 8.854187817e-12
    e0: float = 1.60217653e-19
    k_B: float = 1.3806505e-23
    NA: float = 6.0221415e23
    l_sc: float = 0.5e-9


@dataclass
class ReactionStruct:
    """A reaction: species names, stoichiometric coefficients (+-1, or 0 once
    the reaction has been absorbed into delta_muH) and ``pK`` (a 1-element list)."""

    species: list
    coeffs: list
    pK: list


@dataclass
class TopologyStruct:
    """Tree topology parsed from a sequence string.

    ``indices``, ``children``, ``parents``, ``levels`` and ``sequ_bonds`` hold
    0-based segment indices.  ``paths[i][j]`` is the list of segments on the
    path from ``i`` to ``j``.
    """

    monomers: str
    indices: list
    children: list
    parents: list
    levels: list
    sequ_bonds: list
    paths: list


@dataclass
class ConfigurationStruct:
    """One molecular species: chain model, sequence (monomer indices), number
    of states per segment, topology and per-segment state families."""

    species_model: Any
    sequence: list
    states: list
    topology: TopologyStruct
    state_family: list


@dataclass
class SpeciesProperties:
    species: list
    monomers: list
    compensator: list
    input_pSpecies: np.ndarray
    role: list
    adjustable: list
    species_charge: np.ndarray
    input_densities: np.ndarray
    state_families: dict


@dataclass
class PropertiesStruct:
    """Monomer, pair, species and system properties plus reactions, bond types
    (sorted unique ``(i, j)`` monomer-index pairs, ``i <= j``) and the list of
    free-energy model names."""

    monomers: dict
    pairs: dict
    species: SpeciesProperties
    system: dict
    reactions: list
    bond_types: list
    fe_model: list


@dataclass
class MolecularSystem:
    configurations: list
    properties: PropertiesStruct
    constants: ConstantsStruct = field(default_factory=ConstantsStruct)
