"""Chain models (port of configurations/species_model/*.jl)."""

from __future__ import annotations

from collections import deque

import numpy as np


class AbstractSpecies:
    """Base class for chain models."""


class FreelyJointed(AbstractSpecies):
    """Freely jointed tangent chain.  ``max_distance[i, j]`` is the largest
    possible distance between segments ``i`` and ``j`` (sum of mean bond
    lengths along the path)."""

    julia_name = "freely_jointed"

    def __init__(self, numbeads: int):
        self.max_distance = np.zeros((numbeads, numbeads))

    def __repr__(self):
        return f"FreelyJointed(n={self.max_distance.shape[0]})"


class MonomerBead(AbstractSpecies):
    """A single unbonded bead (ions, small molecules)."""

    julia_name = "monomerbead"

    def __init__(self, numbeads: int):
        pass

    def __repr__(self):
        return "MonomerBead()"


# Julia instantiates the model with eval(Symbol(name)); the names are these.
SPECIES_MODELS = {
    "freely_jointed": FreelyJointed,
    "monomerbead": MonomerBead,
}


def determine_species_model(species: dict, numbeads: int):
    if "model" in species:
        name = species["model"]
        cls = SPECIES_MODELS.get(name)
        if cls is None:
            raise ValueError(f"Unknown chain model {name}.")
        return cls(numbeads)
    return FreelyJointed(numbeads)


def bidirectional_bfs_max_distances(start, config, diameters):
    topology = config.topology
    sequence = config.sequence
    n = len(sequence)
    distances = np.zeros(n)
    queue = deque([(start, 0.0)])
    visited = {start}
    while queue:
        current, dist = queue.popleft()
        for child in topology.children[current]:
            if child not in visited and child < n:
                dij = (diameters[sequence[current]] + diameters[sequence[child]]) / 2.0
                new_dist = dist + dij
                distances[child] = max(distances[child], new_dist)
                queue.append((child, new_dist))
                visited.add(child)
        for parent in topology.parents[current]:
            if parent not in visited and parent < n:
                dij = (diameters[sequence[current]] + diameters[sequence[parent]]) / 2.0
                new_dist = dist + dij
                distances[parent] = max(distances[parent], new_dist)
                queue.append((parent, new_dist))
                visited.add(parent)
    return distances


def max_distance_matrix(config, diameters):
    n = len(config.sequence)
    mat = np.zeros((n, n))
    for i in range(n):
        mat[i, :] = bidirectional_bfs_max_distances(i, config, diameters)
    for i in range(n):
        mat[i, i] = 0.0
    return mat


def bonding_constraint_one(config, properties, species_model):
    if isinstance(species_model, FreelyJointed):
        if "diameters" not in properties.monomers:
            raise ValueError("Missing 'diameters' in properties.monomers. This is "
                             "required for freely_jointed species_model.")
        species_model.max_distance[...] = max_distance_matrix(
            config, properties.monomers["diameters"])
    elif isinstance(species_model, MonomerBead):
        pass
    else:
        raise TypeError(f"No species model found for {type(species_model).__name__}.")


def bonding_constraint(configurations, properties):
    for config in configurations:
        bonding_constraint_one(config, properties, config.species_model)
