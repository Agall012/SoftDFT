"""Bulk propagators, partition functions and densities per chain model
(port of iLST/species_model/*).

Layouts (Julia index order reversed):

* ``gC[parent, state_parent, child_slot, state_child]``
  (Julia ``gC[state_child, child_slot, state_parent, parent]``)
* ``gP[child, state_child, state_parent]``
  (Julia ``gP[state_parent, state_child, child]``)
"""

from __future__ import annotations

import math

import numpy as np

from ..molecular_system.species_models import FreelyJointed, MonomerBead


def _bond_index(bond_types, a, b):
    pair = (a, b) if a <= b else (b, a)
    return bond_types.index(pair)


# --------------------------- freely jointed -------------------------------

def compute_child_propagators(u, molsys, bulk):
    cfg = molsys.configurations[u]
    fam = cfg.state_family
    children = cfg.topology.children
    levels = cfg.topology.levels
    lam = bulk.lambda_
    mu_seg = bulk.mu_ex_seg[u]
    lng = bulk.lng
    bt = molsys.properties.bond_types
    MTS = len(cfg.sequence)
    max_states = max(max(len(x) for x in fam), 1)
    max_childs = max(max(len(x) for x in children), 1)
    gC = np.zeros((MTS, max_states, max_childs, max_states))
    for level in reversed(range(len(levels))):
        for parent in levels[level]:
            for idx_i, state_i in enumerate(fam[parent]):
                gC[parent, idx_i, 0, 0] = 1.0
                for idx_c, child in enumerate(children[parent]):
                    for idx_j, state_j in enumerate(fam[child]):
                        bond = _bond_index(bt, state_i, state_j)
                        v = math.exp(-lam[state_j] - mu_seg[child, idx_j] + lng[bond])
                        for idx_gc, _ in enumerate(children[child]):
                            v *= gC[child, idx_j, idx_gc, :].sum()
                        gC[parent, idx_i, idx_c, idx_j] = v
    return gC


def compute_parent_propagators(u, gC, molsys, bulk):
    cfg = molsys.configurations[u]
    fam = cfg.state_family
    parents = cfg.topology.parents
    children = cfg.topology.children
    levels = cfg.topology.levels
    lam = bulk.lambda_
    mu_seg = bulk.mu_ex_seg[u]
    lng = bulk.lng
    bt = molsys.properties.bond_types
    MTS = len(cfg.sequence)
    max_states = max(max(len(x) for x in fam), 1)
    gP = np.zeros((MTS, max_states, max_states))
    for level in range(len(levels)):
        for child in levels[level]:
            for idx_j, state_j in enumerate(fam[child]):
                gP[child, idx_j, 0] = 1.0
                for parent in parents[child]:
                    for idx_i, state_i in enumerate(fam[parent]):
                        bond = _bond_index(bt, state_i, state_j)
                        val = math.exp(-lam[state_i] - mu_seg[parent, idx_i] + lng[bond])
                        val *= gP[parent, idx_i, :].sum()
                        for idx_oc, other in enumerate(children[parent]):
                            if other != child:
                                val *= gC[parent, idx_i, idx_oc, :].sum()
                        gP[child, idx_j, idx_i] = val
    return gP


def evaluate_partition_function_fj(u, gP, gC, molsys, bulk):
    cfg = molsys.configurations[u]
    lam = bulk.lambda_
    mu_seg = bulk.mu_ex_seg[u]
    root = 0
    Xi = 0.0
    for idx_i, state_i in enumerate(cfg.state_family[root]):
        t = math.exp(-lam[state_i] - mu_seg[root, idx_i]) * gP[root, idx_i, :].sum()
        for idx_c, _ in enumerate(cfg.topology.children[root]):
            t *= gC[root, idx_i, idx_c, :].sum()
        Xi += t
    bulk.Xi[u] = Xi


def accumulate_densities_fj(u, gP, gC, molsys, bulk):
    cfg = molsys.configurations[u]
    fam = cfg.state_family
    children = cfg.topology.children
    parents = cfg.topology.parents
    lam = bulk.lambda_
    rho = bulk.rho
    mu_seg = bulk.mu_ex_seg[u]
    bt = molsys.properties.bond_types
    Xi = bulk.Xi[u]
    n = len(cfg.sequence)
    pairs = rho.pairs[u]
    segs = rho.segments[u]
    pairs[...] = 0.0
    segs[...] = 0.0
    for seg_i in range(n):
        for idx_i, state_i in enumerate(fam[seg_i]):
            pref = (rho.species[u] * math.exp(-lam[state_i] - mu_seg[seg_i, idx_i])
                    * gP[seg_i, idx_i, :].sum() / Xi)
            if children[seg_i]:
                child = children[seg_i][0]
                cc = 0.0
                for idx_j, _ in enumerate(fam[child]):
                    t = gC[seg_i, idx_i, 0, idx_j]
                    for idx_oc, other in enumerate(children[seg_i]):
                        if other != child:
                            t *= gC[seg_i, idx_i, idx_oc, :].sum()
                    cc += t
            else:
                cc = 1.0
            val = pref * cc
            pairs[seg_i, idx_i, seg_i, idx_i] = val
            segs[seg_i, idx_i] = val
            rho.beads[state_i] += val
            for seg_j in range(n):
                if seg_j not in children[seg_i]:
                    continue
                idx_c = children[seg_i].index(seg_j)
                Q_c = gC[seg_i, idx_i, idx_c, :].sum()
                for idx_j, state_j in enumerate(fam[seg_j]):
                    f = val * gC[seg_i, idx_i, idx_c, idx_j] / Q_c
                    pairs[seg_i, idx_i, seg_j, idx_j] = f
                    pairs[seg_j, idx_j, seg_i, idx_i] = f
                    pair = (min(state_i, state_j), max(state_i, state_j))
                    if pair in bt:
                        rho.bonds[bt.index(pair), :] += f
    # mean-field estimate for non-neighbour pairs
    for seg_i in range(n):
        for idx_i, _ in enumerate(fam[seg_i]):
            rho_si = pairs[seg_i, idx_i, seg_i, idx_i]
            for seg_j in range(n):
                if seg_j == seg_i or seg_j in children[seg_i] or seg_j in parents[seg_i]:
                    continue
                for idx_j, _ in enumerate(fam[seg_j]):
                    # Julia sum(rho_pairs_u[:, seg_j, idx_j, seg_j])
                    rho_j = pairs[seg_j, idx_j, seg_j, :].sum()
                    if rho_j < 1e-100:
                        continue
                    a = pairs[seg_j, idx_j, seg_j, idx_j] / rho_j
                    pairs[seg_i, idx_i, seg_j, idx_j] = rho_si * a
                    pairs[seg_j, idx_j, seg_i, idx_i] = rho_si * a


# ----------------------------- monomer bead -------------------------------

def evaluate_partition_function_mb(u, molsys, bulk):
    cfg = molsys.configurations[u]
    bulk.Xi[u] = sum(math.exp(-bulk.lambda_[s]) for s in cfg.state_family[0])


def accumulate_densities_mb(u, molsys, bulk):
    cfg = molsys.configurations[u]
    rho = bulk.rho
    Xi = bulk.Xi[u]
    pairs = rho.pairs[u]
    segs = rho.segments[u]
    pairs[...] = 0.0
    segs[...] = 0.0
    for seg_i in range(len(cfg.sequence)):
        for idx_i, state_i in enumerate(cfg.state_family[seg_i]):
            val = (rho.species[u] / Xi) * math.exp(-bulk.lambda_[state_i])
            pairs[seg_i, idx_i, seg_i, idx_i] = val
            rho.beads[state_i] += val
            segs[seg_i, idx_i] += val


# ------------------------------- dispatch ---------------------------------

def eval_bulk_density_species(u, molsys, bulk, model):
    if isinstance(model, FreelyJointed):
        gC = compute_child_propagators(u, molsys, bulk)
        gP = compute_parent_propagators(u, gC, molsys, bulk)
        evaluate_partition_function_fj(u, gP, gC, molsys, bulk)
        accumulate_densities_fj(u, gP, gC, molsys, bulk)
    elif isinstance(model, MonomerBead):
        evaluate_partition_function_mb(u, molsys, bulk)
        accumulate_densities_mb(u, molsys, bulk)
    else:
        raise TypeError(f"No `eval_bulk_density` implementation for species model of type `{type(model).__name__}`.")


def bulk_chemical_potential_species(u, molsys, bulk, model):
    if isinstance(model, FreelyJointed):
        gC = compute_child_propagators(u, molsys, bulk)
        gP = compute_parent_propagators(u, gC, molsys, bulk)
        evaluate_partition_function_fj(u, gP, gC, molsys, bulk)
    elif isinstance(model, MonomerBead):
        evaluate_partition_function_mb(u, molsys, bulk)
    else:
        raise TypeError(f"Species {u} has no defined species_model: {model}.")
    bulk.mu_species[u] -= math.log(bulk.Xi[u])
