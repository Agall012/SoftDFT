"""Inhomogeneous propagators and densities (port of
iDFT/coordinate_system/Cartesian/species_model/*).

Layouts:

* ``gC[parent, state_parent, child_slot, state_child, *NP]``
  (Julia ``gC[K, state_child, child_slot, state_parent, parent]``)
* ``gP[child, state_child, state_parent, *NP]``
  (Julia ``gP[K, state_parent, state_child, child]``)
"""

from __future__ import annotations

import math

import numpy as np

from .. import backend as B
from .. import compat
from ..molecular_system.species_models import FreelyJointed, MonomerBead
from .grid import (apply_mirroring, distance_squared_grid, get_renorm, real_slices,
                   star_shape)


def get_bond_info(state_i, state_j, bond_types):
    """Returns ``(bond_index, pair_i, pair_j)``; ``pair_*`` are 0 or 1, the end
    of the ordered bond pair at which each state sits."""
    if state_i <= state_j:
        pair, pi, pj = (state_i, state_j), 0, 1
    else:
        pair, pi, pj = (state_j, state_i), 1, 0
    try:
        return bond_types.index(pair), pi, pj
    except ValueError:
        return None, pi, pj


def normative_factor(cfg, delta_muH):
    n = len(cfg.sequence)
    norm = 1.0
    for level in reversed(range(len(cfg.topology.levels))):
        for parent in cfg.topology.levels[level]:
            t = sum(math.exp(-delta_muH[s]) for s in cfg.state_family[parent])
            norm *= t ** (1.0 / n)
    return norm


def fixed_index(arr, nd, fixed, seg_i, trailing):
    """Index into ``arr`` at the grid point of fixed segment ``seg_i``.

    ``trailing`` are the 0-based non-spatial indices in Julia order (e.g.
    ``(idx_i, seg_i)`` for a segment array, ``(state,)`` for a bead array).
    """
    if compat.FIXED_COORDINATE_SLOT:
        # JULIA-COMPAT(FIXED_COORDINATE_SLOT): Julia uses
        # CartesianIndex(fixed.coordinates[1][seg_i]), i.e. element seg_i of
        # segment 1's coordinate tuple, as a single leading index.
        coord_tuple = fixed.coordinates[0]
        if seg_i >= len(coord_tuple):
            raise IndexError(f"Julia BoundsError: coordinates[1][{seg_i + 1}] on a {len(coord_tuple)}-tuple")
        c = coord_tuple[seg_i] + 1
        jl = (c,) + tuple(t + 1 for t in trailing)
        return compat.julia_index(arr.shape, nd, jl)
    coord = fixed.coordinates[seg_i]
    return tuple(reversed(trailing)) + tuple(coord)


def _scalar_index(arr, nd, julia_int, trailing):
    """``arr[julia_int, trailing...]`` where Julia indexes with a bare Int
    (monomerbead handle_fixed, JULIA-COMPAT(FIXED_COORDINATE_SLOT))."""
    jl = (julia_int,) + tuple(t + 1 for t in trailing)
    return compat.julia_index(arr.shape, nd, jl)


# ---------------------------------------------------------------------------
# freely jointed chains
# ---------------------------------------------------------------------------

class _Ctx:
    """Things every propagator step needs."""

    def __init__(self, u, bulk_system, geometry, fields, model):
        self.u = u
        self.molsys = bulk_system.molsys
        self.cfg = self.molsys.configurations[u]
        self.geometry = geometry
        self.fields = fields
        self.model = model
        mp = self.molsys.properties.monomers
        self.diam = mp["diameters"]
        self.delta = mp["delta_muH"]
        self.bt = self.molsys.properties.bond_types
        ex = fields.excess
        self.lam = ex.lambda_K
        self.lng = ex.lng_K
        self.trapez = ex.trapez
        self.fx = fields.fixed[u]
        self.nd = len(geometry.NP)
        self.NP = tuple(geometry.NP)
        self.NPs = star_shape(geometry)
        self.real = real_slices(geometry)
        self.binvol = float(np.prod(geometry.bin_width))
        self.normative = normative_factor(self.cfg, self.delta)
        self.wb = fields.fourier.weight_bonds_hat
        self.filt = fields.fourier.filter

    def convolve(self, real_field, bond):
        """ifft( filter * w_bond * fft( mirrored field ) ), real part on the true domain."""
        xp = B.xp
        f = xp.zeros(self.NPs, dtype=complex)
        f[self.real] = real_field
        apply_mirroring(f, self.geometry)
        f = B.fftn(f)
        f *= self.filt
        f *= self.wb[bond]
        f = B.ifftn(f)
        return f[self.real]

    def dist2(self, coord):
        return distance_squared_grid(self.geometry, coord)


def _child_f(ctx, gC, child, idx_j, state_j, pair_j, bond):
    """calc_f_hat_child! on the whole true domain."""
    xp = B.xp
    f = xp.exp(-ctx.lam[state_j] + ctx.lng[bond, pair_j] / 2.0)
    for idx_gc, _ in enumerate(ctx.cfg.topology.children[child]):
        f = f * gC[child, idx_j, idx_gc].sum(axis=0)
    return f


def _parent_f(ctx, gP, gC, parent, child, idx_j, state_j, pair_j, bond):
    """calc_f_hat_parent! on the whole true domain."""
    f = B.xp.exp(-ctx.lam[state_j] + ctx.lng[bond, pair_j] / 2.0) * gP[parent, idx_j].sum(axis=0)
    for oc_index, other in enumerate(ctx.cfg.topology.children[parent]):
        if other != child:
            if compat.GC_INDEX_SWAP:
                # JULIA-COMPAT(GC_INDEX_SWAP): parent_propagators.jl reads
                # gC[K, :, idx_j, oc_index, parent] (slot and state swapped).
                if idx_j >= gC.shape[2] or oc_index >= gC.shape[1]:
                    raise IndexError("Julia BoundsError in calc_f_hat_parent! (gC index swap)")
                f = f * gC[parent, oc_index, idx_j].sum(axis=0)
            else:
                f = f * gC[parent, idx_j, oc_index].sum(axis=0)
    return f


def compute_child_propagators(u, bulk_system, geometry, fields, model):
    xp = B.xp
    ctx = _Ctx(u, bulk_system, geometry, fields, model)
    cfg = ctx.cfg
    fam = cfg.state_family
    children = cfg.topology.children
    levels = cfg.topology.levels
    fixed_seg = ctx.fx.segments
    coords = ctx.fx.coordinates
    nseg = len(cfg.sequence)
    max_states = max(len(x) for x in fam)
    max_childs = max(max(len(x) for x in children), 1)
    gC = xp.zeros((nseg, max_states, max_childs, max_states) + ctx.NP)
    nrm = ctx.normative

    for level in reversed(range(len(levels))):
        for parent in levels[level]:
            for idx_i, state_i in enumerate(fam[parent]):
                if fixed_seg[parent]:
                    gC[(parent, idx_i, 0, 0) + tuple(coords[parent])] = 1.0
                else:
                    gC[parent, idx_i, 0, 0] = 1.0
                for idx_c, child in enumerate(children[parent]):
                    for idx_j, state_j in enumerate(fam[child]):
                        bond, pair_i, pair_j = get_bond_info(state_i, state_j, ctx.bt)
                        Dij = (ctx.diam[state_i] + ctx.diam[state_j]) / 2.0
                        renorm = get_renorm(Dij, geometry)
                        Dij2 = Dij ** 2
                        if fixed_seg[parent]:
                            K = tuple(coords[parent])
                            if fixed_seg[child]:
                                Kc = tuple(coords[child])
                                f = _child_f(ctx, gC, child, idx_j, state_j, pair_j, bond)
                                gC[(parent, idx_i, idx_c, idx_j) + K] = (
                                    abs(float(f[Kc])) * math.exp(float(ctx.lng[(bond, pair_i) + K]) / 2.0)
                                    / renorm / ctx.binvol / nrm)
                            else:
                                d2 = ctx.dist2(K)
                                f = _child_f(ctx, gC, child, idx_j, state_j, pair_j, bond)
                                inside = d2 <= Dij2
                                edge = xp.abs(d2 - Dij2) <= 1e-6
                                t = (xp.abs(f) * math.exp(float(ctx.lng[(bond, pair_i) + K]) / 2.0)
                                     * ctx.binvol * ctx.trapez[state_j] / renorm)
                                t = xp.where(edge, t / 2.0, t)
                                total = float(xp.sum(xp.where(inside, t / nrm, 0.0)))
                                gC[(parent, idx_i, idx_c, idx_j) + K] = total
                        elif fixed_seg[child]:
                            Kc = tuple(coords[child])
                            f = _child_f(ctx, gC, child, idx_j, state_j, pair_j, bond)
                            val = abs(float(f[Kc]))
                            d2 = ctx.dist2(Kc)
                            inside = d2 <= Dij2
                            edge = xp.abs(d2 - Dij2) <= 1e-6
                            v = val * xp.exp(ctx.lng[bond, pair_i] / 2.0) / renorm / nrm
                            v = xp.where(edge, v / 2.0, v)
                            slot = gC[parent, idx_i, idx_c, idx_j]
                            slot[...] = xp.where(inside, v, slot)
                        else:
                            f = _child_f(ctx, gC, child, idx_j, state_j, pair_j, bond)
                            f = f * ctx.trapez[state_j]
                            conv = ctx.convolve(f, bond)
                            gC[parent, idx_i, idx_c, idx_j] = (xp.abs(conv.real)
                                                               * xp.exp(ctx.lng[bond, pair_i] / 2.0) / nrm)
            for segment, isfixed in enumerate(fixed_seg):
                if isfixed:
                    max_d2 = model.max_distance[parent, segment] ** 2
                    far = ctx.dist2(tuple(coords[segment])) > max_d2
                    gC[parent][:, :, :, far] = 0.0
    return gC


def compute_parent_propagators(u, gC, bulk_system, geometry, fields, model):
    xp = B.xp
    ctx = _Ctx(u, bulk_system, geometry, fields, model)
    cfg = ctx.cfg
    fam = cfg.state_family
    parents = cfg.topology.parents
    levels = cfg.topology.levels
    fixed_seg = ctx.fx.segments
    coords = ctx.fx.coordinates
    nseg = len(cfg.sequence)
    max_states = max(len(x) for x in fam)
    gP = xp.zeros((nseg, max_states, max_states) + ctx.NP)
    nrm = ctx.normative

    for level in range(len(levels)):
        for child in levels[level]:
            for idx_i, state_i in enumerate(fam[child]):
                if fixed_seg[child]:
                    gP[(child, idx_i, 0) + tuple(coords[child])] = 1.0
                else:
                    gP[child, idx_i, 0] = 1.0
                for parent in parents[child]:
                    for idx_j, state_j in enumerate(fam[parent]):
                        bond, pair_i, pair_j = get_bond_info(state_i, state_j, ctx.bt)
                        Dij = (ctx.diam[state_i] + ctx.diam[state_j]) / 2.0
                        Dij2 = Dij ** 2
                        renorm = get_renorm(Dij, geometry)
                        if fixed_seg[parent]:
                            K = tuple(coords[parent])
                            f = _parent_f(ctx, gP, gC, parent, child, idx_j, state_j, pair_j, bond)
                            val = abs(float(f[K]))
                            d2 = ctx.dist2(K)
                            inside = d2 <= Dij2
                            edge = xp.abs(d2 - Dij2) <= 1e-6
                            v = val * xp.exp(ctx.lng[bond, pair_i] / 2.0) / renorm / nrm
                            v = xp.where(edge, v / 2.0, v)
                            slot = gP[child, idx_i, idx_j]
                            slot[...] = xp.where(inside, v, slot)
                        else:
                            f = _parent_f(ctx, gP, gC, parent, child, idx_j, state_j, pair_j, bond)
                            f = f * ctx.trapez[state_j]
                            conv = ctx.convolve(f, bond)
                            gP[child, idx_i, idx_j] = (xp.abs(conv.real)
                                                       * xp.exp(ctx.lng[bond, pair_i] / 2.0) / nrm)
            for segment, isfixed in enumerate(fixed_seg):
                if isfixed:
                    max_d2 = model.max_distance[child, segment] ** 2
                    far = ctx.dist2(tuple(coords[segment])) > max_d2
                    gP[child][:, :, far] = 0.0
    return gP


def _children_product(gC, seg, idx_i, children, fam):
    """Sum over the chain's children used by handle_fixed / accumulate: Julia
    overwrites ``temp`` for every child, so only the last child counts."""
    temp = None
    for idx_c, child in enumerate(children[seg]):
        temp1 = 0.0
        for idx_j, _ in enumerate(fam[child]):
            t2 = gC[seg, idx_i, idx_c, idx_j]
            for idx_oc, other in enumerate(children[seg]):
                if other != child:
                    t2 = t2 * gC[seg, idx_i, idx_oc].sum(axis=0)
            temp1 = temp1 + t2
        temp = temp1
    return temp


def handle_fixed_fj(u, gP, gC, bulk_system, geometry, fields, model):
    xp = B.xp
    molsys = bulk_system.molsys
    cfg = molsys.configurations[u]
    fam = cfg.state_family
    children = cfg.topology.children
    ex = fields.excess
    fx = fields.fixed[u]
    n = len(fx.segments)
    nrm = normative_factor(cfg, molsys.properties.monomers["delta_muH"])
    binvol = float(np.prod(geometry.bin_width))
    if any(fx.segments):
        norm = float(fx.density[0])
        bulk_system.bulk.mu_species[u] = 0.0
        lam = 0.0
        parent = fx.segments.index(False) if False in fx.segments else None
        if parent is None:
            raise AssertionError("No non-fixed segment available for lambda normalization.")
        for idx_i, state_i in enumerate(fam[parent]):
            contr = xp.exp(-ex.lambda_K[state_i]) * gP[parent, idx_i].sum(axis=0)
            if not children[parent]:
                if compat.GC_INDEX_SWAP:
                    # JULIA-COMPAT(GC_INDEX_SWAP): handle_fixed.jl reads gC[K, :, idx_i, 1, parent]
                    if idx_i >= gC.shape[2]:
                        raise IndexError("Julia BoundsError in handle_fixed (gC index swap)")
                    temp = gC[parent, 0, idx_i].sum(axis=0)
                else:
                    temp = gC[parent, idx_i, 0].sum(axis=0)
            else:
                temp = _children_product(gC, parent, idx_i, children, fam)
            lam += float(xp.sum(contr * temp * ex.trapez[state_i])) * binvol
    else:
        lam = 1.0
        norm = nrm ** (n - 1)
    if not math.isfinite(lam) or lam <= 0:
        raise FloatingPointError(f"Normalization error: lambda = {lam} for species {u}. Check propagator integrity.")
    norm *= 1.0 / lam
    lam /= nrm ** (n - 1)
    fx.lambda_[0] = lam
    return norm


def _accumulate_fj(u, norm, gP, gC, bulk_system, geometry, fields, seg_out, bond_out):
    xp = B.xp
    molsys = bulk_system.molsys
    cfg = molsys.configurations[u]
    fam = cfg.state_family
    children = cfg.topology.children
    parents = cfg.topology.parents
    bt = molsys.properties.bond_types
    mu_u = float(bulk_system.bulk.mu_species[u])
    lamK = fields.excess.lambda_K
    for parent in range(len(fam)):
        for idx_i, state_i in enumerate(fam[parent]):
            contr = norm * xp.exp(mu_u - lamK[state_i]) * gP[parent, idx_i].sum(axis=0)
            if not children[parent]:
                temp = gC[parent, idx_i, 0].sum(axis=0)
            else:
                temp = None
                for idx_c, child in enumerate(children[parent]):
                    temp1 = 0.0
                    for idx_j, state_j in enumerate(fam[child]):
                        bond, _, _ = get_bond_info(state_i, state_j, bt)
                        t2 = gC[parent, idx_i, idx_c, idx_j]
                        for idx_oc, other in enumerate(children[parent]):
                            if other != child:
                                t2 = t2 * gC[parent, idx_i, idx_oc].sum(axis=0)
                        bond_out[bond, 0] += contr * t2
                        temp1 = temp1 + t2
                    temp = temp1
            seg_out[parent, idx_i] += contr * temp
    for child in range(len(fam)):
        if not parents[child]:
            continue
        for idx_i, state_i in enumerate(fam[child]):
            contr = norm * xp.exp(mu_u - lamK[state_i])
            for idx_gc, _ in enumerate(children[child]):
                contr = contr * gC[child, idx_i, idx_gc].sum(axis=0)
            for parent in parents[child]:
                for idx_j, state_j in enumerate(fam[parent]):
                    bond, _, _ = get_bond_info(state_i, state_j, bt)
                    bond_out[bond, 1] += contr * gP[child, idx_i, idx_j]


# ---------------------------------------------------------------------------
# monomer beads
# ---------------------------------------------------------------------------

def handle_fixed_mb(u, bulk_system, geometry, fields):
    xp = B.xp
    molsys = bulk_system.molsys
    fam = molsys.configurations[u].state_family
    ex = fields.excess
    fx = fields.fixed[u]
    delta = molsys.properties.monomers["delta_muH"]
    nd = len(geometry.NP)
    if any(fx.segments):
        norm = float(fx.density[0])
        bulk_system.bulk.mu_species[u] = 0.0
        lam = 0.0
        parent = fx.segments.index(True)
        for idx_i, state_i in enumerate(fam[parent]):
            if compat.FIXED_COORDINATE_SLOT:
                # JULIA-COMPAT(FIXED_COORDINATE_SLOT): K = fixed_coordinates[1][parent] (an Int)
                ct = fx.coordinates[0]
                if parent >= len(ct):
                    raise IndexError("Julia BoundsError: fixed_coordinates[1][parent]")
                k = _scalar_index(ex.mu_ex_K, nd, ct[parent] + 1, (state_i,))
            else:
                k = (state_i,) + tuple(fx.coordinates[parent])
            # JULIA: no electrostatic potential in this normalisation (as in monomerbead/handle_fixed.jl)
            lam += math.exp(-float(ex.mu_ex_K[k]) - float(ex.Ext[k]) - delta[state_i])
    else:
        lam = 1.0
        norm = 1.0
    fx.lambda_[0] = lam
    if not math.isfinite(lam) or lam <= 0:
        raise FloatingPointError(f"Normalization error: lambda = {lam} for species {u}. Check propagator integrity.")
    return norm / lam


def _accumulate_mb(u, norm, bulk_system, fields, seg_out):
    xp = B.xp
    fam = bulk_system.molsys.configurations[u].state_family
    mu_u = float(bulk_system.bulk.mu_species[u])
    for parent in range(len(fam)):
        for idx_i, state_i in enumerate(fam[parent]):
            seg_out[parent, idx_i] += norm * xp.exp(mu_u - fields.excess.lambda_K[state_i])


# ---------------------------------------------------------------------------
# dispatch
# ---------------------------------------------------------------------------

def eval_spatial_density_species(u, bulk_system, geometry, fields, in_place=True):
    """Density of species ``u``.  In place (the solver path) it accumulates into
    ``fields.rho_K``; otherwise returns ``(segments, bonds)`` arrays."""
    xp = B.xp
    model = bulk_system.molsys.configurations[u].species_model
    if in_place:
        seg_out = fields.rho_K.segments[u]
        bond_out = fields.rho_K.bonds
    else:
        seg_out = xp.zeros_like(fields.rho_K.segments[u])
        bond_out = xp.zeros_like(fields.rho_K.bonds)
    if isinstance(model, FreelyJointed):
        gC = compute_child_propagators(u, bulk_system, geometry, fields, model)
        gP = compute_parent_propagators(u, gC, bulk_system, geometry, fields, model)
        norm = handle_fixed_fj(u, gP, gC, bulk_system, geometry, fields, model)
        _accumulate_fj(u, norm, gP, gC, bulk_system, geometry, fields, seg_out, bond_out)
    elif isinstance(model, MonomerBead):
        norm = handle_fixed_mb(u, bulk_system, geometry, fields)
        if in_place:
            _accumulate_mb(u, norm, bulk_system, fields, seg_out)
        else:
            # Julia's allocating monomerbead accumulate_densities uses
            # mu_ex_K + Ext + delta_muH (no electrostatic potential).
            fam = bulk_system.molsys.configurations[u].state_family
            ex = fields.excess
            delta = bulk_system.molsys.properties.monomers["delta_muH"]
            mu_u = float(bulk_system.bulk.mu_species[u])
            for parent in range(len(fam)):
                for idx_i, s in enumerate(fam[parent]):
                    seg_out[parent, idx_i] += norm * xp.exp(mu_u - ex.mu_ex_K[s] - ex.Ext[s] - delta[s])
    else:
        raise TypeError(f"No spatial density for species model {type(model).__name__}")
    return seg_out, bond_out
