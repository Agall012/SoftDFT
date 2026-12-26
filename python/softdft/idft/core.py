"""iDFT setup, external fields, Coulomb solver, objective and solver
(port of iDFT/setup, coordinate_system/.../external_fields, fixed_species,
coulomb and evaluation/objective)."""

from __future__ import annotations

import math

import numpy as np

from .. import backend as B
from .. import compat
from ..geometry import (ExtChargedWalls, ExtHardWalls, ExtInputExt, ExtPointChargeWalls,
                        ExtSquareWellWalls)
from ..ilst import IsingLST
from ..ilst.structures import SimulationEval
from ..solvers import AndersonMixing, solver_function
from .functionals import process_functionals
from .grid import (apply_mirroring, coul_func_fft, delta_func_fft, real_slices,
                   spectral_filter, star_shape)
from .species import eval_spatial_density_species, fixed_index
from .structures import (DensityFields, ExcessFields, FixedSpecies, FourierCache,
                         IsingDFT, SpatialFields)

PI = math.pi


# ---------------------------------------------------------------------------
# setup
# ---------------------------------------------------------------------------

def process_numerical(dataset):
    out = {}
    for k, v in (dataset.get("numerical") or {}).items():
        out[k] = float(v)
    return out


def process_propagator(molsys, geometry):
    NPs = star_shape(geometry)
    bt = molsys.properties.bond_types
    s = molsys.properties.monomers["diameters"]
    W = np.zeros((len(bt),) + NPs)
    for u, (i, j) in enumerate(bt):
        s_ij = (s[i] + s[j]) / 2.0
        W[u] = delta_func_fft(NPs, geometry.bin_width, s_ij) / (4 * PI * s_ij ** 2)
    return B.xp.asarray(W)


def process_fourier(molsys, geometry):
    xp = B.xp
    NPs = star_shape(geometry)
    NB = len(molsys.properties.species.monomers)
    MB = len(molsys.properties.bond_types)
    return FourierCache(
        rho_beads_hat=xp.zeros((NB,) + NPs, dtype=complex),
        mu_ex_hat=xp.zeros((NB,) + NPs, dtype=complex),
        mu_sim_hat=xp.zeros((NB,) + NPs, dtype=complex),
        rho_bonds_hat=xp.zeros((MB, 2) + NPs, dtype=complex),
        weight_bonds_hat=process_propagator(molsys, geometry),
        lng_hat=xp.zeros((MB, 2) + NPs, dtype=complex),
        surf_hat=xp.zeros(NPs, dtype=complex),
        filter=xp.asarray(spectral_filter(geometry)),
    )


def process_fields(molsys, geometry):
    xp = B.xp
    NP = tuple(geometry.NP)
    NB = len(molsys.properties.species.monomers)
    MB = len(molsys.properties.bond_types)
    segs = [xp.zeros((len(c.sequence), max(len(f) for f in c.state_family)) + NP)
            for c in molsys.configurations]
    dens = DensityFields(xp.zeros((NB,) + NP), xp.zeros((MB, 2) + NP), xp.zeros((NB,) + NP), segs)
    exc = ExcessFields(xp.zeros((NB,) + NP), xp.zeros((NB,) + NP), xp.zeros((MB, 2) + NP),
                       xp.zeros((NB,) + NP), xp.ones((NB,) + NP), xp.zeros(NP), np.zeros(1))
    fourier = process_fourier(molsys, geometry)
    fixed = [FixedSpecies.empty(len(c.sequence), len(NP)) for c in molsys.configurations]
    return SpatialFields(dens, exc, fourier, fixed)


def compute_wall_indices(dimensions, bin_width):
    lw = [round(0.0 / b) + 1 for b in bin_width]
    rw = [round(d / b) + 1 for d, b in zip(dimensions, bin_width)]
    return lw, rw  # 1-based, as in Julia


def determine_fixed(fixed_position, molsys, fields, geometry):
    s = molsys.properties.monomers["diameters"]
    bw = geometry.bin_width
    dims = geometry.dimensions
    NP = geometry.NP
    nd = len(NP)
    lw, rw = compute_wall_indices(dims, bw)
    if nd == 1:
        for u, fx in enumerate(fields.fixed):
            seq = molsys.configurations[u].sequence
            for L, isfixed in enumerate(fx.segments):
                if not isfixed:
                    continue
                dz = round(s[seq[L]] / bw[-1] / 2.0)
                tag = fixed_position[u][L]
                if tag == "left":
                    fx.coordinates[L] = (lw[-1] + dz - 1,)
                elif tag == "right":
                    fx.coordinates[L] = (rw[-1] - dz - 1,)
                else:
                    raise ValueError(f"Invalid grafting position tag for species {u + 1}, segment {L + 1}: '{tag}'")
    elif nd == 3:
        left = right = 0
        for u, fx in enumerate(fields.fixed):
            seq = molsys.configurations[u].sequence
            if sum(fx.segments) > 1:
                raise ValueError(f"Only one fixed segment per chain is allowed in 3D (species {u + 1}).")
            for L, isfixed in enumerate(fx.segments):
                if not isfixed:
                    continue
                dz = round(s[seq[L]] / bw[-1] / 2.0)
                xc = round(NP[0] / 2)        # 0-based; Julia round(Int, NP/2) + 1
                yc = round(NP[1] / 2)
                if dims[0] != dims[1]:
                    raise ValueError("For 3D brushes, wall dimensions in x and y must match.")
                print(f"Grafting density is currently specified as {fx.density[0]}")
                fx.density[0] = 1.0 / (dims[0] * dims[1])
                print(f"Updated grafting density: {fx.density[0]} based off system dimensions: x = {dims[0]} and y = {dims[1]}.")
                tag = fixed_position[u][L]
                if tag == "left":
                    right += 1
                    fx.coordinates[L] = (xc, yc, lw[-1] + dz - 1)
                elif tag == "right":
                    left += 1
                    fx.coordinates[L] = (xc, yc, rw[-1] - dz - 1)
                else:
                    raise ValueError(f"Invalid grafting position tag for species {u + 1}, segment {L + 1}: '{tag}'")
        if left > 1 or right > 1:
            raise ValueError("Only one brush may be attached to each wall in 3D.")
    else:
        if any(any(fx.segments) for fx in fields.fixed):
            raise NotImplementedError("Fixed segments are only supported in 1D and 3D (as in Julia).")


def process_fixed(dataset, molsys, fields, geometry):
    sd = dataset["species"]
    dens = molsys.properties.species.input_densities
    fixed_position = [[""] * len(c.sequence) for c in molsys.configurations]
    for u, fx in enumerate(fields.fixed):
        if "fixed" not in sd[u]:
            continue
        fd = sd[u]["fixed"]
        if dens[u] > 0.0:
            raise ValueError(f"Species {u + 1} defines a fixed segment but also has nonzero input density ({dens[u]}).\n"
                             "Simultaneous bulk and brush densities are not currently supported.")
        if "density" not in fd:
            raise ValueError(f"Species {u + 1} contains 'fixed' but does not specify a density.")
        fx.density[0] = float(fd["density"])
        if "segment" in fd and "position" in fd:
            seg, pos = fd["segment"], fd["position"]
            if len(seg) != len(pos):
                raise ValueError(f"Mismatch in number of fixed segments and specified positions for species {u + 1}.")
            for i, L in enumerate(seg):
                fx.segments[L - 1] = True
                fixed_position[u][L - 1] = pos[i]
        else:
            raise ValueError(f"Species {u + 1} contains 'fixed' but is missing 'segment' or 'position'.")
    determine_fixed(fixed_position, molsys, fields, geometry)


# ---------------------------------------------------------------------------
# external fields
# ---------------------------------------------------------------------------

def _axis_index(geometry, v):
    """1-based grid index along axis v, broadcastable to the spatial shape."""
    xp = B.xp
    nd = len(geometry.NP)
    shape = [1] * nd
    shape[v] = geometry.NP[v]
    return (xp.arange(geometry.NP[v]) + 1).reshape(shape)


def _eval_hard_walls(molsys, geometry, fields, ext):
    Ext, trapez = fields.excess.Ext, fields.excess.trapez
    diam = molsys.properties.monomers["diameters"]
    bw = geometry.bin_width
    for v, wp in enumerate(ext.positions):
        if not wp:
            continue
        lo, hi = wp
        idx = _axis_index(geometry, v)
        for j, d in enumerate(diam):
            lo_i = round((lo + d / 2.0) / bw[v]) + 1
            hi_i = round((hi - d / 2.0) / bw[v]) + 1
            below, at_lo = idx < lo_i, idx == lo_i
            above, at_hi = idx > hi_i, idx == hi_i
            Ext[j] = Ext[j] + B.xp.where(below, 1.0e20, 0.0)
            trapez[j] = B.xp.where(below, 1.0, B.xp.where(at_lo, 0.5, trapez[j]))
            Ext[j] = Ext[j] + B.xp.where(above, 1.0e20, 0.0)
            trapez[j] = B.xp.where(above, 1.0, B.xp.where(at_hi, 0.5, trapez[j]))


def _eval_charged_walls(molsys, geometry, fields, ext):
    xp = B.xp
    surf = xp.zeros(tuple(geometry.NP))
    bw = geometry.bin_width
    for v, wp in enumerate(ext.positions):
        if not wp:
            continue
        idx = _axis_index(geometry, v)
        for i, pos in enumerate(wp):
            g = round(pos / bw[v]) + 1
            surf = surf + xp.where(idx == g, ext.charges[v][i] / bw[v], 0.0)
    fields.fourier.surf_hat[real_slices(geometry)] += surf
    apply_mirroring(fields.fourier.surf_hat, geometry)


def _eval_pointcharge_walls(molsys, geometry, fields, ext):
    xp = B.xp
    NP = geometry.NP
    nd = len(NP)
    inv_vol = 1.0 / float(np.prod(geometry.bin_width))
    surf = xp.zeros(tuple(NP))
    for v, wp in enumerate(ext.positions):
        if not wp:
            continue
        plane = xp.ones(tuple(NP), dtype=bool)
        for v1 in range(nd):
            if v1 != v:
                c = round(NP[v1] / 2) + 1
                plane = plane & (_axis_index(geometry, v1) == c)
        idx = _axis_index(geometry, v)
        for i, pos in enumerate(wp):
            g = round(pos / geometry.bin_width[v]) + 1
            surf = surf + xp.where(plane & (idx == g), ext.charges[v][i] * inv_vol, 0.0)
    fields.fourier.surf_hat[real_slices(geometry)] += surf
    apply_mirroring(fields.fourier.surf_hat, geometry)


def _eval_sw_walls(molsys, geometry, fields, ext):
    Ext = fields.excess.Ext
    diam = molsys.properties.monomers["diameters"]
    names = {n: i for i, n in enumerate(ext.names)}
    bw = geometry.bin_width
    for dim, walls in enumerate(ext.positions):
        if not walls:
            continue
        lo, hi = walls
        idx = _axis_index(geometry, dim)
        for mi, mname in enumerate(molsys.properties.species.monomers):
            k = names.get(mname)
            if k is None:
                continue
            d = diam[mi]
            lam = ext.lambdas[dim][k]
            eps = ext.energys[dim][k]
            lo_i = round((lo + lam[0] * d / 2) / bw[dim]) + 1
            hi_i = round((hi - lam[1] * d / 2) / bw[dim]) + 1
            Ext[mi] = Ext[mi] + B.xp.where(idx <= lo_i, eps[0], B.xp.where(idx >= hi_i, eps[1], 0.0))


def _eval_input_external(molsys, geometry, fields, ext):
    # JULIA: this handler reads geometry.features["external_field"], which does
    # not exist on CartesianFeatures, so the Julia call fails.  Here the file
    # named in the input (default external_potential.csv) is read: one row per
    # grid point, columns = 0-based grid indices then one value per monomer.
    Ext = fields.excess.Ext
    path = ext.description.get("file", "external_potential.csv")
    data = np.loadtxt(path, delimiter=",", ndmin=2)
    nd = len(geometry.NP)
    ns = Ext.shape[0]
    if data.shape[1] != nd + ns:
        raise AssertionError(f"Expected {nd + ns} columns: dims + {ns} species.")
    for row in data:
        K = tuple(int(round(x)) for x in row[:nd])
        for s in range(ns):
            Ext[(s,) + K] = row[nd + s]


_EXT_HANDLERS = {
    ExtHardWalls: _eval_hard_walls,
    ExtChargedWalls: _eval_charged_walls,
    ExtPointChargeWalls: _eval_pointcharge_walls,
    ExtSquareWellWalls: _eval_sw_walls,
    ExtInputExt: _eval_input_external,
}


def eval_external_field(molsys, geometry, fields):
    ex = fields.excess
    ex.Ext[...] = 0.0
    ex.trapez[...] = 1.0
    fields.fourier.surf_hat[...] = 0.0
    for ext in geometry.external_field:
        h = _EXT_HANDLERS.get(type(ext))
        if h is None:
            raise NotImplementedError(f"No method defined for {type(ext).__name__}.")
        h(molsys, geometry, fields, ext)
    fields.fourier.surf_hat[...] = B.fftn(fields.fourier.surf_hat)


def process_guess(bulk_system, geometry, fields):
    xp = B.xp
    bulk, molsys = bulk_system.bulk, bulk_system.molsys
    rK = fields.rho_K
    ex = fields.excess
    Ext = ex.Ext
    for u, cfg in enumerate(molsys.configurations):
        for seg_i in range(len(cfg.sequence)):
            for idx_i, s in enumerate(cfg.state_family[seg_i]):
                ok = Ext[s] < 1e2
                rK.segments[u][seg_i, idx_i] = xp.where(
                    ok, bulk.rho.segments[u][seg_i, idx_i] * xp.exp(-xp.where(ok, Ext[s], 0.0)),
                    rK.segments[u][seg_i, idx_i])
    for j in range(rK.beads.shape[0]):
        ex.mu_ex_K[j] = bulk.mu_ex[j]
        rK.beads[j] = xp.where(Ext[j] < 1e2, bulk.rho.beads[j], rK.beads[j])
    bt = molsys.properties.bond_types
    for u in range(rK.bonds.shape[0]):
        for idx in range(2):
            ex.lng_K[u, idx] = bulk.lng[u]
            rK.bonds[u, idx] = xp.where(Ext[bt[u][idx]] < 1e2, bulk.rho.bonds[u, idx], rK.bonds[u, idx])


class CoulombFFT:
    def __init__(self, molsys, bulk, geometry):
        NPs = star_shape(geometry)
        self.weight_fft_K = B.xp.asarray(coul_func_fft(NPs, geometry.bin_width,
                                                       molsys.properties.system["bjerrum_length"]))


COULOMB_REGISTRY = {"coul": CoulombFFT}


def process_coulomb(bulk_system, geometry):
    return COULOMB_REGISTRY["coul"](bulk_system.molsys, bulk_system.bulk, geometry)


def setup_iDFT(dataset, bulk_system, geometry):
    numerics = process_numerical(dataset)
    functionals = process_functionals(bulk_system, geometry)
    coulomb = process_coulomb(bulk_system, geometry)
    fields = process_fields(bulk_system.molsys, geometry)
    process_fixed(dataset, bulk_system.molsys, fields, geometry)
    eval_external_field(bulk_system.molsys, geometry, fields)
    process_guess(bulk_system, geometry, fields)
    return IsingDFT(bulk_system, geometry, fields, functionals, coulomb, numerics)


# ---------------------------------------------------------------------------
# objective pieces
# ---------------------------------------------------------------------------

def get_onebody_potential(bulk_system, fields):
    xp = B.xp
    ex = fields.excess
    mp = bulk_system.molsys.properties.monomers
    psi = ex.Psi + float(ex.PsiC[0])
    val = mp["valences"]
    dmu = mp["delta_muH"]
    for j in range(len(val)):
        ex.lambda_K[j] = ex.mu_ex_K[j] + psi * val[j] + ex.Ext[j] + dmu[j]


def eval_spatial_density(bulk_system, geometry, fields):
    """In-place densities of all species (eval_spatial_density! in Julia)."""
    for seg in fields.rho_K.segments:
        seg[...] = 0.0
    fields.rho_K.bonds[...] = 0.0
    get_onebody_potential(bulk_system, fields)
    for u, ev in enumerate(bulk_system.bulk.evaluation):
        if isinstance(ev, SimulationEval):
            continue
        eval_spatial_density_species(u, bulk_system, geometry, fields, in_place=True)


def update_spatial_structures(bulk_system, geometry, fields):
    rK = fields.rho_K
    nd = len(geometry.NP)
    binvol = float(np.prod(geometry.bin_width))
    trapez = fields.excess.trapez
    rK.beads[...] = 0.0
    for u, cfg in enumerate(bulk_system.molsys.configurations):
        fx = fields.fixed[u]
        seg_arr = rK.segments[u]
        for seg_i in range(len(cfg.sequence)):
            for idx_i, s in enumerate(cfg.state_family[seg_i]):
                if fx.segments[seg_i]:
                    ks = fixed_index(seg_arr, nd, fx, seg_i, (idx_i, seg_i))
                    kb = fixed_index(rK.beads, nd, fx, seg_i, (s,))
                    rK.beads[kb] += seg_arr[ks] / binvol / trapez[kb]
                else:
                    rK.beads[s] += seg_arr[seg_i, idx_i]


def calc_rho_beads_hat(geometry, fields):
    xp = B.xp
    nd = len(geometry.NP)
    NB = fields.rho_K.beads.shape[0]
    f = xp.zeros((NB,) + star_shape(geometry), dtype=complex)
    f[(slice(None),) + real_slices(geometry)] = fields.rho_K.beads * fields.excess.trapez
    apply_mirroring(f, geometry)
    fields.fourier.rho_beads_hat[...] = B.fftn_batch(f, nd)


def calc_rho_bonds_hat(bulk_system, geometry, fields):
    xp = B.xp
    nd = len(geometry.NP)
    bt = bulk_system.molsys.properties.bond_types
    if not bt:
        return
    f = xp.zeros((len(bt), 2) + star_shape(geometry), dtype=complex)
    r = real_slices(geometry)
    trapez = fields.excess.trapez
    for u, (i, j) in enumerate(bt):
        f[(u, 0) + r] = fields.rho_K.bonds[u, 0] * trapez[i]
        f[(u, 1) + r] = fields.rho_K.bonds[u, 1] * trapez[j]
    apply_mirroring(f, geometry)
    fields.fourier.rho_bonds_hat[...] = B.fftn_batch(f, nd)


def eval_rho_hat(bulk_system, geometry, fields):
    calc_rho_beads_hat(geometry, fields)
    calc_rho_bonds_hat(bulk_system, geometry, fields)


def eval_mu_functionals(bulk_system, geometry, fields, functionals):
    fo = fields.fourier
    nd = len(geometry.NP)
    fo.mu_ex_hat[...] = fo.mu_sim_hat
    fo.lng_hat[...] = 0.0
    for f in functionals:
        f.eval_mu(bulk_system, fields)
    r = (slice(None),) + real_slices(geometry)
    mu = B.ifftn_batch(fo.mu_ex_hat, nd).real[r].copy()
    rr = (slice(None), slice(None)) + real_slices(geometry)
    lng = B.ifftn_batch(fo.lng_hat, nd).real[rr].copy() if fo.lng_hat.shape[0] else \
        B.xp.zeros(fields.excess.lng_K.shape)
    return mu, lng


def solve_poisson_eq(bulk_system, geometry, fields, coulomb):
    fo = fields.fourier
    val = B.xp.asarray(bulk_system.molsys.properties.monomers["valences"], dtype=float)
    f = fo.surf_hat + (fo.rho_beads_hat * val.reshape((-1,) + (1,) * len(geometry.NP))).sum(axis=0)
    f = f * coulomb.weight_fft_K
    return B.ifftn(f).real[real_slices(geometry)].copy()


def eval_coulomb_energy(bulk_system, geometry, fields, coulomb):
    fo = fields.fourier
    val = B.xp.asarray(bulk_system.molsys.properties.monomers["valences"], dtype=float)
    f = fo.surf_hat + (fo.rho_beads_hat * val.reshape((-1,) + (1,) * len(geometry.NP))).sum(axis=0)
    q = B.ifftn(f).real[real_slices(geometry)]
    return float(B.xp.sum(q * (fields.excess.Psi + float(fields.excess.PsiC[0])) / 2.0))


def _species_number_and_charge(bulk_system, geometry, fields, divide_by_length=True):
    xp = B.xp
    cfgs = bulk_system.molsys.configurations
    val = bulk_system.molsys.properties.monomers["valences"]
    nd = len(geometry.NP)
    binvol = float(np.prod(geometry.bin_width))
    trapez = fields.excess.trapez
    num = np.zeros(len(cfgs))
    chg = np.zeros(len(cfgs))
    for u, cfg in enumerate(cfgs):
        seg_arr = fields.rho_K.segments[u]
        fx = fields.fixed[u]
        for seg_i in range(len(cfg.sequence)):
            for idx_i, s in enumerate(cfg.state_family[seg_i]):
                if fx.segments[seg_i]:
                    n = float(seg_arr[fixed_index(seg_arr, nd, fx, seg_i, (idx_i, seg_i))])
                else:
                    n = float(xp.sum(seg_arr[seg_i, idx_i] * trapez[s])) * binvol
                num[u] += n
                chg[u] += n * val[s]
    return num, chg


def compute_neutrality_shift(bulk_system, geometry, fields):
    cfgs = bulk_system.molsys.configurations
    Qtot = float(sum(geometry.total_charge))
    num, chg = _species_number_and_charge(bulk_system, geometry, fields)
    for u, cfg in enumerate(cfgs):
        num[u] /= len(cfg.sequence)
        if num[u] <= 0.0:
            chg[u] = 0.0
        else:
            chg[u] /= num[u]
    for u, cfg in enumerate(cfgs):
        has_family = any(len(f) > 1 for f in cfg.state_family)
        has_fixed = any(fields.fixed[u].segments)
        is_sim = isinstance(bulk_system.bulk.evaluation[u], SimulationEval)
        if has_family or has_fixed or is_sim:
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
    return fields.excess.PsiC + Psi1C


def solve_coulomb(bulk_system, geometry, fields, coulomb):
    Psi = solve_poisson_eq(bulk_system, geometry, fields, coulomb)
    PsiC = compute_neutrality_shift(bulk_system, geometry, fields)
    return Psi, PsiC


def objective_dft_parts(bulk_system, geometry, fields, functionals, coulomb):
    eval_spatial_density(bulk_system, geometry, fields)
    update_spatial_structures(bulk_system, geometry, fields)
    eval_rho_hat(bulk_system, geometry, fields)
    mu, lng = eval_mu_functionals(bulk_system, geometry, fields, functionals)
    Psi, PsiC = solve_coulomb(bulk_system, geometry, fields, coulomb)
    return mu, lng, Psi, PsiC


def objective_dft(problem_data):
    bulk_system, geometry, fields, functionals, coulomb = problem_data[:5]
    return objective_dft_parts(bulk_system, geometry, fields, functionals, coulomb)


def solution_variables(dft_system):
    ex = dft_system.fields.excess
    return (ex.mu_ex_K, ex.lng_K, ex.Psi, ex.PsiC)


def solver_dft(dft_system, error_file=None, verbose=False):
    d = dft_system
    problem = (d.bulk_system, d.geometry, d.fields, d.functionals, d.coulomb)
    res = solver_function(AndersonMixing(), problem, objective_dft, solution_variables(d),
                          d.numerics, error_file=error_file, verbose=verbose)
    d.solver_result = res
    return res


def update_dft_state(dft_system):
    eval_spatial_density(dft_system.bulk_system, dft_system.geometry, dft_system.fields)
    update_spatial_structures(dft_system.bulk_system, dft_system.geometry, dft_system.fields)
    eval_rho_hat(dft_system.bulk_system, dft_system.geometry, dft_system.fields)
