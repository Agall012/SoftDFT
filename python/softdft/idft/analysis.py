"""Analysis and output files (port of iDFT/evaluation/analysis).

File names, headers and column order match the Julia outputs so the two codes'
results can be compared file by file.  Grid indices in files are 1-based and
run with the first coordinate fastest (Julia's ``CartesianIndices`` order).
"""

from __future__ import annotations

import itertools
import math
import os

import numpy as np

from .. import backend as B
from ..geometry import (ExtChargedWalls, ExtHardWalls, ExtSquareWellWalls)
from .species import eval_spatial_density_species, fixed_index
from .core import _species_number_and_charge


def jl_float(x) -> str:
    """Format a float roughly as Julia's ``string(::Float64)`` does."""
    x = float(x)
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    s = repr(x)
    if "e" in s:
        m, e = s.split("e")
        if "." not in m:
            m += ".0"
        e = str(int(e))
        return f"{m}e{e}"
    return s


def _iter_julia(shape):
    """Indices (0-based tuples) in column-major order."""
    for rev in itertools.product(*[range(n) for n in reversed(shape)]):
        yield tuple(reversed(rev))


def _np(a):
    return B.to_numpy(a)


def write_scalar_value(value, filename, label=None):
    with open(filename, "w") as fh:
        fh.write((f"{label}: " if label else "") + jl_float(value) + "\n")


def write_field_array(arr, filename, NP, names=None, layout="python"):
    """``arr`` is either a scalar field of shape ``NP`` or a multi-field array of
    shape ``(n, *NP)`` (Python layout)."""
    arr = _np(arr)
    NP = tuple(NP)
    nd = len(NP)
    with open(filename, "w") as fh:
        scalar = arr.shape == NP
        if names is not None:
            fh.write(" ".join(f"Index_{i + 1}" for i in range(nd)) + "  " + " ".join(names) + "\n")
        for K in _iter_julia(NP):
            if scalar:
                vals = [arr[K]]
            else:
                vals = [arr[(j,) + K] for j in range(arr.shape[0])]
            fh.write(" ".join(str(k + 1) for k in K) + "  " + " ".join(jl_float(v) for v in vals) + "\n")


def write_segment_array(rho_segments, molsys, NP):
    names = molsys.properties.species.monomers
    for i, (rho, cfg) in enumerate(zip(rho_segments, molsys.configurations)):
        rho = _np(rho)
        nseg = rho.shape[0]
        if nseg <= 1:
            continue
        fam = cfg.state_family
        fn = "rho_segments_" + molsys.properties.species.species[i] + ".txt"
        with open(fn, "w") as fh:
            heads = [f"seg{s + 1}_{names[g]}" for s in range(nseg) for g in fam[s]]
            fh.write(" ".join(f"Index_{d + 1}" for d in range(len(NP))) + "  " + " ".join(heads) + "\n")
            for K in _iter_julia(tuple(NP)):
                vals = [rho[(s, li) + K] for s in range(nseg) for li in range(len(fam[s]))]
                fh.write(" ".join(str(k + 1) for k in K) + "  " + " ".join(jl_float(v) for v in vals) + "\n")


def write_state_fraction_profiles(rho_segments, molsys, NP, out_prefix="state_fraction_"):
    names = molsys.properties.species.monomers
    for i, (rho, cfg) in enumerate(zip(rho_segments, molsys.configurations)):
        fam = cfg.state_family
        if not any(len(f) > 1 for f in fam):
            continue
        rho = _np(rho)
        fn = out_prefix + molsys.properties.species.species[i] + ".txt"
        with open(fn, "w") as fh:
            heads = [f"seg{s + 1}_{names[st]}" for s in range(len(fam)) for st in fam[s]]
            fh.write(" ".join(f"Index_{d + 1}" for d in range(len(NP))) + "  " + " ".join(heads) + "\n")
            for K in _iter_julia(tuple(NP)):
                vals = []
                for s in range(len(fam)):
                    loc = [rho[(s, li) + K] for li in range(len(fam[s]))]
                    den = sum(loc)
                    vals += [v / den for v in loc] if den > 0 else [0.0] * len(loc)
                fh.write(" ".join(str(k + 1) for k in K) + "  " + " ".join(jl_float(v) for v in vals) + "\n")


def write_total_state_fractions(rho_segments, molsys, NP, out_prefix="total_state_fractions_"):
    for i, (rho, cfg) in enumerate(zip(rho_segments, molsys.configurations)):
        fam = cfg.state_family
        if not any(len(f) > 1 for f in fam):
            continue
        rho = _np(rho)
        max_states = max(len(f) for f in fam)
        sums = np.zeros(max_states)
        counts = np.zeros(max_states, dtype=int)
        fn = out_prefix + molsys.properties.species.species[i] + ".txt"
        with open(fn, "w") as fh:
            fh.write("segment " + " ".join(f"state{n + 1}" for n in range(max_states)) + "\n")
            for s in range(len(fam)):
                ns = len(fam[s])
                if ns == 1:
                    continue
                loc = [float(rho[s, li].sum()) for li in range(ns)]
                tot = sum(loc)
                normed = [v / tot for v in loc] if tot > 0 else [0.0] * ns
                for j in range(ns):
                    sums[j] += normed[j]
                    counts[j] += 1
                padded = [jl_float(v) for v in normed] + [""] * (max_states - ns)
                fh.write(f"{s + 1} " + " ".join(padded) + "\n")
            fh.write("\n# Average state fractions across all dissociating segments:\n")
            avg = [jl_float(sums[j] / counts[j]) if counts[j] > 0 else "" for j in range(max_states)]
            fh.write("avg " + " ".join(avg) + "\n")


# ---------------------------------------------------------------------------
# contact value theorem
# ---------------------------------------------------------------------------

def _cvt_one(molsys, geometry, fields, ext):
    NP = geometry.NP
    nd = len(NP)
    contr = np.zeros((2, nd))
    bw = geometry.bin_width
    diam = molsys.properties.monomers["diameters"]
    rho = _np(fields.rho_K.beads)
    if isinstance(ext, ExtHardWalls):
        for v, wp in enumerate(ext.positions):
            if not wp:
                continue
            lo, hi = wp
            for j, d in enumerate(diam):
                lo_i = round((lo + d / 2.0) / bw[v]) + 1
                hi_i = round((hi - d / 2.0) / bw[v]) + 1
                # Julia: K = (NP[1:end-1]..., idx) (last axis, others at their maximum)
                K = tuple(n - 1 for n in NP[:-1]) + (lo_i - 1,)
                contr[0, v] += rho[(j,) + K]
                K = tuple(n - 1 for n in NP[:-1]) + (hi_i - 1,)
                contr[1, v] += rho[(j,) + K]
        return contr
    if isinstance(ext, ExtChargedWalls):
        lB = molsys.properties.system["bjerrum_length"]
        for v, wp in enumerate(ext.positions):
            if not wp:
                continue
            contr[0, v] = -2.0 * math.pi * lB * ext.charges[v][0] ** 2
            contr[1, v] = -2.0 * math.pi * lB * ext.charges[v][1] ** 2
        return contr
    if isinstance(ext, ExtSquareWellWalls):
        names = {n: i for i, n in enumerate(ext.names)}
        for dim, walls in enumerate(ext.positions):
            if not walls:
                continue
            lo, hi = walls
            for mi, mname in enumerate(molsys.properties.species.monomers):
                k = names.get(mname)
                if k is None:
                    continue
                d = diam[mi]
                lam = ext.lambdas[dim][k]
                eps = ext.energys[dim][k]
                lo_i = round((lo + lam[0] * d / 2) / bw[dim]) + 1
                hi_i = round((hi - lam[1] * d / 2) / bw[dim]) + 1
                K = tuple(n - 1 for n in NP[:-1]) + (lo_i - 1,)
                contr[0, dim] += rho[(mi,) + K] * (math.exp(eps[0]) - 1.0)
                K = tuple(n - 1 for n in NP[:-1]) + (hi_i - 1,)
                contr[1, dim] += rho[(mi,) + K] * (math.exp(eps[1]) - 1.0)
        return contr
    print(f"contact_value_theorem not specified for {ext}.")
    return np.zeros(nd)


def contact_value_theorem(molsys, geometry, fields, filename="cvt.txt"):
    nd = len(geometry.NP)
    contr = np.zeros((2, nd))
    for ext in geometry.external_field:
        contr = contr + _cvt_one(molsys, geometry, fields, ext)
    if filename:
        with open(filename, "w") as fh:
            fh.write("# Contact Value Theorem results\n")
            for d in range(nd):
                fh.write(f"dim{d + 1}  {jl_float(contr[0, d])}  {jl_float(contr[1, d])}\n")
    return contr


# ---------------------------------------------------------------------------
# thermodynamics
# ---------------------------------------------------------------------------

def get_num_species(bulk_system, geometry, fields):
    num, _ = _species_number_and_charge(bulk_system, geometry, fields)
    for u, cfg in enumerate(bulk_system.molsys.configurations):
        num[u] /= len(cfg.sequence)
    return num


def excess_adsorption(bulk_system, geometry, fields):
    xp = B.xp
    cfgs = bulk_system.molsys.configurations
    nd = len(geometry.NP)
    binvol = float(np.prod(geometry.bin_width))
    trapez, Ext = fields.excess.trapez, fields.excess.Ext
    out = np.zeros(len(cfgs))
    for u, cfg in enumerate(cfgs):
        seg = fields.rho_K.segments[u]
        bseg = bulk_system.bulk.rho.segments[u]
        fx = fields.fixed[u]
        for s_i in range(len(cfg.sequence)):
            for idx_i, st in enumerate(cfg.state_family[s_i]):
                if fx.segments[s_i]:
                    n = float(seg[fixed_index(seg, nd, fx, s_i, (idx_i, s_i))])
                else:
                    m = Ext[st] < 100.0
                    n = float(xp.sum(xp.where(m, (seg[s_i, idx_i] - bseg[s_i, idx_i]) * trapez[st], 0.0))) * binvol
                out[u] += n / len(cfg.sequence)
    return out


def eval_fe_functional(bulk_system, geometry, fields, functionals):
    return sum(f.eval_fe(bulk_system, geometry, fields) for f in functionals)


def grand_potential(dft_system):
    xp = B.xp
    d = dft_system
    f = d.fields
    Omega = eval_fe_functional(d.bulk_system, d.geometry, f, d.functionals)
    Omega -= float(xp.sum(f.rho_K.beads * f.excess.mu_ex_K * f.excess.trapez))
    Omega += float(xp.sum(f.rho_K.bonds * f.excess.lng_K / 2.0))
    Omega *= float(np.prod(d.geometry.bin_width))
    Omega -= float(np.sum(get_num_species(d.bulk_system, d.geometry, f)))
    return Omega


def brush_height(dft_system, filename="brush_height.txt"):
    """Twice the mean segment distance from the wall for species with a fixed
    segment.  Returns ``{species: height}`` and writes ``filename``."""
    f = dft_system.fields
    molsys = dft_system.bulk_system.molsys
    names = molsys.properties.species.species
    NP = dft_system.geometry.NP
    bw = dft_system.geometry.bin_width
    if not any(any(fx.segments) for fx in f.fixed):
        return {}
    trapez = _np(f.excess.trapez)
    z_vec = np.array([k * bw[-1] for k in range(NP[-1])])
    first = np.arange(NP[0])  # Julia uses K[1], the first grid index
    zK = z_vec[first].reshape((NP[0],) + (1,) * (len(NP) - 1))
    out = {}
    lines = ["# Brush heights per species (computed as 2 * <z>)", "# Format: species brush_height"]
    for i, name in enumerate(names):
        cfg = molsys.configurations[i]
        fx = f.fixed[i]
        if not any(fx.segments):
            continue
        rho = _np(f.rho_K.segments[i])
        num = den = 0.0
        for seg in range(len(cfg.sequence)):
            for idx, st in enumerate(cfg.state_family[seg]):
                if fx.segments[seg]:
                    val = rho[seg, idx] / bw[-1]
                else:
                    val = rho[seg, idx] * trapez[st]
                num += float(np.sum(val * zK))
                den += float(np.sum(val))
        h = 2 * num / den if den > 0 else 0.0
        out[name] = h
        lines.append(f"{name} {jl_float(h)}")
    if filename:
        with open(filename, "w") as fh:
            fh.write("\n".join(lines) + "\n")
    return out


def degree_of_ionization(dft_system, species_index=0, state_index=1):
    """Average fraction of ``state_index`` (0-based) over multistate segments,
    as on the ``avg`` line of total_state_fractions (no file written)."""
    cfg = dft_system.bulk_system.molsys.configurations[species_index]
    rho = _np(dft_system.fields.rho_K.segments[species_index])
    vals = []
    for s, fam in enumerate(cfg.state_family):
        if len(fam) == 1:
            continue
        loc = [float(rho[s, li].sum()) for li in range(len(fam))]
        tot = sum(loc)
        vals.append(loc[state_index] / tot if tot > 0 else 0.0)
    return float(np.mean(vals)) if vals else float("nan")


def write_dft_fields(mu_ex_K, lng_K, Psi, PsiC, filename="dft_fields.txt"):
    """Restart file.  In 1D the format is identical to Julia's restart_fields.txt
    (indices 1-based, Julia index order); in 2D/3D every grid index is written."""
    mu = _np(mu_ex_K)
    lng = _np(lng_K)
    psi = _np(Psi)
    psic = np.asarray(PsiC)
    nd = psi.ndim
    with open(filename, "w") as fh:
        jl_mu = tuple(psi.shape) + (mu.shape[0],)
        fh.write("# mu_ex_K\n")
        fh.write(f"# size = {jl_mu}\n")
        for K in itertools.product(*[range(n) for n in psi.shape]):
            for j in range(mu.shape[0]):
                fh.write("mu_ex_K " + " ".join(str(k + 1) for k in K) + f" {j + 1} {jl_float(mu[(j,) + K])}\n")
        fh.write("\n# lng_K\n")
        fh.write(f"# size = {tuple(psi.shape) + (2, lng.shape[0])}\n")
        for K in itertools.product(*[range(n) for n in psi.shape]):
            for e in range(2):
                for u in range(lng.shape[0]):
                    fh.write("lng_K " + " ".join(str(k + 1) for k in K) + f" {e + 1} {u + 1} {jl_float(lng[(u, e) + K])}\n")
        fh.write("\n# Psi\n")
        fh.write(f"# size = {tuple(psi.shape)}\n")
        for n, K in enumerate(_iter_julia(psi.shape)):
            fh.write(f"Psi {n + 1} {jl_float(psi[K])}\n")
        fh.write("\n# PsiC\n")
        fh.write(f"# size = ({psic.size},)\n")
        for i, v in enumerate(psic.reshape(-1)):
            fh.write(f"PsiC {i + 1} {jl_float(v)}\n")
    del nd


def read_dft_fields(filename, nd=1):
    """Read a restart file written by Julia or by :func:`write_dft_fields`.

    Returns ``mu_ex_K (NB, *NP)``, ``lng_K (MB, 2, *NP)``, ``Psi``, ``PsiC`` in
    the Python layout.
    """
    mu, lng, psi, psic = {}, {}, {}, {}
    with open(filename) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split()
            if p[0] == "mu_ex_K":
                mu[tuple(int(x) for x in p[1:-1])] = float(p[-1])
            elif p[0] == "lng_K":
                lng[tuple(int(x) for x in p[1:-1])] = float(p[-1])
            elif p[0] == "Psi":
                psi[int(p[1])] = float(p[2])
            elif p[0] == "PsiC":
                psic[int(p[1])] = float(p[2])
            else:
                raise ValueError(f"Unknown field entry: {p[0]}")
    sp_mu = [max(k[d] for k in mu) for d in range(nd)]
    NB = max(k[nd] for k in mu)
    MB = max(k[nd + 1] for k in lng) if lng else 0
    mu_a = np.zeros((NB,) + tuple(sp_mu))
    for k, v in mu.items():
        mu_a[(k[nd] - 1,) + tuple(x - 1 for x in k[:nd])] = v
    lng_a = np.zeros((MB, 2) + tuple(sp_mu))
    for k, v in lng.items():
        lng_a[(k[nd + 1] - 1, k[nd] - 1) + tuple(x - 1 for x in k[:nd])] = v
    psi_a = np.zeros(int(np.prod(sp_mu)))
    for i, v in psi.items():
        psi_a[i - 1] = v
    psi_a = psi_a.reshape(tuple(sp_mu), order="F")
    psic_a = np.zeros(max(psic) if psic else 1)
    for i, v in psic.items():
        psic_a[i - 1] = v
    return mu_a, lng_a, psi_a, psic_a


def load_dft_fields(dft_system, filename):
    ex = dft_system.fields.excess
    mu, lng, psi, psic = read_dft_fields(filename, nd=len(dft_system.geometry.NP))
    for name, a, b in (("mu_ex_K", ex.mu_ex_K, mu), ("lng_K", ex.lng_K, lng),
                       ("Psi", ex.Psi, psi), ("PsiC", ex.PsiC, psic)):
        if tuple(a.shape) != tuple(b.shape):
            raise ValueError(f"{name} size mismatch: system {a.shape}, restart {b.shape}")
        a[...] = B.xp.asarray(b) if not isinstance(a, np.ndarray) else b
    print(f"Loaded DFT restart fields from: {filename}")


def output_arrays(dft_system):
    d = dft_system
    molsys = d.bulk_system.molsys
    NP = d.geometry.NP
    write_field_array(excess_adsorption(d.bulk_system, d.geometry, d.fields), "excess_adsorption.txt",
                      (len(d.bulk_system.bulk.rho.species),))
    write_field_array(d.fields.excess.Psi, "MEP.txt", NP, names=["MEP"])
    write_field_array(d.fields.rho_K.beads, "rho_beads_K.txt", NP, names=molsys.properties.species.monomers)
    write_segment_array(d.fields.rho_K.segments, molsys, NP)
    write_state_fraction_profiles(d.fields.rho_K.segments, molsys, NP)
    write_total_state_fractions(d.fields.rho_K.segments, molsys, NP)


def call_analysis(dft_system, directory=None):
    """Write every Julia output file (in ``directory`` or the working directory)."""
    old = os.getcwd()
    if directory is not None:
        os.makedirs(directory, exist_ok=True)
        os.chdir(directory)
    try:
        d = dft_system
        contact_value_theorem(d.bulk_system.molsys, d.geometry, d.fields)
        write_scalar_value(grand_potential(d), "grand_potential.txt")
        brush_height(d)
        output_arrays(d)
        ex = d.fields.excess
        write_dft_fields(ex.mu_ex_K, ex.lng_K, ex.Psi, ex.PsiC, filename="restart_fields.txt")
    finally:
        os.chdir(old)


def calc_density_ij(u, segment_i, coord_i, dft_system):
    """Density of species ``u`` with ``segment_i`` (0-based) pinned at ``coord_i``
    (1D); writes density_ij.txt as in Julia."""
    d = dft_system
    fx = d.fields.fixed[u]
    fx.density[0] = 1.0
    fx.segments[segment_i] = True
    fx.coordinates[segment_i] = (int(math.floor(coord_i / d.geometry.bin_width[0])),)
    seg, _ = eval_spatial_density_species(u, d.bulk_system, d.geometry, d.fields, in_place=False)
    write_field_array(_np(seg)[:, 0], "density_ij.txt", d.geometry.NP)
    fx.density[0] = 0.0
    fx.segments[segment_i] = False
    fx.coordinates[segment_i] = tuple([0] * len(d.geometry.NP))
