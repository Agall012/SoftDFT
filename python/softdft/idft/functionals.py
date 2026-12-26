"""Excess free-energy functionals on the grid (port of iDFT/functionals).

Each functional has ``eval_mu(bulk_system, fields)`` which adds its
contribution to ``fields.fourier.mu_ex_hat`` (and ``lng_hat``), and
``eval_fe(bulk_system, geometry, fields)`` which returns its free energy
summed over the true domain (no bin volume, as in Julia).

Registered names (as in Julia's iDFT registry): ideal, mfmt, TPT1mfmt, msa,
TPT1msa, sw.  ``bimsa`` exists only in the bulk code; ``coul`` is not a
functional (the Coulomb solver is always added separately).
"""

from __future__ import annotations

import math

import numpy as np

from .. import backend as B
from .. import kernels as K
from ..ilst.free_energy import (MFMTFreeEnergy, MSAFreeEnergy, SquareWellFreeEnergy,
                                TPT1MFMTFreeEnergy, TPT1MSAFreeEnergy)
from .grid import (delta_func_fft, real_slices, star_shape, step_func_fft,
                   vectored_delta_func_fft)

PI = math.pi


def _only(fe_model, cls):
    found = [m for m in fe_model if isinstance(m, cls)]
    if len(found) != 1:
        raise ValueError(f"Expected exactly one {cls.__name__} in the bulk model")
    return found[0]


def _ifft_real(a, nd):
    return B.ifftn_batch(a, nd).real


def _fft(a, nd):
    return B.fftn_batch(a, nd)


def _fmt_weights(geometry, diameters):
    """Weights (NB, 5, *NP_star): n2 (delta), n3 (step), nV2 x/y/z."""
    xp = B.xp
    NPs = star_shape(geometry)
    bw = geometry.bin_width
    W = np.zeros((len(diameters), 5) + NPs)
    for j, s in enumerate(diameters):
        b = s / 2.0
        W[j, 0] = delta_func_fft(NPs, bw, b)
        W[j, 1] = step_func_fft(NPs, bw, b)
        for v in range(len(geometry.NP)):
            W[j, 2 + v] = vectored_delta_func_fft(NPs, v, bw, b)
    return xp.asarray(W)


def _bead_weighted(fields, W, nd, ndim_spatial):
    """nai[j, m] as in compute_bead_weighted_densities (MFMT and TPT1MFMT)."""
    xp = B.xp
    rho_hat = fields.fourier.rho_beads_hat  # (NB, *NPs)
    NB = rho_hat.shape[0]
    nai = xp.zeros((NB, 5) + rho_hat.shape[1:])
    nai[:, 0:2] = xp.abs(_ifft_real(rho_hat[:, None] * W[:, 0:2], nd))
    nv = ndim_spatial  # vector slots beyond the grid dimension are zero weights
    if nv:
        nai[:, 2:2 + nv] = _ifft_real(rho_hat[:, None] * (1j * W[:, 2:2 + nv]), nd)
    return nai


def _pointwise_fmt(nai, diameters):
    """Weighted densities per point, capped at n3 = 0.95 (per-species form)."""
    xp = B.xp
    s = xp.asarray(diameters).reshape((-1,) + (1,) * (nai.ndim - 2))
    n0i = nai[:, 0] / (PI * s ** 2)
    n1i = nai[:, 0] / (2 * PI * s)
    n2i = nai[:, 0]
    n3i = nai[:, 1]
    nV1 = (nai[:, 2:5] / (2 * PI * s[:, None])).sum(axis=0)
    nV2 = nai[:, 2:5].sum(axis=0)
    n3 = n3i.sum(axis=0)
    fac = xp.where(n3 > 0.95, 0.95 / xp.where(n3 > 0, n3, 1.0), 1.0)
    return n0i * fac, n1i * fac, n2i * fac, n3i * fac, nV1 * fac, nV2 * fac


def _dphi_to_slots(d, diameters, shape_prefix):
    """dPhi_K[j, m] from the 10 derivative rows (same for every bead)."""
    xp = B.xp
    NB = len(diameters)
    out = xp.zeros((NB, 5) + d.shape[1:])
    for j, s in enumerate(diameters):
        out[j, 0] = d[0] / (PI * s ** 2) + d[1] / (2 * PI * s) + d[2]
        out[j, 1] = d[3]
        for v in range(3):
            out[j, 2 + v] = d[4 + v] / (2 * PI * s) + d[7 + v]
    return out


def _accumulate_fmt_mu(fields, W, dphi, nd, ndim_spatial):
    f = _fft(dphi[:, 0:2], nd)
    acc = (f * W[:, 0:2]).sum(axis=1)
    if ndim_spatial:
        fv = _fft(dphi[:, 2:2 + ndim_spatial], nd)
        acc = acc + (fv * (-1j * W[:, 2:2 + ndim_spatial])).sum(axis=1)
    fields.fourier.mu_ex_hat += acc


class IdealFunctional:
    ideal = True


class MFMTFunctional:
    def __init__(self, molsys, bulk, geometry):
        self.diameters = np.asarray(molsys.properties.monomers["diameters"], dtype=float)
        self.weight_fft_K = _fmt_weights(geometry, self.diameters)
        self.model = _only(bulk.fe_model, MFMTFreeEnergy)
        self.nd = len(geometry.NP)

    def _weighted(self, fields):
        nai = _bead_weighted(fields, self.weight_fft_K, self.nd, self.nd)
        n0i, n1i, n2i, n3i, nV1, nV2 = _pointwise_fmt(nai, self.diameters)
        return n0i.sum(0), n1i.sum(0), n2i.sum(0), n3i.sum(0), nV1, nV2

    def eval_mu(self, bulk_system, fields):
        xp = B.xp
        n0, n1, n2, n3, nV1, nV2 = self._weighted(fields)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            d = K.compute_mfmt_deriv(n0, n1, n2, n3, nV1, nV2)
        d = xp.where(n3 > 1e-10, d, 0.0)
        dphi = _dphi_to_slots(d, self.diameters, None)
        _accumulate_fmt_mu(fields, self.weight_fft_K, dphi, self.nd, self.nd)

    def eval_fe(self, bulk_system, geometry, fields):
        n0, n1, n2, n3, nV1, nV2 = self._weighted(fields)
        r = real_slices(geometry)
        with np.errstate(divide="ignore", invalid="ignore"):
            f = K.free_energy_mfmt(n0[r], n1[r], n2[r], n3[r],
                                   nV1[(slice(None),) + r], nV2[(slice(None),) + r])
        return float(B.xp.sum(f))


class TPT1MFMTFunctional:
    def __init__(self, molsys, bulk, geometry):
        self.diameters = np.asarray(molsys.properties.monomers["diameters"], dtype=float)
        self.weight_fft_K = _fmt_weights(geometry, self.diameters)
        self.model = _only(bulk.fe_model, TPT1MFMTFreeEnergy)
        self.bond_types = molsys.properties.bond_types
        self.nd = len(geometry.NP)

    def _bond_weighted(self, fields):
        xp = B.xp
        rbh = fields.fourier.rho_bonds_hat  # (MB, 2, *NPs)
        W = self.weight_fft_K
        out = xp.zeros(rbh.shape)
        for u, bond in enumerate(self.bond_types):
            for idx, i in enumerate(bond):
                out[u, idx] = xp.abs(B.ifftn(rbh[u, idx] * W[i, 0] / self.diameters[i] ** 2 / PI).real)
        return out

    def _all(self, fields):
        nai = _bead_weighted(fields, self.weight_fft_K, self.nd, self.nd)
        wtb = self._bond_weighted(fields)
        return _pointwise_fmt(nai, self.diameters), wtb

    def eval_mu(self, bulk_system, fields):
        xp = B.xp
        (n0i, n1i, n2i, n3i, nV1, nV2), wtb = self._all(fields)
        bsum = wtb[:, 0] + wtb[:, 1]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            d, lng = K.tpt1mfmt_deriv(bsum, self.bond_types, n0i, n1i, n2i, n3i,
                                      self.diameters, nV1, nV2)
        mask = n3i.sum(0) > 1e-10
        d = xp.where(mask, d, 0.0)
        lng = xp.where(mask, lng, 0.0)
        dphi = _dphi_to_slots(d, self.diameters, None)
        _accumulate_fmt_mu(fields, self.weight_fft_K, dphi, self.nd, self.nd)
        # accumulate_lng!
        W = self.weight_fft_K
        for u, bond in enumerate(self.bond_types):
            fl = B.fftn(lng[u].astype(complex))
            for idx, i in enumerate(bond):
                fields.fourier.lng_hat[u, idx] += fl * W[i, 0] / (PI * self.diameters[i] ** 2)

    def eval_fe(self, bulk_system, geometry, fields):
        (n0i, n1i, n2i, n3i, nV1, nV2), wtb = self._all(fields)
        r = real_slices(geometry)
        rr = (slice(None),) + r
        bsum = (wtb[:, 0] + wtb[:, 1])[rr]
        with np.errstate(divide="ignore", invalid="ignore"):
            f = K.tpt1mfmt_free_energy(bsum, self.bond_types, n0i[rr], n1i[rr], n2i[rr], n3i[rr],
                                       self.diameters, nV1[rr], nV2[rr])
        return float(B.xp.sum(f))


def _msa_weights(geometry, diameters):
    NPs = star_shape(geometry)
    W = np.zeros((len(diameters),) + NPs)
    for j, s in enumerate(diameters):
        b = s / 2.0
        W[j] = delta_func_fft(NPs, geometry.bin_width, b) / (4 * PI * b ** 2)
    return B.xp.asarray(W)


class MSAFunctional:
    def __init__(self, molsys, bulk, geometry):
        m = molsys.properties
        self.diameters = np.asarray(m.monomers["diameters"], dtype=float)
        self.valences = np.asarray(m.monomers["valences"], dtype=float)
        self.lB = m.system["bjerrum_length"]
        self.weight_fft_K = _msa_weights(geometry, self.diameters)
        self.model = _only(bulk.fe_model, MSAFreeEnergy)
        self.nd = len(geometry.NP)

    def _wt(self, fields):
        return B.xp.abs(_ifft_real(fields.fourier.rho_beads_hat * self.weight_fft_K, self.nd))

    def eval_mu(self, bulk_system, fields):
        wt = self._wt(fields)
        d = K.compute_msa_deriv(wt, self.diameters, self.valences, self.lB)
        fields.fourier.mu_ex_hat += _fft(d, self.nd) * self.weight_fft_K

    def eval_fe(self, bulk_system, geometry, fields):
        wt = self._wt(fields)[(slice(None),) + real_slices(geometry)]
        return float(B.xp.sum(K.free_energy_msa(wt, self.diameters, self.valences, self.lB)))


class TPT1MSAFunctional:
    def __init__(self, molsys, bulk, geometry):
        m = molsys.properties
        self.diameters = np.asarray(m.monomers["diameters"], dtype=float)
        self.valences = np.asarray(m.monomers["valences"], dtype=float)
        self.lB = m.system["bjerrum_length"]
        self.bond_types = m.bond_types
        self.weight_fft_K = _msa_weights(geometry, self.diameters)
        self.model = _only(bulk.fe_model, TPT1MSAFreeEnergy)
        self.nd = len(geometry.NP)

    def _wt(self, fields):
        xp = B.xp
        W = self.weight_fft_K
        wt = xp.abs(_ifft_real(fields.fourier.rho_beads_hat * W, self.nd))
        rbh = fields.fourier.rho_bonds_hat
        wtb = xp.zeros(rbh.shape)
        for u, bond in enumerate(self.bond_types):
            for idx, i in enumerate(bond):
                wtb[u, idx] = xp.abs(B.ifftn(rbh[u, idx] * W[i]).real)
        return wt, wtb

    def eval_mu(self, bulk_system, fields):
        wt, wtb = self._wt(fields)
        d, lng = K.tpt1msa_deriv(wtb[:, 0] + wtb[:, 1], self.bond_types, wt,
                                 self.diameters, self.valences, self.lB)
        W = self.weight_fft_K
        fields.fourier.mu_ex_hat += _fft(d, self.nd) * W
        for u, bond in enumerate(self.bond_types):
            fl = B.fftn(lng[u].astype(complex))
            for idx, i in enumerate(bond):
                fields.fourier.lng_hat[u, idx] += fl * W[i]

    def eval_fe(self, bulk_system, geometry, fields):
        wt, wtb = self._wt(fields)
        rr = (slice(None),) + real_slices(geometry)
        f = K.tpt1msa_free_energy((wtb[:, 0] + wtb[:, 1])[rr], self.bond_types, wt[rr],
                                  self.diameters, self.valences, self.lB)
        return float(B.xp.sum(f))


class SquareWellFunctional:
    def __init__(self, molsys, bulk, geometry):
        sw = molsys.properties.pairs["square_well"]
        diam = molsys.properties.monomers["diameters"]
        NPs = star_shape(geometry)
        W = np.zeros((len(sw["pairs"]),) + NPs)
        for u, (i, j) in enumerate(sw["pairs"]):
            lam = sw["lambdas"][u]
            W[u] = (step_func_fft(NPs, geometry.bin_width, lam * (diam[i] + diam[j]) / 2.0)
                    - step_func_fft(NPs, geometry.bin_width, (diam[i] + diam[j]) / 2.0))
        self.weight_fft_K = B.xp.asarray(W)
        self.sw = sw
        self.model = _only(bulk.fe_model, SquareWellFreeEnergy)
        self.nd = len(geometry.NP)

    def _field_hat(self, fields, i):
        xp = B.xp
        rh = fields.fourier.rho_beads_hat
        f = xp.zeros(rh.shape[1:], dtype=complex)
        for j in self.sw["species"]:
            pair = (i, j) if i < j else (j, i)
            if pair in self.sw["pairs"]:
                index = self.sw["pairs"].index(pair)
                f = f + rh[j] * self.weight_fft_K[index] * self.sw["energys"][index]
        return f

    def eval_mu(self, bulk_system, fields):
        for i in self.sw["species"]:
            # JULIA: subtracts the real part of the Fourier-space field
            fields.fourier.mu_ex_hat[i] -= self._field_hat(fields, i).real

    def eval_fe(self, bulk_system, geometry, fields):
        r = real_slices(geometry)
        fe = 0.0
        for i in self.sw["species"]:
            f = B.ifftn(self._field_hat(fields, i)).real[r]
            fe -= 0.5 * float(B.xp.sum(fields.rho_K.beads[i] * f))
        return fe


FUNCTIONAL_REGISTRY = {
    "ideal": IdealFunctional,
    "mfmt": MFMTFunctional,
    "TPT1mfmt": TPT1MFMTFunctional,
    "msa": MSAFunctional,
    "TPT1msa": TPT1MSAFunctional,
    "sw": SquareWellFunctional,
}


def validate_functional_keys(keys):
    unknown = [k for k in keys if k not in FUNCTIONAL_REGISTRY]
    if unknown:
        raise KeyError("Unknown functional(s): " + ", ".join(unknown))


def process_functionals(bulk_system, geometry):
    names = bulk_system.molsys.properties.fe_model
    validate_functional_keys(names)
    out = []
    for name in names:
        cls = FUNCTIONAL_REGISTRY[name]
        if getattr(cls, "ideal", False):
            continue
        out.append(cls(bulk_system.molsys, bulk_system.bulk, geometry))
    return tuple(out)
