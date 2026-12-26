"""Single-chain (SCMF) excess functionals (port of SoftMC/scmf/functionals/).

* ``ScTPT1mfmtFunctional`` -> excluded_volume/TPT1mfmt.jl  (``scTPT1mfmtFunctional``)
* ``ScTPTNmfmtFunctional`` -> excluded_volume/TPTNmfmt.jl  (``scTPTNmfmtFunctional``)
* ``ScTPT1msaFunctional``  -> electrostaticcorrelations/TPT1msa.jl
* ``ScTPTNmsaFunctional``  -> electrostaticcorrelations/TPTNmsa.jl
* ``process_functionals``  -> setup/setup_steps/process_functionals.jl and functionals.jl

Each functional has three parts, as in Julia:

``eval_two_body_terms(bulk_system, fields, geometry)``
    weighted densities on the grid that the Monte Carlo energy uses
    (``nai_K`` for MFMT, ``Zeff_K`` / ``kappa_K`` for MSA);
``calculate_E_LR(u, config, dft_system)``
    the bonded (TPT1) or all-pair (TPTN-MSA) energy of one chain, in kT;
``eval_mu_functional(bulk_system, fields, geometry, configuration)``
    adds the functional derivative carried by the simulated chains to
    ``fields.fourier.mu_sim_hat``, which the iDFT solver adds to its excess
    chemical potential.

Layouts: ``weight_fft_K`` ``(NB, 5, *NP_star)`` (MFMT) or ``(NB, *NP_star)``
(MSA), ``nai_K`` ``(NB, 5, *NP)``, ``dlny_na_K[j, i, m, *NP]`` (Julia
``dlny_na_K[K, m, i, j]``), ``Zeff_K`` ``(NB, *NP)``, ``dZeff_K[W, J, *NP]``
(Julia ``dZeff_K[K, J, W]``), ``kappa_K`` ``NP``, ``dkappa_K`` ``(NB, *NP)``.

Grid-wide formulas are vectorised with the backend array module
(``softdft.backend.xp``).  The per-chain energies used inside the Monte Carlo
moves are evaluated on host (NumPy) copies of the weighted densities, one
vectorised call per chain, because they are called thousands of times per
iteration on a handful of grid points.
"""

from __future__ import annotations

import math

import numpy as np

from .. import backend as B
from .. import kernels as KR
from ..idft.functionals import FUNCTIONAL_REGISTRY as IDFT_FUNCTIONAL_REGISTRY
from ..idft.functionals import _bead_weighted, _fmt_weights, _msa_weights, _only
from ..idft.grid import apply_mirroring, real_slices, star_shape
from ..ilst.free_energy import MFMTFreeEnergy, MSAFreeEnergy
from .utilities import build_indices, check_bounds, check_overlap_fast, chain_info, host, scatter_add

PI = math.pi


def species_norm(u, bulk_system, fields, num_chains, binned):
    """Density carried by one bead of one chain copy, per bin volume (the
    ``norm`` of compute_pointwise_derivative)."""
    if any(fields.fixed[u].segments):
        return float(fields.fixed[u].density[0]) / num_chains / binned
    return float(bulk_system.bulk.rho.species[u]) / num_chains / binned


def _chain_beads(u, config_u, molsys, bin_width, NP):
    """Species index and 0-based grid index of every bead of every chain."""
    info = chain_info(molsys, u)
    st = np.rint(config_u[..., 3]).astype(np.int64)
    species = info.fam_arr[np.arange(info.MTS), st]
    idx = build_indices(config_u, bin_width)
    return info, species, idx


# ---------------------------------------------------------------------------
# hard-sphere bonding (TPT1-MFMT) seen by the simulated chains
# ---------------------------------------------------------------------------

class ScTPT1mfmtFunctional:
    name = "TPT1mfmt"

    def __init__(self, molsys, bulk, geometry):
        xp = B.xp
        self.diameters = np.asarray(molsys.properties.monomers["diameters"], dtype=float)
        NB = len(self.diameters)
        NP = tuple(geometry.NP)
        self.weight_fft_K = _fmt_weights(geometry, self.diameters)
        self.nai_K = xp.zeros((NB, 5) + NP)
        self.dlny_na_K = xp.zeros((NB, NB, 5) + NP)
        self.model = _only(bulk.fe_model, MFMTFreeEnergy)
        self.nd = len(NP)
        s = self.diameters
        s_ij = (s[:, None] + s[None, :]) / 2.0
        self.tau = s[:, None] * s[None, :] / s_ij  # tau[i, j]
        self._nai_host = None

    # -- grid parts -----------------------------------------------------
    def compute_bead_weighted_densities(self, bulk_system, fields):
        return _bead_weighted(fields, self.weight_fft_K, self.nd, self.nd)

    def eval_two_body_terms(self, bulk_system, fields, geometry):
        nai_star = self.compute_bead_weighted_densities(bulk_system, fields)
        self.nai_K[...] = nai_star[(slice(None), slice(None)) + real_slices(geometry)]
        self._nai_host = None

    def _derivFE(self):
        """derivFE_TPTNmfmt! at every grid point (into ``dlny_na_K``)."""
        xp = B.xp
        nai = self.nai_K
        n2 = nai[:, 0].sum(axis=0)
        n3 = nai[:, 1].sum(axis=0)
        nV2 = nai[:, 2:5].sum(axis=0)
        mask = n3 > 1e-10
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            Xi = xp.maximum(1.0 - (nV2 ** 2).sum(axis=0) / n2 ** 2, 0.0)
            inv = 1.0 / (1.0 - n3)
            term2 = n2 * Xi / 4.0 * inv ** 2
            term3 = n2 ** 2 * Xi / 72.0 * inv ** 3
            d = self.dlny_na_K
            NB = len(self.diameters)
            for i in range(NB):
                for j in range(NB):
                    t = float(self.tau[i, j])
                    y = inv + term2 * t + term3 * t * t
                    d[j, i, 0] = xp.where(mask, (t / 4.0 * inv ** 2 + n2 * t * t * inv ** 3 / 36.0) / y, 0.0)
                    d[j, i, 1] = xp.where(mask, (inv ** 2 + n2 * Xi / 2.0 * inv ** 3 * t
                                                 + n2 ** 2 * Xi / 24.0 * inv ** 4 * t * t) / y, 0.0)
                    pre = (t / (2.0 * n2) * inv ** 2 + t * t / 36.0 * inv ** 3) / y
                    for v in range(3):
                        d[j, i, 2 + v] = xp.where(mask, -nV2[v] * pre, 0.0)

    def compute_pointwise_derivative(self, bulk_system, geometry, fields, configuration):
        """Returns dPhi on the calculation domain, shape ``(5, *NP_star)``
        (accumulated on the host, returned as a backend array).

        Julia's ``dPhi_K[K*, m, alpha]`` gets the same value for every bead type
        ``alpha``, so only one copy is kept here.
        """
        xp = B.xp
        nai = self.nai_K
        n3 = nai[:, 1].sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            fac = xp.where(n3 > 0.95, 0.95 / xp.where(n3 > 0, n3, 1.0), 1.0)
        # JULIA: the 0.95 cap scales the stored nai_K in place (views in Julia).
        nai *= fac
        self._nai_host = None
        self._derivFE()

        molsys = bulk_system.molsys
        bw = geometry.bin_width
        NP = tuple(geometry.NP)
        binned = float(np.prod(bw))
        NPs = star_shape(geometry)
        acc = np.zeros((5,) + NPs)
        d_host = host(self.dlny_na_K)
        off = tuple(geometry.offset)
        for u, config_u in enumerate(configuration):
            nch = len(config_u)
            if nch == 0:
                continue
            norm = species_norm(u, bulk_system, fields, nch, binned)
            info, species, idx = _chain_beads(u, config_u, molsys, bw, NP)
            # JULIA: only index-adjacent beads (L, L+1) are treated as bonded,
            # which assumes a linear chain.
            L, L1 = info.adj_L, info.adj_L1
            KL = tuple(a[:, L].ravel() for a in idx)
            KL1 = tuple(a[:, L1].ravel() for a in idx)
            check_bounds(KL, NP, "compute_pointwise_derivative")
            check_bounds(KL1, NP, "compute_pointwise_derivative")
            i = species[:, L].ravel()
            j = species[:, L1].ravel()
            vK = d_host[(j, i, slice(None)) + KL]     # (npairs, 5)
            vK1 = d_host[(j, i, slice(None)) + KL1]
            Ks = tuple(k + o for k, o in zip(KL, off))
            K1s = tuple(k + o for k, o in zip(KL1, off))
            scatter_add(acc, (slice(None),) + Ks, -(norm * vK / 2.0).T)
            scatter_add(acc, (slice(None),) + K1s, -(norm * vK1 / 2.0).T)
        acc = B.xp.asarray(acc)
        apply_mirroring(acc, geometry)
        return acc

    def accumulate_mu_ex(self, fields, dPhi):
        xp = B.xp
        W = self.weight_fft_K
        f = B.fftn_batch(xp.asarray(dPhi, dtype=complex), self.nd)   # (5, *NPs)
        acc = (f[None, 0:2] * W[:, 0:2]).sum(axis=1)
        acc = acc + (f[None, 2:5] * (-1j * W[:, 2:5])).sum(axis=1)
        fields.fourier.mu_sim_hat += acc

    def eval_mu_functional(self, bulk_system, fields, geometry, configuration):
        dPhi = self.compute_pointwise_derivative(bulk_system, geometry, fields, configuration)
        self.accumulate_mu_ex(fields, dPhi)

    # -- Monte Carlo energy ---------------------------------------------
    def _host_nai(self):
        if self._nai_host is None:
            self._nai_host = host(self.nai_K)
        return self._nai_host

    @staticmethod
    def calc_lny_hs(g, tau):
        """log y_HS for weighted densities ``g`` of shape ``(NB, 5, n)``."""
        n2 = g[:, 0].sum(axis=0)
        n3 = g[:, 1].sum(axis=0)
        nV2 = g[:, 2:5].sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            Xi = np.maximum(1.0 - (nV2 ** 2).sum(axis=0) / n2 ** 2, 0.0)
            y = (1.0 / (1.0 - n3) + n2 * Xi / 4.0 / (1.0 - n3) ** 2 * tau
                 + n2 ** 2 * Xi / 72.0 / (1.0 - n3) ** 3 * tau ** 2)
            if np.any(y < 0.0):
                raise ValueError("DomainError: log of a negative y_HS (Julia's log throws here)")
            return np.log(y)

    def calculate_E_LR(self, u, config, dft_system):
        molsys = dft_system.bulk_system.molsys
        geometry = dft_system.geometry
        info, species, idx = _chain_beads(u, config, molsys, geometry.bin_width, geometry.NP)
        P, C = info.bond_P, info.bond_C
        if P.size == 0:
            return 0.0
        KP = tuple(a[P] for a in idx)
        KC = tuple(a[C] for a in idx)
        check_bounds(KP, geometry.NP, "calculate_E_LR")
        check_bounds(KC, geometry.NP, "calculate_E_LR")
        tau = self.tau[species[P], species[C]]
        nai = self._host_nai()
        lng_K = self.calc_lny_hs(nai[(slice(None), slice(None)) + KP], tau)
        lng_K1 = self.calc_lny_hs(nai[(slice(None), slice(None)) + KC], tau)
        return -float(np.sum((lng_K + lng_K1) / 2.0))


class ScTPTNmfmtFunctional(ScTPT1mfmtFunctional):
    name = "TPTNmfmt"

    def calculate_E_LR(self, u, config, dft_system):
        molsys = dft_system.bulk_system.molsys
        # JULIA: check_overlap returns true when there is NO overlap, so this
        # line gives 1e20 (weight exp(-1e20) = 0) to every non-overlapping
        # chain, and the TPT1 value to overlapping ones.  Kept as written.
        if check_overlap_fast(u, config, molsys):
            return 1e20
        return super().calculate_E_LR(u, config, dft_system)


# ---------------------------------------------------------------------------
# electrostatic bonding (TPT1-MSA) and all-pair screened Coulomb (TPTN-MSA)
# ---------------------------------------------------------------------------

def _msa_pieces(rho, D, Zp, lB):
    """Shared intermediate quantities of derivFE_TPT1msa / derivFE_TPTNmsa,
    vectorised over the trailing grid axes of ``rho`` (shape ``(NB, ...)``)."""
    xp = B.xp
    sh = (-1,) + (1,) * (rho.ndim - 1)
    D = xp.asarray(D, dtype=float).reshape(sh)
    Zp = xp.asarray(Zp, dtype=float).reshape(sh)
    Gam, eta, Hgam = KR.gamma_msa(rho, D.ravel(), Zp.ravel(), lB)
    return D, Zp, Gam, eta, Hgam


def derivFE_TPT1msa(rho, Dv, Zv, BJ):
    """dZeff[W, J, ...] = d Zeff_J / d rho_W at every point (derivFE_TPT1msa)."""
    xp = B.xp
    D, Zp, Gam, eta, Hgam = _msa_pieces(rho, Dv, Zv, BJ)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        den = 1.0 + Gam * D
        q = Zp - eta * D * D
        pdf_gam = -2.0 * PI * BJ * (rho * q / den * q / den / den * D).sum(axis=0)
        pdf_eta = -2.0 * PI * BJ * (rho * D * D * q / den / den).sum(axis=0)
        pdeta_gam = -1.0 / Hgam * (rho * Zp * D * D / den / den).sum(axis=0)
        pdeta_Hgam = -eta / Hgam
        pdHgam_gam = -6.0 / PI * (PI / 6.0 * rho * D ** 4 / den / den).sum(axis=0)
        deta_gam = pdeta_gam + pdeta_Hgam * pdHgam_gam
        denom = 1.0 / (2.0 * Gam - pdf_eta * deta_gam - pdf_gam)
        inv = 1.0 / den
        Zeff = q * inv
        pdf_rho = PI * BJ * Zeff ** 2
        pdeta_rho = D / Hgam * Zp * inv
        pdHgam_rho = D ** 3 * (inv - 1.0 / 3.0)
        # JULIA: the inner "pdf_eta *" multiplies pdeta_Hgam*pdHgam_rho by
        # pdf_eta a second time (likely meant to be absent); kept as written.
        dGam_rho = (pdf_rho + pdf_eta * (pdeta_rho + pdf_eta * pdeta_Hgam * pdHgam_rho)) * denom
        deta_rho = deta_gam * dGam_rho
        pdZ_eta = D * D * inv
        pdZ_Gam = D * Zeff * inv
        dZeff = -(pdZ_eta[None] * deta_rho[:, None] + pdZ_Gam[None] * dGam_rho[:, None])
    return dZeff


def terms_TPT1msa(rho, Dv, Zv, BJ):
    """Zeff_J = (Z_J - eta D_J^2) / (1 + Gamma D_J) at every point."""
    D, Zp, Gam, eta, _ = _msa_pieces(rho, Dv, Zv, BJ)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (Zp - eta * D * D) / (1.0 + Gam * D)


class ScTPT1msaFunctional:
    name = "TPT1msa"
    all_pairs = False  # TPT1: bonded pairs only

    def __init__(self, molsys, bulk, geometry):
        xp = B.xp
        m = molsys.properties
        self.diameters = np.asarray(m.monomers["diameters"], dtype=float)
        self.valences = np.asarray(m.monomers["valences"], dtype=float)
        self.lB = float(m.system["bjerrum_length"])
        NB = len(self.diameters)
        NP = tuple(geometry.NP)
        self.weight_fft_K = _msa_weights(geometry, self.diameters)
        self.Zeff_K = xp.zeros((NB,) + NP)
        self.dZeff_K = xp.zeros((NB, NB) + NP)
        self.model = _only(bulk.fe_model, MSAFreeEnergy)
        self.nd = len(NP)
        self._host_cache = None

    def compute_bead_weighted_densities(self, bulk_system, fields):
        return B.xp.abs(B.ifftn_batch(fields.fourier.rho_beads_hat * self.weight_fft_K, self.nd).real)

    def compute_pointwise_free_energy(self, *args, **kwargs):
        # Julia: the loop body is empty ("could just not have this term")
        return 0.0

    # -- grid parts -----------------------------------------------------
    def compute_pointwise_terms(self, wt_rho_K, geometry):
        wt = wt_rho_K[(slice(None),) + real_slices(geometry)]
        self.Zeff_K[...] = terms_TPT1msa(wt, self.diameters, self.valences, self.lB)

    def eval_two_body_terms(self, bulk_system, fields, geometry):
        wt = self.compute_bead_weighted_densities(bulk_system, fields)
        self.compute_pointwise_terms(wt, geometry)
        self._host_cache = None

    def _pointwise_deriv(self, wt):
        self.dZeff_K[...] = derivFE_TPT1msa(wt, self.diameters, self.valences, self.lB)

    def _pair_lists(self, info):
        # JULIA: TPT1 uses index-adjacent beads (L, L+1) only (linear chain).
        return info.adj_L, info.adj_L1

    def _dlny_el(self, h, KL, i, j, r, s_ij):
        Z, dZ = h["Zeff"], h["dZeff"]
        return -self.lB / r * (dZ[(slice(None), i) + KL] * Z[(j,) + KL]
                               + Z[(i,) + KL] * dZ[(slice(None), j) + KL])

    def _host(self):
        if self._host_cache is None:
            self._host_cache = {"Zeff": host(self.Zeff_K), "dZeff": host(self.dZeff_K)}
        return self._host_cache

    def compute_pointwise_derivative(self, wt_rho_K, bulk_system, geometry, fields, configuration):
        wt = wt_rho_K[(slice(None),) + real_slices(geometry)]
        self._pointwise_deriv(wt)
        self._host_cache = None
        h = self._host()
        molsys = bulk_system.molsys
        bw = geometry.bin_width
        NP = tuple(geometry.NP)
        binned = float(np.prod(bw))
        NB = len(self.diameters)
        acc = np.zeros((NB,) + star_shape(geometry))
        off = tuple(geometry.offset)
        for u, config_u in enumerate(configuration):
            nch = len(config_u)
            if nch == 0:
                continue
            norm = species_norm(u, bulk_system, fields, nch, binned)
            info, species, idx = _chain_beads(u, config_u, molsys, bw, NP)
            L, L1 = self._pair_lists(info)
            if L.size == 0:
                continue
            KL = tuple(a[:, L].ravel() for a in idx)
            KL1 = tuple(a[:, L1].ravel() for a in idx)
            check_bounds(KL, NP, "compute_pointwise_derivative")
            check_bounds(KL1, NP, "compute_pointwise_derivative")
            i = species[:, L].ravel()
            j = species[:, L1].ravel()
            dr = config_u[:, L, 0:3] - config_u[:, L1, 0:3]
            r = np.sqrt((dr * dr).sum(axis=-1)).ravel()
            s_ij = (self.diameters[i] + self.diameters[j]) / 2.0
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                vK = self._dlny_el(h, KL, i, j, r, s_ij)       # (NB, npairs)
                vK1 = self._dlny_el(h, KL1, i, j, r, s_ij)
            Ks = tuple(k + o for k, o in zip(KL, off))
            K1s = tuple(k + o for k, o in zip(KL1, off))
            scatter_add(acc, (slice(None),) + Ks, -norm * vK / 2.0)
            scatter_add(acc, (slice(None),) + K1s, -norm * vK1 / 2.0)
        acc = B.xp.asarray(acc)
        apply_mirroring(acc, geometry)
        return acc

    def accumulate_mu_ex(self, fields, dPhi):
        f = B.fftn_batch(B.xp.asarray(dPhi, dtype=complex), self.nd)
        fields.fourier.mu_sim_hat += f * self.weight_fft_K

    def eval_mu_functional(self, bulk_system, fields, geometry, configuration):
        wt = self.compute_bead_weighted_densities(bulk_system, fields)
        dPhi = self.compute_pointwise_derivative(wt, bulk_system, geometry, fields, configuration)
        self.accumulate_mu_ex(fields, dPhi)

    # -- Monte Carlo energy ---------------------------------------------
    def calculate_E_LR(self, u, config, dft_system):
        molsys = dft_system.bulk_system.molsys
        geometry = dft_system.geometry
        info, species, idx = _chain_beads(u, config, molsys, geometry.bin_width, geometry.NP)
        P, C = info.bond_P, info.bond_C
        if P.size == 0:
            return 0.0
        KP = tuple(a[P] for a in idx)
        KC = tuple(a[C] for a in idx)
        check_bounds(KP, geometry.NP, "calculate_E_LR")
        check_bounds(KC, geometry.NP, "calculate_E_LR")
        Z = self._host()["Zeff"]
        i, j = species[P], species[C]
        s_ij = (self.diameters[i] + self.diameters[j]) / 2.0
        lng_K = -self.lB / s_ij * Z[(i,) + KP] * Z[(j,) + KP]
        lng_K1 = -self.lB / s_ij * Z[(i,) + KC] * Z[(j,) + KC]
        return -float(np.sum((lng_K + lng_K1) / 2.0))


class ScTPTNmsaFunctional(ScTPT1msaFunctional):
    name = "TPTNmsa"
    all_pairs = True

    def __init__(self, molsys, bulk, geometry):
        super().__init__(molsys, bulk, geometry)
        xp = B.xp
        NB = len(self.diameters)
        self.kappa_K = xp.zeros(tuple(geometry.NP))
        # Julia allocates dkappa_K on the calculation domain but only fills and
        # reads the true-domain points; only those are kept here.
        self.dkappa_K = xp.zeros((NB,) + tuple(geometry.NP))

    def compute_pointwise_terms(self, wt_rho_K, geometry):
        xp = B.xp
        wt = wt_rho_K[(slice(None),) + real_slices(geometry)]
        self.Zeff_K[...] = terms_TPT1msa(wt, self.diameters, self.valences, self.lB)
        z = xp.asarray(self.valences).reshape((-1,) + (1,) * self.nd)
        self.kappa_K[...] = xp.sqrt(4.0 * PI * self.lB * (wt * z * z).sum(axis=0))

    def _pointwise_deriv(self, wt):
        xp = B.xp
        self.dZeff_K[...] = derivFE_TPT1msa(wt, self.diameters, self.valences, self.lB)
        z = xp.asarray(self.valences).reshape((-1,) + (1,) * self.nd)
        kappa = xp.sqrt(4.0 * PI * self.lB * (wt * z * z).sum(axis=0))
        with np.errstate(divide="ignore", invalid="ignore"):
            dk = 2.0 * PI * self.lB * z ** 2 / kappa
        self.dkappa_K[...] = xp.where(kappa > 1e-10, dk, 0.0)

    def _host(self):
        if self._host_cache is None:
            self._host_cache = {"Zeff": host(self.Zeff_K), "dZeff": host(self.dZeff_K),
                                "kappa": host(self.kappa_K), "dkappa": host(self.dkappa_K)}
        return self._host_cache

    def _pair_lists(self, info):
        return info.pair_L, info.pair_L1   # every L < L1

    def _dlny_el(self, h, KL, i, j, r, s_ij):
        Z, dZ, kap, dkap = h["Zeff"], h["dZeff"], h["kappa"], h["dkappa"]
        ZiZj = Z[(i,) + KL] * Z[(j,) + KL]
        return (-self.lB / r * np.exp(-kap[KL] * (r - s_ij))
                * (dZ[(slice(None), i) + KL] * Z[(j,) + KL] + Z[(i,) + KL] * dZ[(slice(None), j) + KL]
                   + ZiZj * dkap[(slice(None),) + KL] * (r - s_ij)))

    def calculate_E_LR(self, u, config, dft_system):
        molsys = dft_system.bulk_system.molsys
        geometry = dft_system.geometry
        info, species, idx = _chain_beads(u, config, molsys, geometry.bin_width, geometry.NP)
        L, L1 = info.pair_L, info.pair_L1
        if L.size == 0:
            return 0.0
        KL = tuple(a[L] for a in idx)
        KL1 = tuple(a[L1] for a in idx)
        check_bounds(KL, geometry.NP, "calculate_E_LR")
        check_bounds(KL1, geometry.NP, "calculate_E_LR")
        h = self._host()
        Z, kap = h["Zeff"], h["kappa"]
        i, j = species[L], species[L1]
        s_ij = (self.diameters[i] + self.diameters[j]) / 2.0
        dr = config[L, 0:3] - config[L1, 0:3]
        r = np.sqrt((dr * dr).sum(axis=-1))
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            lng_K = self.lB / r * Z[(i,) + KL] * Z[(j,) + KL] * np.exp(-kap[KL] * (r - s_ij))
            lng_K1 = self.lB / r * Z[(i,) + KL1] * Z[(j,) + KL1] * np.exp(-kap[KL1] * (r - s_ij))
        return float(np.sum((lng_K + lng_K1) / 2.0))


# ---------------------------------------------------------------------------
# registry (functionals.jl) and process_functionals.jl
# ---------------------------------------------------------------------------

SC_FUNCTIONAL_REGISTRY = {
    "TPT1mfmt": ScTPT1mfmtFunctional,
    "TPTNmfmt": ScTPTNmfmtFunctional,
    "TPT1msa": ScTPT1msaFunctional,
    "TPTNmsa": ScTPTNmsaFunctional,
}


def validate_functional_keys(keys):
    """Julia validates against its one global registry, which holds both the
    iDFT functionals and the SoftMC ones."""
    unknown = [k for k in keys if k not in SC_FUNCTIONAL_REGISTRY and k not in IDFT_FUNCTIONAL_REGISTRY]
    if unknown:
        raise KeyError("Unknown functional(s): " + ", ".join(unknown))


def process_functionals(sim_details, bulk_system, geometry):
    """Build the SoftMC functionals named in ``simulation.functionals``.

    JULIA: ``functionals.jl`` registers the SoftMC classes in iDFT's global
    registry, *replacing* its ``TPT1mfmt`` and ``TPT1msa`` entries.  So in
    Julia an iDFT ``model:`` list that names TPT1mfmt/TPT1msa would build the
    SoftMC classes inside ``setup_iDFT`` (and then fail in the iDFT solver).
    Python keeps two registries, so iDFT keeps its own classes.  An iDFT-only
    name here (``mfmt``, ``msa``, ``sw``) passes validation, as in Julia, but
    Julia then fails with a MethodError in ``get_scmf_fields``; Python raises
    at construction instead.
    """
    names = [str(n) for n in sim_details.functionals]
    validate_functional_keys(names)
    out = []
    for name in names:
        if name in SC_FUNCTIONAL_REGISTRY:
            out.append(SC_FUNCTIONAL_REGISTRY[name](bulk_system.molsys, bulk_system.bulk, geometry))
            continue
        if getattr(IDFT_FUNCTIONAL_REGISTRY[name], "ideal", False):
            continue
        raise NotImplementedError(
            f"'{name}' is an iDFT functional with no SoftMC methods (Julia fails with a MethodError).")
    return tuple(out)
