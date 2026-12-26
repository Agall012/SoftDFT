"""Bulk free-energy models and their registry (port of iLST/free_energy/).

Each model has ``free_energy(molsys, bulk) -> float`` and
``chemical_potential(molsys, bulk)`` (accumulates into ``bulk.mu_ex``,
``bulk.lng`` and, for BIMSA, ``bulk.mu_ex_seg``).

Registered names (as in Julia): ideal, mfmt, TPT1mfmt, msa, TPT1msa, bimsa,
sw.  ``coul`` is *not* registered in Julia's iLST registry, so an input whose
``model`` list contains ``coul`` fails in both codes.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from .. import kernels as K

PI = math.pi


class AbstractFreeEnergy:
    ideal = False


class IdealFreeEnergy(AbstractFreeEnergy):
    ideal = True

    def __init__(self, rho):
        self.mu = np.zeros(len(rho.species))

    def free_energy(self, molsys, bulk):
        return compute_f_ideal(bulk.rho.species)

    def chemical_potential(self, molsys, bulk):
        compute_mu_ideal(self.mu, bulk.rho.species)
        bulk.mu_species += self.mu


def compute_f_ideal(rho):
    f = 0.0
    for r in rho:
        f += r * (math.log(r) - 1) if r > 1e-100 else 0.0
    return f


def compute_mu_ideal(out, rho):
    for i, r in enumerate(rho):
        out[i] = math.log(r) if r > 1e-100 else -1e20
    return out


class CoulombFreeEnergy(AbstractFreeEnergy):
    """Defined in Julia but not registered (kept for completeness)."""

    def __init__(self, rho):
        self.dPhi = np.zeros(len(rho.beads))
        self.Psi = np.zeros(1)

    def free_energy(self, molsys, bulk):
        return bulk.Psi[0] * float(np.sum(bulk.rho.beads * molsys.properties.monomers["valences"]))

    def chemical_potential(self, molsys, bulk):
        self.dPhi[:] = bulk.Psi[0] * molsys.properties.monomers["valences"]
        bulk.mu_ex += self.dPhi


def _bond_sum(rho_bonds):
    # Julia rho_bonds[1,u] + rho_bonds[2,u]; Python layout is (n_bonds, 2)
    return rho_bonds[:, 0] + rho_bonds[:, 1]


def accumulate_mu_mfmt_bulk(mu_ex, d, sigma):
    mu_ex += d[0] + d[1] * sigma / 2 + d[2] * PI * sigma ** 2 + d[3] * PI * sigma ** 3 / 6


def compute_mfmt_scalars(rho, sigma):
    n0 = float(np.sum(rho))
    n1 = float(np.sum(rho * sigma / 2))
    n2 = float(np.sum(rho * sigma * sigma * PI))
    n3 = float(np.sum(rho * sigma * sigma * sigma * PI / 6))
    return n0, n1, n2, n3


class MFMTFreeEnergy(AbstractFreeEnergy):
    def __init__(self, rho):
        self.dPhi = np.zeros(10)
        self.nV1 = np.zeros(3)
        self.nV2 = np.zeros(3)

    def free_energy(self, molsys, bulk):
        s = molsys.properties.monomers["diameters"]
        n0, n1, n2, n3 = compute_mfmt_scalars(bulk.rho.beads, s)
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(K.free_energy_mfmt(np.float64(n0), n1, n2, np.float64(n3)))

    def chemical_potential(self, molsys, bulk):
        s = molsys.properties.monomers["diameters"]
        n0, n1, n2, n3 = compute_mfmt_scalars(bulk.rho.beads, s)
        with np.errstate(divide="ignore", invalid="ignore"):
            d = K.compute_mfmt_deriv(np.float64(n0), n1, n2, np.float64(n3))
        self.dPhi[:4] = d[:4]
        accumulate_mu_mfmt_bulk(bulk.mu_ex, self.dPhi, s)


class TPT1MFMTFreeEnergy(AbstractFreeEnergy):
    def __init__(self, rho):
        nb = len(rho.beads)
        nbo = rho.bonds.shape[0]
        self.dPhi = np.zeros((10, nb))
        self.lng = np.zeros(nbo)
        self.n0i = np.zeros(nb)
        self.n1i = np.zeros(nb)
        self.n2i = np.zeros(nb)
        self.n3i = np.zeros(nb)
        self.nV1 = np.zeros(3)
        self.nV2 = np.zeros(3)
        self.wt_bonds = np.zeros((nbo, 2))

    def _scalars(self, molsys, bulk):
        s = molsys.properties.monomers["diameters"]
        r = bulk.rho.beads
        self.n0i[:] = r
        self.n1i[:] = r * s / 2
        self.n2i[:] = r * PI * s ** 2
        self.n3i[:] = r * PI * s ** 3 / 6
        return s

    def free_energy(self, molsys, bulk):
        s = self._scalars(molsys, bulk)
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(K.tpt1mfmt_free_energy(_bond_sum(bulk.rho.bonds),
                                                molsys.properties.bond_types,
                                                self.n0i, self.n1i, self.n2i, self.n3i, s))

    def chemical_potential(self, molsys, bulk):
        s = self._scalars(molsys, bulk)
        with np.errstate(divide="ignore", invalid="ignore"):
            d, lng = K.tpt1mfmt_deriv(_bond_sum(bulk.rho.bonds), molsys.properties.bond_types,
                                      self.n0i, self.n1i, self.n2i, self.n3i, s)
        self.dPhi[:] = d[:, None]
        self.lng[:] = lng
        accumulate_mu_mfmt_bulk(bulk.mu_ex, d, s)
        bulk.lng += self.lng


class MSAFreeEnergy(AbstractFreeEnergy):
    def __init__(self, rho):
        nb = len(rho.beads)
        self.dPhi = np.zeros(nb)
        self.wt_rho = np.zeros(nb)

    def free_energy(self, molsys, bulk):
        m = molsys.properties
        return float(K.free_energy_msa(bulk.rho.beads, m.monomers["diameters"],
                                       m.monomers["valences"], m.system["bjerrum_length"]))

    def chemical_potential(self, molsys, bulk):
        m = molsys.properties
        self.dPhi[:] = K.compute_msa_deriv(bulk.rho.beads, m.monomers["diameters"],
                                           m.monomers["valences"], m.system["bjerrum_length"])
        bulk.mu_ex += self.dPhi


class TPT1MSAFreeEnergy(AbstractFreeEnergy):
    def __init__(self, rho):
        nb = len(rho.beads)
        nbo = rho.bonds.shape[0]
        self.dPhi = np.zeros(nb)
        self.lng = np.zeros(nbo)
        self.wt_rho = np.zeros(nb)
        self.wt_bonds = np.zeros((nbo, 2))

    def free_energy(self, molsys, bulk):
        m = molsys.properties
        return float(K.tpt1msa_free_energy(_bond_sum(bulk.rho.bonds), m.bond_types, bulk.rho.beads,
                                           m.monomers["diameters"], m.monomers["valences"],
                                           m.system["bjerrum_length"]))

    def chemical_potential(self, molsys, bulk):
        m = molsys.properties
        d, lng = K.tpt1msa_deriv(_bond_sum(bulk.rho.bonds), m.bond_types, bulk.rho.beads,
                                 m.monomers["diameters"], m.monomers["valences"],
                                 m.system["bjerrum_length"])
        self.dPhi[:] = d
        self.lng[:] = lng
        bulk.mu_ex += self.dPhi
        bulk.lng += self.lng


# ---------------------------------------------------------------------------
# BIMSA (bulk only; not available as an iDFT functional in Julia)
# ---------------------------------------------------------------------------

def calc_path_variables(config, m, n, sigma, G):
    path = config.topology.paths[m][n]
    if not path:
        raise ValueError(f"Empty path for segments {m} and {n}.")
    D = 0.0
    Dstar = 0.0
    W = 1.0
    for i in path:
        s_i = sigma[config.state_family[i][0]]
        D += s_i
        Dstar += s_i / (1.0 + G * s_i)
        W *= (1.0 + G * s_i)
    return D, Dstar, W


def gamma_bimsa(rho_pairs, configs, rho, sigma, Z, lB, tol=1e-10, max_iter=1000):
    kappa = math.sqrt(4.0 * PI * lB * float(np.sum(rho * Z * Z)))
    if kappa < tol:
        return kappa / 2.0, 0.0, 2.0 / PI
    sigma_eff = float(np.sum(rho * sigma)) / float(np.sum(rho))
    eta = 0.0
    x = sigma_eff * math.sqrt(4.0 * PI * lB * float(np.sum(rho * Z * Z)))
    G = (math.sqrt(1.0 + 2.0 * x) - 1.0) / (2.0 * sigma_eff)
    term2 = 2.0 / PI * (1.0 - PI / 6.0 * float(np.sum(rho * sigma ** 3)))
    it = 0
    G1 = 0.0
    H = 0.0
    while True:
        H_poly = eta_poly = G2_poly = 0.0
        for u, cfg in enumerate(configs):
            N = len(cfg.topology.indices)
            for m in range(N):
                for n in range(m + 1, N):
                    D, Ds, W = calc_path_variables(cfg, m, n, sigma, G)
                    for si, st_i in enumerate(cfg.state_family[m]):
                        for sj, st_j in enumerate(cfg.state_family[n]):
                            X_i = Z[st_i] - eta * sigma[st_i] ** 2
                            X_j = Z[st_j] - eta * sigma[st_j] ** 2
                            # Julia rho_pairs[u][si, n, sj, m]
                            r = rho_pairs[u][m, sj, n, si]
                            H_poly += r * (2.0 / D) * sigma[st_i] ** 2 * sigma[st_j] ** 2 / W
                            eta_poly += r * (1.0 / D) * (Z[st_i] * sigma[st_j] ** 2 + Z[st_j] * sigma[st_i] ** 2) / W
                            G2_poly += r * Ds * (2.0 * lB / D) * X_i * X_j / W
        H = float(np.sum(rho * sigma ** 3 / (1.0 + G * sigma))) + term2 + H_poly
        # JULIA: eta_poly is added inside the broadcast sum, i.e. once per bead type.
        eta = float(np.sum(rho * Z * sigma / (1.0 + G * sigma) + eta_poly)) / H
        G1 = math.sqrt(PI * lB * float(np.sum(rho * (Z - eta * sigma * sigma) ** 2
                                                  / (1.0 + G * sigma) ** 2)) + PI * G2_poly)
        G_new = 0.1 * G + 0.9 * G1
        it += 1
        if abs(G1 - G) < tol or it >= max_iter:
            G = G_new
            break
        G = G_new
    if it == max_iter:
        if math.isnan(abs(G1 - G)):
            raise FloatingPointError("Gamma is NaN")
        warnings.warn(f"Gamma iteration reached max_iter = {max_iter} without convergence")
    return G, eta, H


class BIMSAFreeEnergy(AbstractFreeEnergy):
    def __init__(self, rho):
        nb = len(rho.beads)
        nbo = rho.bonds.shape[0]
        self.dPhi = np.zeros(nb)
        self.dPhi_seg = [s.copy() for s in rho.segments]
        self.lng = np.zeros(nbo)
        self.wt_rho = np.zeros(nb)
        self.wt_bonds = np.zeros((nbo, nbo))

    def free_energy(self, molsys, bulk):
        m = molsys.properties
        s, Z, lB = m.monomers["diameters"], m.monomers["valences"], m.system["bjerrum_length"]
        rho = bulk.rho.beads
        cfgs = molsys.configurations
        G, eta, _ = gamma_bimsa(bulk.rho.pairs, cfgs, rho, s, Z, lB)
        f = G ** 3 / (3.0 * PI)
        for k, r in enumerate(rho):
            f -= r / s[k] * Z[k] ** 2
        for u, cfg in enumerate(cfgs):
            N = len(cfg.topology.indices)
            for mm in range(N):
                for n in range(mm + 1, N):
                    D, _, W = calc_path_variables(cfg, mm, n, s, G)
                    for si, st_i in enumerate(cfg.state_family[mm]):
                        for sj, st_j in enumerate(cfg.state_family[n]):
                            X_i = Z[st_i] - eta * s[st_i] ** 2
                            X_j = Z[st_j] - eta * s[st_j] ** 2
                            tau = (lB / D) * X_i * X_j / W
                            f -= bulk.rho.pairs[u][mm, sj, n, si] * tau
        return f

    def chemical_potential(self, molsys, bulk):
        m = molsys.properties
        s, Z, lB = m.monomers["diameters"], m.monomers["valences"], m.system["bjerrum_length"]
        rho = bulk.rho.beads
        cfgs = molsys.configurations
        self.lng[:] = 0.0
        G, eta, H = gamma_bimsa(bulk.rho.pairs, cfgs, rho, s, Z, lB)
        u_star = -PI / 6 * float(np.sum(rho * s * s * (2.0 * (Z - eta * s * s) / (1.0 + G * s) + Z)))
        self.dPhi[:] = -lB * (G * (Z - eta * s ** 2) ** 2 / (1.0 + G * s)
                              + (2.0 / 3.0) * eta * s * (3.0 * Z - eta * s ** 2)
                              + Z * u_star)
        for u, cfg in enumerate(cfgs):
            dseg = self.dPhi_seg[u]
            dseg[...] = 0.0
            pairs = bulk.rho.pairs[u]
            N = len(cfg.topology.indices)
            for mm in range(N):
                for n in range(N):
                    if mm == n:
                        continue
                    D, _, W = calc_path_variables(cfg, mm, n, s, G)
                    for si, st_i in enumerate(cfg.state_family[mm]):
                        for sj, st_j in enumerate(cfg.state_family[n]):
                            X_i = Z[st_i] - eta * s[st_i] ** 2
                            X_j = Z[st_j] - eta * s[st_j] ** 2
                            lng_el = -(2.0 * lB / D) * (X_i * X_j) / W
                            # Julia rho_pairs[u][sj, n, si, m] / (rho_pairs[u][si, m, si, m] + 1e-100)
                            a = pairs[mm, si, n, sj] / (pairs[mm, si, mm, si] + 1e-100)
                            dseg[mm, si] -= a * lng_el
        bulk.mu_ex += self.dPhi
        for u in range(len(cfgs)):
            bulk.mu_ex_seg[u] += self.dPhi_seg[u]
        # Julia: bulk.lng += 0.0


# ---------------------------------------------------------------------------
# Square well (mean field)
# ---------------------------------------------------------------------------

def _sw_loop(rho, sigma, sw, fn):
    for i in sw["species"]:
        for j in sw["species"]:
            key = (min(i, j), max(i, j))
            try:
                index = sw["pairs"].index(key)
            except ValueError:
                continue
            s_ij = (sigma[i] + sigma[j]) / 2.0
            V = (4.0 * PI / 3.0) * s_ij ** 3 * (sw["lambdas"][index] ** 3 - 1.0)
            fn(i, j, sw["energys"][index], V)


class SquareWellFreeEnergy(AbstractFreeEnergy):
    def __init__(self, rho):
        self.dPhi = np.zeros(len(rho.beads))

    def free_energy(self, molsys, bulk):
        rho = bulk.rho.beads
        acc = [0.0]

        def f(i, j, eps, V):
            acc[0] -= 0.5 * rho[i] * rho[j] * eps * V

        _sw_loop(rho, molsys.properties.monomers["diameters"],
                 molsys.properties.pairs["square_well"], f)
        return acc[0]

    def chemical_potential(self, molsys, bulk):
        rho = bulk.rho.beads
        self.dPhi[:] = 0.0

        def f(i, j, eps, V):
            self.dPhi[i] -= rho[j] * eps * V

        _sw_loop(rho, molsys.properties.monomers["diameters"],
                 molsys.properties.pairs["square_well"], f)
        bulk.mu_ex += self.dPhi


MODEL_REGISTRY = {
    "ideal": IdealFreeEnergy,
    "mfmt": MFMTFreeEnergy,
    "TPT1mfmt": TPT1MFMTFreeEnergy,
    "msa": MSAFreeEnergy,
    "TPT1msa": TPT1MSAFreeEnergy,
    "bimsa": BIMSAFreeEnergy,
    "sw": SquareWellFreeEnergy,
}


def register_model(name, cls):
    MODEL_REGISTRY[name] = cls


def validate_model_keys(keys):
    unknown = [k for k in keys if k not in MODEL_REGISTRY]
    if unknown:
        raise KeyError("Unknown model(s): " + ", ".join(unknown))


def initialize_fe_model(models_list, rho):
    validate_model_keys(models_list)
    return tuple(MODEL_REGISTRY[name](rho) for name in models_list)
