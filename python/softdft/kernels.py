"""Pointwise free-energy kernels shared by the bulk (iLST) and grid (iDFT) code.

Every function here works on NumPy (or CuPy) arrays where the species axis is
axis 0 and any trailing axes are grid points, so the bulk code (no trailing
axes) and the grid code (one value per grid point) run the same formulas.
The formulas follow the Julia sources line by line:

* ``free_energy_mfmt`` / ``compute_mfmt_deriv``  -> excluded_volume/mfmt.jl
* ``tpt1mfmt_*``                                  -> excluded_volume/TPT1mfmt.jl
* ``gamma_msa``, ``*_msa``                        -> electrostaticcorrelations/msa.jl
* ``tpt1msa_*``                                   -> electrostaticcorrelations/TPT1msa.jl
"""

from __future__ import annotations

import math
import warnings

import numpy as np

PI = math.pi


def _xp(a):
    try:
        import cupy  # noqa: F401
        return cupy.get_array_module(a)
    except Exception:
        return np


# ---------------------------------------------------------------------------
# MFMT (hard spheres)
# ---------------------------------------------------------------------------

def free_energy_mfmt(n0, n1, n2, n3, nV1=None, nV2=None):
    """MFMT excess free-energy density; ``nV1``/``nV2`` have the 3 vector
    components on axis 0 (omit them for the bulk form)."""
    one_m = 1.0 - n3
    log_t = np.log(one_m)
    inv_denom = 1.0 / (36.0 * PI * n3 ** 2 * one_m ** 2)
    if nV1 is None:
        dot12 = 0.0
        dot22 = 0.0
    else:
        dot12 = (nV1 * nV2).sum(axis=0)
        dot22 = (nV2 * nV2).sum(axis=0)
    scalar = -n0 * log_t
    cross = (n1 * n2 - dot12) / one_m
    cubic = (n2 ** 3 - 3.0 * n2 * dot22) * (n3 + one_m ** 2 * log_t) * inv_denom
    return scalar + cross + cubic


def compute_mfmt_deriv(n0, n1, n2, n3, nV1=None, nV2=None):
    """Derivatives of the MFMT free energy.

    Returns an array of shape ``(10, ...)``: rows 0-3 are d/dn0..d/dn3, rows
    4-6 d/dnV1 and rows 7-9 d/dnV2 (zero in the bulk form).
    """
    xp = _xp(n3)
    one_m = 1.0 - n3
    log1m = xp.log(one_m)
    inv1m = 1.0 / one_m
    inv_n3 = 1.0 / n3
    inv36 = 1.0 / (36.0 * PI)
    if nV1 is None:
        dot12 = 0.0
        dot22 = 0.0
    else:
        dot12 = (nV1 * nV2).sum(axis=0)
        dot22 = (nV2 * nV2).sum(axis=0)
    shape = np.shape(n3)
    d = xp.zeros((10,) + tuple(shape))
    d[0] = -log1m
    d[1] = n2 * inv1m
    d[2] = n1 * inv1m + (n2 ** 2 - dot22) * 3.0 * inv36 * inv_n3 * (log1m * inv_n3 + inv1m ** 2)
    d[3] = (n0 * inv1m + (n1 * n2 - dot12) * inv1m ** 2
            - (log1m * inv_n3 ** 3 * 2.0 * inv36
               + inv_n3 ** 2 * inv1m * inv36
               + (1.0 - 3.0 * n3) * inv_n3 ** 2 * inv36 * inv1m ** 3)
            * (n2 ** 3 - 3.0 * n2 * dot22))
    if nV1 is not None:
        for v in range(3):
            d[v + 4] = -nV2[v] * inv1m
            d[v + 7] = (-nV1[v] * inv1m
                        - (log1m * inv_n3 + inv1m ** 2) * n2 * nV2[v] * inv_n3 * 6.0 * inv36)
    return d


def _tau(sigma, i, j):
    s_ij = (sigma[i] + sigma[j]) / 2.0
    return sigma[i] * sigma[j] / s_ij


def tpt1mfmt_free_energy(rho_bond_sum, bond_types, n0i, n1i, n2i, n3i, sigma,
                         nV1=None, nV2=None):
    """MFMT + TPT1 free-energy density.  ``rho_bond_sum[u]`` is the sum of the
    two end densities of bond type ``u`` (``rho_bonds[1,u] + rho_bonds[2,u]``
    in Julia)."""
    n0 = n0i.sum(axis=0)
    n1 = n1i.sum(axis=0)
    n2 = n2i.sum(axis=0)
    n3 = n3i.sum(axis=0)
    f_hs = free_energy_mfmt(n0, n1, n2, n3, nV1, nV2)
    if nV1 is None:
        Xi = 1.0
    else:
        # free_energy_TPT1mfmt (vector form) has no max(..., 0) clamp
        Xi = 1.0 - (nV2 * nV2).sum(axis=0) / n2 ** 2
    inv = 1.0 / (1.0 - n3)
    term2 = n2 * Xi / 4.0 * inv ** 2
    term3 = n2 ** 2 * Xi / 72.0 * inv ** 3
    f_ch = 0.0
    for u, (i, j) in enumerate(bond_types):
        t = _tau(sigma, i, j)
        y = inv + term2 * t + term3 * t ** 2
        f_ch = f_ch - 0.5 * rho_bond_sum[u] * np.log(y)
    return f_hs + f_ch


def tpt1mfmt_deriv(rho_bond_sum, bond_types, n0i, n1i, n2i, n3i, sigma,
                   nV1=None, nV2=None):
    """Derivatives for MFMT + TPT1.

    Returns ``(dPhi, lng)``: ``dPhi`` has shape ``(10, ...)`` (identical for
    every bead type, as in Julia, where each column of ``dPhi`` is the same),
    ``lng`` has shape ``(n_bonds, ...)``.
    """
    xp = _xp(n3i)
    n0 = n0i.sum(axis=0)
    n1 = n1i.sum(axis=0)
    n2 = n2i.sum(axis=0)
    n3 = n3i.sum(axis=0)
    d = compute_mfmt_deriv(n0, n1, n2, n3, nV1, nV2)
    if nV1 is None:
        Xi = 1.0
        d[4:] = 0.0
    else:
        Xi = xp.maximum(1.0 - (nV2 * nV2).sum(axis=0) / n2 ** 2, 0.0)
    inv = 1.0 / (1.0 - n3)
    term2 = n2 * Xi / 4.0 * inv ** 2
    term3 = n2 ** 2 * Xi / 72.0 * inv ** 3
    lng = xp.zeros((len(bond_types),) + tuple(np.shape(n3)))
    for u, (i, j) in enumerate(bond_types):
        t = _tau(sigma, i, j)
        y = inv + term2 * t + term3 * t ** 2
        dlny_na2 = (t / 4.0 * inv ** 2 + n2 * t ** 2 * inv ** 3 / 36.0) / y
        dlny_na3 = (inv ** 2 + n2 * Xi / 2.0 * inv ** 3 * t
                    + n2 ** 2 * Xi / 24.0 * inv ** 4 * t ** 2) / y
        rb = 0.5 * rho_bond_sum[u]
        d[2] = d[2] - rb * dlny_na2
        d[3] = d[3] - rb * dlny_na3
        if nV1 is not None:
            for v in range(3):
                dlny_naV2v = -nV2[v] * (t / (2.0 * n2) * inv ** 2 + t ** 2 / 36.0 * inv ** 3) / y
                d[v + 7] = d[v + 7] - rb * dlny_naV2v
        lng[u] = xp.log(y)
    return d, lng


# ---------------------------------------------------------------------------
# MSA
# ---------------------------------------------------------------------------

def gamma_msa(rho, sigma, Z, lB, tol=1e-10, max_iter=1000):
    """MSA screening parameter with charge renormalisation.

    ``rho`` has shape ``(NB, ...)``.  Returns ``(Gamma, eta, H)`` with the
    trailing shape.  Each grid point runs its own fixed-point iteration with
    exactly the update and stopping rule of ``Gamma_msa`` in Julia.
    """
    xp = _xp(rho)
    rho = xp.asarray(rho, dtype=float)
    sig = xp.asarray(sigma, dtype=float).reshape((-1,) + (1,) * (rho.ndim - 1))
    Zc = xp.asarray(Z, dtype=float).reshape((-1,) + (1,) * (rho.ndim - 1))
    trail = rho.shape[1:]
    R = rho.reshape(rho.shape[0], -1)
    s = sig.reshape(-1, 1)
    z = Zc.reshape(-1, 1)
    M = R.shape[1]

    kappa = xp.sqrt(4.0 * PI * lB * (R * z * z).sum(axis=0))
    Gamma = xp.zeros(M)
    eta = xp.zeros(M)
    H = xp.full(M, 2.0 / PI)
    small = kappa < tol
    Gamma[small] = kappa[small] / 2.0

    act = ~small
    if bool(act.any()):
        with np.errstate(divide="ignore", invalid="ignore"):
            sum_rho = R.sum(axis=0)
            sigma_eff = (R * s).sum(axis=0) / sum_rho
            x = sigma_eff * kappa
            G = (xp.sqrt(1.0 + 2.0 * x) - 1.0) / (2.0 * sigma_eff)
            term2 = 2.0 / PI * (1.0 - PI / 6.0 * (R * s ** 3).sum(axis=0))
        idx = xp.nonzero(act)[0]
        G_act = G[idx]
        Ra = R[:, idx]
        t2 = term2[idx]
        it = 0
        G1 = xp.zeros_like(G_act)
        H_a = xp.zeros_like(G_act)
        e_a = xp.zeros_like(G_act)
        alive = xp.ones(G_act.shape, dtype=bool)
        while True:
            a = xp.nonzero(alive)[0]
            if a.size == 0:
                break
            g = G_act[a]
            r = Ra[:, a]
            den = 1.0 + g[None, :] * s
            h = (r * s ** 3 / den).sum(axis=0) + t2[a]
            e = (r * z * s / den).sum(axis=0) / h
            q = z - e[None, :] * s * s
            g1 = xp.sqrt(PI * lB * (r * q * q / den / den).sum(axis=0))
            g_new = 0.8 * g + 0.2 * g1
            it += 1
            H_a[a] = h
            e_a[a] = e
            G1[a] = g1
            stop = (xp.abs(g1 - g) < tol) | (it >= max_iter)
            G_act[a] = g_new
            alive[a[stop]] = False
        if it >= max_iter:
            diff = xp.abs(G1 - G_act)
            if bool(xp.isnan(G1).any()) or bool(xp.isnan(G_act).any()):
                raise FloatingPointError("Gamma is NaN")
            warnings.warn(f"Gamma iteration reached max_iter = {max_iter} without convergence")
            del diff
        Gamma[idx] = G_act
        eta[idx] = e_a
        H[idx] = H_a
    return Gamma.reshape(trail), eta.reshape(trail), H.reshape(trail)


def _bcast(v, nd):
    return np.asarray(v, dtype=float).reshape((-1,) + (1,) * nd)


def free_energy_msa(rho, sigma, Z, lB, gamma=None):
    nd = rho.ndim - 1
    G, eta, _ = gamma_msa(rho, sigma, Z, lB) if gamma is None else gamma
    s = _bcast(sigma, nd)
    z = _bcast(Z, nd)
    return G ** 3 / (3.0 * PI) - lB * (rho * z * (z * G + eta * s) / (1.0 + G * s)).sum(axis=0)


def compute_msa_deriv(rho, sigma, Z, lB, gamma=None):
    """MSA excess chemical potential per bead type, shape like ``rho``."""
    nd = rho.ndim - 1
    G, eta, _ = gamma_msa(rho, sigma, Z, lB) if gamma is None else gamma
    s = _bcast(sigma, nd)
    z = _bcast(Z, nd)
    u_star = -PI / 6.0 * (rho * s * s * (2.0 * (z - eta * s * s) / (1.0 + G * s) + z)).sum(axis=0)
    return -lB * (G * z ** 2 / (1.0 + G * s)
                  + eta * s * ((2.0 * z - eta * s ** 2) / (1.0 + G * s) + eta * s ** 2 / 3.0)
                  + z * u_star)


def tpt1msa_free_energy(rho_bond_sum, bond_types, rho, sigma, Z, lB):
    gam = gamma_msa(rho, sigma, Z, lB)
    f_el = free_energy_msa(rho, sigma, Z, lB, gamma=gam)
    G, eta, _ = gam
    f_ch = 0.0
    for u, (i, j) in enumerate(bond_types):
        s_ij = (sigma[i] + sigma[j]) / 2.0
        X_i = (Z[i] - eta * sigma[i] ** 2) / (1.0 + G * sigma[i])
        X_j = (Z[j] - eta * sigma[j] ** 2) / (1.0 + G * sigma[j])
        lng = -lB / s_ij * X_i * X_j
        f_ch = f_ch - 0.5 * rho_bond_sum[u] * lng
    return f_el + f_ch


def tpt1msa_deriv(rho_bond_sum, bond_types, rho, sigma, Z, lB):
    """Returns ``(dPhi, lng)`` for TPT1-MSA (compute_TPT1msa_deriv! in Julia)."""
    xp = _xp(rho)
    nd = rho.ndim - 1
    gam = gamma_msa(rho, sigma, Z, lB)
    dPhi = compute_msa_deriv(rho, sigma, Z, lB, gamma=gam)
    G, eta, H = gam
    trail = rho.shape[1:]
    lng = xp.zeros((len(bond_types),) + trail)
    # Julia: isapprox(Gamma, 0.0) is true only for Gamma == 0 exactly.
    zero = (G == 0.0)
    s = _bcast(sigma, nd)
    z = _bcast(Z, nd)
    for u, (i, j) in enumerate(bond_types):
        s_ij = (sigma[i] + sigma[j]) / 2.0
        X_i = (Z[i] - eta * sigma[i] ** 2) / (1.0 + G * sigma[i])
        X_j = (Z[j] - eta * sigma[j] ** 2) / (1.0 + G * sigma[j])
        lng_full = -lB / s_ij * X_i * X_j
        lng_zero = -lB / s_ij * Z[i] * Z[j]
        lng[u] = xp.where(zero, lng_zero, lng_full)
    if bool(xp.all(zero)):
        return dPhi, lng
    with np.errstate(divide="ignore", invalid="ignore"):
        den = 1.0 + G * s
        q = z - eta * s * s
        df_G = -2.0 * PI * lB * (rho * s * q * q / den ** 3).sum(axis=0)
        df_eta = -2.0 * PI * lB * (rho * s * s * q / den ** 2).sum(axis=0)
        deta_G = -1.0 / H * (rho * z * s * s / den ** 2).sum(axis=0)
        deta_H = -eta / H
        dH_G = -(rho * s ** 4 / den ** 2).sum(axis=0)
        detaG = deta_G + deta_H * dH_G
        denom = 1.0 / (2.0 * G - df_eta * detaG - df_G)
        corr = xp.zeros_like(dPhi)
        for w in range(len(sigma)):
            inv_w = 1.0 / (1.0 + G * sigma[w])
            X_w = (Z[w] - eta * sigma[w] ** 2) * inv_w
            df_rho = PI * lB * X_w ** 2
            deta_rho = sigma[w] / H * Z[w] * inv_w
            dH_rho = sigma[w] ** 3 * (inv_w - 1.0 / 3.0)
            # total derivatives: eta depends on rho explicitly, through H and through Gamma
            dG_rho = (df_rho + df_eta * (deta_rho + deta_H * dH_rho)) * denom
            deta_rho_tot = deta_rho + deta_H * dH_rho + detaG * dG_rho
            acc = 0.0
            for u, (i, j) in enumerate(bond_types):
                s_ij = (sigma[i] + sigma[j]) / 2.0
                inv_i = 1.0 / (1.0 + G * sigma[i])
                X_i = (Z[i] - eta * sigma[i] ** 2) * inv_i
                dXi = -(sigma[i] ** 2 * inv_i * deta_rho_tot + sigma[i] * X_i * inv_i * dG_rho)
                inv_j = 1.0 / (1.0 + G * sigma[j])
                X_j = (Z[j] - eta * sigma[j] ** 2) * inv_j
                dXj = -(sigma[j] ** 2 * inv_j * deta_rho_tot + sigma[j] * X_j * inv_j * dG_rho)
                acc = acc + rho_bond_sum[u] / 2.0 * lB / s_ij * (dXi * X_j + X_i * dXj)
            corr[w] = acc
    dPhi = dPhi + xp.where(zero, 0.0, corr)
    return dPhi, lng
