"""Grid helpers: calculation domain, mirroring, Fourier weights, spectral filter
(port of iDFT/coordinate_system/Cartesian/{fourier_transforms,utilities}).

The FFT ("star") domain doubles every mirrored direction.  A field on the true
domain sits at ``[offset : offset + NP]`` and is reflected into the second half
before each FFT, which gives a cosine-like (reflecting-wall) transform.
"""

from __future__ import annotations

import math

import numpy as np

from .. import backend as B
from ..geometry import compute_full_domain

PI = math.pi


def star_shape(geometry):
    return compute_full_domain(geometry.NP, geometry.mirrored, geometry.offset)


def real_slices(geometry):
    """Slices that pick the true domain out of the calculation domain."""
    return tuple(slice(o, o + n) for o, n in zip(geometry.offset, geometry.NP))


def apply_mirroring(field, geometry):
    """Fill the mirrored halves of ``field`` (spatial axes last) in place.

    Same result as Julia's ``apply_mirroring!``: every true-domain value is
    copied to all of its reflections ``NP_star - i - 1`` (0-based).
    """
    xp = B.xp
    nd = len(geometry.NP)
    NPs = star_shape(geometry)
    lead = field.ndim - nd
    for d in range(nd):
        if not geometry.mirrored[d]:
            continue
        src = np.arange(geometry.offset[d], geometry.offset[d] + geometry.NP[d])
        dst = NPs[d] - 1 - src
        idx_src = [slice(None)] * field.ndim
        idx_dst = [slice(None)] * field.ndim
        idx_src[lead + d] = xp.asarray(src)
        idx_dst[lead + d] = xp.asarray(dst)
        field[tuple(idx_dst)] = field[tuple(idx_src)]
    return field


def _kvectors(NPs, DR):
    """Julia's wave numbers: kv = 2 pi j/(N dr) for j <= N/2, else -2 pi (N-j)/(N dr).

    Note the Nyquist point (j = N/2, even N) is +pi/dr here (numpy's fftfreq
    makes it negative); this matters for the odd vector weights.
    """
    ks = []
    for v, N in enumerate(NPs):
        j = np.arange(N)
        kv = np.where(j <= N // 2, 2.0 * PI * j / (N * DR[v]), -2.0 * PI * (N - j) / (N * DR[v]))
        ks.append(kv)
    return ks


def _k_magnitude(NPs, DR):
    ks = _kvectors(NPs, DR)
    grids = np.meshgrid(*ks, indexing="ij")
    k2 = np.zeros(NPs)
    for g in grids:
        k2 = k2 + g * g
    return np.sqrt(k2), grids


def delta_func_fft(NPs, DR, b):
    k, _ = _k_magnitude(NPs, DR)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = 4.0 * PI * b * np.sin(b * k) / k
    w.flat[0] = 4.0 * PI * b ** 2
    return w


def step_func_fft(NPs, DR, b):
    if len(NPs) != len(DR):
        raise ValueError("The number of dimensions of weight_fft must match the length of DR")
    k, _ = _k_magnitude(NPs, DR)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = 4.0 * PI * (np.sin(b * k) - b * k * np.cos(b * k)) / k ** 3
    w.flat[0] = (4.0 / 3.0) * PI * b ** 3
    return w


def vectored_delta_func_fft(NPs, index, DR, b):
    """Vector weight along axis ``index`` (0-based)."""
    if len(NPs) != len(DR):
        raise ValueError("The number of dimensions of weight_fft must match the length of DR")
    if index >= len(NPs):
        return np.zeros(NPs)
    k, grids = _k_magnitude(NPs, DR)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = -4.0 * PI * (np.sin(b * k) - b * k * np.cos(b * k)) / k ** 3 * grids[index]
    w.flat[0] = 0.0
    return w


def coul_func_fft(NPs, DR, BJ):
    ks = _kvectors(NPs, DR)
    grids = np.meshgrid(*ks, indexing="ij")
    temp = np.zeros(NPs)
    for v, g in enumerate(grids):
        temp = temp + (1.0 - np.cos(g * DR[v])) / DR[v] ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        w = 2.0 * PI * BJ / temp
    w.flat[0] = 0.0
    return w


def spectral_filter(geometry, frac_cut=0.5, p=4):
    """exp(-(k/k_cut)^p) on the calculation domain (apply_filter! in Julia)."""
    NPs = star_shape(geometry)
    bw = geometry.bin_width
    k_nyq = PI / max(bw)
    k_cut = frac_cut * k_nyq
    ks = []
    for d, N in enumerate(NPs):
        n = np.arange(N)
        n = np.where(n > N // 2, n - N, n)
        ks.append(2.0 * PI * n / (N * bw[d]))
    grids = np.meshgrid(*ks, indexing="ij")
    k2 = np.zeros(NPs)
    for g in grids:
        k2 = k2 + g * g
    return np.exp(-(np.sqrt(k2) / k_cut) ** p)


def to_star_index(K, geometry):
    return tuple(k + o for k, o in zip(K, geometry.offset))


def distance_squared_grid(geometry, coord):
    """|K - coord|^2 (physical units) for every true-domain point K."""
    xp = B.xp
    bw = geometry.bin_width
    axes = [(xp.arange(n) - c) * bw[d] for d, (n, c) in enumerate(zip(geometry.NP, coord))]
    grids = xp.meshgrid(*axes, indexing="ij")
    d2 = xp.zeros(geometry.NP)
    for g in grids:
        d2 = d2 + g * g
    return d2


def get_renorm(Dij, geometry):
    nd = len(geometry.NP)
    if nd == 1:
        return 2.0 * Dij
    if nd == 3:
        return 4.0 * PI * Dij ** 2
    raise NotImplementedError("Not added yet.")
