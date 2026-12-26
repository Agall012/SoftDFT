"""Small helpers of the Monte Carlo moves (port of
SoftMC/scmf/routines/conformational/utilities/*.jl).

* ``build_index``      -> build_index.jl (0-based grid index of a bead)
* ``get_sphere``       -> get_sphere.jl
* ``get_cone``         -> get_cone.jl (the active version)
* ``get_cone_cosmax``  -> get_cone.jl, the commented-out ``get_cone!(cosmax, move)``
                          that the (disabled) rebridging move calls
* ``pflex``            -> Pflex.jl (commented out in Julia; only rebridging uses it)
* ``check_overlap``    -> check_overlap.jl
* ``select_conform``   -> select_conform.jl

``update_index.jl`` is not included by Julia's ``utilities.jl`` (the file is a
broken fragment), so it is not ported.

Random numbers come from a ``numpy.random.Generator`` passed in as ``rng``.
"""

from __future__ import annotations

import math

import numpy as np

from .. import backend as B

PI = math.pi


def jl_exp(x: float) -> float:
    """``exp`` that returns ``inf`` on overflow, as Julia's ``exp`` does."""
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


# ---------------------------------------------------------------------------
# grid index of a bead (build_index.jl)
# ---------------------------------------------------------------------------

def build_index(coord, bin_width):
    """0-based grid index of a bead at ``coord = (x, y, z, ...)``.

    As in Julia, a 1D grid uses z, a 2D grid (y, z) and a 3D grid (x, y, z).
    """
    nd = len(bin_width)
    if nd == 1:
        return (math.floor(coord[2] / bin_width[0]),)
    if nd == 2:
        return (math.floor(coord[1] / bin_width[0]), math.floor(coord[2] / bin_width[1]))
    if nd == 3:
        return (math.floor(coord[0] / bin_width[0]), math.floor(coord[1] / bin_width[1]),
                math.floor(coord[2] / bin_width[2]))
    raise ValueError(f"Unsupported ndim = {nd}")


def build_indices(coords, bin_width):
    """Vectorised ``build_index`` for ``coords[..., 0:3]``: a tuple of int arrays."""
    coords = np.asarray(coords)
    nd = len(bin_width)
    if nd not in (1, 2, 3):
        raise ValueError(f"Unsupported ndim = {nd}")
    first = 3 - nd
    return tuple(np.floor(coords[..., first + d] / bin_width[d]).astype(np.int64)
                 for d in range(nd))


def in_bounds(idx, NP) -> bool:
    return all(0 <= i < n for i, n in zip(idx, NP))


def check_bounds(idx, NP, where=""):
    """Raise ``IndexError`` where Julia would raise a ``BoundsError``.

    ``idx`` is a tuple of ints or of int arrays.  Without this check a
    negative index would silently wrap around in NumPy.
    """
    for d, (i, n) in enumerate(zip(idx, NP)):
        a = np.asarray(i)
        if a.size and (a.min() < 0 or a.max() >= n):
            raise IndexError(f"BoundsError{(' in ' + where) if where else ''}: grid index along "
                             f"axis {d + 1} outside 1:{n} (Julia 1-based)")


# ---------------------------------------------------------------------------
# random directions (get_sphere.jl, get_cone.jl)
# ---------------------------------------------------------------------------

def get_sphere(move, sigma=1.0, rng=None):
    """Random vector of length ``sigma`` (in place on ``move``)."""
    move[:] = rng.standard_normal(3)
    nrm = math.sqrt(move[0] * move[0] + move[1] * move[1] + move[2] * move[2])
    if nrm == 0.0:
        move[:] = 0.0
        move[-1] = sigma
        return move
    move *= sigma / nrm
    return move


def get_cone(move, sigma=1.0, rng=None):
    """Bond vector from bead ``IB-1`` that keeps bead ``IB`` at distance
    ``sigma`` from both neighbours.  On entry ``move = r[IB+1] - r[IB-1]``."""
    X, Y, Z = float(move[0]), float(move[1]), float(move[2])
    prev_norm = math.sqrt(X * X + Y * Y + Z * Z)
    cos_t = prev_norm / (2.0 * sigma)
    if prev_norm == 0.0:
        X, Y, Z = 0.0, 0.0, 1.0
    else:
        X /= prev_norm
        Y /= prev_norm
        Z /= prev_norm
    get_sphere(move, sigma, rng)
    ran1 = X * move[0] + Y * move[1] + Z * move[2]
    move[0] -= ran1 * X
    move[1] -= ran1 * Y
    move[2] -= ran1 * Z
    ran1 = math.sqrt(abs(1.0 - cos_t * cos_t)) / math.sqrt(float(move @ move))
    move[0] = move[0] * ran1 + cos_t * X
    move[1] = move[1] * ran1 + cos_t * Y
    move[2] = move[2] * ran1 + cos_t * Z
    move *= sigma / math.sqrt(float(move @ move))
    return move


def get_cone_cosmax(cosmax, move, rng=None):
    """Port of the commented-out ``get_cone!(cosmax, move)``: rotate ``move``
    randomly within a cone of half-angle ``acos(cosmax)`` around itself and
    return a unit vector.  Only the disabled rebridging move uses it."""
    rinv = 1.0 / math.sqrt(float(move @ move))
    Xp, Yp, Zp = move[0] * rinv, move[1] * rinv, move[2] * rinv
    cos_t = rng.random() * (1.0 - cosmax) + cosmax
    sin_t = math.sqrt(1.0 - cos_t * cos_t)
    phi = 2.0 * PI * rng.random()
    cphi, sphi = math.cos(phi), math.sin(phi)
    if abs(Zp) < 0.999:
        nu = 1.0 / math.sqrt(Xp * Xp + Yp * Yp)
        u1, u2, u3 = -Yp * nu, Xp * nu, 0.0
    else:
        u1, u2, u3 = 0.0, 1.0, 0.0
    v1 = Yp * u3 - Zp * u2
    v2 = Zp * u1 - Xp * u3
    v3 = Xp * u2 - Yp * u1
    rinv = 1.0 / math.sqrt(v1 * v1 + v2 * v2 + v3 * v3)
    v1, v2, v3 = v1 * rinv, v2 * rinv, v3 * rinv
    move[0] = sin_t * (cphi * u1 + sphi * v1) + cos_t * Xp
    move[1] = sin_t * (cphi * u2 + sphi * v2) + cos_t * Yp
    move[2] = sin_t * (cphi * u3 + sphi * v3) + cos_t * Zp
    move /= math.sqrt(float(move @ move))
    return move


def pflex(r, n):
    """Port of the commented-out ``Pflex(r, n)`` (end-to-end distribution of a
    freely jointed chain).  Only the disabled rebridging move uses it."""
    if r >= n:
        return 0.0
    factor = PI * r * 2.0 ** (n + 1) / (n * (n - 1))
    sumF = 0.0
    Kmax = math.floor((n - r) / 2.0)
    inv_fact1 = 1.0
    inv_factn = 1.0 / math.factorial(n)
    for k in range(Kmax + 1):
        sign = -1.0 if k % 2 else 1.0
        sumF += sign * (n - 2 * k - r) ** (n - 2) * inv_fact1 * inv_factn
        inv_fact1 /= (k + 1)
        inv_factn *= (n - k)
    return sumF / factor


# ---------------------------------------------------------------------------
# overlaps and selection
# ---------------------------------------------------------------------------

def overlap_between(seg_i, seg_j, conform, state_family, sigma):
    """True when beads ``seg_i`` and ``seg_j`` overlap.  Uses the diameter of
    each segment's *first* state, as Julia does."""
    i, j = state_family[seg_i][0], state_family[seg_j][0]
    s_ij = 0.5 * (sigma[i] + sigma[j])
    d = conform[seg_i, 0:3] - conform[seg_j, 0:3]
    return float(d @ d) < (0.999 * s_ij) ** 2


def check_overlap(u, conform, molsys, before=None, after=None, IB=None):
    """``check_overlap`` in Julia.  Returns **True when there is no overlap**.

    With ``before``/``after``/``IB`` (0-based) it checks bead ``IB`` against
    beads ``0..before`` and ``after..MTS-1`` (Julia: ``1:before`` and
    ``after:MTS``); otherwise every pair at least two apart along the index.
    """
    fam = molsys.configurations[u].state_family
    sig = molsys.properties.monomers["diameters"]
    MTS = len(fam)
    if IB is not None:
        for L in range(0, before + 1):
            if overlap_between(L, IB, conform, fam, sig):
                return False
        for L in range(after, MTS):
            if overlap_between(L, IB, conform, fam, sig):
                return False
        return True
    return check_overlap_fast(u, conform, molsys)


def check_overlap_fast(u, conform, molsys):
    """``check_overlap(u, conform, molsys)`` vectorised over every pair
    ``L1 >= L + 2``.  True when there is no overlap."""
    info = chain_info(molsys, u)
    if info.far_L.size == 0:
        return True
    pos = np.asarray(conform)[:, 0:3]
    d = pos[info.far_L] - pos[info.far_L1]
    return not bool(np.any((d * d).sum(axis=1) < info.far_cut2))


class ChainInfo:
    """Index tables of one species' chain, built once (0-based).

    ``fam_arr[L, s]`` is the monomer index of local state ``s`` of segment
    ``L`` (-1 padding); ``bond_P/bond_C`` list the parent-child bonds in the
    order Julia's ``for L in eachindex(children), L1 in children[L]`` visits
    them; ``adj_L/adj_L1`` are the index-adjacent pairs ``(L, L+1)``;
    ``pair_L/pair_L1`` every ``L < L1``; ``far_L/far_L1`` every ``L1 >= L+2``
    with ``far_cut2 = (0.999 sigma_ij)^2`` from the first-state diameters.
    """

    def __init__(self, cfg, diameters):
        fam = cfg.state_family
        MTS = len(fam)
        self.MTS = MTS
        ms = max(len(f) for f in fam)
        self.fam_arr = np.full((MTS, ms), -1, dtype=np.int64)
        for L, f in enumerate(fam):
            self.fam_arr[L, :len(f)] = f
        P, C = [], []
        for L, ch in enumerate(cfg.topology.children):
            for L1 in ch:
                P.append(L)
                C.append(L1)
        self.bond_P = np.asarray(P, dtype=np.int64)
        self.bond_C = np.asarray(C, dtype=np.int64)
        self.adj_L = np.arange(MTS - 1, dtype=np.int64)
        self.adj_L1 = self.adj_L + 1
        iu = np.triu_indices(MTS, 1)
        self.pair_L, self.pair_L1 = iu[0].astype(np.int64), iu[1].astype(np.int64)
        far = self.pair_L1 >= self.pair_L + 2
        self.far_L, self.far_L1 = self.pair_L[far], self.pair_L1[far]
        first = np.array([diameters[f[0]] for f in fam], dtype=float)
        self.far_cut2 = (0.999 * 0.5 * (first[self.far_L] + first[self.far_L1])) ** 2


def chain_info(molsys, u):
    cfg = molsys.configurations[u]
    info = getattr(cfg, "_softmc_info", None)
    if info is None:
        info = ChainInfo(cfg, molsys.properties.monomers["diameters"])
        cfg._softmc_info = info
    return info


def select_conform(Weights, rng):
    """Pick a trial index with probability proportional to its weight."""
    total = float(np.sum(Weights))
    threshold = rng.random() * total
    cumulative = 0.0
    for i, w in enumerate(Weights):
        cumulative += float(w)
        if cumulative >= threshold:
            return i
    return len(Weights) - 1


# ---------------------------------------------------------------------------
# scatter-add on the array backend
# ---------------------------------------------------------------------------

def scatter_add(target, index, values):
    """``target[index] += values`` with repeated indices accumulated."""
    if isinstance(target, np.ndarray):
        np.add.at(target, index, values)
        return target
    import cupyx  # pragma: no cover - only with the CuPy backend
    xp = B.xp
    index = tuple(xp.asarray(i) if isinstance(i, np.ndarray) else i for i in index)
    cupyx.scatter_add(target, index, xp.asarray(values))
    return target


def host(a):
    """NumPy view (or copy, on the GPU) of a backend array."""
    return B.to_numpy(a)
