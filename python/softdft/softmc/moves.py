"""Monte Carlo moves of the simulated chains (port of SoftMC/scmf/routines/).

* ``configurational_mc``          -> configurationalMC.jl
* ``conformation_bias_mc``,
  ``pick_segment``                -> conformational/conformationbiasMC.jl
* ``move_onebead``,
  ``move_onebead_eval``           -> conformational/functions/move_onebead.jl
* ``rebridging``                  -> conformational/functions/rebridging.jl
                                     (commented out in Julia: ported, never called)
* ``chemical_state_mc``           -> chemicalstate/chemicalstateMC.jl
* ``calculate_E_LR``              -> energy/calculate_E_LR.jl

Every move works on one chain, an ``(MTS, 4)`` array (x, y, z, 0-based
local state), and draws its random numbers from ``rng`` in the order Julia
draws them.  The fields the moves read (``lambda_K`` and each functional's
weighted densities) are host (NumPy) arrays, so a move never allocates or
touches a full grid.

JULIA notes that apply to the whole file:

* the bead moved by ``move_onebead`` is placed relative to beads ``IB-1`` and
  ``IB+1`` (index neighbours): the code assumes a linear chain;
* there is no periodic wrap: a trial bead outside the grid along any axis,
  periodic or not, gets weight 0 (and in 3D x/y are never wrapped);
* the configurational-bias weights are kept in linear space,
  ``exp(-lambda - E_LR)``, so they can underflow to 0 or overflow to inf.
"""

from __future__ import annotations

import math

import numpy as np

from .utilities import (build_index, check_bounds, check_overlap, get_cone, get_cone_cosmax,
                        get_sphere, host, in_bounds, jl_exp, pflex, select_conform)

PI = math.pi


# ---------------------------------------------------------------------------
# energy (calculate_E_LR.jl): sum over the functionals
# ---------------------------------------------------------------------------

def calculate_E_LR(u, config, dft_system, functionals):
    E = 0.0
    for f in functionals:
        E = E + f.calculate_E_LR(u, config, dft_system)
    return E


class _MCContext:
    """Things every move of species ``u`` needs (host copies)."""

    def __init__(self, dft_system, lambda_host, functionals, rng, u):
        self.dft_system = dft_system
        self.lam = lambda_host
        self.functionals = functionals
        self.rng = rng
        self.u = u
        molsys = dft_system.bulk_system.molsys
        self.molsys = molsys
        self.fam = molsys.configurations[u].state_family
        self.diam = molsys.properties.monomers["diameters"]
        self.bw = dft_system.geometry.bin_width
        self.NP = tuple(dft_system.geometry.NP)
        self.fixed = dft_system.fields.fixed[u].segments

    def E_LR(self, config):
        return calculate_E_LR(self.u, config, self.dft_system, self.functionals)


# ---------------------------------------------------------------------------
# configurational-bias one-bead move (move_onebead.jl)
# ---------------------------------------------------------------------------

def _trial(ctx, trial, old, IB, move, modify):
    """One trial of loop_trial! / loop_trials_eval!: returns its weight."""
    MTS = old.shape[0]
    j = ctx.fam[IB][int(round(old[IB, 3]))]
    sigma = ctx.diam[j]
    trial[...] = old
    if modify:
        if IB == 0:
            # JULIA: reads old_config[:, 0] under @inbounds (undefined
            # behaviour).  Only reachable for a chain with no fixed segment,
            # which Julia cannot initialise anyway (see generate_random_configs).
            raise IndexError("BoundsError: move_onebead! on the first bead reads bead 0")
        if IB == MTS - 1:
            get_sphere(move, sigma, ctx.rng)
            trial[IB, 0:3] = old[IB - 1, 0:3] + move
        else:
            move[:] = old[IB + 1, 0:3] - old[IB - 1, 0:3]
            get_cone(move, sigma, ctx.rng)
            trial[IB, 0:3] = old[IB - 1, 0:3] + move
    idx = build_index(trial[IB], ctx.bw)
    if not in_bounds(idx, ctx.NP):
        return 0.0
    E = ctx.E_LR(trial)
    return jl_exp(-float(ctx.lam[(j,) + idx]) - E)


def move_onebead(ctx, IB, temps, old, new):
    """Grow ``ntrials`` new positions for bead ``IB``, pick one into ``new``
    and return the Rosenbluth weight (0 if every trial is forbidden)."""
    W = temps.Weights
    for ichoi in range(temps.ntrials):
        W[ichoi] = _trial(ctx, temps.trialed_config[ichoi], old, IB, temps.move, True)
    total = float(np.sum(W))
    if total == 0.0:
        new[...] = old
        return 0.0
    ichoi = select_conform(W, ctx.rng)
    new[...] = temps.trialed_config[ichoi]
    return total


def move_onebead_eval(ctx, IB, temps, old):
    """Rosenbluth weight of the old position: trial 1 is the old bead itself."""
    W = temps.Weights
    for ichoi in range(temps.ntrials):
        W[ichoi] = _trial(ctx, temps.trialed_config[ichoi], old, IB, temps.move, ichoi != 0)
    return float(np.sum(W))


# ---------------------------------------------------------------------------
# conformationbiasMC.jl
# ---------------------------------------------------------------------------

_PICK_CACHE = {}


def _pick_weights(fixed_segments, alpha):
    key = (tuple(bool(x) for x in fixed_segments), alpha)
    w = _PICK_CACHE.get(key)
    if w is None:
        MTS = len(fixed_segments)
        w = []
        fixed_idx = [j for j in range(MTS) if fixed_segments[j]]
        for i in range(MTS):
            if fixed_segments[i]:
                continue
            min_d = 2 ** 63 - 1   # Julia typemax(Int)
            for j in fixed_idx:
                d = abs(i - j)
                if d < min_d:
                    min_d = d
            w.append((i, (min_d + 1e-6) ** alpha))
        _PICK_CACHE[key] = w
    return w


def pick_segment(fixed_segments, rng, alpha=0.5):
    """Pick a free segment with weight ``(distance to nearest fixed segment)^alpha``."""
    w = _pick_weights(fixed_segments, alpha)
    total = 0.0
    for _, wi in w:
        total += wi
    r = rng.random() * total
    accum = 0.0
    for i, wi in w:
        accum += wi
        if accum >= r:
            return i
    return len(fixed_segments) - 1


def conformation_bias_mc(ctx, temps, old, new):
    IB = pick_segment(ctx.fixed, ctx.rng)
    Wn = move_onebead(ctx, IB, temps, old, new)
    Wo = move_onebead_eval(ctx, IB, temps, old)
    if Wn == 0.0:
        new[...] = old
        return 0
    if Wo == 0.0:
        ratio = math.inf if Wn > 0.0 else math.nan   # Julia: Wn / 0.0
    else:
        ratio = Wn / Wo
    if ctx.rng.random() < ratio:
        return 1
    new[...] = old
    return 0


# ---------------------------------------------------------------------------
# chemicalstateMC.jl
# ---------------------------------------------------------------------------

def chemical_state_mc(ctx, old, new):
    fam = ctx.fam
    n_beads = len(fam)
    if all(len(sf) == 1 for sf in fam):
        new[...] = old
        return 0
    IB = -1
    while IB < 0:
        cand = int(ctx.rng.integers(n_beads))
        if len(fam[cand]) > 1:
            IB = cand
    K = build_index(old[IB], ctx.bw)
    check_bounds(K, ctx.NP, "chemicalstateMC!")
    family = fam[IB]
    old_local = int(round(old[IB, 3]))
    n_family = len(family)
    if n_family == 2:
        new_local = 1 if old_local == 0 else 0
    else:
        new_local = old_local
        while new_local == old_local:
            new_local = int(ctx.rng.integers(n_family))
    j_old = family[old_local]
    j_new = family[new_local]
    dE = float(ctx.lam[(j_new,) + K]) - float(ctx.lam[(j_old,) + K])
    new[IB, 3] = float(new_local)
    E_LR = ctx.E_LR(new)
    E_LR0 = ctx.E_LR(old)
    dE_LR = E_LR - E_LR0
    if ctx.rng.random() < jl_exp(-dE - dE_LR):
        return 1
    new[...] = old
    return 0


# ---------------------------------------------------------------------------
# configurationalMC.jl
# ---------------------------------------------------------------------------

def configurational_mc_species(numerics, dft_system, lambda_host, functionals, temps, config_u,
                               u, rng):
    ctx = _MCContext(dft_system, lambda_host, functionals, rng, u)
    new = temps.new_config
    accepted = 0
    for c in range(len(config_u)):
        old = config_u[c]
        new[...] = old
        if rng.random() < numerics.p_conform:
            accepted += conformation_bias_mc(ctx, temps, old, new)
        else:
            accepted += chemical_state_mc(ctx, old, new)
        old[...] = new
    return accepted


def configurational_mc(scmf_system):
    """One sweep: every chain of every simulated species makes one move.
    Returns the number of accepted moves (Julia returns nothing)."""
    from ..ilst.structures import SimulationEval
    s = scmf_system
    lam = host(s.lambda_K)
    acc = 0
    for u, (temps, config_u, ev) in enumerate(zip(s.solver_temps, s.configuration,
                                                  s.dft_system.bulk_system.bulk.evaluation)):
        if not isinstance(ev, SimulationEval):
            continue
        acc += configurational_mc_species(s.numerics, s.dft_system, lam, s.functionals, temps,
                                          config_u, u, s.rng)
    return acc


# ---------------------------------------------------------------------------
# rebridging.jl -- JULIA: the whole move is commented out and never called.
# It is ported here (adapted to the current data structures) but, as in
# Julia, nothing calls it.
# ---------------------------------------------------------------------------

def rebridging(ctx, IB, IE, conform0, conform=None, ntrials=10):
    """Rebridge beads ``IB..IE`` (0-based, inclusive) between fixed ends
    ``IB-1`` and ``IE+1``.  With ``conform=None`` only the old weight is
    computed.  Not used by the SCMF loop (disabled in Julia)."""
    rng = ctx.rng
    Ext = host(ctx.dft_system.fields.excess.Ext)
    lam = ctx.lam
    MTS = conform0.shape[0]
    j = ctx.fam[IB][int(round(conform0[IB, 3]))]
    trialed = np.repeat(conform0[None].copy(), ntrials, axis=0)
    Weights = np.zeros(ntrials)
    move = np.zeros(3)
    Ncut = IE - IB + 1
    move[:] = conform0[IE + 1, 0:3] - conform0[IB - 1, 0:3]
    Rcut0 = math.sqrt(float(move @ move))
    Pbond0 = pflex(Rcut0, Ncut + 1)
    if Pbond0 < 1e-6:
        return 0.0
    total_weight = 1.0
    tmp = conform0.copy()
    for ibead in range(IB, IE + 1):
        Weights[:] = 0.0
        for ichoi in range(ntrials):
            trialed[ichoi] = tmp
            if conform is None and ichoi == 0:
                continue
            if ibead < IE:
                amax = IE - ibead + 1
                cosmax = max((1 + Rcut0 ** 2 - amax ** 2) / (2 * Rcut0), -1.0)
                move[:] = tmp[IE + 1, 0:3] - tmp[ibead - 1, 0:3]
                get_cone_cosmax(cosmax, move, rng)
                trialed[ichoi, ibead, 0:3] = tmp[ibead - 1, 0:3] + move
                d = tmp[IE + 1, 0:3] - trialed[ichoi, ibead, 0:3]
                Rcut = math.sqrt(float(d @ d))
                Pbond = pflex(Rcut, IE + 1 - ibead)
                if rng.random() >= Pbond / (4 * PI * Pbond0):
                    continue
            else:
                move[:] = tmp[IE + 1, 0:3] - tmp[IE - 1, 0:3]
                get_cone_cosmax(0.99, move, rng)
                trialed[ichoi, ibead, 0:3] = tmp[IE - 1, 0:3] + move
            # JULIA: the field is read at bead IB (not ibead).
            K = build_index(trialed[ichoi, IB], ctx.bw)
            if (Ext[(j,) + K] <= 50.0
                    and check_overlap(ctx.u, trialed[ichoi], ctx.molsys, before=IB - 1, after=IB + 1, IB=IB)):
                E_LR = 0.0
                Weights[ichoi] = jl_exp(-float(lam[(j,) + K]) - E_LR)
        sumW = float(Weights.sum())
        if sumW > 0.0:
            if conform is not None:
                ichoi = select_conform(Weights, rng)
                tmp[...] = trialed[ichoi]
            total_weight *= sumW
    if conform is not None:
        conform[...] = tmp
    return total_weight
