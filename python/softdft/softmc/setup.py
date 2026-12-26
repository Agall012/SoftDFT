"""SCMF setup (port of SoftMC/scmf/setup/).

* ``process_simulation``        -> setup_steps/process_simulation.jl
* ``process_ensemble``          -> setup_steps/process_ensemble.jl
* ``initialize_configuration``,
  ``generate_random_configs``   -> setup_steps/initialize_configs.jl
* ``rebuild_profiles``          -> setup_steps/rebuild_profiles.jl
* ``process_functionals``       -> setup_steps/process_functionals.jl (in functionals.py)
* ``setup_scmf``                -> setup_scmf.jl (all three methods)

Random numbers: Julia draws from its global default RNG, which the Python
port cannot reproduce.  Every random draw here comes from the
``numpy.random.Generator`` passed in, so a fixed seed makes a Python run
reproducible.  Julia reads ``simulation.misc.seed`` into ``numerics.misc`` but
never uses it; the port does the same (pass ``seed=`` to :func:`setup_scmf`
or :func:`softdft.softmc.SCMF` instead).
"""

from __future__ import annotations

import copy
import math

import numpy as np

from .. import compat
from ..idft.core import eval_external_field, process_guess, update_spatial_structures
from ..ilst.structures import SimulationEval
from .functionals import process_functionals
from .structures import ScmfNumerics, SingleChainMeanField, SolverTemps
from .utilities import build_index, build_indices, check_bounds, host, scatter_add


# ---------------------------------------------------------------------------
# process_simulation.jl
# ---------------------------------------------------------------------------

def _jl_int(x, key):
    """Julia ``Int(x)``: exact conversion or an InexactError."""
    if isinstance(x, bool):
        return int(x)
    if isinstance(x, int):
        return x
    xf = float(x)
    if not xf.is_integer():
        raise ValueError(f"InexactError: Int64({x}) for simulation key '{key}'")
    return int(xf)


def process_simulation(dataset):
    """Parse the ``simulation`` block.  Defaults as in Julia: n_equil 1000,
    n_trial 1000, num_copies 100, p_conform 0.1, p_sample 0.1, no functionals.
    """
    raw = dataset.get("simulation") or {}
    sim = {str(k): v for k, v in raw.items()}

    def getint(key, default):
        return _jl_int(sim[key], key) if key in sim else default

    def getnum(key, default):
        return float(sim[key]) if key in sim else default

    n_equil = getint("n_equil", 1000)
    n_trial = getint("n_trial", 1000)
    num_copies = getint("num_copies", 100)
    p_conform = getnum("p_conform", 0.1)
    p_sample = getnum("p_sample", 0.1)

    if "functionals" not in sim or sim["functionals"] is None:
        functionals = []
    else:
        f = sim["functionals"]
        if isinstance(f, str):
            functionals = [f]
        elif isinstance(f, (list, tuple)):
            functionals = [str(x) for x in f]
        else:
            raise TypeError(f"Invalid type for 'functionals': {type(f).__name__}. "
                            "Must be String, Symbol, or Vector.")

    # JULIA: misc (e.g. misc.seed, misc.save_interval) is stored but never used.
    misc = dict(sim["misc"]) if "misc" in sim else {}
    return ScmfNumerics(n_equil, n_trial, num_copies, p_conform, p_sample, functionals, misc)


# ---------------------------------------------------------------------------
# process_ensemble.jl
# ---------------------------------------------------------------------------

def process_ensemble(dft_system, sim_details, old_scmf_system=None):
    """One ``(num_copies, MTS, 4)`` array per simulated species, ``(0, MTS, 4)``
    for analytical species.

    With ``old_scmf_system`` this is Julia's unused 3-argument method, which
    returns a list of 3D arrays (Julia ``(4, MTS, num_chains)``) and
    ``(0, 0, 0)`` arrays for analytical species.
    """
    evaluator = dft_system.bulk_system.bulk.evaluation
    cfgs = dft_system.bulk_system.molsys.configurations
    nch = sim_details.num_copies
    out = []
    for u, cfg in enumerate(cfgs):
        MTS = len(cfg.sequence)
        if isinstance(evaluator[u], SimulationEval):
            out.append(np.zeros((nch, MTS, 4)))
        elif old_scmf_system is None:
            out.append(np.zeros((0, MTS, 4)))
        else:
            out.append(np.zeros((0, 0, 0)))
    return tuple(out) if old_scmf_system is None else out


# ---------------------------------------------------------------------------
# initialize_configs.jl
# ---------------------------------------------------------------------------

def initialize_configuration(configuration, dft_system, rng):
    """Random self-avoiding start for every chain; every bead in its first state."""
    for u, species_configs in enumerate(configuration):
        for c in range(len(species_configs)):
            config = species_configs[c]
            config[:, 3] = 0.0   # Julia 1.0 (first state)
            positions = generate_random_configs(u, dft_system, rng)
            config[:, 0:3] = positions
    return None


def _copy_chain(dst, src):
    if dst.shape != src.shape:
        raise ValueError(f"DimensionMismatch: chain of shape {src.shape} into {dst.shape}")
    dst[...] = src


def initialize_configuration_from_old(configuration, dft_system, old_scmf_system):
    """``initialize_configuration(configuration, dft_system, old_scmf_system)``."""
    fields = dft_system.fields
    for u, config_u in enumerate(configuration):
        old = old_scmf_system.configuration[u]
        n_old = len(old)
        for i in range(len(config_u)):
            _copy_chain(config_u[i], old[i % n_old])
        fields.rho_K.segments[u][...] = old_scmf_system.densityfield[u]
    update_spatial_structures(dft_system.bulk_system, dft_system.geometry, fields)
    fields.excess.PsiC[...] = old_scmf_system.dft_system.fields.excess.PsiC


def read_configuration_file(config_file):
    """Chains stored in a ``configuration_out.txt`` file: ``(n_chains, n_seg, 4)``
    with 0-based states.  Assumes equal-length chains (as Julia does)."""
    data = np.loadtxt(config_file, ndmin=2)
    seg_idx = data[:, 0].astype(np.int64)
    coords = data[:, 1:4]
    states = data[:, 4]
    starts = np.nonzero(seg_idx == 1)[0]
    if len(starts) < 2:
        raise IndexError("BoundsError: chain_starts[2] (the file holds fewer than two chains)")
    n_seg = int(starts[1] - starts[0])
    old = np.zeros((len(starts), n_seg, 4))
    for ci, start in enumerate(starts):
        stop = start + n_seg
        if stop > len(data):
            raise IndexError("BoundsError: last chain is shorter than the first")
        old[ci, :, 0:3] = coords[start:stop]
        old[ci, :, 3] = states[start:stop] - 1.0   # 1-based in the file
    return old


def initialize_configuration_from_file(configuration, dft_system, config_file):
    for u, config_u in enumerate(configuration):
        # Julia reads (and must be able to parse) the file once per species,
        # including analytical species with no chains.
        old = read_configuration_file(config_file)
        for i in range(len(config_u)):
            _copy_chain(config_u[i], old[i % len(old)])


def generate_random_configs(u, dft_system, rng):
    """Random self-avoiding walk of species ``u`` that respects the walls and
    the external field.  Returns positions ``(N, 3)``."""
    bulk_system, geometry, fields = dft_system.bulk_system, dft_system.geometry, dft_system.fields
    molsys = bulk_system.molsys
    fam = molsys.configurations[u].state_family
    topology = molsys.configurations[u].topology
    N = len(fam)
    periodic = geometry.periodic
    dimensions = geometry.dimensions
    bw = geometry.bin_width
    NP = tuple(geometry.NP)
    nd = len(periodic)
    Ext = host(fields.excess.Ext)
    diam = molsys.properties.monomers["diameters"]

    def check_external_field(current, pos):
        idx = build_index(pos, bw)
        check_bounds(idx, NP, "generate_random_configs (Ext[K, j])")
        j = fam[current][0]
        return math.inf if Ext[(j,) + idx] > 50.0 else 0.0

    def random_start_position(current):
        # JULIA: this closure reads `length(offsets)`, but no variable
        # `offsets` exists (only `offset` is unpacked), so Julia throws
        # UndefVarError for every chain without a fixed segment.  Kept.
        raise NameError("UndefVarError: `offsets` not defined (SoftMC generate_random_configs "
                        "needs a fixed segment)")

    while True:   # Julia restarts by calling itself recursively
        positions = np.full((N, 3), np.nan)
        visited = set()

        def is_valid_position(current, cand):
            for d in range(nd):
                c = 3 - nd + d
                if not periodic[d] and (cand[c] < 0.0 or cand[c] > dimensions[d]):
                    return False
            if check_external_field(current, cand) > 100.0:
                return False
            s_j = diam[fam[current][0]]
            for i in visited:
                s_i = diam[fam[i][0]]
                dvec = positions[i] - cand
                if math.sqrt(float(dvec @ dvec)) < (s_i + s_j) / 2.0 * 0.999:
                    return False
            return True

        def place(parent, current):
            """walk_recursive without the recursion into the children."""
            if current in visited:
                # JULIA: returns `nothing`, and `!nothing` is a MethodError.
                raise TypeError("MethodError: walk_recursive revisited a segment (non-tree topology)")
            s_ij = (diam[fam[parent][0]] + diam[fam[current][0]]) / 2.0
            max_attempts = 100
            for _attempt in range(max_attempts):
                for _ii in range(max_attempts):
                    step = rng.standard_normal(3)
                    step = step / math.sqrt(float(step @ step)) * s_ij
                    cand = positions[parent] + step
                    if is_valid_position(current, cand):
                        positions[current] = cand
                        visited.add(current)
                        return True
            print(f"\u274c Too many failed attempts for segment {current + 1}, restarting!")
            return False

        fx = fields.fixed[u]
        fixed_segments = fx.segments
        if any(fixed_segments):
            parent = next(i for i, x in enumerate(fixed_segments) if x)
            pos = [0.0, 0.0, 0.0]
            if compat.FIXED_COORDINATE_SLOT:
                # JULIA-COMPAT(FIXED_COORDINATE_SLOT): Julia takes
                # fixed.coordinates[1][parent] (element `parent` of segment 1's
                # coordinate tuple, an Int of length 1), so the bead goes to
                # z = (that index - 1) * bin_width[1], x = y = 0.
                coord_tuple = fx.coordinates[0]
                if parent >= len(coord_tuple):
                    raise IndexError(f"BoundsError: coordinates[1][{parent + 1}]")
                pos[2] = coord_tuple[parent] * bw[0]
            else:
                coord = fx.coordinates[parent]
                n = len(coord)
                for d in range(n):
                    pos[3 - n + d] = coord[d] * bw[d]
            # JULIA: the walk always starts at segment 1, placed at the graft
            # site of the first fixed segment.
            positions[0] = pos
        else:
            positions[0] = random_start_position(0)
        visited.add(0)

        ok = True
        stack = [(0, c) for c in reversed(topology.children[0])]
        while stack:
            p, c = stack.pop()
            if not place(p, c):
                ok = False
                break
            stack.extend((c, cc) for cc in reversed(topology.children[c]))
        if ok:
            return positions
        print("\u274c Walk failed, resetting!")


# ---------------------------------------------------------------------------
# rebuild_profiles.jl
# ---------------------------------------------------------------------------

def rebuild_profiles_species(u, config_species, dft_system):
    """Histogram the chains of species ``u`` into ``fields.rho_K.segments[u]``."""
    molsys = dft_system.bulk_system.molsys
    fields, geometry = dft_system.fields, dft_system.geometry
    bw = geometry.bin_width
    NP = tuple(geometry.NP)
    binned = float(np.prod(bw))
    fixed_segments = np.asarray(fields.fixed[u].segments, dtype=bool)
    nch = len(config_species)
    rho = fields.rho_K.segments[u]
    rho[...] = 0.0
    norm = (float(fields.fixed[u].density[0]) if fixed_segments.any()
            else float(dft_system.bulk_system.bulk.rho.species[u]))
    idx = build_indices(config_species, bw)
    check_bounds(idx, NP, "rebuild_profiles")
    MTS = config_species.shape[1]
    L = np.broadcast_to(np.arange(MTS), (nch, MTS))
    st = np.rint(config_species[..., 3]).astype(np.int64)
    # trapez is commented out in Julia (... / binned #/ trapez[K, j])
    vals = np.where(fixed_segments[L], norm / nch, norm / nch / binned)
    scatter_add(rho, (L.ravel(), st.ravel()) + tuple(k.ravel() for k in idx), vals.ravel())
    return None


def rebuild_profiles(configuration, dft_system):
    for u, config_species in enumerate(configuration):
        if len(config_species) == 0:
            continue
        rebuild_profiles_species(u, config_species, dft_system)
    return None


# ---------------------------------------------------------------------------
# setup_scmf.jl
# ---------------------------------------------------------------------------

def setup_scmf(dataset, dft_system, old=None, seed=None, rng=None):
    """Build a :class:`SingleChainMeanField`.

    ``old`` selects Julia's method: ``None`` (random start), a
    :class:`SingleChainMeanField` (restart from its chains and averaged
    densities) or a path to a ``configuration_out.txt`` file.  ``seed`` or
    ``rng`` fix the random numbers (new in Python).
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    bulk_system, geometry, fields = dft_system.bulk_system, dft_system.geometry, dft_system.fields
    sim_details = process_simulation(dataset)
    configuration = process_ensemble(dft_system, sim_details)
    functionals = process_functionals(sim_details, bulk_system, geometry)
    lambda_K = fields.excess.mu_ex_K.copy()

    if old is None:
        densityfield = [seg.copy() for seg in fields.rho_K.segments]   # deepcopy
        eval_external_field(bulk_system.molsys, geometry, fields)
        process_guess(bulk_system, geometry, fields)
        initialize_configuration(configuration, dft_system, rng)
        rebuild_profiles(configuration, dft_system)
    elif isinstance(old, SingleChainMeanField):
        densityfield = copy.deepcopy(old.densityfield)
        eval_external_field(bulk_system.molsys, geometry, fields)
        initialize_configuration_from_old(configuration, dft_system, old)
    elif isinstance(old, str):
        # JULIA: `copy(dft_system.fields.rho_K.segments)` is a shallow copy, so
        # densityfield[u] *is* rho_K.segments[u] (zeroed and accumulated into
        # itself by the solver).  The list below aliases the same arrays.
        densityfield = list(fields.rho_K.segments)
        eval_external_field(bulk_system.molsys, geometry, fields)
        initialize_configuration_from_file(configuration, dft_system, old)
    else:
        raise TypeError("old must be None, a SingleChainMeanField or a configuration file path")

    solver_temps = SolverTemps.for_configuration(configuration, 3)
    return SingleChainMeanField(dft_system, configuration, densityfield, lambda_K, functionals,
                                solver_temps, sim_details, rng)
