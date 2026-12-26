"""Bulk Ising liquid-state theory (port of iLST/).

``iLST(input)`` builds the molecular system, solves the bulk state (species
densities from pSpecies, fixed densities, reactions and electroneutrality)
and evaluates the pressure, exactly as ``iLST`` does in Julia.
"""

from __future__ import annotations

import math

import numpy as np

from ..molecular_system import MolecularSystem, molecular_system
from ..molecular_system.setup import concentration_to_density
from ..solvers import AndersonMixing, AndersonResidual, solver_function
from ..yaml_io import load_yaml
from .free_energy import (MODEL_REGISTRY, initialize_fe_model, register_model,
                          validate_model_keys)
from .species_eval import bulk_chemical_potential_species, eval_bulk_density_species
from .structures import AnalyticalEval, BulkDensities, BulkState, IsingLST, SimulationEval

__all__ = ["iLST", "setup_iLST", "IsingLST", "BulkState", "BulkDensities",
           "AnalyticalEval", "SimulationEval", "eval_bulkstate", "summarize_bulk_thermo",
           "MODEL_REGISTRY", "register_model"]


# ---------------------------------------------------------------------------
# setup
# ---------------------------------------------------------------------------

def initialize_densities(molsys):
    cfgs = molsys.configurations
    props = molsys.properties
    mp = props.monomers
    sp = props.species
    delta = mp["delta_muH"]
    n_species = len(sp.species)
    rho_species = np.zeros(n_species)
    rho_segments = [None] * n_species
    rho_pairs = [None] * n_species
    rho_beads = np.zeros(len(sp.monomers))
    rho_bonds = np.zeros((len(props.bond_types), 2))
    if "valences" not in mp:
        mp["valences"] = np.zeros(len(sp.monomers))
    val = mp["valences"]
    sp.species_charge[:] = 0.0

    for u, cfg in enumerate(cfgs):
        fam = cfg.state_family
        nseg = len(cfg.sequence)
        max_states = max(len(fam[s]) for s in range(nseg))
        rho_segments[u] = np.zeros((nseg, max_states))
        rho_pairs[u] = np.zeros((nseg, max_states, nseg, max_states))
        if not math.isnan(sp.input_pSpecies[u]):
            conc = 10.0 ** (-sp.input_pSpecies[u])
            density = concentration_to_density(conc, molsys.constants)
        else:
            density = sp.input_densities[u]
        pd = density / nseg
        rho_species[u] = pd
        for seg_i in range(nseg):
            st_i = fam[seg_i]
            Q_i = sum(math.exp(-delta[s]) for s in st_i)
            for idx_i, state_i in enumerate(st_i):
                w_i = math.exp(-delta[state_i]) / Q_i
                rho_segments[u][seg_i, idx_i] += pd * w_i
                rho_beads[state_i] += pd * w_i
                sp.species_charge[u] += w_i * val[state_i]
                for seg_j in range(nseg):
                    st_j = fam[seg_j]
                    Q_j = sum(math.exp(-delta[s]) for s in st_j)
                    for idx_j, state_j in enumerate(st_j):
                        w_j = math.exp(-delta[state_j]) / Q_j
                        p = pd * w_i * w_j
                        rho_pairs[u][seg_i, idx_i, seg_j, idx_j] += p
                        par = cfg.topology.parents[seg_i]
                        if not par:
                            continue
                        if par[0] == seg_j:
                            bond = (min(state_i, state_j), max(state_i, state_j))
                            if bond in props.bond_types:
                                rho_bonds[props.bond_types.index(bond), :] += p
                            else:
                                raise ValueError("Mismatch in bond from parent-child relation")
    return BulkDensities(rho_species, rho_segments, rho_pairs, rho_beads, rho_bonds)


def process_evaluation(dataset):
    out = []
    for s in dataset["species"]:
        t = s.get("evaluation", "analytical")
        if t == "analytical":
            out.append(AnalyticalEval())
        elif t == "simulation":
            out.append(SimulationEval())
        else:
            raise ValueError(f"Unknown evaluation method '{t}'. Must be 'analytical' or 'simulation'.")
    return tuple(out)


def parse_numerical(dataset):
    data = dataset.setdefault("numerical", {})
    out = {}
    for k, v in (data or {}).items():
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"Could not convert value for key '{k}' to Float64: {v}")
    return out


def parse_bulkstate(molsys, evaluation):
    rho = initialize_densities(molsys)
    fe_model = initialize_fe_model(molsys.properties.fe_model, rho)
    return BulkState(rho, fe_model, evaluation)


def setup_iLST(dataset, molsys=None):
    if molsys is None:
        molsys = molecular_system(dataset)
    evaluation = process_evaluation(dataset)
    bulk = parse_bulkstate(molsys, evaluation)
    numerics = parse_numerical(dataset)
    return IsingLST(molsys, bulk, numerics)


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

def eval_bulk_density(molsys, bulk):
    bulk.rho.beads[:] = 0.0
    bulk.rho.bonds[:] = 0.0
    for u, cfg in enumerate(molsys.configurations):
        eval_bulk_density_species(u, molsys, bulk, cfg.species_model)


def get_onebody_potential_bulk(molsys, bulk):
    mp = molsys.properties.monomers
    bulk.lambda_[:] = bulk.mu_ex + bulk.Psi[0] * mp["valences"] + mp["delta_muH"]


def bulk_chemical_potential(molsys, bulk):
    bulk.mu_species[:] = 0.0
    bulk.mu_ex[:] = 0.0
    for m in bulk.mu_ex_seg:
        m[...] = 0.0
    bulk.lng[:] = 0.0
    for model in bulk.fe_model:
        model.chemical_potential(molsys, bulk)
    get_onebody_potential_bulk(molsys, bulk)
    for u, cfg in enumerate(molsys.configurations):
        bulk_chemical_potential_species(u, molsys, bulk, cfg.species_model)


def _get_first_of_type(tp, tup):
    for x in tup:
        if isinstance(x, tp):
            return x
    raise KeyError(f"Missing item of type {tp.__name__}")


def objective_bulkstate(problem_data):
    molsys = _get_first_of_type(MolecularSystem, problem_data)
    bulk = _get_first_of_type(BulkState, problem_data)
    keep_mu = bulk.mu_ex.copy()
    keep_lng = bulk.lng.copy()
    eval_bulk_density(molsys, bulk)
    bulk_chemical_potential(molsys, bulk)
    t1 = bulk.mu_ex.copy()
    t2 = bulk.lng.copy()
    bulk.mu_ex[:] = keep_mu
    bulk.lng[:] = keep_lng
    return (t1, t2)


def solver_bulkstate(molsys, bulk):
    sol = (bulk.mu_ex, bulk.lng)
    numerics = {"mixing_max": 0.1, "tole": 1e-10, "damping": 0.1}
    return solver_function(AndersonMixing(), (molsys, bulk, sol), objective_bulkstate, sol, numerics)


def _species_in_reactions(reactions):
    out = set()
    for rxn in reactions:
        if all(c == 0 for c in rxn.coeffs):
            continue
        out.update(rxn.species)
    return out


def balance_charge(molsys, bulk, Q_solver, strategy="equal"):
    rho = bulk.rho
    sp = molsys.properties.species
    adj = sp.adjustable
    if Q_solver == 0:
        sign_Q = -1
        for i in range(len(adj)):
            adj[i] = False
        for i in range(len(rho.species)):
            if sp.compensator[i] and np.sign(sp.species_charge[i]) == -sign_Q:
                adj[i] = True
        return
    sign_Q = np.sign(Q_solver)
    for i in range(len(adj)):
        adj[i] = False
    for i in range(len(rho.species)):
        if sp.compensator[i] and np.sign(sp.species_charge[i]) == -sign_Q:
            adj[i] = True
    if not any(adj):
        raise RuntimeError(f"No compensating species available to absorb net charge {Q_solver}")
    total_w = 0.0
    for i in range(len(rho.species)):
        if adj[i]:
            total_w += abs(sp.species_charge[i]) if strategy == "valence_weighted" else 1.0
    for i in range(len(rho.species)):
        if adj[i]:
            w = abs(sp.species_charge[i]) if strategy == "valence_weighted" else 1.0
            d = -Q_solver * (w / total_w) / sp.species_charge[i]
            rho.species[i] = sp.input_densities[i] + max(d, 0.0)
        elif sp.compensator[i]:
            rho.species[i] = sp.input_densities[i]


def update_bulk_structures(molsys, bulk, solution):
    sp = molsys.properties.species
    log_rxn, log_pH, Q = solution
    balance_charge(molsys, bulk, Q[0])
    in_rxn = _species_in_reactions(molsys.properties.reactions)
    i_r = i_p = 0
    for i, s in enumerate(sp.species):
        if not math.isnan(sp.input_pSpecies[i]):
            bulk.rho.species[i] = math.exp(log_pH[i_p])
            i_p += 1
        elif s in in_rxn:
            bulk.rho.species[i] = math.exp(log_rxn[i_r])
            i_r += 1


def eval_residuals(molsys, bulk):
    props = molsys.properties
    sp = props.species
    res = []
    unit = concentration_to_density(1.0, molsys.constants)
    for i in range(len(sp.species)):
        if not math.isnan(sp.input_pSpecies[i]):
            res.append(bulk.mu_species[i] + sp.input_pSpecies[i] * math.log(10.0) - math.log(unit))
    for rxn in props.reactions:
        if all(c == 0 for c in rxn.coeffs):
            continue
        s = 0.0
        for name, nu in zip(rxn.species, rxn.coeffs):
            s += nu * bulk.mu_species[sp.species.index(name)]
        res.append(s - rxn.pK[0])
    res.append(-float(np.sum(bulk.rho.beads * props.monomers["valences"])))
    return (np.array(res),)


def residual_iLST(problem_data):
    molsys = _get_first_of_type(MolecularSystem, problem_data)
    bulk = _get_first_of_type(BulkState, problem_data)
    soln = _get_first_of_type(tuple, problem_data)
    update_bulk_structures(molsys, bulk, soln)
    solver_bulkstate(molsys, bulk)
    return eval_residuals(molsys, bulk)


def assign_solution_variables(bulk_system):
    molsys, bulk = bulk_system.molsys, bulk_system.bulk
    sp = molsys.properties.species
    in_rxn = _species_in_reactions(molsys.properties.reactions)
    log_rxn, log_pH = [], []
    for i, s in enumerate(sp.species):
        r = bulk.rho.species[i]
        if not math.isnan(sp.input_pSpecies[i]):
            log_pH.append(math.log(r))
        elif s in in_rxn:
            log_rxn.append(math.log(r))
    return (np.array(log_rxn, dtype=float), np.array(log_pH, dtype=float), np.zeros(1))


def solver_iLST(bulk_system):
    sol = assign_solution_variables(bulk_system)
    problem = (bulk_system.molsys, bulk_system.bulk, sol)
    numerics = {"mixing_max": 0.1, "tole": 1e-10, "damping": 0.1}
    numerics.update(bulk_system.numerics)  # Julia merge(): user values win
    return solver_function(AndersonResidual(), problem, residual_iLST, sol, numerics)


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------

def excess_free_energy(molsys, bulk):
    f = 0.0
    for m in bulk.fe_model:
        if not m.ideal:
            f += float(m.free_energy(molsys, bulk))
    return f


def eval_bulk_pressure(molsys, bulk):
    rho = bulk.rho
    f_ex = excess_free_energy(molsys, bulk)
    pair = 0.0
    for u, seg in enumerate(rho.segments):
        pair += float(np.sum(seg * bulk.mu_ex_seg[u]))
    bond = float(np.sum((rho.bonds[:, 0] + rho.bonds[:, 1]) * bulk.lng / 2.0))
    bulk.Pressure[0] = float(np.sum(rho.species)) - f_ex + float(np.sum(rho.beads * bulk.mu_ex)) + pair - bond
    return bulk.Pressure[0]


def summarize_bulk_thermo(molsys, bulk):
    return {"chemical_potential": bulk.mu_species.copy(),
            "excess_free_energy": excess_free_energy(molsys, bulk),
            "pressure": eval_bulk_pressure(molsys, bulk)}


def eval_bulkstate(bulk_system):
    result = solver_iLST(bulk_system)
    eval_bulk_pressure(bulk_system.molsys, bulk_system.bulk)
    bulk_system.solver_result = result
    return result


def iLST(source):
    """Build and solve the bulk system from a YAML path, a dict or an :class:`IsingLST`."""
    if isinstance(source, str):
        source = load_yaml(source)
    if isinstance(source, dict):
        source = setup_iLST(source)
    eval_bulkstate(source)
    return source
