"""Build a :class:`MolecularSystem` from an input dataset (port of molecular_system/setup)."""

from __future__ import annotations

import math
import re
import warnings

import numpy as np

from ..yaml_io import load_yaml
from .structures import (ConfigurationStruct, ConstantsStruct, MolecularSystem,
                         PropertiesStruct, ReactionStruct, SpeciesProperties)
from .topology import parse_topology
from .species_models import bonding_constraint, determine_species_model

LOG10 = math.log(10.0)


# ---------------------------------------------------------------------------
# Conversions (core/conversions/conversions.jl)
# ---------------------------------------------------------------------------

def density_to_concentration(rho, constants: ConstantsStruct):
    """Number density in 1/l_sc^3 -> mol/L."""
    vol_liters = constants.l_sc ** 3 * 1000.0
    return rho / vol_liters / constants.NA


def concentration_to_density(conc, constants: ConstantsStruct):
    """mol/L -> number density in 1/l_sc^3."""
    vol_liters = constants.l_sc ** 3 * 1000.0
    return conc * constants.NA * vol_liters


def kBT_to_J(T, constants):
    return constants.k_B * T


def J_to_kBT(E, T, constants):
    return E / (constants.k_B * T)


def mM_to_molL(c):
    return c * 1e-3


def molL_to_mM(c):
    return c * 1e3


def kcalmol_to_J(E):
    return E * 4184.0 / 6.02214076e23


def J_to_kcalmol(E):
    return E * 6.02214076e23 / 4184.0


def nm_to_lsc(length_nm, constants):
    return (length_nm * 1e-9) / constants.l_sc


def lsc_to_nm(length_lsc, constants):
    return length_lsc * constants.l_sc * 1e9


# ---------------------------------------------------------------------------
# System constants (core/system_constants.jl)
# ---------------------------------------------------------------------------

def process_constants(dataset):
    if not isinstance(dataset, dict):
        raise TypeError(f"process_constants expects a dict, but got {type(dataset).__name__}")
    ru = dataset.get("reduced_units")
    if isinstance(ru, dict) and "l_sc" in ru:
        return ConstantsStruct(l_sc=float(ru["l_sc"]) * 1e-9)
    return ConstantsStruct(l_sc=0.5e-9)


def _is_float(v):
    # Julia checks `isa Float64`; YAML integers are Int64 there and are rejected.
    return isinstance(v, float)


def get_temperature(dataset):
    # NB: Julia reads these from a "constraints" section, not "system".
    temperature = 298.15
    if "constraints" in dataset:
        c = dataset["constraints"]
        if "temperature" in c:
            v = c["temperature"]
            if not _is_float(v):
                raise ValueError("Temperature must be a Float64 value.")
            temperature = v
        else:
            print("No temperature specified. Defaulting to 298.15 K")
    return temperature


def get_dielectric_constant(dataset):
    eps = 78.4
    if "constraints" in dataset:
        c = dataset["constraints"]
        if "dielectric_constant" in c:
            v = c["dielectric_constant"]
            if not _is_float(v):
                raise ValueError("Dielectric constant must be a Float64 value.")
            eps = v
        else:
            print("No dielectric value specified. Defaulting to 78.4.")
    return eps


def compute_bjerrum_length(constants, eps_r, T):
    return constants.e0 ** 2 / (4 * math.pi * constants.epsilon0 * eps_r * constants.k_B * T) / constants.l_sc


def process_system(dataset, constants):
    T = get_temperature(dataset)
    eps = get_dielectric_constant(dataset)
    BJ = compute_bjerrum_length(constants, eps, T)
    return {"temperature": T, "dielectric_constant": eps, "bjerrum_length": BJ}


def system_constants(dataset):
    constants = process_constants(dataset)
    return constants, process_system(dataset, constants)


def parse_free_energy(models_list_raw):
    names = [models_list_raw] if isinstance(models_list_raw, str) else list(models_list_raw)
    return [str(n) for n in names]


# ---------------------------------------------------------------------------
# Chemistry (species/parse_chemistry.jl and species/chemistry/*.jl)
# ---------------------------------------------------------------------------

class SpeciesEntry:
    def __init__(self, name, density, concentration, pSpecies, adjustable, role):
        self.name = name
        self.density = density
        self.concentration = concentration
        self.pSpecies = pSpecies
        self.adjustable = adjustable
        self.role = role


def parse_reactions(dataset):
    raw = dataset.get("reactions")
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(f"Expected 'reactions' to be a list of reaction entries, but got: {type(raw).__name__}")
    out = []
    for rxn in raw:
        species = list(rxn["species"])
        coeffs_raw = rxn["coeffs"]
        pK = rxn["pK"]
        if len(species) != len(coeffs_raw):
            raise ValueError(f"Mismatch between number of species and coefficients in reaction: {rxn}")
        coeffs = []
        for c in coeffs_raw:
            c_int = int(round(c))
            if abs(c - c_int) > 1e-8:
                raise ValueError(f"Non-integer stoichiometric coefficient {c} in reaction: {rxn}. Only +-1 are supported.")
            if c_int not in (1, -1):
                raise ValueError(f"Unsupported coefficient {c_int} in reaction: {rxn}. Only +-1 are allowed.")
            coeffs.append(c_int)
        out.append(ReactionStruct(species, coeffs, [float(pK)]))
    return out


def parse_species(dataset):
    if "species" not in dataset:
        raise ValueError("Input file is missing the required 'species' section.")
    entries = []
    for entry in dataset["species"]:
        has_seq = "sequence" in entry
        has_den = "density" in entry
        has_conc = "concentration" in entry
        has_ps = "pSpecies" in entry
        adjustable = entry.get("adjustable", False)
        role = str(entry.get("role", "monomer"))
        if not has_seq:
            raise ValueError("Each species must define a 'sequence' field.")
        name = entry["sequence"]
        if (has_den or has_conc) and has_ps:
            raise ValueError(f"Species '{name}' is overspecified: both 'density/concentration' and 'pSpecies' are defined. Only one may be specified.")
        if has_den and has_conc:
            raise ValueError(f"Species '{name}' is overspecified: both 'density' and 'concentration' Only one may be specified.")
        if has_ps and adjustable:
            raise ValueError(f"Species '{name}' has 'pSpecies' and is also marked as 'adjustable'. This is not allowed.")
        entries.append(SpeciesEntry(name, entry.get("density", 0.0),
                                    entry.get("concentration", 0.0),
                                    entry.get("pSpecies", math.nan), adjustable, role))
    return entries


def build_used_monomers(species_data, reaction_entries):
    names = set()
    for entry in species_data:
        for c in entry["sequence"]:
            if c.isalpha():
                names.add(c)
    for rxn in reaction_entries:
        for s in rxn.species:
            names.add(s)
    return {name: i for i, name in enumerate(sorted(names))}


def _split_rxn(rxn):
    reactants = [s for s, c in zip(rxn.species, rxn.coeffs) if c == -1]
    products = [s for s, c in zip(rxn.species, rxn.coeffs) if c == +1]
    return reactants, products


def detect_neutralization_participants(reactions):
    out = set()
    for rxn in reactions:
        reactants, products = _split_rxn(rxn)
        if not reactants or not products:
            for s in (products if not reactants else reactants):
                out.add(s)
    return out


def assign_neutralizer_roles(species_entries, reactions):
    names = detect_neutralization_participants(reactions)
    for e in species_entries:
        if e.name in names:
            e.role = "neutralizer"


def find_polymer_monomers(species_entries):
    out = set()
    for e in species_entries:
        if len(e.name) > 1:
            for c in e.name:
                if c.isalpha():
                    out.add(c)
    return out


def find_all_monomers(species_entries):
    out = set()
    for e in species_entries:
        for c in e.name:
            if c.isalpha():
                out.add(c)
    return out


def is_supported_reaction_form(reactants, products):
    r, p = len(reactants), len(products)
    return (r == 1 and p in (1, 2)) or (r == 2 and p == 1)


def find_component_membership(neighbors, start):
    # Not defined in the Julia sources (resolve_pending_edges! calls it); a
    # connected-component search is the evident intent.
    seen = set()
    stack = [start]
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        stack.extend(neighbors.get(n, ()))
    return seen


def resolve_pending_edges(pending, neighbors, species_roles):
    for reactants, products, rxn in pending:
        union = list(dict.fromkeys(reactants + products))
        candidates = [s for s in union if species_roles[s] == "monomer"]
        if len(candidates) != 2:
            continue
        a, b = candidates
        fam_a = find_component_membership(neighbors, a)
        fam_b = find_component_membership(neighbors, b)
        neighbors.setdefault(a, set())
        neighbors.setdefault(b, set())
        if a in fam_b or b in fam_a:
            continue
        neighbors[a].add(b)
        neighbors[b].add(a)


def finalize_state_families(neighbors, all_monomers):
    visited = set()
    families = {}

    def dfs(root):
        stack = [root]
        group = []
        while stack:
            node = stack.pop()
            if node not in visited:
                visited.add(node)
                group.append(node)
                stack.extend(neighbors.get(node, set()))
        return sorted(group)

    for mon in sorted(all_monomers):
        if mon not in visited:
            group = dfs(mon)
            for m in group:
                families[m] = group
    return families


def build_state_families(species_entries, reactions):
    assign_neutralizer_roles(species_entries, reactions)
    species_roles = {e.name: e.role for e in species_entries}
    neighbors: dict = {}
    pending = []
    polymer_monomers = find_polymer_monomers(species_entries)

    for rxn in reactions:
        reactants, products = _split_rxn(rxn)
        if not reactants or not products:
            for s in (products if not reactants else reactants):
                if s in polymer_monomers:
                    raise ValueError(f"Monomer '{s}' appears in a neutralization reaction, but it is part of a polymer sequence. This is not allowed.")
            continue
        if not is_supported_reaction_form(reactants, products):
            raise ValueError(f"Unsupported reaction form: {rxn.species} with coeffs {rxn.coeffs}")
        if len(reactants) == 2 and len(products) == 1:
            roles = (species_roles.get(reactants[0], "monomer"), species_roles.get(reactants[1], "monomer"))
            if all(r == "monomer" for r in roles):
                raise ValueError(f"Reaction {rxn.species} has two reactants and one product, but both reactants are marked or assumed as :monomer. Please declare one (e.g. '{reactants[1]}') as a :partner or :neutralizer.")
        if len(reactants) == 1 and len(products) == 2:
            roles = (species_roles.get(products[0], "monomer"), species_roles.get(products[1], "monomer"))
            if all(r == "monomer" for r in roles):
                raise ValueError(f"Reaction {rxn.species} has one reactant and two products, but both products are marked or assumed as :monomer. Please declare one (e.g. '{products[1]}') as a :partner or :neutralizer.")

        lhs = [s for s in reactants if species_roles.get(s, "monomer") not in ("partner", "neutralizer")]
        rhs = [s for s in products if species_roles.get(s, "monomer") not in ("partner", "neutralizer")]
        total = len(lhs) + len(rhs)
        if total > 2:
            raise ValueError(f"Reaction {rxn.species} connects more than two candidate monomers - ambiguous state family inference.")
        elif total == 2:
            # Julia takes lhs[1] and rhs[1]; with two candidates on one side this
            # raises a BoundsError there, and IndexError here.
            a = lhs[0]
            b = rhs[0]
            neighbors.setdefault(a, set()).add(b)
            neighbors.setdefault(b, set()).add(a)
        elif total == 1:
            pending.append((reactants, products, rxn))

    resolve_pending_edges(pending, neighbors, species_roles)
    return finalize_state_families(neighbors, find_all_monomers(species_entries))


def parse_chemistry(dataset, constants):
    reaction_entries = parse_reactions(dataset)
    species_data = dataset["species"]
    species_entries = parse_species(dataset)
    used_monomers = build_used_monomers(species_data, reaction_entries)
    state_families = build_state_families(species_entries, reaction_entries)

    species_names = [s["sequence"] for s in species_data]
    input_densities = []
    for s in species_data:
        if "concentration" in s:
            input_densities.append(concentration_to_density(float(s["concentration"]), constants))
        else:
            input_densities.append(float(s.get("density", 0.0)))
    input_pSpecies = [float(s.get("pSpecies", math.nan)) for s in species_data]
    adjustable = [bool(s.get("adjustable", False)) for s in species_data]
    # Julia: compensator flags are read from "adjustable" too.
    compensator = [bool(s.get("adjustable", False)) for s in species_data]
    role = [s.get("role", "context") for s in species_data]

    species_dict = {
        "species": species_names,
        "input_densities": np.array(input_densities, dtype=float),
        "input_pSpecies": np.array(input_pSpecies, dtype=float),
        "adjustable": adjustable,
        "compensator": compensator,
        "species_charge": np.zeros(len(species_data)),
        "monomers": sorted(used_monomers.keys()),
        "state_families": state_families,
        "role": role,
    }
    return species_dict, reaction_entries, used_monomers, state_families


# ---------------------------------------------------------------------------
# Configurations (configurations/process_configs.jl, process_bonds.jl)
# ---------------------------------------------------------------------------

def process_configurations(dataset, used_monomers, state_families):
    configurations = []
    for species in dataset["species"]:
        topology = parse_topology(species["sequence"])
        n_beads = len(topology.monomers)
        model = determine_species_model(species, n_beads)
        sequence = [0] * n_beads
        states = [1] * n_beads
        family = [None] * n_beads
        for i in range(n_beads):
            name = topology.monomers[i]
            idx = used_monomers.get(name)
            if idx is None:
                raise ValueError(f"Monomer {name} not found in used_monomers.")
            sequence[i] = idx
            if name in state_families:
                fam = [used_monomers[n] for n in state_families[name]]
                states[i] = len(fam)
                family[i] = fam
            else:
                states[i] = 1
                family[i] = [idx]
        configurations.append(ConfigurationStruct(model, sequence, states, topology, family))
    return configurations


def process_bonds(configurations):
    bond_set = set()
    for config in configurations:
        parents = config.topology.parents
        for level in config.topology.levels:
            for child in level:
                for j in config.state_family[child]:
                    for parent in parents[child]:
                        for j1 in config.state_family[parent]:
                            bond_set.add((min(j, j1), max(j, j1)))
    return sorted(bond_set)


# ---------------------------------------------------------------------------
# Properties (species/parse_properties.jl and properties/*.jl)
# ---------------------------------------------------------------------------

def process_monomers(used_monomers, dataset, properties):
    data = dataset["monomers"]
    mp = properties.monomers
    max_index = max(used_monomers.values()) + 1
    prev = -1
    for name, index in sorted(used_monomers.items(), key=lambda kv: kv[1]):
        if name not in data:
            raise ValueError(f'Species {name} listed in used_monomers not found in dataset["monomers"]')
        for prop_str, value in data[name].items():
            prop = prop_str + "s"
            if isinstance(value, dict):
                mp.setdefault(prop, {})
                for sub_str, subval in value.items():
                    sub = sub_str + "s"
                    if sub not in mp[prop]:
                        mp[prop][sub] = np.zeros(max_index)
                    mp[prop][sub][prev + 1:index + 1] = subval
            else:
                if prop not in mp:
                    mp[prop] = np.zeros(max_index)
                mp[prop][prev + 1:index + 1] = value
        prev = index


def assign_delta_muH(properties, used_monomers, state_families, constants):
    mp = properties.monomers
    sp = properties.species
    reactions = properties.reactions
    delta_muH = np.zeros(len(used_monomers))
    densities = sp.input_densities
    pSpecies = sp.input_pSpecies
    name_to_index = {n: i for i, n in enumerate(sp.species)}

    # Step 1: pSpecies of the partner in a neutralisation reaction
    for rxn in reactions:
        pK = rxn.pK[0]
        reactants, products = _split_rxn(rxn)
        if not reactants or not products:
            mon1, mon2 = (products if not reactants else reactants)
            total = -LOG10 * pK
            i1, i2 = name_to_index[mon1], name_to_index[mon2]
            ps1, ps2 = pSpecies[i1], pSpecies[i2]
            if not math.isnan(ps1):
                d1 = -LOG10 * ps1
                pSpecies[i2] = (total - d1) / -LOG10
            elif not math.isnan(ps2):
                d2 = -LOG10 * ps2
                pSpecies[i1] = (total - d2) / -LOG10

    # Step 2: graph of free-energy differences within state families
    graph: dict = {}
    for rxn in reactions:
        species, coeffs, pK = rxn.species, rxn.coeffs, rxn.pK[0]
        reactants, products = _split_rxn(rxn)
        if "valences" in mp:
            val = mp["valences"]
            dq = 0.0
            for s, c in zip(species, coeffs):
                if s in used_monomers:
                    dq += c * val[used_monomers[s]]
            if abs(dq) > 1e-6:
                raise ValueError(f"Reaction {species} violates charge neutrality: dq = {dq}")
        state_reactants = [s for s in reactants if s in state_families]
        state_products = [s for s in products if s in state_families]
        found = False
        mon1 = mon2 = ""
        fam1 = []
        for r in state_reactants:
            for p in state_products:
                mon1, mon2 = r, p
                fam1, fam2 = state_families[mon1], state_families[mon2]
                if fam1 == fam2:
                    found = True
                    break
            if found:
                break
        if not found:
            continue
        base = sorted(fam1)[0]
        is_forward = (mon1 == base)
        from_mon, to_mon = (mon1, mon2) if is_forward else (mon2, mon1)
        dmu = LOG10 * pK
        for s, coeff in zip(species, coeffs):
            if s == mon1 or s == mon2:
                continue
            idx = name_to_index.get(s)
            if idx is None:
                raise ValueError(f"Context species {s} is not defined in species list.")
            ps = pSpecies[idx]
            if not math.isnan(ps):
                dmu -= LOG10 * ps * coeff
            else:
                rho = densities[idx]
                if rho > 0:
                    c = density_to_concentration(rho, constants)
                    dmu += coeff * -math.log(c)
                else:
                    dmu = 0.0  # Julia: "Assuming pSpecies ~ pK"
        graph.setdefault(from_mon, []).append((to_mon, dmu))
        graph.setdefault(to_mon, []).append((from_mon, dmu))
        # equilibrium is now built into delta_muH
        for k in range(len(rxn.coeffs)):
            rxn.coeffs[k] = 0

    # Step 3: accumulate delta_muH from the base state of each family
    for _, family in state_families.items():
        base = sorted(family)[0]
        visited = set()
        work = {base: 0.0}

        def dfs(monomer, acc):
            visited.add(monomer)
            for neighbor, dmu in graph.get(monomer, []):
                if neighbor not in visited:
                    work[neighbor] = acc + dmu
                    dfs(neighbor, acc + dmu)

        dfs(base, 0.0)
        for mon, val in work.items():
            delta_muH[used_monomers[mon]] = val
        delta_muH[used_monomers[base]] = 0.0

    # Step 4: neutralisation reactions whose pSpecies is now known are bookkeeping
    for rxn in reactions:
        reactants, products = _split_rxn(rxn)
        if (not reactants or not products) and all(c != 0 for c in rxn.coeffs):
            mon1, mon2 = (products if not reactants else reactants)
            i1, i2 = name_to_index[mon1], name_to_index[mon2]
            if not math.isnan(pSpecies[i1]) or not math.isnan(pSpecies[i2]):
                for k in range(len(rxn.coeffs)):
                    rxn.coeffs[k] = 0

    mp["delta_muH"] = delta_muH


def process_pairs(used_monomers, dataset, properties):
    pair_data = dataset.get("pairs") or {}
    pp = properties.pairs
    srt = sorted(used_monomers.items(), key=lambda kv: kv[1])
    for pair_type, pairs_dict in pair_data.items():
        entry = {"pairs": []}
        pp[pair_type] = entry
        # Julia's Iterators.product(a, a) varies the FIRST factor fastest.
        for (name2, index2) in srt:
            for (name1, index1) in srt:
                pair_name = f"{name1}, {name2}"
                if pair_name in pairs_dict:
                    inter = pairs_dict[pair_name]
                    j1, j2 = index1, index2
                    entry["pairs"].append((j1, j2) if j1 < j2 else (j2, j1))
                    for prop_str, value in inter.items():
                        key = prop_str + "s"
                        entry.setdefault(key, []).append(float(value))
        if "energys" in entry and "lambdas" not in entry:
            entry["lambdas"] = [1.5] * len(entry["energys"])
        involved = set()
        for a, b in entry["pairs"]:
            involved.add(a)
            involved.add(b)
        # Julia collects a Set (hash order); sorted order is used here.
        entry["species"] = sorted(involved)
    return pp


def assign_species_charge(configurations, properties):
    if "valences" not in properties.monomers:
        return
    val = properties.monomers["valences"]
    for i, config in enumerate(configurations):
        properties.species.species_charge[i] = sum(val[m] for m in config.sequence)


def parse_species_properties(dataset, used_monomers, state_families, constants,
                             configurations, properties):
    process_monomers(used_monomers, dataset, properties)
    assign_delta_muH(properties, used_monomers, state_families, constants)
    process_pairs(used_monomers, dataset, properties)
    assign_species_charge(configurations, properties)


# ---------------------------------------------------------------------------
# YAML checks and entry points
# ---------------------------------------------------------------------------

def check_duplicate_keys_in_section(yaml_text, section):
    in_section = False
    key_indent = None
    seen = set()
    dupes = []
    for line in yaml_text.split("\n"):
        if re.match(r"^\s*$", line) or line.strip().startswith("#"):
            continue
        if not in_section:
            if line.strip() == section + ":":
                in_section = True
            continue
        m = re.match(r"^(\s*)([^:\s]+):", line)
        if m is None:
            continue
        indent, key = m.group(1), m.group(2)
        if key_indent is None:
            key_indent = indent
        elif len(indent) < len(key_indent):
            break
        elif len(indent) > len(key_indent):
            continue
        if key in seen:
            dupes.append(key)
        else:
            seen.add(key)
    return dupes


def check_yaml(input_file):
    with open(input_file, "r", encoding="utf-8") as fh:
        text = fh.read()
    dupes = check_duplicate_keys_in_section(text, "monomers")
    if dupes:
        raise ValueError("Duplicate monomer keys in 'monomers' section: " + ", ".join(dupes))


def setup_molsys(dataset):
    constants, system_props = system_constants(dataset)
    fe_model = parse_free_energy(dataset["model"])
    species_dict, reactions, used_monomers, state_families = parse_chemistry(dataset, constants)
    configurations = process_configurations(dataset, used_monomers, state_families)
    bond_types = process_bonds(configurations)
    properties = PropertiesStruct({}, {}, SpeciesProperties(**species_dict), dict(system_props),
                                  reactions, bond_types, fe_model)
    parse_species_properties(dataset, used_monomers, state_families, constants,
                             configurations, properties)
    bonding_constraint(configurations, properties)
    return MolecularSystem(configurations, properties, constants)


def molecular_system(source):
    """Build a :class:`MolecularSystem` from a YAML path or a parsed dict."""
    if isinstance(source, str):
        check_yaml(source)
        return setup_molsys(load_yaml(source))
    if isinstance(source, dict):
        return setup_molsys(source)
    raise TypeError("molecular_system expects a file path or a dict")
