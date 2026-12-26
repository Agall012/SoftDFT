"""Cartesian grid geometry and external-field metadata (port of geometry/)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..yaml_io import load_yaml


class AbstractExternalField:
    pass


@dataclass
class ExtHardWalls(AbstractExternalField):
    positions: list


@dataclass
class ExtChargedWalls(AbstractExternalField):
    positions: list
    charges: list


@dataclass
class ExtPointChargeWalls(AbstractExternalField):
    positions: list
    charges: list


@dataclass
class ExtSquareWellWalls(AbstractExternalField):
    names: list
    positions: list
    energys: list   # energys[dim][monomer_entry] = [eps_left, eps_right]
    lambdas: list


@dataclass
class ExtInputExt(AbstractExternalField):
    description: dict = field(default_factory=dict)


@dataclass
class CartesianFeatures:
    dimensions: list
    periodic: list
    mirrored: list
    offset: list
    total_charge: list


@dataclass
class CartesianGrid:
    """Regular Cartesian grid.  ``NP[d] = ceil(dimensions[d] / bin_width[d]) + 1``.

    ``periodic``, ``mirrored``, ``offset`` and ``total_charge`` mirror the Julia
    fields.  As in Julia, every direction starts ``mirrored = True`` and the
    offset is always 0 (it is computed before any wall turns periodicity off).
    """

    dimensions: tuple
    bin_width: tuple
    NP: tuple
    periodic: list
    mirrored: list
    offset: list
    total_charge: list
    external_field: list
    features: CartesianFeatures

    @property
    def ndim(self):
        return len(self.NP)


def _charge_list(charge, what):
    # Julia accepts Vector{Float64} (promoted to [charge]) or a vector of vectors.
    if isinstance(charge, (list, tuple)) and charge and all(isinstance(c, float) for c in charge):
        return [list(charge)]
    if isinstance(charge, (list, tuple)) and all(isinstance(c, (list, tuple)) for c in charge):
        return [[float(x) for x in c] for c in charge]
    raise ValueError(f"Charge must be a vector of vectors, e.g., [[qL1, qR1], [qL2, qR2], ...] ({what}).")


def _hard_walls(features, description):
    if "dims" not in description:
        raise ValueError("Missing 'dims' key in external_field[:hard_walls]. Please specify affected directions.")
    dims = description["dims"]
    nd = len(features.periodic)
    positions = [[] for _ in range(nd)]
    for dim in dims:
        if not 1 <= dim <= nd:
            raise AssertionError(f"Invalid dimension index: {dim} (expected between 1 and {nd})")
        features.periodic[dim - 1] = False
        positions[dim - 1] = [0.0, features.dimensions[dim - 1]]
    description["position"] = positions
    return ExtHardWalls(positions)


def _charged_walls(features, description, cls):
    dims = description.get("dims")
    if dims is None:
        raise ValueError("Please specify the dimensions using 'dims: [i, j, ...]'.")
    D = len(features.dimensions)
    if not all(1 <= d <= D for d in dims):
        raise AssertionError(f"Invalid dimension index in dims: {dims}")
    charge = description.get("charge")
    if charge is None:
        raise ValueError("Please specify wall charges under 'charge'.")
    charge = _charge_list(charge, cls.__name__)
    if len(charge) != len(dims):
        raise ValueError(f"Mismatch: number of charge entries does not match dims.\nDims = {dims}, Charge = {charge}")
    positions = [[] for _ in range(D)]
    charges = [[] for _ in range(D)]
    for i, dim in enumerate(dims):
        d = dim - 1
        features.periodic[d] = False
        qL, qR = charge[i]
        positions[d] = [0.0, features.dimensions[d]]
        charges[d] = [qL, qR]
        features.total_charge[d] += qL + qR
        if qL != qR:
            features.mirrored[d] = True
    description["position"] = positions
    description["charges"] = charges
    description["charge"] = charge
    return cls(positions, charges)


def _sw_walls(features, spec):
    dims = spec.get("dims")
    if dims is None:
        raise ValueError("Missing required key: 'dims' under 'sw_walls'. Please specify as 'dims: [i, j, ...]'.")
    nd = len(features.dimensions)
    positions = [[] for _ in range(nd)]
    for dim in dims:
        if dim < 1 or dim > nd:
            raise ValueError(f"Invalid dimension {dim} in 'sw_walls.dims'. Must be between 1 and {nd}.")
        features.periodic[dim - 1] = False
        positions[dim - 1] = [0.0, features.dimensions[dim - 1]]
    spec["position"] = positions
    if "monomers" not in spec:
        raise ValueError("Missing required section: 'monomers' under 'sw_walls'.")
    names, menergy, mlambda = [], {}, {}
    for monomer, data in spec["monomers"].items():
        names.append(monomer)
        e = data.get("energy")
        l = data.get("lambda")
        if e is None or l is None:
            raise ValueError("Each monomer entry under 'sw_walls.monomers' must define both 'energy' and 'lambda'.")
        if len(e) == 1:
            e = [e[0]] * nd
            l = [l[0]] * nd
        elif len(e) != nd:
            raise ValueError(f"Energy/lambda for monomer {monomer} must either be length 1 or length {nd}.")
        menergy[monomer] = [[float(x) for x in v] for v in e]
        mlambda[monomer] = [[float(x) for x in v] for v in l]
    energys = [[menergy[n][d] for n in names] for d in range(nd)]
    lambdas = [[mlambda[n][d] for n in names] for d in range(nd)]
    return ExtSquareWellWalls(names, positions, energys, lambdas)


def _input_external(features, description):
    dims = description.get("dims")
    if dims is None:
        raise ValueError("Error: please specify the dimensions using 'dims: [i, j, ...]'.")
    nd = len(features.dimensions)
    description["position"] = [[] for _ in range(nd)]
    for dim in dims:
        if not 1 <= dim <= nd:
            raise AssertionError(f"Invalid dimension index: {dim}")
    return ExtInputExt(description)


_HANDLERS = {
    "hard_walls": _hard_walls,
    "charged_walls": lambda f, d: _charged_walls(f, d, ExtChargedWalls),
    "pointcharge_walls": lambda f, d: _charged_walls(f, d, ExtPointChargeWalls),
    "sw_walls": _sw_walls,
    "input_external": _input_external,
}


def create_cartesian(dataset):
    geom = dataset["geometry"]
    if "dimensions" not in geom or "bin_width" not in geom:
        raise ValueError("Error: Please specify both `dimensions` and `bin_width` under `geometry`.")
    bins = [float(x) for x in geom["bin_width"]]
    dims = [float(x) for x in geom["dimensions"]]
    if len(bins) != len(dims):
        raise ValueError("Error: Mismatch in number of `dimensions` and `bin_width` entries.")
    D = len(bins)
    if D not in (1, 2, 3):
        raise ValueError("Error: Only 1D, 2D, or 3D Cartesian grids are supported.")

    periodic = [True] * D
    mirrored = [True] * D
    offset = [0] * D
    total_charge = [0.0] * D
    offset_value = 1.0
    for i in range(D):
        if not periodic[i]:  # never true here, exactly as in Julia
            offset[i] = round(offset_value / bins[i])
    features = CartesianFeatures(list(dims), periodic, mirrored, offset, total_charge)

    ext = geom.get("external_field") or {}
    external_field = []
    for name, desc in ext.items():
        handler = _HANDLERS.get(str(name))
        if handler is None:
            raise ValueError(f"No feature handler defined for external field: {name}")
        external_field.append(handler(features, desc))

    NP = tuple(int(math.ceil(dims[i] / bins[i])) + 1 for i in range(D))
    return CartesianGrid(tuple(dims), tuple(bins), NP, features.periodic, features.mirrored,
                         features.offset, features.total_charge, external_field, features)


def setup_geometry(dataset):
    geom = dataset.get("geometry")
    if geom is None:
        raise ValueError("Missing required section: 'geometry'.")
    cs = geom.get("coordinate_system")
    if cs is None:
        raise ValueError("Missing required key: 'coordinate_system' under 'geometry'.")
    if cs == "Cartesian":
        return create_cartesian(dataset)
    if cs in ("Spherical", "Cylindrical"):
        raise NotImplementedError(f"{cs} coordinate system not yet supported.")
    raise ValueError(f"Unknown coordinate system: {cs}. Supported: :Cartesian.")


def geometry_system(source):
    """Build a :class:`CartesianGrid` from a YAML path or a parsed dict."""
    if isinstance(source, str):
        return setup_geometry(load_yaml(source))
    return setup_geometry(source)


def compute_full_domain(NP, mirrored, offset):
    """Size of the FFT (calculation) domain: offsets on each side, doubled when mirrored."""
    return tuple((NP[i] + 2 * offset[i]) * (2 if mirrored[i] else 1) for i in range(len(NP)))
