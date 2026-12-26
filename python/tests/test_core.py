"""Tests of the molecular system, kernels, bulk (iLST) and grid (iDFT) ports.

Comparisons with Julia use the archived Julia run in tests/data/julia_salt3d
(see its README).  Values marked "Python regression" were produced by this
port and only guard against unintended changes.
"""
import math
import os

import numpy as np
import pytest

import softdft as S
from softdft import kernels as K
from softdft.idft import build_iDFT, objective_dft
from softdft.idft.analysis import (excess_adsorption, grand_potential, read_dft_fields,
                                   write_dft_fields)
from softdft.molecular_system.topology import parse_topology

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
REPO = os.path.dirname(os.path.dirname(HERE))


# --------------------------------------------------------------------------
# Topology
# --------------------------------------------------------------------------

def test_linear_topology():
    t = parse_topology("AAAB")
    assert t.monomers == "AAAB"
    assert t.parents == [[], [0], [1], [2]]
    assert t.children[:3] == [[1], [2], [3]]
    assert t.paths[0][3] == [0, 1, 2, 3]


def test_branched_topology():
    t = parse_topology("AAA(BB)A")
    assert t.monomers == "AAABBA"
    assert t.children[2] == [3, 5]          # bead 2 carries the branch and the main chain
    assert t.parents[5] == [2]
    assert t.paths[4][5] == [4, 3, 2, 5]
    # JULIA: sequ_bonds records the last linear bead, so after a branch it is
    # (4, 5) rather than (2, 5).  Julia never reads TopologyStruct.sequ_bonds.
    assert t.sequ_bonds[-1] == (4, 5)


# --------------------------------------------------------------------------
# Kernels: analytic derivatives against finite differences
# --------------------------------------------------------------------------

def _fd(f, x, h=1e-7):
    return (f(x + h) - f(x - h)) / (2 * h)


def test_mfmt_bulk_derivatives():
    rho, sig = 0.4, 1.0
    n = lambda r: (r, r * sig / 2, r * math.pi * sig ** 2, r * math.pi * sig ** 3 / 6)
    n0, n1, n2, n3 = (np.array([v]) for v in n(rho))
    d = K.compute_mfmt_deriv(n0, n1, n2, n3)
    for row, idx in ((0, 0), (1, 1), (2, 2), (3, 3)):
        def f(x, idx=idx):
            args = [n0.copy(), n1.copy(), n2.copy(), n3.copy()]
            args[idx] = np.array([x])
            return K.free_energy_mfmt(*args)[0]
        base = [n0, n1, n2, n3][idx][0]
        assert d[row][0] == pytest.approx(_fd(f, base), rel=1e-6)


def test_mfmt_carnahan_starling_limit():
    # Bulk MFMT reduces to the Carnahan-Starling excess free energy per volume.
    rho = 0.5
    eta = math.pi * rho / 6
    n = [np.array([v]) for v in (rho, rho / 2, rho * math.pi, eta)]
    phi = K.free_energy_mfmt(*n)[0]
    cs = rho * (4 * eta - 3 * eta ** 2) / (1 - eta) ** 2
    assert phi == pytest.approx(cs, rel=1e-12)


def test_msa_derivative_matches_free_energy():
    lB = 1.4297414291151598
    sigma = np.array([1.0, 1.0])
    Z = np.array([1.0, -1.0])
    rho = np.array([0.01, 0.01])
    mu = K.compute_msa_deriv(rho, sigma, Z, lB)
    for i in range(2):
        def f(x, i=i):
            r = rho.copy()
            r[i] = x
            return float(np.sum(K.free_energy_msa(r, sigma, Z, lB)))
        assert float(mu[i]) == pytest.approx(_fd(f, rho[i], 1e-8), rel=1e-5)


# --------------------------------------------------------------------------
# Bulk (iLST)
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def bulk_test_input():
    return S.iLST(os.path.join(REPO, "SoftDFT", "test_input.yaml"))


def test_bulk_test_input(bulk_test_input):
    b = bulk_test_input
    assert b.solver_result.converged
    rho = np.asarray(b.bulk.rho.species)
    # Python regression values for SoftDFT/test_input.yaml
    ref = [3.011e-6, 7.965e-4, 7.528e-4, 8.306e-7, 8.306e-11]
    assert rho == pytest.approx(ref, rel=2e-3)
    assert float(np.ravel(b.bulk.Pressure)[0]) == pytest.approx(0.00150557, rel=1e-5)


def test_bulk_electroneutral(bulk_test_input):
    b = bulk_test_input
    # Bead densities times bead valences (a chain's charge depends on its states).
    q = np.dot(np.asarray(b.bulk.rho.beads),
               np.asarray(b.molsys.properties.monomers["valences"]))
    scale = np.dot(np.asarray(b.bulk.rho.beads),
                   np.abs(np.asarray(b.molsys.properties.monomers["valences"])))
    assert abs(q) / scale < 1e-5          # neutral to the bulk solver tolerance


# --------------------------------------------------------------------------
# Grid (iDFT)
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def salt_1d():
    return S.iDFT(os.path.join(DATA, "salt_chargedwalls_1d.yaml"), write_outputs=False)


def _read_two_column(path):
    vals = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            vals.append([float(x) for x in line.split()[1:]])
    return vals


def test_salt_1d_converges(salt_1d):
    assert salt_1d.solver_result.converged


def test_salt_against_julia_3d_run(salt_1d):
    """The Julia run is 3D ([2, 2, 10] with walls on dimension 3) and uniform in
    x and y, so per-area values should match the 1D Python run.  Julia's
    input file was edited after that run, and the Python 3D run of the current
    file gives the 1D numbers exactly, so the tolerance is 1.5%.  Observed:
    adsorption 0.45%, grand potential 0.93%, contact value 0.34%."""
    area = 2.1 * 2.1              # (NP - 1 + 1) * bin width = 21 * 0.1 in x and y
    jl_ads = [v[0] for v in _read_two_column(os.path.join(DATA, "julia_salt3d",
                                                          "excess_adsorption.txt"))]
    py_ads = excess_adsorption(salt_1d.bulk_system, salt_1d.geometry, salt_1d.fields)
    assert np.asarray(py_ads) * area == pytest.approx(jl_ads, rel=0.015)
    with open(os.path.join(DATA, "julia_salt3d", "grand_potential.txt")) as fh:
        jl_omega = float(fh.read().split()[-1])
    assert grand_potential(salt_1d) * area == pytest.approx(jl_omega, rel=0.015)


def test_bulk_consistency_mid_box(salt_1d):
    """Far from the walls the excess chemical potentials equal the bulk values."""
    mu = np.asarray(salt_1d.fields.excess.mu_ex_K)
    mid = mu.shape[-1] // 2
    bulk_mu = np.asarray(salt_1d.bulk_system.bulk.mu_ex)
    assert mu[..., mid] == pytest.approx(bulk_mu.reshape(mu[..., mid].shape), abs=1e-4)


def test_restart_roundtrip(salt_1d, tmp_path):
    ex = salt_1d.fields.excess
    f = tmp_path / "dft_fields.txt"
    write_dft_fields(ex.mu_ex_K, ex.lng_K, ex.Psi, ex.PsiC, filename=str(f))
    mu, lng, psi, psic = read_dft_fields(str(f), nd=1)
    assert np.asarray(mu) == pytest.approx(np.asarray(ex.mu_ex_K), rel=1e-12, abs=1e-15)
    assert np.asarray(psi) == pytest.approx(np.asarray(ex.Psi), rel=1e-12, abs=1e-15)


def test_objective_deterministic():
    d = build_iDFT(os.path.join(DATA, "salt_chargedwalls_1d.yaml"))
    p = (d.bulk_system, d.geometry, d.fields, d.functionals, d.coulomb)
    a = [np.array(x, copy=True) for x in objective_dft(p)]
    b = [np.array(x, copy=True) for x in objective_dft(p)]
    for x, y in zip(a, b):
        assert np.array_equal(x, y)
