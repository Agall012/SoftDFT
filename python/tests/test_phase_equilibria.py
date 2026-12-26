"""Tests for the Python port of SoftDFT/src/phase_equilibria.

Reference data: ``data/julia_binodal_9.csv`` is the Julia output file
binodal_9.csv from the uploaded SoftDFT archive.  ``data/phase_input_4species.yaml``
is SoftDFT/phase_input.yaml with species Y and Z and the reactions removed;
with that input the first row of binodal_9.csv satisfies the Python
coexistence equations to |R|_2 < 1e-8, and the Python continuation from that
row reproduces the next rows of the Julia file.

Run: cd python && python3 -m pytest tests/test_phase_equilibria.py -q
"""

import csv
import math
import os
import re

import numpy as np
import pytest

from softdft.yaml_io import load_yaml
from softdft import phase_equilibria as _toplevel_fn
from softdft.phase_equilibria import (
    FixedDensityBeta, MidpointDensity, MidpointRatio, MuEqual, MuFixedAlpha, MuFixedBeta,
    PressureEqual, binodal_header, continue_binodal, eval_phase_equilibria_residual,
    julia_float_str, n_residuals, n_unknowns, pack_phase_equilibria_unknowns, set_verbose,
    setup_phase_equilibria, solve_phase_equilibria, species_index)

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "data")
JULIA_CSV = os.path.join(DATA, "julia_binodal_9.csv")
SOFTDFT = os.path.join(HERE, "..", "..", "SoftDFT")   # the Julia package's input files

set_verbose(False)


def _read_csv(path):
    with open(path) as fh:
        rows = list(csv.reader(fh))
    return rows[0], rows[1:]


def _state_from_julia_row(peq, header, row):
    """Put the Julia CSV point into the phases (species densities, PsiG, rho_mid)."""
    r = dict(zip(header, row))
    ns = len(peq.alpha.bulk.rho.species)
    for i in range(ns):
        peq.alpha.bulk.rho.species[i] = float(r[f"alpha_species_{i + 1}"])
        peq.beta.bulk.rho.species[i] = float(r[f"beta_species_{i + 1}"])
    peq.work.shared["PsiG"][0] = float(r["PsiG"])
    i0 = species_index(peq.alpha.molsys, peq.problem.alpha_explicit_species[0])
    peq.work.shared["rho_mid"][0] = 0.5 * (peq.alpha.bulk.rho.species[i0] + peq.beta.bulk.rho.species[i0])
    pack_phase_equilibria_unknowns(peq)
    return r


@pytest.fixture(scope="module")
def converged_peq():
    """Phase equilibrium at the first point of the Julia binodal_9.csv, re-solved in Python."""
    peq = setup_phase_equilibria(load_yaml(os.path.join(DATA, "phase_input_4species.yaml")))
    header, rows = _read_csv(JULIA_CSV)
    _state_from_julia_row(peq, header, rows[0])
    solve_phase_equilibria(peq)
    return peq


# ----------------------------------------------------------------------------
# setup
# ----------------------------------------------------------------------------

def test_toplevel_name():
    assert callable(_toplevel_fn)


def test_julia_float_format():
    assert julia_float_str(1e-5) == "1.0e-5"
    assert julia_float_str(0.0001) == "0.0001"
    assert julia_float_str(0.011) == "0.011"
    assert julia_float_str(100000.0) == "100000.0"
    assert julia_float_str(1e6) == "1.0e6"
    assert julia_float_str(2.0654669095780476e-5) == "2.0654669095780476e-5"
    assert julia_float_str(-5.955252419580213e-11) == "-5.955252419580213e-11"


def test_setup_phase_input():
    peq = setup_phase_equilibria(load_yaml(os.path.join(SOFTDFT, "phase_input.yaml")))
    pr = peq.problem
    assert pr.coexistence_type == "two_phase"
    assert pr.alpha_explicit_species == ["B" * 25, "C" * 25, "c", "a", "Y", "Z"]
    assert pr.beta_explicit_species == ["B" * 25, "C" * 25, "a", "Y", "Z"]
    assert pr.shared_unknowns == ["PsiG", "rho_mid"]
    assert n_unknowns(pr) == n_residuals(pr) == 13
    kinds = [type(eq) for eq in pr.equations]
    # Y has pSpecies 5.5 and Z gets pSpecies 14 - 5.5 from the water reaction
    assert kinds.count(MuFixedAlpha) == 2 and kinds.count(MuFixedBeta) == 2
    assert kinds.count(MuEqual) == 4 and kinds.count(PressureEqual) == 1
    assert kinds.count(MidpointDensity) == 1 and kinds.count(MidpointRatio) == 1
    fixed = [eq for eq in pr.equations if isinstance(eq, FixedDensityBeta)]
    assert len(fixed) == 1 and fixed[0].species == "c" and fixed[0].value == [0.01]
    unit = 6.0221415e23 * (0.5e-9) ** 3 * 1000.0
    y = next(eq for eq in pr.equations if isinstance(eq, MuFixedAlpha) and eq.species == "Y")
    assert y.target == pytest.approx(-5.5 * math.log(10.0) + math.log(unit), rel=1e-14)
    # phase_bias alpha_rich: 0.1 / nseg in alpha, 1e-20 / nseg in beta
    assert peq.alpha.bulk.rho.species[0] == pytest.approx(0.1 / 25)
    assert peq.beta.bulk.rho.species[0] == pytest.approx(1e-20 / 25)
    assert peq.work.shared == {"PsiG": [0.0], "rho_mid": [0.001]}
    assert peq.numerics == {"max_iter": 1000.0, "tol": 1e-5}


def test_setup_new_phase():
    peq = setup_phase_equilibria(load_yaml(os.path.join(SOFTDFT, "new_phase.yaml")))
    pr = peq.problem
    assert pr.alpha_explicit_species == ["CCCCCBBBBBCCCCCBBBBB", "c", "a"]
    assert pr.beta_explicit_species == ["CCCCCBBBBBCCCCCBBBBB", "a"]
    assert n_unknowns(pr) == n_residuals(pr) == 7
    fixed = [eq for eq in pr.equations if isinstance(eq, FixedDensityBeta)]
    # Julia uses the `concentration` value unconverted as the fixed density
    assert fixed[0].value == [1e-10]
    assert peq.work.shared["rho_mid"] == [0.1]
    assert len(peq.work.x) == 7 and len(peq.work.residual) == 7


# ----------------------------------------------------------------------------
# converged point
# ----------------------------------------------------------------------------

def test_residual_zero_at_converged_point(converged_peq):
    peq = converged_peq
    assert peq.work.converged
    assert peq.work.residual_norm < 1e-8
    assert np.linalg.norm(peq.work.residual) < 1e-8
    # re-evaluating at the same x stays within the solver tolerance
    eval_phase_equilibria_residual(peq)
    assert np.linalg.norm(peq.work.residual) < 1e-8


def test_equal_mu_and_pressure_at_converged_point(converged_peq):
    a, b = converged_peq.alpha.bulk, converged_peq.beta.bulk
    for name in ["B" * 25, "C" * 25, "c", "a"]:
        i = species_index(converged_peq.alpha.molsys, name)
        assert abs(a.mu_species[i] - b.mu_species[i]) < 1e-8
    assert abs(a.Pressure[0] - b.Pressure[0]) < 1e-8 * max(1.0, abs(a.Pressure[0]))
    assert abs(a.net_charge[0]) < 1e-10 and abs(b.net_charge[0]) < 1e-10
    # a real two-phase point, not the trivial alpha == beta solution
    assert np.linalg.norm(a.rho.species - b.rho.species) > 1e-3


# ----------------------------------------------------------------------------
# short binodal trace, compared with the Julia file
# ----------------------------------------------------------------------------

NSTEPS = 2

_JULIA_EXP = re.compile(r"e-0|e\+")   # Python-style exponents Julia never prints


def test_short_binodal_trace_matches_julia(tmp_path):
    header_jl, rows_jl = _read_csv(JULIA_CSV)
    peq = setup_phase_equilibria(load_yaml(os.path.join(DATA, "phase_input_4species.yaml")))
    _state_from_julia_row(peq, header_jl, rows_jl[0])
    solve_phase_equilibria(peq)
    assert peq.work.converged
    peq.work.iter = int(rows_jl[0][3])   # niters of Julia's first solve, written as step 0

    out = tmp_path / "binodal.csv"
    history = continue_binodal(peq, ds=0.001, nsteps=NSTEPS, solve_fun=solve_phase_equilibria,
                               filename=str(out))
    assert len(history) == NSTEPS + 1
    assert all(h["converged"] for h in history)

    header_py, rows_py = _read_csv(out)
    assert header_py == header_jl
    assert ",".join(header_py) == binodal_header(4, 4)
    assert len(rows_py) == NSTEPS + 1
    text = out.read_text()
    assert not _JULIA_EXP.search(text)

    for k, (rp, rj) in enumerate(zip(rows_py, rows_jl)):
        assert len(rp) == len(rj)
        # step, control and ds print identically
        assert rp[:3] == rj[:3]
        # Newton iteration counts: same algorithm and starting point
        assert abs(int(rp[3]) - int(rj[3])) <= 1
        a = np.array([float(v) for v in rp[4:-1]])
        b = np.array([float(v) for v in rj[4:-1]])
        # densities, norms and pressures: both codes stop at |R|_2 < 1e-8 and
        # the bulk solver at 1e-10, which moves the densities by ~1e-9
        # relative here; 1e-6 leaves room for different BLAS/LAPACK rounding.
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=0.0)
        # PsiG is ~1e-10 to 1e-16 (zero by symmetry): absolute tolerance
        assert abs(float(rp[-1]) - float(rj[-1])) < 1e-8


def test_phase_equilibria_entry_point_reproduces_julia_first_point(tmp_path, monkeypatch):
    """Full path: setup from the phase_bias guess, first Newton solve, CSV.

    Julia needed 133 Newton iterations for this point; the Python port takes
    the same path.  ``phase_equilibria`` hard-codes nsteps = 100 as Julia does;
    the test sets the module constant to 0 so only step 0 is written (~30 s).
    """
    import importlib
    # (softdft.phase_equilibria as an attribute is the function, as with
    # softdft.molecular_system; import_module returns the subpackage)
    pe = importlib.import_module("softdft.phase_equilibria")

    monkeypatch.setattr(pe, "DEFAULT_NSTEPS", 0)
    monkeypatch.chdir(tmp_path)
    peq = pe.phase_equilibria(os.path.join(DATA, "phase_input_4species.yaml"))
    assert peq.work.converged
    out = tmp_path / "binodal_6.0.csv"   # Julia's hard-coded file name
    assert out.exists()
    header_py, rows_py = _read_csv(out)
    header_jl, rows_jl = _read_csv(JULIA_CSV)
    assert header_py == header_jl and len(rows_py) == 1
    rp, rj = rows_py[0], rows_jl[0]
    assert rp[:3] == rj[:3]
    assert abs(int(rp[3]) - int(rj[3])) <= 2
    np.testing.assert_allclose([float(v) for v in rp[4:-1]], [float(v) for v in rj[4:-1]],
                               rtol=1e-6, atol=0.0)
    assert abs(float(rp[-1]) - float(rj[-1])) < 1e-8


def test_julia_binodal_10_first_point_is_a_solution():
    """binodal_10.csv (6 species: B25, C25, c, a, Y, Z; 6 bead types) comes from
    phase_input.yaml with pSpecies(Y) = 9 and no acid reaction; its first row
    makes the Python residual vanish to the Newton tolerance."""
    peq = setup_phase_equilibria(load_yaml(os.path.join(DATA, "phase_input_pY9_noacid.yaml")))
    header, rows = _read_csv(os.path.join(DATA, "julia_binodal_10.csv"))
    r = _state_from_julia_row(peq, header, rows[0])
    eval_phase_equilibria_residual(peq)
    assert np.linalg.norm(peq.work.residual) < 1e-8
    nb = len(peq.alpha.bulk.rho.beads)
    np.testing.assert_allclose(peq.alpha.bulk.rho.beads,
                               [float(r[f"alpha_beads_{i + 1}"]) for i in range(nb)], rtol=1e-8)
    np.testing.assert_allclose([peq.alpha.bulk.Pressure[0], peq.beta.bulk.Pressure[0]],
                               [float(r["P_alpha"]), float(r["P_beta"])], rtol=1e-8)
