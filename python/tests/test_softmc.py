"""Tests of the SoftMC (SCMF) port, softdft.softmc.

The inputs in tests/data/scmf_*.yaml are shrunk copies of
SoftMC/scmf/examples/*.yaml (smaller grid, fewer chains and steps, and no
``coul`` model, which no bulk registry knows).  Every test runs in well
under a few seconds.
"""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

from softdft import compat
from softdft.idft import solver_dft
from softdft.idft.core import _species_number_and_charge
from softdft.softmc import (SCMF, ScTPT1mfmtFunctional, ScTPT1msaFunctional, ScTPTNmfmtFunctional,
                            ScTPTNmsaFunctional, build_scmf, configurational_mc,
                            eval_electroneutrality, get_scmf_fields, process_simulation,
                            read_configuration_file, rebuild_profiles, report_config_now,
                            sampling_interval)
from softdft.softmc import moves as mc_moves
from softdft.softmc.utilities import build_index, check_overlap_fast
from softdft.yaml_io import load_yaml

DATA = os.path.join(os.path.dirname(__file__), "data")


def data(name):
    return os.path.join(DATA, name)


@pytest.fixture(autouse=True)
def _reset_compat():
    saved = (compat.FIXED_COORDINATE_SLOT, compat.SOFTMC_FIELD_WITHOUT_PSI)
    yield
    compat.FIXED_COORDINATE_SLOT, compat.SOFTMC_FIELD_WITHOUT_PSI = saved


def bond_lengths(chains):
    d = np.diff(chains[:, :, 0:3], axis=1)
    return np.sqrt((d * d).sum(axis=-1))


def check_chains(s, u=0):
    """Connectivity, graft, bounds and state checks that every move must keep."""
    d = s.dft_system
    chains = s.configuration[u]
    cfg = d.bulk_system.molsys.configurations[u]
    sigma = d.bulk_system.molsys.properties.monomers["diameters"]
    # all diameters equal in the examples -> every bond is exactly sigma
    s0 = sigma[cfg.state_family[0][0]]
    assert np.allclose(bond_lengths(chains), s0, rtol=0, atol=1e-9)
    # grafted bead stays at its grid point
    fx = d.fields.fixed[u]
    L = fx.segments.index(True)
    z_graft = fx.coordinates[L][0] * d.geometry.bin_width[0]
    assert np.all(chains[:, L, 2] == z_graft)
    # z inside the grid, states valid
    NP = d.geometry.NP[0]
    k = np.floor(chains[:, :, 2] / d.geometry.bin_width[0])
    assert k.min() >= 0 and k.max() < NP
    nfam = np.array([len(f) for f in cfg.state_family])
    assert np.all(chains[:, :, 3] >= 0) and np.all(chains[:, :, 3] < nfam[None, :])
    assert np.all(chains[:, :, 3] == np.rint(chains[:, :, 3]))


# ---------------------------------------------------------------------------
# setup
# ---------------------------------------------------------------------------

def test_process_simulation_defaults_and_keys():
    n = process_simulation({})
    assert (n.n_equil, n.n_trial, n.num_copies, n.p_conform, n.p_sample) == (1000, 1000, 100, 0.1, 0.1)
    assert n.functionals == [] and n.misc == {}
    n = process_simulation(load_yaml(data("scmf_test.yaml")))
    assert n.functionals == ["TPT1mfmt", "TPT1msa"]
    assert (n.n_equil, n.n_trial, n.num_copies, n.p_conform, n.p_sample) == (6, 4, 20, 0.9, 1.0)
    assert process_simulation(load_yaml(data("scmf_input.yaml"))).functionals == []  # "functionals:" empty
    assert process_simulation({"simulation": {"functionals": "TPTNmsa", "misc": {"seed": 4}}}).functionals == ["TPTNmsa"]
    with pytest.raises(ValueError, match="InexactError"):
        process_simulation({"simulation": {"n_equil": 2.5}})
    assert sampling_interval(0.05) == 20 and sampling_interval(0.1) == 10
    with pytest.raises(ValueError, match="InexactError"):
        sampling_interval(0.3)


@pytest.mark.parametrize("name, types", [
    ("scmf_input.yaml", ()),
    ("scmf_test.yaml", (ScTPT1mfmtFunctional, ScTPT1msaFunctional)),
    ("scmf_newtest.yaml", (ScTPTNmfmtFunctional, ScTPTNmsaFunctional)),
    ("scmf_february11.yaml", (ScTPT1mfmtFunctional, ScTPT1msaFunctional)),
])
def test_setup_examples(name, types):
    s = build_scmf(data(name), seed=3)
    assert tuple(type(f) for f in s.functionals) == types
    d = s.dft_system
    cfgs = d.bulk_system.molsys.configurations
    assert s.configuration[0].shape == (20, len(cfgs[0].sequence), 4)
    assert all(len(c) == 0 for c in s.configuration[1:])
    assert s.lambda_K.shape == d.fields.excess.mu_ex_K.shape
    assert s.solver_temps[0].trialed_config.shape == (3,) + s.configuration[0].shape[1:]
    check_chains(s)
    # the random walk is self-avoiding and avoids the walls (Ext <= 50)
    for chain in s.configuration[0]:
        assert check_overlap_fast(0, chain, d.bulk_system.molsys)
        for b in range(chain.shape[0]):
            j = cfgs[0].state_family[b][0]
            assert float(d.fields.excess.Ext[(j,) + build_index(chain[b], d.geometry.bin_width)]) <= 50.0


def test_density_normalisation():
    s = build_scmf(data("scmf_test.yaml"), seed=5)
    d = s.dft_system
    fx = d.fields.fixed[0]
    rho = d.fields.rho_K.segments[0]
    binned = float(np.prod(d.geometry.bin_width))
    per_seg = rho.reshape(rho.shape[0], -1).sum(axis=1)
    norm = fx.density[0]
    for L, fixed in enumerate(fx.segments):
        expect = norm if fixed else norm / binned
        assert per_seg[L] == pytest.approx(expect, rel=1e-12)
    # every bead is counted in its current state
    st = s.configuration[0][:, :, 3].astype(int)
    for L in range(rho.shape[0]):
        frac = rho[L].reshape(rho.shape[1], -1).sum(axis=1) / per_seg[L]
        assert np.allclose(frac, np.bincount(st[:, L], minlength=rho.shape[1]) / st.shape[0])


def test_unfixed_chain_raises_like_julia():
    ds = load_yaml(data("scmf_test.yaml"))
    del ds["species"][0]["fixed"]
    ds["species"][0]["density"] = 1e-4
    with pytest.raises(NameError, match="offsets"):
        build_scmf(ds, seed=0)


def test_3d_has_no_periodic_wrap():
    # JULIA: the 3D walk is not wrapped across the periodic x/y faces, so
    # reading Ext outside the grid is a BoundsError in both codes.
    for slot in (True, False):
        compat.FIXED_COORDINATE_SLOT = slot
        with pytest.raises(IndexError, match="BoundsError"):
            build_scmf(data("scmf_input_3D.yaml"), seed=0)


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["scmf_input.yaml", "scmf_test.yaml", "scmf_newtest.yaml"])
def test_moves_keep_chains_connected(name):
    s = build_scmf(data(name), seed=11)
    solver_dft(s.dft_system)
    get_scmf_fields(s.dft_system, s.lambda_K, s.functionals)
    start = s.configuration[0].copy()
    accepted = sum(configurational_mc(s) for _ in range(5))
    assert accepted > 0
    assert not np.array_equal(start, s.configuration[0])
    check_chains(s)


def test_tptn_mfmt_overlap_quirk():
    # JULIA: check_overlap is true when there is no overlap, so TPTNmfmt gives
    # E_LR = 1e20 to the (non-overlapping) initial chains.
    s = build_scmf(data("scmf_newtest.yaml"), seed=2)
    solver_dft(s.dft_system)
    get_scmf_fields(s.dft_system, s.lambda_K, s.functionals)
    f = s.functionals[0]
    assert isinstance(f, ScTPTNmfmtFunctional)
    chain = s.configuration[0][0]
    assert f.calculate_E_LR(0, chain, s.dft_system) == 1e20
    folded = chain.copy()
    folded[2, 0:3] = folded[0, 0:3] + 0.01   # bead 3 on top of bead 1
    assert f.calculate_E_LR(0, folded, s.dft_system) < 1e3


def test_rebridging_is_not_used(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("rebridging is disabled in Julia")
    monkeypatch.setattr(mc_moves, "rebridging", boom)
    s = build_scmf(data("scmf_test.yaml"), seed=1)
    solver_dft(s.dft_system)
    get_scmf_fields(s.dft_system, s.lambda_K, s.functionals)
    configurational_mc(s)


def test_electroneutrality():
    s = build_scmf(data("scmf_test.yaml"), seed=4)
    d = s.dft_system
    solver_dft(d)
    get_scmf_fields(d, s.lambda_K, s.functionals)
    configurational_mc(s)
    rebuild_profiles(s.configuration, d)
    eval_electroneutrality(d.bulk_system, d.geometry, d.fields)
    _, chg = _species_number_and_charge(d.bulk_system, d.geometry, d.fields)
    assert abs(chg.sum() + sum(d.geometry.total_charge)) < 1e-9


# ---------------------------------------------------------------------------
# full runs
# ---------------------------------------------------------------------------

def test_short_run_completes(tmp_path):
    s = SCMF(data("scmf_test.yaml"), seed=7, output_dir=str(tmp_path), verbose=False)
    lines = (tmp_path / "end_to_end_data.txt").read_text().splitlines()
    assert lines[0] == "n_iter, sum_e2"
    assert len(lines) == 1 + 10                       # (n_equil + n_trial) * Int(1/p_sample)
    n_iter, e2, alpha = lines[-1].split(", ")
    assert n_iter == "10" and float(e2) > 0 and 0 <= float(alpha) <= 1
    for fn in ("configuration_out.txt", "rho_beads_K.txt", "MEP.txt", "grand_potential.txt",
               "restart_fields.txt", "brush_height.txt"):
        assert (tmp_path / fn).exists(), fn
    check_chains(s)
    # configuration_out.txt: "bead x y z state", 1-based beads and states
    rows = np.loadtxt(tmp_path / "configuration_out.txt")
    MTS = s.configuration[0].shape[1]
    assert rows.shape == (20 * MTS, 5)
    assert np.array_equal(rows[:MTS, 0], np.arange(1, MTS + 1))
    assert set(np.unique(rows[:, 4])) <= {1.0, 2.0}
    # the averaged profile keeps the normalisation of one sample
    fx = s.dft_system.fields.fixed[0]
    binned = float(np.prod(s.dft_system.geometry.bin_width))
    dens = s.densityfield[0]
    per_seg = dens.reshape(dens.shape[0], -1).sum(axis=1)
    assert per_seg[0] == pytest.approx(fx.density[0])
    assert np.allclose(per_seg[1:], fx.density[0] / binned)


def _short_run(seed, tmp, name="scmf_newtest.yaml"):
    s = build_scmf(data(name), seed=seed)
    s.numerics.n_equil, s.numerics.n_trial = 1, 2
    from softdft.softmc import eval_singlechainmeanfield
    eval_singlechainmeanfield(s, output_dir=str(tmp), verbose=False, write_outputs=False)
    return s


def test_deterministic_with_seed(tmp_path):
    a = _short_run(123, tmp_path / "a")
    b = _short_run(123, tmp_path / "b")
    c = _short_run(124, tmp_path / "c")
    assert np.array_equal(a.configuration[0], b.configuration[0])
    assert all(np.array_equal(x, y) for x, y in zip(a.densityfield, b.densityfield))
    assert (tmp_path / "a" / "end_to_end_data.txt").read_text() == \
        (tmp_path / "b" / "end_to_end_data.txt").read_text()
    assert not np.array_equal(a.configuration[0], c.configuration[0])


def test_restart_from_system_and_file(tmp_path):
    s = build_scmf(data("scmf_test.yaml"), seed=9)
    old = s.configuration[0].copy()
    s2 = build_scmf(data("scmf_test.yaml"), old=s, seed=1)
    assert np.array_equal(s2.configuration[0], old)
    fn = str(tmp_path / "configuration_out.txt")
    report_config_now(s, fn)
    back = read_configuration_file(fn)
    assert np.allclose(back, old, rtol=0, atol=0)    # repr round trip is exact
    s3 = build_scmf(data("scmf_test.yaml"), old=fn, seed=1)
    assert np.array_equal(s3.configuration[0], old)
    # JULIA: the file restart shares densityfield with rho_K.segments
    assert s3.densityfield[0] is s3.dft_system.fields.rho_K.segments[0]


# ---------------------------------------------------------------------------
# JULIA-COMPAT switches
# ---------------------------------------------------------------------------

def test_compat_field_without_psi():
    s = build_scmf(data("scmf_test.yaml"), seed=0)
    d = s.dft_system
    solver_dft(d)
    ex = d.fields.excess
    ex.Psi[...] = np.linspace(-0.3, 0.2, ex.Psi.size).reshape(ex.Psi.shape)
    ex.PsiC[...] = 0.05
    val = d.bulk_system.molsys.properties.monomers["valences"]
    compat.SOFTMC_FIELD_WITHOUT_PSI = True
    get_scmf_fields(d, s.lambda_K, s.functionals)
    lam_julia = s.lambda_K.copy()
    compat.SOFTMC_FIELD_WITHOUT_PSI = False
    get_scmf_fields(d, s.lambda_K, s.functionals)
    psi = ex.Psi + ex.PsiC[0]
    for j, z in enumerate(val):
        ok = ex.Ext[j] < 1e2          # inside the walls 1e20 swallows the difference
        assert ok.sum() > 10
        assert np.allclose((s.lambda_K[j] - lam_julia[j])[ok], (psi * z)[ok], rtol=0, atol=1e-12)
    # the corrected field is iDFT's one-body field
    from softdft.idft.core import get_onebody_potential
    get_onebody_potential(d.bulk_system, d.fields)
    assert np.array_equal(s.lambda_K, ex.lambda_K)


@pytest.mark.parametrize("slot", [True, False])
def test_compat_fixed_slot_first_segment(slot):
    # Segment 1 grafted in 1D: both readings give the same grid point.
    compat.FIXED_COORDINATE_SLOT = slot
    s = build_scmf(data("scmf_test.yaml"), seed=6)
    d = s.dft_system
    z = d.fields.fixed[0].coordinates[0][0] * d.geometry.bin_width[0]
    assert np.all(s.configuration[0][:, 0, 2] == z)
    assert np.all(s.configuration[0][:, 0, 0:2] == 0.0)
    cstar = eval_electroneutrality(d.bulk_system, d.geometry, d.fields)
    assert math.isfinite(cstar)


def test_compat_fixed_slot_second_segment():
    ds = load_yaml(data("scmf_test.yaml"))
    ds["species"][0]["fixed"]["segment"] = [2]
    compat.FIXED_COORDINATE_SLOT = True
    with pytest.raises(IndexError, match="BoundsError"):   # coordinates[1][2] on a 1-tuple
        build_scmf(ds, seed=0)
    compat.FIXED_COORDINATE_SLOT = False
    s = build_scmf(ds, seed=0)
    d = s.dft_system
    z = d.fields.fixed[0].coordinates[1][0] * d.geometry.bin_width[0]
    assert np.all(s.configuration[0][:, 0, 2] == z)   # JULIA: the walk starts at segment 1
    assert math.isfinite(eval_electroneutrality(d.bulk_system, d.geometry, d.fields))
