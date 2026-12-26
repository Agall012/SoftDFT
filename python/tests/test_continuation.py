"""Tests of softdft.continuation (port of new_continuation.jl, plus the
Python-only pH parameter and titration)."""

import copy
import importlib.util
import math
import os
import warnings

import numpy as np
import pytest

from softdft import continuation as C
from softdft.idft import degree_of_ionization
from softdft.solvers import count_total_entries
from softdft.yaml_io import load_yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
COMPARE = os.path.join(REPO, "validation", "scripts", "compare_titration.py")


def _compare_titration():
    spec = importlib.util.spec_from_file_location("compare_titration", COMPARE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def salt_run(tmp_path_factory):
    """Two initial points and two PAC steps of log10(salt) from 0.1 M."""
    base = tmp_path_factory.mktemp("salt")
    dataset = load_yaml(os.path.join(DATA, "salt_1d_hardwalls.yaml"))
    p = C.make_salt_parameter(dataset)
    cont = C.initialize_continuation(dataset, p, parameter_step=0.1, verbose=False)
    tracker = C.run_pac_continuation(dataset, p, cont, nsteps=2,
                                     base_directory=str(base), verbose=False)
    return dataset, p, cont, tracker, base


def test_salt_parameter_get_set():
    d = load_yaml(os.path.join(DATA, "salt_1d.yaml"))
    p = C.make_salt_parameter(d)
    assert p.name == "log10_salt" and (p.lower, p.upper) == (-5.0, 0.0)
    assert p.getter(d) == pytest.approx(-1.0)
    p.setter(d, -2.0)
    assert d["species"][0]["concentration"] == pytest.approx(0.01)
    assert d["species"][1]["concentration"] == pytest.approx(0.01)
    d["species"][1]["concentration"] = 0.02
    with pytest.raises(ValueError, match="inconsistent"):
        p.getter(d)


def test_flatten_apply_roundtrip():
    a, b = np.arange(6.0).reshape(2, 3), np.array([7.0])
    X = np.zeros(8)
    C.flatten_continuation_state(X, (a, b), 0.5)
    assert X.tolist() == [0, 1, 2, 3, 4, 5, 7, 0.5]
    a2, b2, lam = np.zeros((2, 3)), np.zeros(1), np.zeros(1)
    C.apply_continuation_state((a2, b2), lam, X)
    assert np.array_equal(a2, a) and b2[0] == 7.0 and lam[0] == 0.5


def test_initialize_continuation_charged_walls():
    """The straight 1D copy of SoftDFT/input.yaml: two natural points."""
    d = load_yaml(os.path.join(DATA, "salt_1d.yaml"))
    p = C.make_salt_parameter(d)
    cont = C.initialize_continuation(d, p, parameter_step=0.05, direction=-1, verbose=False)
    assert cont["lambda0"] == pytest.approx(-1.0)
    assert cont["lambda1"] == pytest.approx(-1.05)
    assert cont["tangent"][-1] < 0
    assert np.linalg.norm(cont["tangent"]) == pytest.approx(1.0)
    assert cont["system0"].solver_result.converged and cont["system1"].solver_result.converged
    n = sum(count_total_entries(v) for v in C.get_dft_solution_variables(cont["system0"]))
    assert len(cont["X0"]) == n + 1
    with pytest.raises(ValueError, match="direction"):
        C.initialize_continuation(d, p, direction=0, verbose=False)


def test_salt_pac_continuation(salt_run):
    dataset, p, cont, tracker, base = salt_run
    assert tracker.directory == os.path.join(str(base), "log10_salt")
    assert [r.step for r in tracker.records] == [0, 1, 2, 3]
    lams = [r.lambda_ for r in tracker.records]
    assert lams[0] == pytest.approx(-1.0) and lams[1] == pytest.approx(-0.9)
    assert lams[1] < lams[2] < lams[3] <= p.upper       # moving in +lambda
    for r in tracker.records[2:]:
        assert abs(r.pac_residual) < 1e-3                # arclength condition
        # t . dX = ds, so |dX| >= ds
        assert cont["secant_norm"] * (1 - 1e-6) <= r.step_norm < 1.5 * cont["secant_norm"]
        assert os.path.isfile(os.path.join(r.directory, "restart_fields.txt"))
        assert os.path.isfile(os.path.join(r.directory, "rho_beads_K.txt"))
    assert os.path.basename(tracker.records[1].directory) == "step_0001_lambda_-0.90000000"


def test_continuation_summary_format(salt_run):
    _, _, cont, tracker, _ = salt_run
    path = os.path.join(tracker.directory, "continuation_summary.csv")
    lines = open(path).read().splitlines()
    assert lines[0] == "step,lambda,pac_residual,step_norm,tangent_lambda,directory"
    assert len(lines) == 5
    f0 = lines[1].split(",")
    assert f0[:5] == ["0", "-1.0", "NaN", "NaN", "NaN"]      # Julia's printing
    assert f0[5] == tracker.records[0].directory
    f1 = lines[2].split(",")
    assert f1[2] == "NaN" and float(f1[3]) == cont["secant_norm"]
    for line, rec in zip(lines[1:], tracker.records):
        f = line.split(",")
        assert int(f[0]) == rec.step and float(f[1]) == rec.lambda_


def test_ph_parameter_setter():
    d = load_yaml(os.path.join(DATA, "brush_ph_1d.yaml"))
    p = C.make_ph_parameter(d)
    assert p.name == "pH" and p.getter(d) == 4.0
    d["species"][4]["pSpecies"] = 10.0           # stale partner value
    p.setter(d, 6.5)
    assert d["species"][3]["pSpecies"] == 6.5 and "pSpecies" not in d["species"][4]
    d["species"][3] = {"sequence": "Y", "concentration": 1e-3}
    assert C.make_ph_parameter(d).getter(d) == pytest.approx(3.0)
    p.setter(d, 5.0)
    assert d["species"][3] == {"sequence": "Y", "pSpecies": 5.0}


def test_ph_titration(tmp_path):
    out = tmp_path / "pH_sweep"
    res = C.ph_titration(os.path.join(DATA, "brush_ph_1d.yaml"), [3.0, 4.0, 5.0], str(out),
                         verbose=False)
    assert all(res.converged)
    alpha = [r[3] for r in res.rows]
    assert all(0.0 <= a <= 1.0 for a in alpha)
    assert alpha[0] < alpha[1] < alpha[2]
    assert res.rows[-1][3] == pytest.approx(degree_of_ionization(res.system), rel=1e-12)
    assert all(r[2] > 0 for r in res.rows)

    lines = open(res.summary_file).read().splitlines()
    assert lines[0] == "step,pH,brush_height,alpha"
    for line, (step, ph, h, a) in zip(lines[1:], res.rows):
        assert line == "%d,%.12g,%.12g,%.12g" % (step, ph, h, a)

    ct = _compare_titration()
    pts = ct.load(res.summary_file)
    assert [x for x, _ in pts] == [3.0, 4.0, 5.0]
    assert [y for _, y in pts] == pytest.approx(alpha, rel=1e-11)
    err, n = ct.rms(pts, pts)
    assert n == 3 and err == 0.0

    bh = open(os.path.join(str(out), "step_0002_lambda_+5.00000000",
                           "brush_height.txt")).read().splitlines()[-1].split()
    assert bh[0] == "AAAAA" and float(bh[1]) == pytest.approx(res.rows[-1][2], rel=1e-11)


def test_ph_titration_coul_model(tmp_path):
    d = load_yaml(os.path.join(DATA, "brush_ph_1d.yaml"))
    d["model"] = ["ideal", "mfmt", "msa", "coul"]
    with pytest.raises(KeyError, match="coul"):              # as Julia: no "coul" model
        C.ph_titration(copy.deepcopy(d), [4.0], str(tmp_path / "a"), verbose=False)
    with pytest.warns(UserWarning, match="Poisson"):
        res = C.ph_titration(d, [4.0], str(tmp_path / "b"), drop_coul=True,
                             write_analysis=False, verbose=False)
    assert d["model"] == ["ideal", "mfmt", "msa", "coul"]   # input not modified
    assert res.converged == [True] and 0.0 < res.rows[0][3] < 1.0
    assert not os.path.exists(tmp_path / "b" / "continuation_summary.csv")
