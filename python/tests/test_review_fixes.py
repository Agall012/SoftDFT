"""Regression tests for the three bugs fixed in Julia after the Dec 2026 review.

The same inputs and checks run in Julia (SoftDFT/test/review_fixes/runtests.jl).
"""
import os

import numpy as np
import pytest

import softdft as S
from softdft import compat

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INPUTS = os.path.join(REPO, "SoftDFT", "test", "review_fixes", "inputs")


def run(name):
    return S.iDFT(os.path.join(INPUTS, name), write_outputs=False)


def test_fixed_defaults():
    assert not compat.FIXED_COORDINATE_SLOT
    assert not compat.GC_INDEX_SWAP
    assert not compat.SOFTMC_FIELD_WITHOUT_PSI


def test_brush_grafted_by_last_segment():
    first = run("brush_graft_first.yaml")
    last = run("brush_graft_last.yaml")
    a = np.asarray(first.fields.rho_K.segments[0])
    b = np.asarray(last.fields.rho_K.segments[0])
    for k in (1, 2, 3):
        assert np.max(np.abs(a[k] - b[4 - k])) < 0.02 * a[k].max()


def test_branched_equals_linear():
    b = np.asarray(run("branched_slit.yaml").fields.rho_K.segments[0])
    lin = np.asarray(run("linear_slit.yaml").fields.rho_K.segments[0])
    assert np.max(np.abs(b[[4, 0, 1, 2, 3]] - lin)) < 1e-8 * lin.max()


def test_branched_differs_with_old_index_order():
    saved = compat.GC_INDEX_SWAP
    compat.GC_INDEX_SWAP = True
    try:
        b = np.asarray(run("branched_slit.yaml").fields.rho_K.segments[0])
    finally:
        compat.GC_INDEX_SWAP = saved
    lin = np.asarray(run("linear_slit.yaml").fields.rho_K.segments[0])
    assert np.max(np.abs(b[[4, 0, 1, 2, 3]] - lin)) > 0.01 * lin.max()


def test_last_segment_graft_failed_with_old_slot():
    saved = compat.FIXED_COORDINATE_SLOT
    compat.FIXED_COORDINATE_SLOT = True
    try:
        with pytest.raises(IndexError):
            run("brush_graft_last.yaml")
    finally:
        compat.FIXED_COORDINATE_SLOT = saved
