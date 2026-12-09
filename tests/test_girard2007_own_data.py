"""Tests of reproductions/girard2007_own_data.py (Girard-Pappas 2007 safety examples with
data generated here): the paper's qualitative claims C1-C4 and the reach-set helper."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.certificates import sdp_available

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def mod():
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        yield importlib.import_module("girard2007_own_data")
    finally:
        sys.path.remove(str(ROOT / "reproductions"))


def test_output_support_is_attained_and_contains_runs(mod):
    """The returned reachable outputs attain the support function, and simulated runs stay
    inside every supporting half-plane (up to quadrature error)."""
    rng = np.random.default_rng(3)
    A = np.array([[-0.2, 1.0, 0.0], [-1.0, -0.2, 0.5], [0.0, 0.0, -1.0]])
    B = np.array([[0.0], [0.0], [1.0]])
    C = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    c0, r0 = np.array([1.0, 0.0, 0.0]), np.array([0.2, 0.1, 0.1])
    cu, ru = np.array([0.1]), np.array([0.3])
    T, steps = 5.0, 2000
    L, h, Y = mod.output_support(A, B, C, c0, np.diag(r0), cu, ru, T, steps, n_dir=64)
    assert np.allclose(np.einsum("kij,ij->ki", Y, L), h, atol=1e-9)
    from scipy.linalg import expm

    dt = T / steps
    big = expm(np.block([[A, B], [np.zeros((1, 4))]]) * dt)
    Ad, Bd = big[:3, :3], big[:3, 3:]
    for _ in range(5):
        x = c0 + r0 * rng.uniform(-1, 1, 3)
        for k in range(steps + 1):
            assert np.all(L @ (C @ x) <= h[k] + 1e-4)
            x = Ad @ x + Bd @ (cu + ru * rng.uniform(-1, 1, 1))


def test_random_system_structure(mod):
    for kind in ("normal", "gaussian"):
        A, C, X0 = mod.random_system(0, kind)
        re = np.sort(np.linalg.eigvals(A).real)[::-1]
        assert A.shape == (100, 100) and C.shape == (2, 100)
        assert np.all(re[:6] > 0) and np.all(re[6:] <= -0.1 + 1e-9)
        assert np.allclose(X0.hi - X0.lo, 0.04)


def test_automatica_claims_hold_with_own_projections(mod):
    """C2-C4 for Automatica Sec. 6.1 with ddma's projections and generated unsafe disks
    (Lyapunov precisions; C1 needs the SDP runs, see the slow test)."""
    r = mod.automatica_6_1(sdp=False, steps=400)
    p = r["precisions"]
    k = r["key"]
    assert p[7][k] < 0.1 * p[5][k]  # C2
    b = r["bands"]  # C3: radii certified by dim 7 and not by dim 5 exist
    assert np.sum(b[:, 1] > np.maximum(b[:, 0], 0)) >= 12
    assert np.all(b[:, 1] <= b[:, 3] + 1e-6)  # certified radii never exceed the true distance
    for d in (5, 7):  # C4
        assert r["errors"][d] <= p[d]["lyapunov"]


@pytest.mark.parametrize("kind", ["normal", "gaussian"])
def test_tac_bound_holds_but_band_needs_large_disks(mod, kind):
    """C4 holds on generated 100-dimensional systems; the radii where only the 10-dimensional
    approximation certifies safety are larger than the reach set (finding of this script)."""
    t = mod.tac_8_2(0, kind, steps=200)
    for k in (6, 10):
        assert t["res"][k]["error"] <= t["res"][k]["delta"]
    b = t["bands"]
    ok = b[:, 1] > np.maximum(b[:, 0], 0)
    assert ok.any()
    assert np.min(np.maximum(b[ok, 0], 0)) > t["reach_width"]


@pytest.mark.slow
@pytest.mark.skipif(not sdp_available(), reason="no SDP solver")
def test_automatica_sdp_much_tighter(mod):
    """C1: the SDP precisions are much smaller than the Lyapunov ones (both dimensions)."""
    p = mod.automatica_6_1(sdp=True, steps=100)["precisions"]
    assert p[5]["sdp"] < 0.6 * p[5]["lyapunov"] and p[7]["sdp"] < 0.6 * p[7]["lyapunov"]
