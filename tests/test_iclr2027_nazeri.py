"""The reproduction script of Nazeri et al. 2026 on its small system (the full numbers are in
``reproductions/expected/iclr2027_nazeri_full.txt``)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1] / "reproductions"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("iclr2027", ROOT / "iclr2027_nazeri.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["iclr2027"] = m
    spec.loader.exec_module(m)
    return m


def test_boxes_contain_the_next_states(script):
    """Also the hand-written box of the charging pad, and the wide angles of the vehicles."""
    rng = np.random.default_rng(0)
    for name, c in script.CASES.items():
        grid = c.grid()
        q = rng.integers(0, grid.n_cells, 300)
        lo, hi = grid.cell_boxes(q)
        u = c.points()[rng.integers(0, len(c.points()), 300)]
        a, b = c.system().noise_form.nominal_box(lo, hi, u, u)
        for _ in range(10):
            x = np.minimum(lo + (hi - lo) * rng.uniform(1e-6, 1 - 1e-6, lo.shape), c.hi)
            y = c.f(x, u)
            assert np.all(y >= a - 1e-9) and np.all(y <= b + 1e-9), name


def test_every_system_has_a_stored_controller(script):
    for name, c in script.CASES.items():
        lo, hi = np.array(c.lo), np.array(c.hi)
        u = script.stored(name)(0.5 * (lo + hi)[None])
        assert u.shape == (1, len(c.n_u)) and np.all(np.abs(u) <= c.u)


def test_collision_avoidance(script):
    """Table 2: the paper has 0.999; boxes that contain all next states give a little less."""
    c = script.CASES["CollisionAvoidance"]
    tube = script.tube_of(c, script.stored("CollisionAvoidance"))
    sound, as_code, simulated = script.values(c, tube)
    assert 0.99 < sound <= as_code <= simulated
    assert as_code == pytest.approx(0.999, abs=1e-3)
    # the larger tube is not worse
    small = script.tube_of(c, script.stored("CollisionAvoidance"), margin=[0, 0], k=3)
    assert script.first_value(c, script.solve(c, small)[1]) <= sound + 1e-3


def test_full_battery_drains(script):
    """One step after 100 the battery is in the layer below, in the model as in the system."""
    c = script.CASES["Quadcopter4D+battery"]
    lo, hi = c.grid().cell_boxes(c.grid().index_of(np.array([[0.1, 0.1, 6, 0.1, 100.0]])))
    a, b = c.system().noise_form.nominal_box(lo, hi, np.zeros((1, 2)), np.zeros((1, 2)))
    assert lo[0, 4] == 100 and a[0, 4] == b[0, 4] == 95
    assert c.f(np.array([[0.1, 0.1, 6, 0.1, 100.0]]), np.zeros((1, 2)))[0, 4] == 95
