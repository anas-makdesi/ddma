"""The reproduction script of Schoen et al. 2024 on coarse grids (the full numbers are in
``reproductions/expected/tac2024_schoen.txt``)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

chi2 = pytest.importorskip("scipy.stats").chi2
ROOT = Path(__file__).resolve().parents[1] / "reproductions"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("tac2024", ROOT / "tac2024_schoen.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _bounds(s, case, goal, modes, N, gap, k=40, inputs=3):
    return s.bounds(case, goal, modes, case.learn(N), k, inputs, gap, steps=40)


def test_largest_errors_of_the_figures(script):
    s = script
    d = _bounds(s, s.PACKAGE, s.package, 2, 10**4, s.printed_gap)[1]
    assert d.max() == pytest.approx(0.18, abs=0.01)  # Fig. 7
    d = _bounds(s, s.VAN_DER_POL, s.reach, 1, 10**4, s.printed_gap)[1]
    assert d.max() == pytest.approx(0.5, abs=0.03)  # Fig. 14


def test_correct_set_and_exact_maximum_give_more_here(script):
    s = script
    low = [
        _bounds(s, s.PACKAGE, s.package, 2, N, gap)[2]
        for N in (10**4, 10**5)
        for gap in (s.printed_gap, s.corrected_gap)
    ]
    assert (low[1] >= low[0] - 1e-9).all() and (low[3] >= low[2] - 1e-9).all()
    assert low[0].min() == 0 and low[3].max() > low[2].max() + 0.1


def test_printed_error_is_too_small_near_the_origin(script):
    model = script.PACKAGE.learn(10**4)
    f = np.array([[0.0, 0.0, 1.0, 1.0], [6.0, 6.0, 1.0, 1.0]])
    printed, right = script.printed_gap(model, f), script.corrected_gap(model, f)
    assert printed[0] < 0.9 * right[0] and printed[1] > 3 * right[1]


def test_simulated_runs_do_better_than_the_bound(script, capsys):
    s = script
    model = s.PACKAGE.learn(10**5)
    grid, _, V, policy = s.bounds(s.PACKAGE, s.package, 2, model, 40, 5, s.printed_gap, steps=60)
    s.simulate((model, grid, V, policy), runs=100)
    out = capsys.readouterr().out
    assert "100 steps" in out
    share = float(out.splitlines()[-1].split("met in ")[1].split()[0])
    assert share > V.max()
