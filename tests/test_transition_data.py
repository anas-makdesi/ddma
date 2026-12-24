"""Transition data record (roadmap M1.4): round trips with the array formats, the noisy-output
case and MATLAB parity."""

import json
from pathlib import Path

import numpy as np
import pytest

import ddma
from ddma import (
    PartitionedSimulatingMap,
    RectangularPartition,
    TransitionData,
    transitions_to_data,
)
from ddma.core import Box, Uncertainty, UnknownSystem, as_transition_arrays

ROOT = Path(__file__).resolve().parents[1]


def plant(X, U):
    return np.stack([0.9 * X[:, 0] + 0.1 * X[:, 1], 0.8 * X[:, 1] + 0.3 * U[:, 0]], axis=1)


def g(X, U):
    return 0.5 * X


@pytest.fixture()
def arrays():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (200, 2))
    U = rng.uniform(-1, 1, (200, 1))
    return X, U, plant(X, U) + rng.uniform(-0.01, 0.01, (200, 2))


def test_round_trip_with_arrays(arrays):
    X, U, Xn = arrays
    d = TransitionData(X, U, Xn)
    assert (len(d), d.n_x, d.n_u, d.n_y) == (200, 2, 1, None)
    assert d.has_states and not d.has_outputs
    X2, U2, Xn2 = d.arrays()
    assert np.array_equal(X2, X) and np.array_equal(U2, U) and np.array_equal(Xn2, Xn)
    X2[0, 0] = 99.0  # arrays() hands out copies
    assert d.states[0, 0] == X[0, 0]
    assert as_transition_arrays(d)[0].shape == (200, 2)
    assert as_transition_arrays(X, U, Xn)[0] is X


def test_round_trip_with_regression_data(arrays):
    X, U, Xn = arrays
    d = TransitionData(X, U, Xn)
    for gg in (None, g):
        Z, Y = d.regression(gg)
        Z0, Y0 = transitions_to_data(X, U, Xn, gg)
        assert np.array_equal(Z, Z0) and np.array_equal(Y, Y0)
        Z1, Y1 = transitions_to_data(d, g=gg)
        assert np.array_equal(Z1, Z0) and np.array_equal(Y1, Y0)
        back = TransitionData.from_regression(Z, Y, n_x=2, g=gg)
        assert np.array_equal(back.states, X) and np.array_equal(back.inputs, U)
        if gg is None:
            assert back == d
        else:  # (x+ - g) + g is exact up to rounding
            np.testing.assert_allclose(back.successors, Xn, rtol=0, atol=1e-15)


def test_models_learn_the_same_from_record_and_arrays(arrays):
    X, U, Xn = arrays
    d = TransitionData(X, U, Xn)
    P = RectangularPartition.uniform([-1, -1, -1], [1, 1, 1], [4, 4, 3])
    a = PartitionedSimulatingMap.from_data(*transitions_to_data(X, U, Xn, g), P, -0.01, 0.01)
    b = PartitionedSimulatingMap.from_data(*d.regression(g), P, -0.01, 0.01)
    assert np.array_equal(a.lower, b.lower) and np.array_equal(a.upper, b.upper)


def test_bounded_derivative_update_takes_a_record(arrays):
    pytest.importorskip("scipy")
    X, U, Xn = arrays
    P = RectangularPartition.uniform([-1, -1, -1], [1, 1, 1], [4, 4, 3])
    A_lo = np.array([[0.9, 0.1], [0.0, 0.8]])
    B = np.array([[0.0], [0.3]])
    args = (P, A_lo, A_lo, B, B, -0.01, 0.01)
    m1 = ddma.BoundedDerivativeModel.from_data(X[:100], U[:100], Xn[:100], *args)
    m2 = ddma.BoundedDerivativeModel.from_data(X[:100], U[:100], Xn[:100], *args)
    m1.update(X[100:], U[100:], Xn[100:])
    m2.update(TransitionData(X, U, Xn).select(np.arange(100, 200)))
    lo1, hi1 = m1.bounds(X, U)
    lo2, hi2 = m2.bounds(X, U)
    assert np.array_equal(lo1, lo2) and np.array_equal(hi1, hi2)


def test_benchmark_sample_transitions_equals_sample_data():
    from ddma.benchmarks import get

    for bid in ("acc3d_tac", "scalar_map_tac"):
        b = get(bid)
        X, U, Xn = b.sample_data(np.random.default_rng(3), 50)
        d = b.sample_transitions(np.random.default_rng(3), 50)
        assert d == TransitionData(X, U, Xn)
        for a, b in zip(d.arrays(), (X, U, Xn)):
            assert a.shape == b.shape and np.array_equal(a, b)
        assert d.n_x == X.shape[1]  # 0 for a static map


def test_select_and_concatenate(arrays):
    d = TransitionData(*arrays, outputs=arrays[0][:, :1])
    a, b = d.select(np.arange(120)), d.select(np.arange(120, 200))
    assert TransitionData.concatenate(a, b) == d
    mask = np.zeros(200, bool)
    mask[::2] = True
    assert len(d.select(mask)) == 100
    with pytest.raises(ValueError, match="mask"):
        d.select(mask[:10])
    assert len(d.select([])) == 0 and len(d.select(1)) == 1
    assert d.select(1) == d.select([1])
    with pytest.raises(ValueError, match="outputs is stored"):
        TransitionData.concatenate(a, TransitionData(*arrays))


def test_validation():
    X, U = np.zeros((3, 2)), np.zeros((3, 1))
    with pytest.raises(ValueError, match="inputs are required"):
        TransitionData(X, None, X)
    with pytest.raises(ValueError, match="both states and successors"):
        TransitionData(X, U, None)
    with pytest.raises(ValueError, match="rows"):
        TransitionData(X, np.zeros((4, 1)), X)
    with pytest.raises(ValueError, match="columns"):
        TransitionData(X, U, np.zeros((3, 3)))
    with pytest.raises(ValueError, match="finite"):
        TransitionData(X, U, np.full((3, 2), np.nan))
    with pytest.raises(ValueError, match="needs both outputs"):
        TransitionData(None, U, None, outputs=X)
    with pytest.raises(ValueError, match="successor_outputs"):
        TransitionData(X, U, X, outputs=X, successor_outputs=np.zeros((3, 1)))
    with pytest.raises(ValueError, match="n_x"):
        TransitionData.from_regression(np.zeros((3, 3)), np.zeros((3, 2)), n_x=1)
    d = TransitionData(np.arange(3.0), np.zeros((3, 0)), np.arange(3.0) + 1)
    assert (d.n_x, d.n_u) == (1, 0)  # 1-D arrays are N scalars
    with pytest.raises(AttributeError):
        d.states = X
    with pytest.raises(ValueError):
        d.states[0, 0] = 1.0  # read-only


def test_noisy_output_data():
    """The noisy-output test case of the core interface spec (M1.4): states are exact,
    outputs are y = H(x) + v with H and v described by the system, not by the data."""
    rng = np.random.default_rng(5)
    n = 300
    v_bound = 0.05
    system = UnknownSystem(
        state_space=Box([-1, -1], [1, 1]),
        input_space=Box([-1], [1]),
        output_space=Box([-2], [2]),
        measurement_noise=Uncertainty(support=Box([-v_bound], [v_bound])),
        output_map=lambda x: np.atleast_2d(x)[:, :1],
    )
    X = rng.uniform(-1, 1, (n, 2))
    U = rng.uniform(-1, 1, (n, 1))
    Xn = plant(X, U)

    def measure(x):
        return system.output(x) + rng.uniform(-v_bound, v_bound, (len(x), 1))

    d = TransitionData(X, U, Xn, outputs=measure(X), successor_outputs=measure(Xn))
    assert (d.n_x, d.n_u, d.n_y) == (2, 1, 1) and d.has_outputs
    # the measurements lie within the system's noise support around H(x)
    sup = system.measurement_noise.support
    assert np.all(sup.contains(d.outputs - system.output(d.states)))
    assert np.all(sup.contains(d.successor_outputs - system.output(d.successors)))
    # methods learn from the exact states: the outputs do not change the derived arrays
    exact = TransitionData(X, U, Xn)
    for a, b in zip(d.arrays(), exact.arrays()):
        assert np.array_equal(a, b)
    assert "n_y=1" in repr(d)
    # output-only data: no ddma method learns from it yet, so it is refused, not passed on
    only = TransitionData(None, U, None, outputs=d.outputs, successor_outputs=d.successor_outputs)
    assert not only.has_states and only.n_x is None and "outputs only" in repr(only)
    for call in (only.arrays, only.regression, lambda: transitions_to_data(only)):
        with pytest.raises(ValueError, match="output-only"):
            call()
    assert TransitionData.from_dict(only.to_dict()) == only


def test_copy_and_pickle(arrays):
    import copy
    import pickle

    d = TransitionData(*arrays, outputs=arrays[0][:, :1])
    assert copy.deepcopy(d) == d and copy.copy(d) == d
    assert pickle.loads(pickle.dumps(d)) == d


def test_from_regression_static_scalar_map():
    k = np.arange(5.0)
    d = TransitionData.from_regression(k, k**2, n_x=0)
    assert (d.n_x, d.n_u, len(d)) == (0, 1, 5)
    Z, Y = d.regression()
    assert np.array_equal(Z[:, 0], k) and np.array_equal(Y[:, 0], k**2)


def test_dict_round_trip(arrays):
    d = TransitionData(*arrays, outputs=arrays[0][:, :1])
    assert TransitionData.from_dict(json.loads(json.dumps(d.to_dict()))) == d
    s = TransitionData(np.zeros((4, 0)), np.ones((4, 1)), np.ones((4, 1)))
    assert TransitionData.from_dict(json.loads(json.dumps(s.to_dict()))) == s


def _make_reference():
    import importlib.util

    path = ROOT / "matlab" / "tests" / "make_reference_transition_data.py"
    spec = importlib.util.spec_from_file_location("make_reference_transition_data", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.reference()


def _assert_close_tree(new, saved, path="ref"):
    """Equal records, numbers up to a few units in the last place."""
    assert type(new) is type(saved), path
    if isinstance(new, dict):
        assert new.keys() == saved.keys(), path
        for k in new:
            _assert_close_tree(new[k], saved[k], f"{path}.{k}")
    elif isinstance(new, list):
        assert len(new) == len(saved), path
        for i, (a, b) in enumerate(zip(new, saved, strict=True)):
            _assert_close_tree(a, b, f"{path}[{i}]")
    elif isinstance(new, float):
        assert new == pytest.approx(saved, rel=1e-14, abs=1e-15), path
    else:
        assert new == saved, path


def test_matlab_reference_is_current():
    saved = json.loads((ROOT / "matlab" / "tests" / "reference_transition_data.json").read_text())
    # the sines of the example differ in the last bit between the C libraries of the systems
    _assert_close_tree(json.loads(json.dumps(_make_reference())), saved)
