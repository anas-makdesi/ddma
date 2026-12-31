"""Finite random models of networks kept as one small table per part (R-0227)."""

import itertools

import numpy as np
import pytest

import ddma
from ddma import core
from ddma.core import FactoredTransitions, MarkovTransitions
from ddma.core.finite_model import factored as module
from ddma.methods.coupling_compensator import robust_bounds
from ddma.methods.lifted_network import SlopeSystem, reduce_part, relate_network


def _random_model(rng, parts=None, outside=True):
    """Random sizes, parents (any, also none or without the part itself) and tables."""
    N = parts or int(rng.integers(1, 5))
    n, m = rng.integers(1, 5, N), rng.integers(1, 4, N)
    tables, parents = [], []
    for i in range(N):
        D = rng.permutation(N)[: rng.integers(0, N + 1)]
        T = rng.random((*n[D], m[i], n[i])) * (rng.random((*n[D], m[i], n[i])) < 0.7) + 1e-3
        T /= T.sum(axis=-1, keepdims=True)
        if outside:
            T = T * rng.uniform(0.5, 1.0, T.shape[:-1] + (1,))
        tables.append(T)
        parents.append(D)
    return FactoredTransitions(tables, parents, outside)


def _by_hand(M):
    """The full table (|Q|, |P|, |Q|) from the definition, entry by entry."""
    n = int(np.prod(M.shape))
    out = np.zeros((M.n_states, M.n_inputs, M.n_states))
    states = list(itertools.product(*map(range, M.shape)))
    inputs = list(itertools.product(*map(range, M.input_shape)))
    for a, q in enumerate(states):
        for b, p in enumerate(inputs):
            for c, t in enumerate(states):
                out[a, b, c] = np.prod(
                    [
                        T[tuple(q[j] for j in D) + (p[i], t[i])]
                        for i, (T, D) in enumerate(zip(M.tables, M.parents))
                    ]
                )
            if M.outside is not None:
                out[a, b, n] = 1.0 - out[a, b, :n].sum()
    return out


@pytest.mark.parametrize("seed", range(12))
def test_means_are_those_of_the_full_table(seed, monkeypatch):
    """Every pair, some pairs in any order with repeats, and the best input; with small blocks as
    well, so that every way of cutting the work is used."""
    rng = np.random.default_rng(seed)
    M = _random_model(rng, outside=seed % 3 != 0)
    if seed % 2:
        monkeypatch.setattr(module, "_BLOCK", int(rng.integers(1, 40)))
        monkeypatch.setattr(module, "_SMALL", 0)
    P = _by_hand(M)
    n = int(np.prod(M.shape))
    V = rng.random(M.n_states) * (rng.random(M.n_states) < 0.6)
    want = (P @ V)[:n]
    np.testing.assert_allclose(M.mean(V), want.ravel(), atol=1e-13)
    pairs = rng.integers(0, n * M.n_inputs, 20)
    np.testing.assert_allclose(M.mean(V, True, pairs), want.ravel()[pairs], atol=1e-13)
    states = np.flatnonzero(rng.random(n) < 0.4)
    best = M.best_input(V, states)
    np.testing.assert_allclose(best.mean, want[states].max(axis=1), atol=1e-13)
    np.testing.assert_allclose(want[states, best.inputs], best.mean, atol=1e-13)
    np.testing.assert_allclose(M.highest_mean(V, states), best.mean, atol=0)
    # single rows, single entries and the full table
    k = int(pairs[0])
    np.testing.assert_allclose(M.row(k), P.reshape(-1, M.n_states)[k], atol=1e-13)
    each = [M.probability(k, s) for s in range(M.n_states)]
    np.testing.assert_allclose(each, M.row(k), atol=1e-13)
    full = M.to_markov()
    np.testing.assert_allclose([full.row(k) for k in pairs], [M.row(k) for k in pairs], atol=1e-13)
    assert M.contains(k, M.row(k)) and full.probability(k, 0) == pytest.approx(M.probability(k, 0))


@pytest.mark.parametrize("seed", range(4))
def test_goals_agree_with_the_full_table(seed):
    rng = np.random.default_rng(seed)
    M = _random_model(rng, parts=3)
    full = M.to_markov()
    safe, target = rng.random((2, M.n_states)) < 0.6
    for name, sets, N in (
        ("safety_probability", (safe,), 6),
        ("reach_avoid_probability", (target, ~safe), 6),
        ("safety_probability", (safe,), None),
        ("reach_avoid_probability", (target, None), None),
    ):
        a, b = (getattr(model, name)(*sets, horizon=N) for model in (M, full))
        np.testing.assert_allclose(a.lower, b.lower, atol=1e-9)
        np.testing.assert_allclose(a.upper, b.upper, atol=1e-9)
    # a given controller reaches what the solver says
    a = M.safety_probability(safe, 6)
    again = M.safety_probability(safe, 6, policy=a.policy)
    np.testing.assert_allclose(again.lower, a.lower, atol=1e-12)


def test_result_does_not_depend_on_the_number_of_threads(monkeypatch):
    rng = np.random.default_rng(0)
    M = FactoredTransitions(
        [rng.dirichlet(np.ones(8), (8, 8, 2)) for _ in range(4)],
        [(i, (i + 1) % 4) for i in range(4)],
    )
    monkeypatch.setattr(module, "_SMALL", 0)
    monkeypatch.setattr(module, "_BLOCK", 5000)
    V, before = rng.random(M.n_states), ddma.threads.get_num_threads()
    out = []
    try:
        for k in (1, 3):
            ddma.threads.set_num_threads(k)
            with ddma.threads.blas_threads(1):
                out.append(M.best_input(V, np.arange(8**4)))
    finally:
        ddma.threads.set_num_threads(before)
    np.testing.assert_array_equal(out[0].mean, out[1].mean)
    np.testing.assert_array_equal(out[0].inputs, out[1].inputs)


def test_only_the_needed_numbers_are_stored():
    """A ring of four parts with 40 cells and 3 inputs, and the work of one step (R-0227)."""
    T = np.full((40, 40, 3, 40), 1 / 40)
    M = FactoredTransitions([T] * 4, [(i, (i - 1) % 4) for i in range(4)])
    assert (M.n_states, M.n_inputs, M.n_numbers()) == (40**4 + 1, 81, 768_000)
    n = 40.0
    assert M._work() == pytest.approx(n**6 * (3 + 9 + 27) + 81 * n**5)
    assert M.enabled_mask.shape == (M.n_states, 81) and M.enabled_mask.strides[1] == 0
    with pytest.raises(ValueError, match="with a time limit"):
        M.support()
    # one pair of a large model costs little
    V = np.zeros(M.n_states)
    V[-1] = 1.0
    assert M.mean(V, False, [5])[0] == pytest.approx(0.0, abs=1e-12)
    assert M.probability(5, 7) == pytest.approx(40.0**-4)


def test_refusals():
    T = np.full((2, 1, 2), 0.5)
    good = FactoredTransitions([T], [(0,)])
    for tables, parents, match in (
        ([], [], "one table"),
        ([T], [(1,)], "part numbers"),
        ([T], [()], "axes"),
        ([np.full((3, 1, 2), 0.5)], [(0,)], "sizes"),
        ([T * 3], [(0,)], "between 0 and 1"),
        ([T * np.nan], [(0,)], "between 0 and 1"),
        ([T * 1.5], [(0,)], "more than 1"),
    ):
        with pytest.raises(ValueError, match=match):
            FactoredTransitions(tables, parents)
    with pytest.raises(ValueError, match="not 1"):
        FactoredTransitions([T * 0.9], [(0,)], outside=False)
    with pytest.raises(ValueError, match="extra state"):
        FactoredTransitions([T], [(0,)], outside=False).to_markov(drop=0.1)
    with pytest.raises(ValueError, match="not enabled"):
        good.mean(np.ones(3), False, [2])
    with pytest.raises(ValueError, match="out of range"):
        good.mean(np.ones(3), False, [3])
    with pytest.raises(ValueError, match="no input"):
        good.best_input(np.ones(3), [2])
    with pytest.raises(ValueError, match="out of range or not enabled"):
        good.probability(2, 0)
    assert not good.row(2).any() and not good.enabled_mask[2].any()


# ------------------------------------------------------------------ networks of random systems
def _rooms(N, cells, half=1.2, inputs=(-0.4, 0.0, 0.4), **options):
    """A ring of rooms: distance from 20 degrees C, each room hears both neighbours."""
    room = SlopeSystem([[0.865]], [[1.0]], [[0.2]], D=[[0.045]])
    grid = ddma.RectangularPartition.uniform([-half], [half], [cells])
    near = {(i, j): [[1.0]] for i in range(N) for j in {(i - 1) % N, (i + 1) % N}}
    net = relate_network([reduce_part(room, [[1.0]], cells=grid)] * N, near, delta=0.0)
    return net.as_abstraction([list(inputs)] * N, **options)


@pytest.mark.parametrize("goal", ["stay", "reach"])
def test_two_rooms_product_and_full_table(goal):
    """The product form gives the guarantee of the full table."""
    sets = {"safe": core.Box([-1.0] * 2, [1.0] * 2)}
    if goal == "reach":
        sets["target"] = core.Box([0.0] * 2, [0.8] * 2)
    full, product = (_rooms(2, 15, form=f) for f in ("full", "product"))
    assert isinstance(full.abstract.model, MarkovTransitions)
    assert isinstance(product.abstract.model, FactoredTransitions)
    a, b = (robust_bounds(m, 8, **sets) for m in (full, product))
    np.testing.assert_allclose(a.lower, b.lower, atol=1e-12)
    np.testing.assert_allclose(a.upper, b.upper, atol=1e-12)
    assert 0.05 < a.lower.max() <= 1


def test_dropping_per_part_is_not_looser():
    safe, drop = core.Box([-1.0] * 2, [1.0] * 2), 1e-3
    exact, full, product = (
        robust_bounds(_rooms(2, 15, form=f, drop=d), 8, safe=safe)
        for f, d in (("full", 0.0), ("full", drop), ("product", drop))
    )
    tol = 1e-12
    assert np.all(full.lower <= product.lower + tol) and np.all(product.lower <= exact.lower + tol)
    assert np.all(full.upper >= product.upper - tol) and np.all(product.upper >= exact.upper - tol)
    assert np.any(product.lower > full.lower + 1e-6)


def test_form_is_chosen_by_size():
    assert isinstance(_rooms(2, 9).abstract.model, MarkovTransitions)
    small = _rooms(2, 9, max_entries=10_000)
    assert isinstance(small.abstract.model, FactoredTransitions)
    with pytest.raises(ValueError, match="max_entries"):
        _rooms(2, 9, max_entries=10_000, form="full")
    with pytest.raises(ValueError, match="max_entries"):
        _rooms(2, 9, max_entries=1000)
    with pytest.raises(ValueError, match="form must be"):
        _rooms(2, 9, form="sparse")


def test_four_rooms_hold_what_is_promised():
    """The controller found on the product form, on the simulated rooms, and the relation."""
    a = _rooms(4, 11, half=1.1)
    assert isinstance(a.abstract.model, FactoredTransitions)
    safe = core.Box([-1.0] * 4, [1.0] * 4)
    bounds = robust_bounds(a, 10, safe=safe, recovery=lambda x, t: np.zeros(4))
    low, high = bounds.at(np.zeros(4))
    assert 0.9 < low <= high
    rng = np.random.default_rng(0)
    runs = [bounds.controller.closed_loop(np.zeros(4), rng)[0] for _ in range(100)]
    good = np.mean([np.all(np.abs(x) <= 1) for x in runs])
    assert good >= low - 4 * np.sqrt(low * (1 - low) / 100)
    report = core.check_relation(
        a, rng=rng, states=[np.zeros(4), np.array([0.5, -0.3, 0.2, 0.7])], successors=100,
        abstract_inputs=2,
    )  # fmt: skip
    assert report.n_moves > 0 and not report.refuted
    q = a.abstract.sample_step(rng, a.relation.witness.first_abstract_state(np.zeros(4)), 40)
    assert 0 <= q < a.abstract.model.n_states


# ------------------------------------------------------------------ found in review
def test_blocks_in_which_no_state_is_asked(monkeypatch):
    """Sets that are no boxes leave some blocks empty."""
    T = np.random.default_rng(0).dirichlet(np.ones(12), (12, 12, 2))
    M = FactoredTransitions([T] * 3, [(i, (i + 1) % 3) for i in range(3)], outside=False)
    cells = np.array(np.unravel_index(np.arange(12**3), M.shape))
    safe = np.ptp(cells, axis=0) <= 6
    want = M.safety_probability(safe, 2)
    for block in (30, 300, 1000, 3000, 10_000):
        monkeypatch.setattr(module, "_BLOCK", block)
        got = M.safety_probability(safe, 2)
        np.testing.assert_allclose(got.lower, want.lower, atol=1e-14)
    np.testing.assert_allclose(want.lower, M.to_markov().safety_probability(safe, 2).lower)


def test_a_rest_from_rounding_is_no_way_out():
    T = np.tile([0.7, 0.2, 0.1], (3, 1, 1))
    assert T.sum(axis=-1).max() < 1
    M = FactoredTransitions([T, T], [(0,), (1,)])
    inside = np.arange(10) < 9
    for r in (M.safety_probability(inside, None), M.to_markov().safety_probability(inside, None)):
        np.testing.assert_allclose(r.lower[:9], 1.0, atol=1e-9)
    assert M.probability(0, 9) == 0 == M.row(0)[9]
    # for noise that can always lead outside the rest is kept
    M = FactoredTransitions([T, T], [(0,), (1,)], rounding=False)
    assert M.probability(0, 9) > 0
    assert M.safety_probability(inside, None).lower[0] < 1e-6


def test_a_large_value_outside_does_not_spoil_the_others():
    """A finite price of 1e15 for leaving, from states that cannot leave."""
    stay, leave = [0.7, 0.2, 0.1], [0.7, 0.2, 0.0]
    M = FactoredTransitions([[[stay, leave]] * 3], [(0,)])
    V = np.array([5.0, 7.0, 3.0, 1e15])
    np.testing.assert_allclose(M.mean(V)[:2], [5.2, 1e14], rtol=1e-12)
