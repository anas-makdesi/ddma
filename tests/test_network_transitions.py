"""Transition systems of networks: cells, proven edges, proofs of leaving (R-0118)."""

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.core import Box, DiscreteTimeSystem
from ddma.core.finite_model.multiresolution import AdaptiveBoxPartition
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.core.relation.falsify import check_relation
from ddma.methods.network_transitions import (
    SafeCells,
    cell_transitions,
    entropy_partition,
    leaving_proof,
    leaving_sets,
)
from ddma.methods.neural_abstraction import NeuralAbstraction, TaylorBounds, certify_error
from ddma.methods.neural_network import NeuralNetwork, fit_network

REPRO = Path(__file__).resolve().parent.parent / "reproductions"


def affine(A, b=None):
    """The network without hidden layer x -> A x + b."""
    A = np.atleast_2d(np.asarray(A, float))
    return NeuralNetwork([A], [np.zeros(len(A)) if b is None else b])


def random_net(rng, n_in=2, n_out=2, width=8, size=0.6):
    W = [rng.normal(size=(width, n_in)), size * rng.normal(size=(n_out, width)) / np.sqrt(width)]
    return NeuralNetwork(W, [rng.normal(size=width), 0.1 * rng.normal(size=n_out)])


def grid(k, n=2):
    return RectangularPartition.uniform([-1.0] * n, [1.0] * n, [k] * n)


def draw(rng, P, q, k):
    lo, hi = P.cell_boxes(q)
    return np.repeat(lo, k, axis=0) + rng.random((len(lo) * k, P.ndim)) * np.repeat(hi - lo, k, 0)


# ------------------------------------------------------------------------------ cells


def halves(X, lo, hi, gain, min_side, cut_empty):
    """Algorithm 1 cell by cell, with the entropy of eq. (3) computed from scratch."""
    cells, k = [(lo, hi)], 0

    def count(c):
        return np.all((X >= c[0]) & (X < c[1]), axis=1).sum()

    def entropy(cs):
        p = np.array([count(c) for c in cs]) / len(X)
        p = p[p > 0]
        return -(p * np.log2(p)).sum()

    while k < len(cells):
        a, b = cells[k]
        i = int(np.argmax(b - a))
        m = 0.5 * (a[i] + b[i])
        left, right = b.copy(), a.copy()
        left[i], right[i] = m, m
        new = [*cells[:k], (a, left), (right, b), *cells[k + 1 :]]
        some = count((a, left)) and count((right, b))
        rise = entropy(new) - entropy(cells) >= gain - 1e-12
        if (b - a)[i] > min_side and count((a, b)) and (rise if some else cut_empty):
            cells = new
        else:
            k += 1
    return np.array([np.r_[a, b] for a, b in cells])


@pytest.mark.parametrize("cut_empty", [True, False])
def test_entropy_cells_against_the_definition(cut_empty):
    X = np.random.default_rng(0).normal(0.5, 0.15, size=(200, 2)) % 1.0
    lo, hi = np.zeros(2), np.array([1.0, 1.5])
    got = entropy_partition(X, lo, hi, gain=0.02, min_side=0.05, cut_empty=cut_empty)
    want = halves(X, lo, hi, 0.02, 0.05, cut_empty)
    a, b = got.partition.cell_boxes(np.arange(got.partition.n_cells))
    assert {tuple(r) for r in np.hstack([a, b])} == {tuple(r) for r in want}
    assert got.partition.n_cells == len(want) > (15 if cut_empty else 0)
    assert got.counts.sum() == len(X)
    p = got.counts[got.occupied] / len(X)
    assert got.entropy == pytest.approx(-(p * np.log2(p)).sum())


def test_entropy_cells_by_hand():
    # three samples right, one left: rise 0.811 bits, then 2 against 1: 0.689, then no more
    X = [[0.1], [0.6], [0.7], [0.9]]
    r = entropy_partition(X, [0.0], [1.0], gain=0.65, min_side=0.01, cut_empty=False)
    assert np.allclose(r.partition.cell_boxes([0, 1, 2])[0].ravel(), [0, 0.5, 0.75])
    assert list(r.counts) == [1, 2, 1] and r.entropy == pytest.approx(1.5)
    assert entropy_partition(X, [0.0], [1.0], gain=0.82, min_side=0.01).partition.n_cells == 1
    one = entropy_partition([[0.1]], [0.0], [1.0], gain=1.0, min_side=0.2)  # cut around it
    assert one.partition.n_cells == 4 and one.occupied_volume == pytest.approx(0.125)
    for bad in ({"gain": 0.0, "min_side": 0.1}, {"gain": 0.1, "min_side": 0.0}):
        with pytest.raises(ValueError):
            entropy_partition(X, [0.0], [1.0], **bad)
    with pytest.raises(ValueError, match="no sample"):
        entropy_partition([[2.0]], [0.0], [1.0], gain=0.1, min_side=0.1)


# ------------------------------------------------------------------------------ edges


def test_edges_against_dense_samples():
    rng = np.random.default_rng(4)
    P = AdaptiveBoxPartition(grid(3)).split([0, 4])
    for _ in range(6):
        net = random_net(rng)
        T = cell_transitions(net, P)
        q = np.arange(P.n_cells)
        x = draw(rng, P, q, 3000)
        y = net(x)
        to = np.full(len(y), T.outside)
        inside = P.covers(y)
        to[inside] = P.index_of(y[inside])
        seen = np.zeros((P.n_cells, P.n_cells + 1), bool)
        seen[np.repeat(q, 3000), to] = True
        assert not (seen & ~T.possible[:-1, 0]).any()
        # confirmed edges are real; the sample misses few of them
        assert (T.confirmed[:-1, 0] & ~seen).sum() <= 3
        assert T.undecided <= 1
        assert T.possible[-1].all() and not T.confirmed[-1].any()
        T.transitions.validate()


def test_edges_of_a_shift():
    # x -> x + 0.5 on cells of width 0.5: each half-open cell goes exactly to the next one
    T = cell_transitions(affine([[1.0]], [0.5]), grid(4, 1))
    assert T.confirmed[:-1, 0].argmax(axis=1).tolist() == [1, 2, 3, 4]
    # closed boxes with a margin cannot rule out the cells that touch: kept, and counted
    assert T.confirmed.sum() == 4 and T.undecided == T.possible[:-1].sum() - 4 > 0
    little = cell_transitions(affine([[1.0]], [0.25]), grid(4, 1), max_boxes=1)
    assert little.possible[:-1].sum() >= 8  # stopped early: nothing is lost


def test_an_axis_that_does_not_matter_costs_nothing():
    # x+ = x + 0.5 with an input that the network ignores; cells touch, so edges stay undecided
    ignored = NeuralNetwork([[[1.0, 0.0]]], [[0.5]])
    T = cell_transitions(ignored, grid(4, 1), inputs=([[-1.0]], [[1.0]]))
    plain = cell_transitions(affine([[1.0]], [0.5]), grid(4, 1))
    assert (T.possible == plain.possible).all() and T.n_boxes < 1000
    # two states, the second one ignored
    T = cell_transitions(affine([[0.9, 0.0], [0.3, 0.0]], [0.01, 0.02]), grid(8), finest=2**-6)
    assert T.n_boxes < 20_000
    constant = cell_transitions(affine(np.zeros((2, 2)), [0.0, 0.0]), grid(8))
    assert constant.n_boxes == 64 and constant.confirmed[:-1, 0].any(axis=1).all()
    # an axis that matters although the affine bounds are flat: |x|, seen as relu(x) + relu(-x)
    bend = NeuralNetwork([[[1.0], [-1.0]], [[1.0, 1.0]]], [[0.0, 0.0], [0.25]])
    T = cell_transitions(bend, RectangularPartition.uniform([-1.0], [1.0], [1]), finest=2**-6)
    assert T.possible[0, 0].all() and T.undecided == 0


def test_bounds_that_are_not_numbers_rule_nothing_out():
    class Overflow:
        n_in = 1

        def box_bounds(self, lo, hi):
            bad = hi > 0.8
            return np.where(bad, np.nan, 0.5 * lo - 0.1), np.where(bad, np.nan, 0.5 * hi - 0.1)

    T = cell_transitions(Overflow(), grid(2, 1), max_boxes=200)
    assert T.possible[1].all() and T.undecided > 0 and not T.confirmed[1, 0, 2]
    assert SafeCells(T, np.ones(2, bool)).winning.tolist() == [True, False]
    with pytest.raises(TypeError, match="boolean mask"):
        SafeCells(T, [0, 1])


def test_overflow_in_a_tanh_layer_rules_nothing_out():
    # the first neuron's range is [-8.5e307, inf]; N(1, 1) = 2.03 lies outside the cell [-0.5, 2]
    net = NeuralNetwork(
        [[[1.7e308, 0.0], [0.0, 0.01]], [[0.5, 30.0]]], [[0.0, 0.0], [1.23]], activation="tanh"
    )
    P = RectangularPartition.uniform([-0.5], [2.0], [1])
    with np.errstate(all="ignore"):
        T = cell_transitions(net, P, inputs=([[-1.0]], [[1.0]]), max_boxes=500)
        assert net([[1.0, 1.0]])[0, 0] > 2.0
    assert T.possible[0, 0].all()


def test_partial_overflow_rules_nothing_out():
    # tanh: the terms of the range sum to inf - 1.7e308 although the neuron is negative
    # step: the range is not a number
    P, u = RectangularPartition.uniform([0.0], [4.0], [4]), ([[1.0] * 3], [[1.0] * 3])
    tanh = NeuralNetwork(
        [[[1e308, -1e308, 0.85e308, -0.7e308]], [[1.5]]], [[-1.7e308], [2.0]], activation="tanh"
    )
    step = NeuralNetwork(
        [[[1e308, -1e308, 1e308, -1e308]], [[1.5]]], [[1.0], [2.0]], activation="step"
    )
    for net, y in ((tanh, 0.5), (step, 3.5)):
        with np.errstate(all="ignore"):
            a, b = net.box_bounds(np.ones((1, 4)), np.ones((1, 4)))
            T = cell_transitions(net, P, inputs=u, max_boxes=100)
        assert not a[0, 0] > y and not b[0, 0] < y
        assert T.possible[1, 0, int(y)]


def test_an_output_that_overflows_does_not_stop_the_others():
    # y1 = 0.5 abs(x1); y2 is beyond the largest double
    net = NeuralNetwork(
        [[[1.0, 0.0], [-1.0, 0.0], [0.0, 0.0]], [[0.5, 0.5, 0.0], [0.0, 0.0, 1.7e308]]],
        [[0.0, 0.0, 1.0], [0.0, 1.7e308]],
    )
    P = grid(8)
    with np.errstate(all="ignore"):
        a, b = net.box_bounds(np.zeros((1, 2)), np.zeros((1, 2)))
        T = cell_transitions(net, P, max_boxes=5_000)
    assert a[0, 0] == b[0, 0] == 0.0 and b[0, 1] == np.inf
    below = P.cell_boxes(np.arange(64))[1][:, 0] < -1e-9  # cells with x1 < 0 are not reached
    assert not T.possible[:-1, 0, :-1][:, below].any()


def test_small_cells_far_from_zero_keep_their_confirmed_edges():
    # the error model adds a margin for rounding, 1e-12 of the value, wider than 1e-6 of a cell
    net = NeuralNetwork([[[0.5]]], [[0.5e5]])
    lo, hi = [1e5 - 0.01], [1e5 + 0.01]
    f = lambda x: 0.5 * x + 0.5e5  # noqa: E731
    M = NeuralAbstraction(net, certify_error(f, net, lo, hi, bounds=TaylorBounds(f)))
    P = RectangularPartition.uniform(lo, hi, [10])
    T, N = cell_transitions(M, P), cell_transitions(net, P)
    assert T.confirmed[:-1].any(axis=2).all() and (T.confirmed | ~N.confirmed).all()


def test_a_jump_at_a_test_point_confirms_nothing_in_between():
    # the network takes only the values 0.5 and 3.5; it jumps in the middle of the first cell
    net = NeuralNetwork([[[1.0]], [[3.0]]], [[-0.5], [0.5]], activation="step")
    T = cell_transitions(net, RectangularPartition.uniform([0.0], [4.0], [4]))
    assert T.confirmed[0, 0].tolist() == [True, False, False, True, False]
    assert T.possible[0, 0].tolist() == [True] * 4 + [False] and T.undecided == 2
    assert (T.confirmed[1:4, 0].argmax(axis=1) == 3).all()
    # the same far from zero, where the margin for rounding is wider than the jump
    far = NeuralNetwork([[[1.0]], [[3.0]]], [[0.5 - 1e12], [1e12 + 0.5]], activation="step")
    T = cell_transitions(far, RectangularPartition.uniform([1e12 - 1], [1e12 + 7], [8]))
    assert not T.confirmed[0, 0, 2:4].any() and T.possible[0, 0, [1, 4]].all()


def test_an_output_without_bounds_does_not_stop_the_others():
    class Model:
        n_in = 2

        def __init__(self, width):
            self.width = width

        def box_bounds(self, lo, hi):  # x (1 - x), too wide on a box; and an unknown output
            y_lo, y_hi = lo[:, 0] * (1 - hi[:, 0]), hi[:, 0] * (1 - lo[:, 0])
            w = np.full(len(lo), self.width)
            return np.stack([y_lo, -w], axis=1), np.stack([y_hi, w], axis=1)

    P = RectangularPartition.uniform([0.0, 0.0], [1.0, 1.0], [8, 1])
    a, b = (cell_transitions(Model(w), P, max_boxes=5_000).possible for w in (np.inf, 1e3))
    assert (a == b).all() and not a[:-1].all()


def test_no_leaving_proof_from_motions_without_bounds():
    class OneSided:
        n_in = 1

        def box_bounds(self, lo, hi):
            return np.full_like(lo, -np.inf), hi - 0.1

    T = cell_transitions(OneSided(), grid(2, 1), max_boxes=100)
    with np.errstate(all="ignore"):
        assert leaving_proof(T, T.mask([0])) is None


def test_a_weak_input_does_not_cost_the_strong_one():
    # x+ = x + 0.5 + 1e-5 u: the state decides the edges, the input hardly matters
    net = NeuralNetwork([[[1.0, 1e-5]]], [[0.5]])
    T = cell_transitions(net, grid(4, 1), inputs=([[-1.0]], [[1.0]]))
    assert T.undecided == 0


def test_many_dimensions():
    n = 12
    T = cell_transitions(affine(0.5 * np.eye(n), np.zeros(n)), grid(1, n), max_boxes=10)
    assert T.confirmed[0, 0].tolist() == [True, False] and not T.possible[0, 0, 1]


def test_error_covers_the_system():
    def f(x):
        return np.stack([0.9 * x[:, 0] + 0.2 * x[:, 1], 0.8 * x[:, 1] - 0.3 * x[:, 0] ** 2], axis=1)

    rng = np.random.default_rng(0)
    net = fit_network(f, [-1, -1], [1, 1], (12,), rng=rng, iterations=1500)
    cert = certify_error(f, net, [-1, -1], [1, 1], bounds=TaylorBounds(f))
    M = NeuralAbstraction(net, cert)
    P = grid(8)
    T, N = cell_transitions(M, P), cell_transitions(net, P)
    assert (T.possible | ~N.possible).all() and T.possible.sum() > N.possible.sum()
    system = DiscreteTimeSystem(
        lambda x, u, w: f(np.atleast_2d(x)), Box([-1, -1], [1, 1]), Box(np.zeros(0), np.zeros(0))
    )
    A = T.as_abstraction(system)
    assert A.relation.kind == "simulation" and not A.guarantee.conditional()
    x = rng.uniform(-1, 1, (300, 2))

    def step(x, u, rng):
        return f(np.atleast_2d(x))[0]

    assert not check_relation(A, step, rng=rng, states=x).refuted
    # without one of its edges the check finds a counterexample
    E = T.possible.copy()
    q = int(P.index_of(x[:1])[0])
    E[q, 0, int(P.index_of(f(x[:1]))[0])] = False
    assert T.transitions is T.transitions
    B = dataclasses.replace(T, possible=E).as_abstraction(system)
    assert check_relation(B, step, rng=rng, states=x[:1]).refuted
    with pytest.raises(ValueError, match="vector field"):
        cell_transitions(NeuralAbstraction(net, cert, continuous=True), P)


def test_inputs_nobody_chooses():
    # x + u with u in [-0.4, 0.4]: every edge that some input takes
    net = NeuralNetwork([[[1.0, 1.0]]], [[0.0]])
    P = grid(4, 1)
    T = cell_transitions(net, P, inputs=([[-0.4]], [[0.4]]))
    assert T.possible[1, 0].tolist() == [True, True, True, False, False]
    assert T.confirmed[1, 0, :3].all() and T.confirmed[0, 0, 4]
    assert T.check("AX c", {"c": [0, 1, 2, 3]}).yes[1]
    with pytest.raises(ValueError, match="input boxes"):
        cell_transitions(net, P)
    with pytest.raises(ValueError, match="rows of 1"):
        cell_transitions(net, P, inputs=([[0.0, 0.0]], [[0.0, 0.0]]))
    with pytest.raises(ValueError, match="input points"):
        SafeCells(T, np.ones(4, bool))


# ---------------------------------------------------------------------- leaving a cell


def test_leaving_proof_bounds_the_visits():
    rng = np.random.default_rng(1)
    net = affine([[0.97, 0.05], [-0.05, 0.97]], [0.01, 0.0])
    P = grid(5)
    T = cell_transitions(net, P)
    proofs = T.leaving_proofs()
    centre = int(P.index_of([[0.0, 0.0]])[0])
    cells = [int(np.flatnonzero(p.states)[0]) for p in proofs]
    assert centre not in cells and len(cells) >= 18
    longest = 0
    for q, p in zip(cells, proofs):
        x = draw(rng, P, [q], 500)
        stay = np.zeros(500, int)
        inside = np.ones(500, bool)
        while inside.any():
            stay += inside
            x = net(x)
            inside &= P.covers(x) & (P.index_of(np.clip(x, -1, 1)) == q)
        assert stay.max() <= p.visit
        longest = max(longest, stay.max() / p.visit)
        assert p.fact.certified and p.fact.parameters["steps"] == p.visit
    assert longest > 0.25
    # the centre holds a fixed point, and a turning motion never leaves the ring around it
    assert leaving_proof(T, T.mask([centre])) is None
    with pytest.raises(ValueError, match="not the outside"):
        leaving_proof(T, np.ones(26, bool))


def test_a_loop_that_samples_would_delete():
    # one step moves by 1e-4 times the distance to 0: no run leaves the cell of 0 ever, and
    # sampled runs of 50 states would not show it
    T = cell_transitions(affine([[0.9999]]), RectangularPartition.uniform([-1.0], [1.0], [3]))
    assert T.leaving_proofs([1]) == []
    r = T.check("AF side", {"side": [0, 2]})
    assert r.no[1] and r.yes[0]


def test_sets_with_a_common_direction():
    # x1 grows by 0.02 in every step while an input moves x2 up and down: single cells are left,
    # but a run could go back and forth between two of them; the set of all cells shows it cannot
    net = NeuralNetwork([[[1.0, 0.0, 0.0], [0.0, 0.5, 1.0]]], [[0.02, 0.0]])
    T = cell_transitions(net, grid(4), inputs=([[-0.4]], [[0.4]]))
    goal = {"goal": np.arange(16) >= 12, "box": np.ones(16, bool)}  # the last column of x1
    proofs = T.leaving_proofs()
    assert len(proofs) == 16
    text = "AF (goal | !box)"
    assert T.check(text, goal, progress=proofs).yes[:-1].sum() == 4
    sets = leaving_sets(T, 8)
    assert max(p.states.sum() for p in sets) == 16
    both = T.check(text, goal, progress=sets)
    assert both.yes.all() and T.check("AG box", goal).undecided[0]
    assert "progress" in {a.name for a in both.guarantee.assumptions}
    assert leaving_sets(cell_transitions(affine(np.eye(2)), grid(4)), 4) == []


def test_answers_hold_for_the_network():
    rng = np.random.default_rng(8)
    P = grid(6)
    n_yes = n_no = 0
    for _ in range(8):
        net = random_net(rng, size=1.2)
        T = cell_transitions(net, P)
        a, b = rng.random((2, 36)) < 0.5
        x = draw(rng, P, np.arange(36), 40)
        runs = []
        for _ in range(60):
            inside = P.covers(x)
            q = np.full(len(x), 36)
            q[inside] = P.index_of(x[inside])
            runs.append(q)
            x = net(x)
        runs = np.array(runs)
        A, B = np.append(a, False)[runs], np.append(b, False)[runs]
        # the network has one run per state: "A" and "E" agree
        first = np.where(B.any(axis=0), B.argmax(axis=0), 60)
        until = np.array([k < 60 and A[:k, i].all() for i, k in enumerate(first)])
        start = np.repeat(np.arange(36), 40)
        for quantifier in "AE":
            r = T.check(f"{quantifier} [ a U b ]", {"a": a, "b": b}, progress=T.leaving_proofs())
            assert until[r.yes[start]].all() and not until[r.no[start]].any()
            n_yes, n_no = n_yes + r.yes[:-1].sum(), n_no + r.no[:-1].sum()
        r = T.check("EX b", {"b": b})
        assert B[1][r.yes[start]].all() and not B[1][r.no[start]].any()
    assert n_yes > 100 and n_no > 100
    with pytest.raises(ValueError, match="36 entries"):
        T.mask(np.ones(37, bool))
    with pytest.raises(ValueError, match="0..35"):
        T.mask([36])


# ------------------------------------------------------------------------ control


def test_safe_cells_and_the_record():
    # x+ = 1.2 x + u: unstable, held by the inputs -0.4, 0, 0.4
    net = NeuralNetwork([[[1.2, 1.0]]], [[0.0]])
    P = grid(10, 1)
    U = np.array([[-0.4], [0.0], [0.4]])
    T = cell_transitions(net, P, inputs=(U, U))
    S = SafeCells(T, np.ones(10, bool))
    assert S.winning.all() and S.guarantee.claim.specification == "safety"
    x = np.linspace(-1, 1, 101)[:, None]
    for _ in range(50):
        u, has = S.safe_inputs(x)
        assert has.all()
        x = net(np.hstack([x, u]))
    assert S.contains(x).all()
    assert S.safe_input([5.0]) is None and np.isnan(S.safe_inputs([[5.0]])[0]).all()
    none = SafeCells(cell_transitions(net, P, inputs=(U[1:2], U[1:2])), np.ones(10, bool))
    assert none.winning.sum() < 10
    system = DiscreteTimeSystem(
        lambda x, u, w: 1.2 * np.atleast_2d(x) + np.atleast_2d(u), Box([-1.0], [1.0]),
        Box([-0.4], [0.4]),
    )  # fmt: skip
    A = T.as_abstraction(system)
    assert A.relation.kind == "feedback_refinement"
    two = cell_transitions(net, P, inputs=([[-0.4], [0.0]], [[0.0], [0.4]]))
    with pytest.raises(ValueError, match="several input boxes"):
        two.as_abstraction(system)


def test_reproduction_runs_without_outside_files(capsys):
    sys.path.insert(0, str(REPRO))
    try:
        import acc2024_yang as module

        module.part_1()
    finally:
        sys.path.remove(str(REPRO))
    out = capsys.readouterr().out
    # the source's graph says yes, no run does it, and ddma does not say yes
    line = next(r for r in out.splitlines() if r.startswith("no run leaves the cells with"))
    assert line.split()[-5:] == ["yes", "undecided", "undecided", "0.0", "%"]
    line = next(r for r in out.splitlines() if r.startswith("every run comes near rest"))
    assert line.split()[-3:] == ["yes", "100.0", "%"]
