"""Networks that store a grid abstraction and its controller (Majumdar et al. 2023)."""

import dataclasses
import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest

import ddma
from ddma.core import Assumption, Box, Citation, DiscreteTimeSystem
from ddma.core.bound.oracles import SuccessorOracle, build_oracle_abstraction
from ddma.core.finite_model.finite import as_finite
from ddma.methods.network_compression import (
    AbstractionBoxes,
    CompressedAbstraction,
    CornerStore,
    OracleBoxes,
    PredecessorBoxes,
    _nearest_head,
    _read_scores,
    candidate_reach_avoid,
    compress_controller,
    compress_corners,
    compress_indices,
    mismatch_rate,
)
from ddma.methods.neural_network import NeuralNetwork, fit_network
from ddma.methods.symbolic import GridAbstraction

STORES = ["real", "cells", "index", "index_cells", "nearest", "nearest_cells"]
SMALL = {"hidden": (24, 24), "iterations": 1500, "batch": 256}


class Pendulum(SuccessorOracle):
    """Euler step of a pendulum; exact boxes from the monotone pieces on |x1| <= 1.5."""

    name = "test pendulum"
    sources = (Citation("majumdar2023neural"),)

    def assumption(self):
        return Assumption("exact boxes", self.sources[0])

    def box_image(self, lo, hi, u):
        a = lo[:, 0] + 0.2 * lo[:, 1], hi[:, 0] + 0.2 * hi[:, 1]
        s = np.sin(lo[:, 0]), np.sin(hi[:, 0])
        b = 0.9 * lo[:, 1] - 0.2 * s[1] + 0.3 * u[:, 0], 0.9 * hi[:, 1] - 0.2 * s[0] + 0.3 * u[:, 0]
        return np.stack([a[0], b[0]], 1), np.stack([a[1], b[1]], 1)


X = Box([-1.5, -1.5], [1.5, 1.5])
INPUTS = np.linspace(-1, 1, 5)[:, None]


@pytest.fixture(scope="module")
def pend():
    oracle = Pendulum()
    abst = build_oracle_abstraction(oracle, X, INPUTS, [20, 20])
    return abst, OracleBoxes(oracle, abst.X, INPUTS), AbstractionBoxes(abst)


@pytest.fixture(scope="module")
def stores(pend):
    _, real, cells = pend
    rng = np.random.default_rng(0)
    return {
        "real": compress_corners(real, rng=rng, **SMALL),
        "cells": compress_corners(cells, rng=rng, **SMALL),
        "index": compress_indices(real, rng=rng, **{**SMALL, "hidden": (64, 64)}),
        "nearest": compress_indices(real, rng=rng, head="nearest", **SMALL),
        "nearest_cells": compress_indices(cells, rng=rng, head="nearest", widen=0.0, **SMALL),
        "index_cells": compress_indices(cells, rng=rng, **{**SMALL, "hidden": (64, 64)}),
    }


def contained(abst, store):
    """Pair by pair, with plain sets: every enabled pair of the store is enabled in the
    abstraction and has all its successors."""
    small = as_finite(CompressedAbstraction(store, abst))
    big = as_finite(abst)
    n = extra = 0
    for q, p in itertools.product(range(abst.n_states), range(abst.n_inputs)):
        s = set(small.successors(q, p).tolist())
        if s:
            t = set(big.successors(q, p).tolist())
            assert t and t <= s
            n, extra = n + 1, extra + len(s - t)
    return n, extra


@pytest.mark.parametrize("name", STORES)
def test_every_transition_is_kept(pend, stores, name):
    """Lemma 3.1, checked transition by transition."""
    abst, real, cells = pend
    n, extra = contained(abst, stores[name])
    assert n > 0.8 * abst.enabled.sum()
    data = cells if "cells" in name else real
    assert mismatch_rate(data, stores[name]) == pytest.approx(extra / abst.n_transitions())


def test_untrained_network_is_still_sound(pend):
    """The correction, not the training, gives the containment."""
    abst, real, cells = pend
    rng = np.random.default_rng(1)
    net = NeuralNetwork(
        [rng.normal(size=(8, 3)), rng.normal(size=(4, 8))], [np.zeros(8), np.zeros(4)]
    )
    for data in (real, cells):
        for how in ("corner", "sum"):
            contained(abst, compress_corners(data, network=net, correction=how))
    net = NeuralNetwork(
        [rng.normal(size=(8, 3)), rng.normal(size=(84, 8))], [np.zeros(8), np.zeros(84)]
    )
    store = compress_indices(real, network=net)
    assert store.error_rate > 0.5
    contained(abst, store)
    # a constant network says the same cells everywhere: ties go to the table
    flat = NeuralNetwork([np.zeros((1, 3)), np.zeros((84, 1))], [np.zeros(1), np.zeros(84)])
    store = compress_indices(real, network=flat)
    assert store.error_rate == 1
    assert contained(abst, store) == (int(abst.enabled.sum()), 0)


def test_nearest_head_names_the_cell(pend, stores):
    """Classes from positions (R-0111 item 7): fewer pairs in the table than scores."""
    assert stores["nearest"].error_rate < stores["index"].error_rate
    y = np.array([[0.2, 3.9], [2.6, 4.99], [-0.3, 6.2]])
    net = NeuralNetwork([np.eye(2)], [np.zeros(2)])
    head = _nearest_head(net, np.array([6]), 0.0)
    sure, f, g = _read_scores(head(y), np.array([6]))
    assert sure.all() and f.ravel().tolist() == [0, 2, -1] and g.ravel().tolist() == [3, 4, 6]


def test_corner_correction_is_never_larger(pend, stores):
    """Eq. (6) adds the two largest errors; the corner error is at most that sum."""
    _, real, _ = pend
    net = stores["real"].network
    both = [compress_corners(real, network=net, correction=c).error for c in ("corner", "sum")]
    assert np.all(both[0] <= both[1])


def test_small_error_loses_nothing(pend):
    """An error below a quarter of a cell, on boxes between cell centres, gives back the
    abstraction itself: the stored box is larger by at most twice the error (elementary)."""
    abst, _, cells = pend

    class Exact(NeuralNetwork):
        """The boxes themselves, off by 0.2 of a cell."""

        def __call__(self, z):
            q = np.ravel_multi_index(tuple(abst.X.locate(z[:, :2]).T), abst.X.shape)
            p = np.abs(z[:, 2:] - INPUTS.T).argmin(axis=1)
            _, lo, hi = cells.boxes(q, p)
            return np.hstack([(lo + hi) / 2 + 0.2 * 0.15 * np.sin(q)[:, None], (hi - lo) / 2])

    net = Exact([np.zeros((4, 3))], [np.zeros(4)])
    err = np.full(2, 0.2 * 0.15 + 1e-9)
    store = CornerStore(cells, net, err, np.packbits(~abst.enabled.reshape(-1)))
    assert contained(abst, store) == (int(abst.enabled.sum()), 0)
    assert mismatch_rate(cells, store) == 0


@pytest.mark.parametrize("name", ["real", "index"])
def test_solvers_run_on_the_network(pend, stores, name):
    """Lazy and written-out tables give the same controller, and never win a cell that the
    abstraction loses."""
    abst = pend[0]
    small = CompressedAbstraction(stores[name], abst)
    c = abst.X.cell_centers(abst.X.all_indices())
    target = np.all(np.abs(c) < 0.4, axis=1)
    safe = np.all(np.abs(c) < 1.2, axis=1)
    full = small.expand()
    assert isinstance(full, GridAbstraction) and full.n_transitions() == small.n_transitions()
    for solve, args in ((ddma.reach_avoid, (target,)), (ddma.safety, (safe,))):
        a, b, best = solve(small, *args), solve(full, *args), solve(abst, *args)
        assert np.array_equal(a.domain, b.domain) and not np.any(a.domain & ~best.domain)
        assert a.domain.sum() > 0


def test_record_is_a_feedback_refinement(pend, stores):
    """The chain of the original carries over with the source of the compression added."""
    abst = pend[0]
    small = CompressedAbstraction(stores["real"], abst)
    system = DiscreteTimeSystem(lambda x, u, w: x, X, Box([-1], [1]))
    rec = small.as_abstraction(system=system)
    assert "majumdar2023neural" in str(rec.guarantee)
    assert small.method_parameters()["bytes"] == stores["real"].n_bytes


def test_predecessors(pend, stores):
    """The boxes hold exactly the hull of the predecessors (eqs. (2), (5))."""
    abst, real, cells = pend
    back = PredecessorBoxes(real)
    other = PredecessorBoxes(cells)
    fin = as_finite(abst)
    pre = {}
    for q, p in itertools.product(range(abst.n_states), range(abst.n_inputs)):
        for t in fin.successors(q, p):
            pre.setdefault((int(t), p), []).append(np.unravel_index(q, (20, 20)))
    assert back.present.sum() == len(pre)
    for (t, p), cells_ in pre.items():
        assert np.array_equal(back.first[t, p], np.min(cells_, axis=0))
        assert np.array_equal(back.last[t, p], np.max(cells_, axis=0))
    assert np.array_equal(back.first, other.first) and np.array_equal(back.last, other.last)


def test_candidate_synthesis(pend, stores):
    """Alg. 3 with kept candidates gives the exact fixed point; as printed it is a part."""
    abst, real, _ = pend
    back = compress_corners(PredecessorBoxes(real), rng=np.random.default_rng(3), **SMALL)
    small = CompressedAbstraction(stores["real"], abst)
    c = abst.X.cell_centers(abst.X.all_indices())
    target, avoid = np.all(np.abs(c) < 0.4, axis=1), np.all(c > 0.9, axis=1)
    best = ddma.reach_avoid(small, target, avoid)
    kept = candidate_reach_avoid(small, back, target, avoid)
    printed = candidate_reach_avoid(small, back, target, avoid, keep_candidates=False)
    assert np.array_equal(kept.domain, best.domain)
    assert np.array_equal(kept.value, best.value)
    assert not np.any(printed.domain & ~best.domain)


def test_printed_candidate_rule_misses_a_winning_cell():
    """Three cells in a row, one input, target cell 0; cells 1 and 2 both go to 0. The
    network adds the transition 2 -> 1. Cell 2 is examined once, before cell 1 is won."""
    first = np.array([0, 0, 0])[:, None, None]
    grid = build_oracle_abstraction(Pendulum(), X, INPUTS, [2, 2])
    P, U = grid.X.uniform([0], [3], [3]), grid.U
    abst = GridAbstraction(
        P, type(U)([[0.0]]), np.ones((3, 1), bool), first, first.copy(),
        None, None, "feedback_refinement", Assumption("a", Citation("x")), "table",
    )  # fmt: skip
    data = AbstractionBoxes(abst)

    class Table(NeuralNetwork):
        def __call__(self, z):  # boxes [0.5, 0.5], [0.5, 0.5], [0.5, 1.5]
            wide = z[:, 0] > 2
            return np.stack([np.where(wide, 1.0, 0.5), np.where(wide, 0.5, 0.0)], axis=1)

    net = Table([np.zeros((2, 2))], [np.zeros(2)])
    small = CompressedAbstraction(CornerStore(data, net, np.full(1, 0.1)), abst)
    back = CornerStore(PredecessorBoxes(data), fit_exact(), np.full(1, 0.1))
    target = np.array([True, False, False])
    assert as_finite(small).successors(2, 0).tolist() == [0, 1]
    assert ddma.reach_avoid(small, target).domain.tolist() == [True, True, True]
    kept = candidate_reach_avoid(small, back, target)
    printed = candidate_reach_avoid(small, back, target, keep_candidates=False)
    assert kept.domain.tolist() == [True, True, True]
    assert printed.domain.tolist() == [True, True, False]


def fit_exact():
    """Predecessors of cell 0: all cells; of the others: none (an empty box)."""

    class Back(NeuralNetwork):
        def __call__(self, z):
            zero = z[:, 0] < 1
            return np.stack([np.full(len(z), 1.5), np.where(zero, 1.0, -5.0)], axis=1)

    return Back([np.zeros((2, 2))], [np.zeros(2)])


@pytest.mark.parametrize("keep", [True, False])
def test_controller_compression(pend, keep):
    """Lemma 4.1: an allowed input at every winning cell, so the same cells win."""
    abst = pend[0]
    c = abst.X.cell_centers(abst.X.all_indices())
    ctrl = ddma.reach_avoid(abst, np.all(np.abs(c) < 0.4, axis=1))
    small = compress_controller(ctrl, rng=np.random.default_rng(0), keep_domain=keep, **SMALL)
    act = np.flatnonzero(ctrl.domain & ctrl.allowed.any(axis=1))
    assert small.n_defined == act.size and small.error_rate < 0.5
    assert ctrl.allowed[act, small.inputs(act)].all()
    rest = np.setdiff1d(np.arange(abst.n_states), act)
    assert np.all(small.inputs(rest) == -1) == keep
    x = c[act[0]]
    assert np.allclose(small(x), INPUTS[small.inputs(act[0])[0]])
    assert small([9.0, 0.0]) is None
    # closed loop on the abstraction: the value falls along every transition
    fin = as_finite(abst)
    for q in act:
        assert ctrl.value[fin.successors(q, small.inputs(q)[0])].max() < ctrl.value[q]


def test_refusals(pend, stores):
    abst, real, cells = pend
    with pytest.raises(ValueError, match="rng"):
        compress_corners(real)
    with pytest.raises(ValueError, match="correction"):
        compress_corners(real, network=stores["real"].network, correction="mean")
    with pytest.raises(ValueError, match="outputs"):
        compress_indices(real, network=stores["real"].network)
    with pytest.raises(ValueError, match="stored transitions"):
        AbstractionBoxes(CompressedAbstraction(stores["real"], abst))


def test_guarantee_and_type_of_the_original(pend, stores):
    """All assumptions of the original are kept, also when it has its own guarantee, and an
    original that reads states in its own way is refused."""
    abst = pend[0]

    class Own(GridAbstraction):
        guarantee = dataclasses.replace(
            abst.guarantee, assumptions=(Assumption("a"), Assumption("b")), confidence=0.9
        )

    own = Own(*(getattr(abst, k) for k in ("X", "U", "enabled", "first", "last")), *[None] * 5)
    small = CompressedAbstraction(stores["cells"], own)
    for g in (small.guarantee, small.expand().guarantee):
        assert [a.name for a in g.assumptions] == ["a", "b"] and g.confidence == 0.9
        assert g.sources[-1].key == "majumdar2023neural"

    class Reads(GridAbstraction):
        def cells_inside(self, lo, hi):
            return super().cells_inside(lo + 0.1, hi - 0.1)

    own.__class__ = Reads
    with pytest.raises(ValueError, match="cells_inside"):
        CompressedAbstraction(stores["cells"], own)
    other = build_oracle_abstraction(Pendulum(), X, INPUTS, [10, 10])
    with pytest.raises(ValueError, match="another grid"):
        CompressedAbstraction(stores["cells"], other)


def test_pairs_without_a_finite_box_are_disabled():
    """An oracle that gives up on some cells (infinite or missing numbers)."""

    class Gaps(Pendulum):
        def box_image(self, lo, hi, u):
            a, b = super().box_image(lo, hi, u)
            a[lo[:, 0] < -1.3], b[lo[:, 0] < -1.3] = -np.inf, np.inf
            a[lo[:, 1] > 1.3] = np.nan
            return a, b

    grid = build_oracle_abstraction(Pendulum(), X, INPUTS, [20, 20]).X
    data = OracleBoxes(Gaps(), grid, INPUTS)
    lo, _ = grid.cell_boxes(np.arange(400))
    gap = (lo[:, 0] < -1.3) | (lo[:, 1] > 1.3)
    q, p = np.divmod(np.arange(2000), 5)
    ok, _, _ = data.cells_met(*data.boxes(q, p)[1:])
    rng = np.random.default_rng(0)
    for store in (
        compress_corners(data, rng=rng, **SMALL),
        compress_indices(data, rng=rng, **SMALL),
        compress_indices(data, rng=rng, head="nearest", **SMALL),
    ):
        k, _, _ = store.pair_boxes(q, p)
        assert not np.any(k & gap[q]) and not np.any(k & ~ok) and k.sum() > 0.6 * ok.sum()
        mismatch_rate(data, store)


def test_a_given_tanh_network_stays_tanh(pend):
    """The stored single-precision copy has the layers of the network that was given."""
    data = AbstractionBoxes(pend[0])
    rng = np.random.default_rng(0)
    net = NeuralNetwork(
        [rng.normal(size=(8, 3)), 0.1 * rng.normal(size=(4, 8))],
        [np.zeros(8), np.full(4, 0.2)],
        activation="tanh",
    )
    store = compress_corners(data, network=net)
    assert store.network.activation == "tanh"
    x = rng.normal(size=(5, 3))
    assert np.allclose(store.network(x), net(x), atol=1e-6)


def test_nearest_head_on_a_fine_grid():
    """2000 cells on an axis: the lead asked for must not grow with the squared index."""

    class Shift(Pendulum):
        def box_image(self, lo, hi, u):
            return lo + 0.3 / 2000, hi + 0.4 / 2000

    grid = type(build_oracle_abstraction(Pendulum(), X, INPUTS, [2, 2]).X).uniform([0], [1], [2000])
    data = OracleBoxes(Shift(), grid, [[0.0]])
    exact = NeuralNetwork(
        [[[1.0, 0.0]], [[2000.0], [2000.0]]], [[0.0], [-0.5 + 0.3, 0.5 + 0.4]]
    )  # positions from the cell centre
    store = compress_indices(data, network=_nearest_head(exact, data.shape, 0.0))
    assert store.error_rate < 0.01


def test_draw_replaces_the_uniform_points():
    """fit_network on rows of a table."""
    Z = np.linspace(-1, 1, 21)[:, None]

    def draw(rng, k):
        i = rng.integers(21, size=k)
        return Z[i], np.abs(Z[i])

    net = fit_network(
        None, [-1], [1], (16,), rng=np.random.default_rng(0), iterations=1500, batch=64, draw=draw
    )
    assert np.abs(net(Z) - np.abs(Z)).max() < 0.15


def test_reproduction_of_the_pendulum():
    """Tables 2 to 4 of the source for the pendulum, from the stored networks (the script
    checks all systems)."""
    path = Path(__file__).parents[1] / "reproductions" / "tecs2023_majumdar.py"
    spec = importlib.util.spec_from_file_location("tecs2023_majumdar", path)
    rep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rep)
    name = "Inverted pendulum"
    for k, way in enumerate(("F", "B")):
        _, e, d, size, n, *_ = rep.check(f"R{way} {name}")
        assert n == rep.TABLE2[name][0]
        assert e < rep.TABLE2[name][4 + k] and d < rep.TABLE2[name][1 + k] and size < 244
        _, err, d, size = rep.check(f"I{way} {name}")
        assert err < rep.TABLE3[name][k] and d < 0.02 and size < rep.TABLE3[name][4] / 2
    _, err, _, size, _ = rep.check(f"C {name}")
    assert err < rep.TABLE4[name][1] and size < rep.TABLE4[name][3]
