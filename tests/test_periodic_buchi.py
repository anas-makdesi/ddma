"""Periodic grid abstractions (Reissig et al. 2017, Thm. VIII.7) and the generalized Büchi
game (``ddma.synthesis.controllers.generalized_buchi``), including the patrol problem of Sec.
IX-A."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.core import Box, read_hoa
from ddma.methods.symbolic import (
    LipschitzGrowthBound,
    build_abstraction,
    build_box_abstraction,
    grid_partition,
)
from ddma.synthesis.controllers import generalized_buchi, reach_avoid, safety
from ddma.synthesis.omega import synthesize_omega

ROOT = Path(__file__).resolve().parents[1]
P = 2 * np.pi


def _shift_image(lo, hi, u):
    """A box image that moves and widens the cell, and turns it by 2.5 u (any angle)."""
    c = (lo + hi) / 2
    r = (hi - lo) / 2 * np.array([1.5, 1.0 + 3 * abs(u[0, 0])])
    shift = np.array([0.3 * u[0, 0], 2.5 * u[0, 0]])
    return c + shift - r, c + shift + r


def _brute_successors(Xp, ylo, yhi):
    """Cells of which a 2 pi shift (axis 1) meets the closed box [ylo, yhi]."""
    lo, hi = Xp.cell_boxes(np.arange(Xp.n_cells))
    out = set()
    t = 1e-9
    for k in range(-5, 6):
        m = (
            (lo[:, 0] <= yhi[0] + t)
            & (hi[:, 0] >= ylo[0] - t)
            & (lo[:, 1] + k * P <= yhi[1] + t)
            & (hi[:, 1] + k * P >= ylo[1] - t)
        )
        out |= set(np.flatnonzero(m).tolist())
    return sorted(out)


def test_periodic_rows_match_brute_force():
    X = Box([0.0, -np.pi], [3.0, np.pi])
    inputs = np.array([[0.0], [1.0], [-1.0], [2.5]])
    a = build_box_abstraction(_shift_image, X, inputs, [6, 7], periodic=(1,))
    assert a.periodic == (1,) and a.has_exact_successors
    lo, hi = a.X.cell_boxes(np.arange(a.n_states))
    for q in range(a.n_states):
        for p in range(len(inputs)):
            ylo, yhi = _shift_image(lo[q][None], hi[q][None], inputs[p][None])
            enabled = ylo[0, 0] >= 0 and yhi[0, 0] <= 3  # only the plain axis disables
            assert enabled == a.enabled[q, p]
            if enabled:
                got = a.successor_cells(q, p).tolist()
                assert got == _brute_successors(a.X, ylo[0], yhi[0])
                # the index box covers the row (the whole axis when it wraps)
                idx = np.array(np.unravel_index(got, a.X.shape)).T
                assert np.all(idx >= a.first[q, p]) and np.all(idx <= a.last[q, p])
            else:
                assert a.successor_cells(q, p).size == 0
    assert a.n_transitions() == int(a.succ_ptr[-1])
    assert "Thm. VIII.7" in " ".join(c.location for c in a.guarantee.sources)


def test_periodic_growth_bound_builder_and_wrap():
    """build_abstraction with an angle axis: a pure turn by one period (or more) has the
    whole angle axis as successors; ``cell_of`` reduces states modulo the period."""
    X = Box([0.0, -np.pi], [1.0, np.pi])

    def step(x, u, w):
        return x + np.array([0.0, 1.0]) * u[:, :1] * P  # turn by u periods

    beta = LipschitzGrowthBound(np.zeros((2, 2)), 1.0)
    a = build_abstraction(step, X, np.array([[0.0], [1.0], [0.5]]), [3, 8], beta, periodic=(1,))
    q = int(np.ravel_multi_index((1, 3), a.X.shape))  # middle cell of axis 0 stays enabled
    assert a.enabled[q].all()

    def angle_cells(p):
        return sorted(set(np.unravel_index(a.successor_cells(q, p), a.X.shape)[1].tolist()))

    # u = 1: back to the same angle cell (the box touches the two neighbours: closed cells)
    assert angle_cells(1) == [2, 3, 4]
    # u = 0.5: half a turn, cell 3 -> cell 7 and its neighbours 6 and 0 (wrapped)
    assert angle_cells(2) == [0, 6, 7]
    assert a.first[q, 2, 1] == 0 and a.last[q, 2, 1] == 7  # wrapped: whole axis
    x = np.array([[0.2, -np.pi + 0.1 + 4 * P], [0.7, np.pi + 0.1]])
    np.testing.assert_allclose(a.wrap(x)[:, 1], [-np.pi + 0.1, -np.pi + 0.1], atol=1e-9)
    assert a.cell_of(x).tolist() == [0, 16]
    assert a.cell_of(np.array([[2.0, 0.0]])).tolist() == [-1]


def test_periodic_unbounded_box_meets_the_whole_axis():
    X = Box([0.0, -np.pi], [3.0, np.pi])

    def img(lo, hi, u):
        ylo, yhi = lo.copy(), hi.copy()
        ylo[:, 1], yhi[:, 1] = -np.inf if u[0, 0] == 0 else lo[:, 1], np.inf
        if u[0, 0] == 2:  # finite but longer than a period
            ylo[:, 1], yhi[:, 1] = lo[:, 1], lo[:, 1] + 3 * P
        return ylo, yhi

    a = build_box_abstraction(img, X, np.array([[0.0], [1.0], [2.0]]), [2, 6], periodic=(1,))
    for q in range(a.n_states):
        for p in range(3):
            assert a.enabled[q, p]
            angles = set(np.unravel_index(a.successor_cells(q, p), a.X.shape)[1].tolist())
            assert angles == set(range(6))


def test_periodic_relation_controller_and_note():
    """The relation witness and the safety controller reduce angles modulo the period;
    a caller's guarantee note is kept."""
    from ddma.core.relation.relations import PeriodicCellMembership

    X = Box([0.0, -np.pi], [3.0, np.pi])

    def turn(lo, hi, u):  # keep x1, turn by 2.5 u
        d = np.array([0.0, 2.5]) * u[:, :1]
        return lo + d, hi + d

    a = build_box_abstraction(
        turn, X, np.array([[0.0], [1.0]]), [6, 7], periodic=(1,), note="my note"
    )
    w = a.relation.witness
    assert isinstance(w, PeriodicCellMembership) and w.axes == (1,)
    x = np.array([1.2, 0.3 + 2 * P])
    q = int(a.cell_of(x[None])[0])
    assert w.abstract_state(x) == q and w.contains(x, q)
    assert w.to_dict()["periodic_axes"] == [1]
    assert a.guarantee.note.count("my note") == 1 and "periodic" in a.guarantee.note
    c = safety(a, np.ones(a.n_states, bool))
    assert c.domain.any()
    lo, hi = a.X.cell_boxes(np.flatnonzero(c.domain)[:1])
    x = (lo[0] + hi[0]) / 2 + np.array([0.0, -3 * P])  # a winning cell, three turns away
    np.testing.assert_array_equal(c.input_cells(x), c.input_cells(a.wrap(x[None])[0]))
    u, has = c.inputs_at(np.array([x, a.wrap(x[None])[0]]))
    assert has.all() and np.array_equal(u[0], u[1])


def test_periodic_refuses_bad_settings():
    X = Box([0.0, -np.pi], [3.0, np.pi])
    with pytest.raises(ValueError, match="not an axis"):
        build_box_abstraction(_shift_image, X, np.zeros((1, 1)), [3, 4], periodic=(2,))
    with pytest.raises(ValueError, match="exclude"):
        build_box_abstraction(
            _shift_image, X, np.zeros((1, 1)), [3, 4], periodic=(1,), assume_invariant=True
        )
    beta = LipschitzGrowthBound(np.zeros((2, 2)), 1.0)
    with pytest.raises(ValueError, match="cover exactly X"):
        build_abstraction(
            lambda x, u, w: x, X, np.zeros((1, 1)), [3, 4], beta, centred=True, periodic=(1,)
        )
    # centring only the other axis is fine
    a = build_abstraction(
        lambda x, u, w: x,
        X,
        np.zeros((1, 1)),
        [3, 4],
        beta,
        centred=[True, False],
        periodic=(1,),
    )
    assert a.periodic == (1,)


def test_grid_partition_centred_per_axis():
    X = Box([0.0, -np.pi], [10.0, np.pi])
    g = grid_partition(X, [51, 35], centred=[True, False])
    np.testing.assert_allclose(g.lo, [-0.1, -np.pi])
    np.testing.assert_allclose(g.hi, [10.1, np.pi])
    np.testing.assert_allclose(grid_partition(X, [51, 35], True).lo[1], -np.pi - P / 68)


# ----------------------------------------------------------------------------- the game


class _Ring:
    """Cells 0..n-1 on a ring with exact rows: input 0 stays, 1 moves +1, 2 moves +1 or +2
    (environment), all enabled except where ``blocked``."""

    def __init__(self, n=8, blocked=()):
        from ddma import FinitePointPartition, RectangularPartition

        self.X = RectangularPartition.uniform(np.zeros(1), np.full(1, float(n)), [n])
        self.U = FinitePointPartition(np.arange(3.0)[:, None])
        self.enabled = np.ones((n, 3), bool)
        for q, p in blocked:
            self.enabled[q, p] = False
        rows = []
        for q in range(n):
            for p in range(3):
                s = (
                    []
                    if not self.enabled[q, p]
                    else {0: [q], 1: [(q + 1) % n], 2: [(q + 1) % n, (q + 2) % n]}[p]
                )
                rows.append(sorted(s))
        self.succ_ptr = np.concatenate([[0], np.cumsum([len(r) for r in rows])])
        self.succ_idx = np.array([c for r in rows for c in r], np.int64)
        self.first = self.last = None

    n_states = property(lambda s: s.X.n_cells)
    n_inputs = property(lambda s: 3)

    def successor_cells(self, q, p):
        i = q * 3 + p
        return self.succ_idx[self.succ_ptr[i] : self.succ_ptr[i + 1]]


def _mask(n, cells):
    m = np.zeros(n, bool)
    m[list(cells)] = True
    return m


def test_generalized_buchi_on_a_ring():
    a = _Ring(8)
    t = np.array([_mask(8, [1]), _mask(8, [5])])
    c = generalized_buchi(a, t)
    assert c.domain.all() and c.n_goals == 2
    # an unsafe cell 3 cuts the ring
    c = generalized_buchi(a, t, ~_mask(8, [3]))
    assert not c.domain.any()  # 1 -> 5 needs to pass cell 3
    # Büchi on {1} alone: staying in 1 visits it for ever; cell 2 can only stay or enter 3
    c1 = generalized_buchi(a, _mask(8, [1]), ~_mask(8, [3]))
    assert c1.domain.tolist() == [True, True, False, False, True, True, True, True]
    # the memory switches targets: run the strategy and check both are visited
    c = generalized_buchi(a, t)
    assert c.step(-1, 0)[0].size == 0  # a state outside the grid gets no input
    q, mode, seen = 0, 0, set()
    for _ in range(40):
        ins, mode = c.step(q, mode)
        assert ins.size
        q = int(a.successor_cells(q, int(ins[0]))[-1])  # environment: farthest move
        seen.add(q)
    assert {1, 5} <= seen


def _dba(n_targets=2):
    """Deterministic Büchi automaton for G !a & GF t1 & GF t2 (state i waits for t_{i+1})."""
    return (
        'HOA: v1\nStates: 2\nStart: 0\nAcceptance: 1 Inf(0)\nAP: 3 "a" "t1" "t2"\n--BODY--\n'
        "State: 0\n[!0&1] 1\n[!0&!1] 0\n"
        "State: 1\n[!0&2] 0 {0}\n[!0&!2] 1\n--END--\n"
    )


def _vehicle_small():
    """A coarse periodic vehicle abstraction (Reissig et al. 2017, Sec. IX-A model) on a
    small open course."""
    from ddma.benchmarks.vehicle_maze import flow

    levels = (0.0, 0.6, -0.6, 0.9, -0.9)
    U = np.array([[a, b] for a in levels for b in levels])

    def lip(u):
        lu = abs(u[0]) * np.sqrt(np.tan(u[1]) ** 2 / 4 + 1)
        return np.array([[0.0, 0.0, lu], [0.0, 0.0, lu], [0.0, 0.0, 0.0]])

    beta = LipschitzGrowthBound(lip, 0.3)
    X = Box([0.0, 0.0, -np.pi], [3.0, 3.0, np.pi])
    return build_abstraction(
        lambda x, u, w: flow(x, u, 0.3), X, U, [20, 20, 20], beta, periodic=(2,)
    )


def test_generalized_buchi_matches_the_product_game():
    """Same winning cells as the product with a deterministic Büchi automaton
    (ddma.synthesis.omega), on a periodic vehicle abstraction; and as two nested calls of
    the public reach-avoid and safety solvers."""
    a = _vehicle_small()
    inf = np.inf
    sets = {
        "a": Box([1.3, 0.0, -inf], [1.7, 1.9, inf]),
        "t1": Box([0.2, 0.2, -inf], [1.0, 1.0, inf]),
        "t2": Box([2.0, 0.2, -inf], [2.8, 1.0, inf]),
    }
    lo, hi = a.X.cell_boxes(np.arange(a.n_states))
    A = sets["a"]
    avoid = np.all((lo <= A.hi) & (hi >= A.lo), axis=1)
    targets = np.array([a.cells_inside(sets[k].lo, sets[k].hi) for k in ("t1", "t2")])
    c = generalized_buchi(a, targets, ~avoid)
    assert 0 < c.domain.sum() < (~avoid).sum()
    ref = synthesize_omega(a, read_hoa(_dba()), sets)
    np.testing.assert_array_equal(c.domain, ref.winning_cells())
    # the winning set is controlled invariant and every target is reachable inside it
    inv = safety(a, c.domain)
    np.testing.assert_array_equal(inv.domain, c.domain)
    for i in range(2):
        r = reach_avoid(a, c.goal[i], ~c.domain)
        np.testing.assert_array_equal(r.domain, c.domain)


def test_generalized_buchi_box_and_exact_rows_agree():
    """Non-periodic box abstraction (index boxes) vs the same with stored rows."""
    from ddma.benchmarks.vehicle_maze import flow

    levels = (0.0, 0.6, -0.6, 0.9, -0.9)
    U = np.array([[a, b] for a in levels for b in levels])

    def lip(u):
        lu = abs(u[0]) * np.sqrt(np.tan(u[1]) ** 2 / 4 + 1)
        return np.array([[0.0, 0.0, lu], [0.0, 0.0, lu], [0.0, 0.0, 0.0]])

    X = Box([-0.5, -0.5, -1.6], [3.5, 3.5, 1.6])
    beta = LipschitzGrowthBound(lip, 0.3)
    a = build_abstraction(lambda x, u, w: flow(x, u, 0.3), X, U, [20, 20, 11], beta)
    t = np.array([a.cells_inside([0, 0, -2], [1, 1.5, 2]), a.cells_inside([2, 0, -2], [3, 1.5, 2])])
    c_box = generalized_buchi(a, t)
    rows = [a.successor_cells(q, p) for q in range(a.n_states) for p in range(a.n_inputs)]
    a.succ_ptr = np.concatenate([[0], np.cumsum([len(r) for r in rows])])
    a.succ_idx = np.concatenate(rows).astype(np.int64)
    c_rows = generalized_buchi(a, t)
    assert 0 < c_box.domain.sum() < a.n_states
    np.testing.assert_array_equal(c_box.domain, c_rows.domain)
    np.testing.assert_array_equal(c_box.stay, c_rows.stay)


def test_generalized_buchi_refuses_bad_input():
    a = _Ring(4)
    with pytest.raises(ValueError, match="targets"):
        generalized_buchi(a, np.zeros((1, 3), bool))
    with pytest.raises(ValueError, match="safe"):
        generalized_buchi(a, np.ones(4, bool), np.ones(3, bool))


# ----------------------------------------------------------------------------- reproduction


@pytest.fixture(scope="module")
def patrol():
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        yield importlib.import_module("tac2017_reissig_patrol")
    finally:
        sys.path.remove(str(ROOT / "reproductions"))


@pytest.mark.slow
def test_reissig_patrol_reproduction(patrol):
    """Sec. IX-A: the patrol problem is solvable with L(u) and unsolvable with sup_u L(u);
    the closed loop from (0.4, 0.4, 0) avoids the obstacles and visits both targets."""
    abst, ctrl, row = patrol.run("L(u)", lambda: patrol.reissig_abstraction(False))
    assert row["solvable"] and row["winning"] == 65114 and row["free"] == 65345
    assert abs(row["transitions"] / 37266181 - 1) < 0.01  # source: 37 266 181
    xs, visits = patrol.closed_loop(abst, ctrl)
    assert patrol.hits_obstacle(xs) == 0 and min(visits) >= 1
    del abst, ctrl
    _, ctrl_sup, row_sup = patrol.run("sup L", lambda: patrol.reissig_abstraction(True))
    assert not row_sup["solvable"] and row_sup["winning"] == 0
