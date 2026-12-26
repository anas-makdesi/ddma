"""Promises found by search (core part 14a, R-0240), against brute force and against the numbers of
Eqtami and Girard 2019 and Saoud, Girard and Fribourg 2021."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.core import (
    Box,
    Contract,
    LinearCoupling,
    LinearSystem,
    Promise,
    falsify_contracts,
    interconnect,
)
from ddma.methods.promise_control import control_part
from ddma.methods.promise_search import PromiseFamily, _Parts, find_promises, one_pass

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproductions"))

SWAP = LinearCoupling([[0, 1], [1, 0]])


def I(a):  # noqa: E743 - an interval
    return Box([-a], [a])


def part(a, c, u, goal=1.0, d=0.0):  # x+ = a x + u + c (what arrives) + d
    E = [[c, 1.0]] if d else [[c]]
    W = Box([-goal, -d], [goal, d]) if d else I(goal)
    return LinearSystem([[a]], [[1.0]], E=E, state_space=I(goal), input_space=I(u), disturbance=W)


def points(u, n):
    return np.linspace(-u, u, n)[:, None]


@pytest.fixture(scope="module")
def pair():
    """The example of the design: x_i+ = 1.2 x_i + 0.3 x_j + u_i, |u_i| <= 0.4, goal |x_i| <= 1."""
    p = part(1.2, 0.3, 0.4)
    return interconnect([p, p], reads="state", disturbance_coupling=SWAP)


def search(net, **k):
    return find_promises(net, [I(1)] * 2, [points(0.4, 81)] * 2, cells=200, **k)


# ------------------------------------------------------------------------------ the example


def test_equal_shares_and_weights(pair):
    r = search(pair)
    assert r.found and r.report.proven and r.shares == (0.8, 0.8)  # 1.2 s + 0.3 s - 0.4 <= s
    assert falsify_contracts(r.closed_network(), runs=20, steps=50) is None
    assert search(pair, weights=[2, 1]).shares == (1.0, 0.5)
    assert search(pair, weights=[1, 2]).shares == (0.5, 1.0)
    # a very small promise needs room too: the other part moves it by up to 0.3
    F = PromiseFamily.scaled(I(1), 200)
    P = _Parts(pair, [F, F], [points(0.4, 81)] * 2, None, [(), ()], 1, "time")
    assert not P.keeps(0, (F.shares.index(0.1), 19)) and P.keeps(0, (F.shares.index(0.35), 19))
    small = search(pair, prefer="small")
    assert small.found and small.shares == (0.05, 0.05) and small.smallest == small.sizes


def test_growing_all_promises_at_once_breaks_them(pair):
    """From (0.5, 0.5) each part could grow to 1 alone, but (1, 1) is not valid."""
    F = PromiseFamily.scaled(I(1), 200)
    P = _Parts(pair, [F, F], [points(0.4, 81)] * 2, None, [(), ()], 1, "time")
    half, full = F.shares.index(0.5), len(F.shares) - 1
    assert P.keeps(0, (half, half)) and P.keeps(0, (full, half)) and P.keeps(1, (half, full))
    assert not P.keeps(0, (full, full))
    assert P.grow((half, half)) == (full, half)  # one at a time, checked again


def test_one_pass(pair):
    r = one_pass(pair, [I(1)] * 2, [points(0.4, 81)] * 2, cells=200)
    assert r.found and r.promises[0].hi[0] == 1
    good = r.controllers[0].winning
    lo, hi = r.controllers[0].grid.cell_boxes(np.flatnonzero(good))
    assert 0.48 < hi.max() <= 0.5 + 1e-9  # 1.2 s + 0.3 - 0.4 <= s: s <= 0.5
    # a stronger disturbance: one pass fails, the search does not
    p = part(1.2, 0.5, 0.4)
    net = interconnect([p, p], reads="state", disturbance_coupling=SWAP)
    r = one_pass(net, [I(1)] * 2, [points(0.4, 81)] * 2, cells=200)
    assert not r.found and "smaller promises" in r.reason
    r = search(net)
    assert r.found and r.shares == (0.55, 0.55)  # 1.7 s - 0.4 <= s: s <= 0.571


def test_nothing_to_find(pair):
    p = part(1.2, 0.3, 0.4, d=0.45)  # the disturbance is stronger than the input
    F = np.zeros((4, 2))
    F[0, 1] = F[2, 0] = 1
    G = np.zeros((4, 2))
    G[1, 0] = G[3, 1] = 1
    net = interconnect(
        [p, p],
        reads="state",
        disturbance_coupling=LinearCoupling(F, G),
        disturbance=Box([-0.45] * 2, [0.45] * 2),
    )
    r = search(net)
    assert not r.found and r.shares is None and "no choice among these sizes" in r.reason
    assert r.report is None and r.promises == []


# ------------------------------------------------------------------------------ brute force


def random_net(rng, n):
    parts, rows = [], np.zeros((n, n))
    for i in range(n):
        a, u, d = rng.uniform(0.3, 1.5), rng.uniform(0.2, 0.9), rng.uniform(0, 0.25)
        parts.append(part(a, 1.0, u, d=max(d, 0.01)))
        rows[i] = rng.uniform(-0.5, 0.5, n) * (rng.random(n) < 0.7)
        rows[i, i] = 0
    F, G = np.zeros((2 * n, n)), np.zeros((2 * n, n))
    F[::2] = rows
    G[1::2] = np.eye(n)
    d = np.array([p.disturbance.support.box_hull().hi[1] for p in parts])
    net = interconnect(
        parts,
        reads="state",
        disturbance_coupling=LinearCoupling(F, G),
        disturbance=Box(-d, d),
    )
    return net, [points(p.input_space.hi[0], 9) for p in parts]


@pytest.mark.parametrize("with_starts", [False, True])
def test_against_all_choices(with_starts):
    """All size vectors of small random networks: the search finds the smallest valid one, the
    best equal share and a choice in which no part can grow alone. It fails only if there is
    none."""
    rng, seen = np.random.default_rng(1), {"none": 0, "whole": 0, "between": 0}
    for trial in range(40):
        n = 2 + trial % 2
        net, inputs = random_net(rng, n)
        m = 6 if n == 2 else 4
        w = rng.choice([1.0, 2.0], n)
        starts = [I(0.1)] * n if with_starts else None
        k = {"cells": 24, "sizes": m, "starts": starts}
        r = find_promises(net, [I(1)] * n, inputs, weights=w, **k)
        F = PromiseFamily.scaled(I(1), 24, sizes=m)
        P = _Parts(net, [F] * n, inputs, starts, [()] * n, 1, "time")
        every = itertools.product(range(m), repeat=n)
        valid = {s for s in every if all(P.keeps(i, s) for i in range(n))}
        if not valid:
            assert not r.found and r.sizes is None
            seen["none"] += 1
            continue
        least = tuple(np.min(list(valid), axis=0))
        assert least in valid and r.smallest == least  # componentwise smallest, itself valid
        v = w / w.max()

        def share(s, v=v, F=F):
            return min(F.shares[k] / x for k, x in zip(s, v))

        assert r.found and r.sizes in valid
        # shares above the weight do not count: more than the whole goal cannot be asked for
        assert min(share(r.sizes), 1) == pytest.approx(min(max(map(share, valid)), 1))
        for i, k_ in itertools.product(range(n), range(m)):
            assert k_ <= r.sizes[i] or (*r.sizes[:i], k_, *r.sizes[i + 1 :]) not in valid
        seen["whole" if min(r.sizes) == m - 1 else "between"] += 1
    assert seen["none"] >= 3 and seen["between"] >= 5


def test_equal_parts_share_their_controllers(pair):
    n = 12
    p = pair.components[0]
    F = np.roll(np.eye(n), 1, axis=1)
    ring = interconnect([p] * n, reads="state", disturbance_coupling=LinearCoupling(F))
    goals, inputs = [I(1)] * n, [points(0.4, 81)] * n
    r = find_promises(ring, goals, inputs, cells=200, prefer="small", starts=[I(0.3)] * n)
    assert r.found and r.checks <= 20
    assert set(r.shares) == {r.shares[0]}


# ------------------------------------------------------------------------------ other forms


def test_reading_a_neighbour_helps():
    """x_i+ = x_i + x_j + u_i, |u_i| <= 0.5: with x_j in view the input can cancel it."""
    p = part(1.0, 1.0, 0.5)
    net = interconnect([p, p], names=["a", "b"], reads="state", disturbance_coupling=SWAP)
    k = {"cells": 40, "sizes": 10, "slices": 20}
    assert not find_promises(net, [I(1)] * 2, [points(0.5, 41)] * 2, **k).found
    r = find_promises(net, [I(1)] * 2, [points(0.5, 41)] * 2, sees={"a": ["b"], "b": ["a"]}, **k)
    assert r.found and r.shares == (0.5, 0.5)
    assert falsify_contracts(r.closed_network(), runs=30, steps=60) is None
    c = r.controllers[0]
    with pytest.raises(ValueError, match="give w"):
        c.act(c.initial, [0.0])
    # the input answers the neighbour
    assert c.act(c.initial, [0.0], [0.49])[0][0] <= 0 <= c.act(c.initial, [0.0], [-0.49])[0][0]


def test_seen_slices_cover_every_value():
    """Every allowed input of a controller that reads keeps the promise, checked on points."""
    p, rng = part(1.0, 1.0, 0.5), np.random.default_rng(0)
    c = control_part(
        p, Contract(I(0.5), disturbances=I(0.5)), 20, points(0.5, 21), X=I(0.5), sees=[0]
    )
    assert c.covers(I(0.5))
    x, w = rng.uniform(-0.5, 0.5, (2, 2000))
    for a, b in zip(x, w):
        row = c.allowed(0, 0, c.slab_of([b]))[int(c.grid.index_of(np.array([[a]]))[0])]
        assert row.any() and np.all(np.abs(a + b + c.inputs[row]) <= 0.5 + 1e-12)
    with pytest.raises(ValueError, match="cover all"):
        control_part(p, Contract(I(1)), 5, points(0.5, 3), sees=[0], slices=[[-0.5, 0.5]])
    with pytest.raises(ValueError, match="different coordinates"):
        control_part(p, Contract(I(1)), 5, points(0.5, 3), sees=[1])


def test_equal_parts_with_different_slices_do_not_share_a_controller():
    """Two equal parts read neighbours whose goals differ, so their slices differ. Now both
    neighbours promise the same, but the coarse slices are too coarse. The answer must not depend
    on which part is asked first."""
    p, small, large = part(1.0, 1.0, 0.5), part(0.5, 1.0, 0.5), part(0.5, 1.0, 0.5, goal=2.0)
    F = np.zeros((4, 4))
    F[0, 2] = F[1, 3] = 1
    net = interconnect([p, p, small, large], reads="state", disturbance_coupling=LinearCoupling(F))
    one, two = PromiseFamily.scaled(I(1), 20, sizes=5), PromiseFamily.scaled(I(2), 20, sizes=10)
    sizes, answers = (1, 1, 1, 1), []  # all promise 0.4
    for order in ((0, 1), (1, 0)):
        P = _Parts(
            net, [one, one, one, two], [points(0.5, 41)] * 4, None, [[2], [3], [], []], 3, "time"
        )
        assert P.received(0, sizes).hi == P.received(1, sizes).hi == 0.4
        got = {i: P.keeps(i, sizes) for i in order}
        answers.append((got[0], got[1]))
    assert answers == [(True, False)] * 2


def test_timetables_can_be_searched_too():
    """Two rooms, x+ = 0.9 x + 0.1 (other) + u + weather, from 5 degrees off. The list holds the
    timetables "r degrees closer every minute"; the smallest valid one is the fastest."""
    rates = [0.5, 0.45, 0.4, 0.35, 0.3, 0.2]
    tables = [Promise.timetable([I(5 - r * k) for k in range(9)]) for r in rates]
    shares = [(k + 1) / len(rates) for k in range(len(rates))]
    F = PromiseFamily(tables, [400] * len(rates), shares)
    room = LinearSystem(
        [[0.9]],
        [[1.0]],
        E=[[0.1, 1.0]],
        state_space=I(5),
        input_space=I(0.5),
        disturbance=Box([-5, -0.1], [5, 0.1]),
    )
    couple = LinearCoupling([[0, 1], [0, 0], [1, 0], [0, 0]], [[0, 0], [1, 0], [0, 0], [0, 1]])
    net = interconnect(
        [room, room],
        reads="state",
        disturbance_coupling=couple,
        disturbance=Box([-0.1] * 2, [0.1] * 2),
    )
    r = find_promises(net, [F, F], [points(0.5, 21)] * 2, prefer="small")
    # the heater gives 0.5, the weather takes 0.1: 0.4 is the limit, the cells need a little more
    assert r.found and r.sizes == (3, 3)
    assert falsify_contracts(r.closed_network(), runs=20, steps=20) is None


def test_parts_with_several_coordinates():
    """A cart that is pushed (position, speed) next to a scalar part."""
    cart = LinearSystem(
        [[1.0, 0.2], [0.0, 1.0]],
        [[0.02], [0.2]],
        E=[[0.0], [0.05]],
        state_space=Box([-1, -1], [1, 1]),
        input_space=I(2.0),
        disturbance=I(1),
    )
    other = LinearSystem(
        [[0.5]],
        [[1.0]],
        E=[[0.2, 0.1]],
        state_space=I(1),
        input_space=I(0.2),
        disturbance=Box([-1, -1], [1, 1]),
    )
    F = np.zeros((3, 3))
    F[0, 2] = F[1, 0] = F[2, 1] = 1
    net = interconnect(
        [cart, other],
        names=["cart", "other"],
        reads="state",
        disturbance_coupling=LinearCoupling(F),
    )
    goals, inputs = [Box([-1, -1], [1, 1]), I(1)], [points(2.0, 21), points(0.2, 5)]
    r = one_pass(net, goals, inputs, cells=[[20, 20], 20])
    assert r.found and 0.3 < r.controllers[0].winning.mean() < 1
    r = find_promises(
        net,
        goals,
        inputs,
        cells=[[20, 20], 20],
        sizes=5,
        starts=[Box([-0.2] * 2, [0.2] * 2), I(0.1)],
    )
    assert r.found and falsify_contracts(r.closed_network(), runs=10, steps=40) is None


# ------------------------------------------------------------------------------ wrong input


def test_families_and_wrong_input(pair):
    F = PromiseFamily.layers(Box([0, 0], [10, 6]), [10, 6])
    assert [P.lo.tolist() for P in F.promises] == [[2, 2], [1, 1], [0, 0]]
    assert F.cells == ([6, 2], [8, 4], [10, 6]) and F.shares[-1] == 1
    F = PromiseFamily.scaled(Box([0], [4]), 10, centre=[1], sizes=4)
    assert [(P.lo[0], P.hi[0]) for P in F.promises][:2] == [(0.75, 1.75), (0.5, 2.5)]
    with pytest.raises(ValueError, match="inside the next"):
        PromiseFamily([I(1), I(0.5)], [4, 4], [0.5, 1])
    with pytest.raises(ValueError, match="shares must grow"):
        PromiseFamily([I(0.5), I(1)], [4, 4], [1, 0.5])
    with pytest.raises(ValueError, match="boxes and timetables"):
        PromiseFamily([Promise.deadline(I(0.5), 3, before=I(1))], [4], [1])
    with pytest.raises(ValueError, match="bounded"):
        PromiseFamily.scaled(Box([0], [np.inf]), 4)
    inputs = [points(0.4, 5)] * 2
    with pytest.raises(ValueError, match="positive weight"):
        find_promises(pair, [I(1)] * 2, inputs, cells=5, weights=[1, 0])
    with pytest.raises(ValueError, match="prefer"):
        find_promises(pair, [I(1)] * 2, inputs, cells=5, prefer="best")
    with pytest.raises(ValueError, match="one goal per part"):
        find_promises(pair, [I(1)], inputs, cells=5)
    with pytest.raises(ValueError, match="unknown parts"):
        find_promises(pair, [I(1)] * 2, inputs, cells=5, sees={"kitchen": []})
    with pytest.raises(ValueError, match="not in its input set"):
        find_promises(pair, [I(1)] * 2, [points(2.0, 5)] * 2, cells=5)
    fed_back = interconnect(
        pair.components,
        reads="state",
        disturbance_coupling=SWAP,
        input_coupling=LinearCoupling(5 * np.eye(2), np.eye(2)),
        input_space=Box([-0.4] * 2, [0.4] * 2),
    )
    with pytest.raises(ValueError, match="choose its own input"):
        find_promises(fed_back, [I(1)] * 2, inputs, cells=5)
    with pytest.raises(ValueError, match="cells of every part"):
        find_promises(pair, [I(1)] * 2, inputs)


# ---------------------------------------------------------------------------------- papers


def test_eqtami_girard_two_rooms():
    import ecc2019_eqtami as m

    F = m.families()
    r = find_promises(m.rooms(), F, [m.HEAT] * 2, prefer="small")
    assert r.found
    assert m.delta(F, 0, r.sizes[0]) == pytest.approx(-1.3750, abs=1e-9)
    assert m.delta(F, 1, r.sizes[1]) == pytest.approx(-1.3620, abs=1e-9)
    # the promises are really the smallest sets: one layer less is not valid for either room
    small = [
        PromiseFamily(f.promises[: k + 1], f.cells[: k + 1], f.shares[: k + 1])
        for f, k in zip(F, r.sizes)
    ]
    for i in range(2):
        cut = [
            f if j != i else PromiseFamily(f.promises[:-1], f.cells[:-1], f.shares[:-1])
            for j, f in enumerate(small)
        ]
        assert not find_promises(m.rooms(), cut, [m.HEAT] * 2, prefer="small").found


@pytest.fixture(scope="module")
def saoud():
    import tac2021_saoud

    return tac2021_saoud


def test_saoud_table_ii(saoud):
    C, PD, TD, pd, td = saoud.table_ii()
    assert round(100 * C.mean()) == 99 and td.mean() == 0  # as printed
    assert pd.mean() == pytest.approx(0.8304, abs=0.002)  # printed: 98 %
    assert np.all(pd <= C)  # a controller that sees more loses nothing
    # neighbours that always heat at least 0.2: as good as seeing all, 98.6 %
    assert np.array_equal(saoud.table_ii(0.2)[3], C)


def test_saoud_rooms_one_pass_fails_and_the_search_works(saoud):
    net, goals = saoud.held_rooms(), [Box([lo], [hi]) for lo, hi in saoud.GOALS]
    heat = [np.linspace(0, 0.6, 13)[:, None]] * 4
    assert not one_pass(net, goals, heat, cells=50).found
    r = find_promises(net, goals, heat, cells=50, sizes=20)
    assert r.found and min(r.shares) == pytest.approx(0.9)
    assert falsify_contracts(r.closed_network(), runs=5, steps=60) is None


def test_saoud_vehicles(saoud):
    D, V, won = saoud.drive([2.0] * 6 + [3.5] * 4, seconds=60)
    assert all(0.7 < s < 1 for s in won.values())
    assert D.min() >= 10 and V.min() >= 0 and V.max() <= 15
