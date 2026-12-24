"""Tests of ddma.methods.adaptive_sequences (Girard and Gössler 2020)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from ddma.core import Box
from ddma.methods.adaptive_sequences import (
    SwitchingRule,
    adaptive_safety_controller,
    adaptive_sequences,
)
from ddma.methods.input_sequences import build_sequence_model
from ddma.methods.switched_symbolic import affine_flow, switched_certificate

A = [np.array([[-1.0, 0.5], [0.0, -1.2]]), np.array([[-0.8, 0.0], [0.4, -1.0]])]
B = [np.array([1.0, 0.0]), np.array([-1.0, 0.5])]
TAU = 0.7
FLOWS = [affine_flow(a, b, TAU) for a, b in zip(A, B)]
CERT = switched_certificate(A, P=np.array([[1.0, 0.2], [0.2, 1.5]]))


def model(n1=2, n2=6, flows=FLOWS, cert=CERT, xs=(0.1, 0.2)):
    return adaptive_sequences(flows, cert, xs, min_depth=n1, max_depth=n2, tau=TAU, exact_flow=True)


def by_definition(m, safe, avoid, rule, start, coarsest):
    """reach(T^#) or reach(T^natural) of the source, from the whole model."""
    M, n1, n2 = m.n_modes, m.min_depth, m.max_depth
    rows = np.atleast_2d(start) if start is not None else None
    W = [(k, s) for k in range(n1, n2 + 1) for s in range(M**k)]
    good = {}
    for k, s in W:
        x, h = m.point(k, s), m.halfwidths(k)
        ok = np.all(x - h >= safe.lo) and np.all(x + h <= safe.hi)
        good[k, s] = ok and not any(np.all(x + h >= b.lo) and np.all(x - h <= b.hi) for b in avoid)
    Q = range(len(rule.next_state))
    star = {(k, s, q) for k, s in W for q in Q if good[k, s]}

    def nexts(z):
        k, s, q = z
        for p in range(1, M + 1):
            if rule.next_state[q][p - 1] >= 0:
                for l in range(n1, min(k + 1, n2) + 1):  # noqa: E741
                    yield p, (*m.successor(k, s, p, l), rule.next_state[q][p - 1])

    while True:
        new = {z for z in star if any(t in star for _, t in nexts(z))}
        if new == star:
            break
        star = new

    def top(z):
        k, s, q = z
        return not any((j, s % M**j, q) in star for j in range(n1, k))

    sharp = {z for z in star if top(z)}
    first = {
        z for z in sharp
        if z[2] == rule.start and (rows is None or any(m.related(z[0], z[1], x) for x in rows))
    }  # fmt: skip
    seen, todo, moves = set(first), list(first), {}
    while todo:
        z = todo.pop()
        go = {p: t for p, t in nexts(z) if t in sharp}
        if coarsest:
            low = min(t[0] for t in go.values())
            go = {p: t for p, t in go.items() if t[0] == low}
        moves[z] = go
        for t in go.values():
            if t not in seen:
                seen.add(t)
                todo.append(t)
    return first, moves


def cases():
    any_mode = SwitchingRule(((0, 0),))
    alternate = SwitchingRule.allowed_pairs([[0, 1], [1, 1]])
    count = SwitchingRule(((1, 0), (2, 0), (-1, 0)))
    for side, rule in itertools.product((0.62, 0.7, 0.8, 0.9, 1.1), (any_mode, alternate, count)):
        yield Box([-side, -side], [side, side]), (), rule, None
        yield Box([-2 * side, -side], [side, side]), (), rule, [[0.3, 0.1], [-0.4, 0.2]]
    for rule in (any_mode, count):
        yield Box([-3, -3], [3, 3]), (Box([-0.35, 0.05], [-0.2, 0.15]),), rule, None


@pytest.mark.parametrize("coarsest", [True, False])
def test_search_finds_the_sets_of_the_definitions(coarsest):
    m = model()
    sizes = set()
    for safe, avoid, rule, start in cases():
        c = adaptive_safety_controller(m, safe, avoid, rule=rule, start=start, coarsest=coarsest)
        first, moves = by_definition(m, safe, avoid, rule, start, coarsest)
        assert set(c.starts) == first
        assert c.moves == moves
        sizes.add((len(moves), c.lengths))
    assert len(sizes) > 8  # the cases differ, some need longer sequences
    assert any(n and ls[1] > ls[0] for n, ls in sizes)


def test_relation_radii_and_nesting():
    """Thm. 2 and Lemma 1 on random states, for every transition."""
    m = model()
    rng = np.random.default_rng(0)
    L = np.linalg.inv(np.linalg.cholesky(CERT.P[0])).T
    for _ in range(300):
        k = int(rng.integers(2, 7))
        s = int(rng.integers(2**k))
        d = rng.normal(size=2)
        x = m.point(k, s) + m.radius(k) * (1 - 1e-9) * L @ (d / np.linalg.norm(d))
        assert m.related(k, s, x)
        assert all(m.related(j, s % 2**j, x) for j in range(2, k))
        for p in (1, 2):
            y = FLOWS[p - 1](x[None])[0]
            for length in range(2, min(k + 1, 6) + 1):
                assert m.related(*m.successor(k, s, p, length), y)


def test_points_are_those_of_the_fixed_length_model():
    m = model(3, 5)
    fixed = build_sequence_model(FLOWS, CERT, [0.1, 0.2], depth=5, tau=TAU)
    assert np.allclose([m.point(5, s) for s in range(32)], fixed.points, atol=1e-13)
    assert m.sequence(5, 11) == tuple(fixed.sequence(11)[0])
    three = build_sequence_model(FLOWS, CERT, [0.1, 0.2], depth=3, tau=TAU)
    assert m.gap == pytest.approx(three.gap)
    assert m.radius(3) == pytest.approx(three.eps * CERT.alpha_lo)
    assert m.n_states == 8 + 16 + 32


def test_plan_keeps_real_runs_safe_and_follows_the_rule():
    m = model()
    safe = Box([-0.8, -0.8], [0.8, 0.8])
    rule = SwitchingRule(((1, 0), (2, 0), (-1, 0)))  # at most two times mode 1 in a row
    x0 = np.array([0.3, 0.1])
    c = adaptive_safety_controller(m, safe, rule=rule, start=x0)
    assert c.contains(x0)[0]
    assert c.guarantee.status == "published"
    plan = c.plan(x0, 60, choose=lambda z, modes: min(modes))
    assert "111" not in "".join(map(str, plan))
    x = x0
    for p in plan:
        x = FLOWS[p - 1](x[None])[0]
        assert np.all(np.abs(x) <= 0.8)
    assert not c.contains([5.0, 5.0])[0]
    with pytest.raises(ValueError, match="start sequence"):
        c.plan([5.0, 5.0], 3)


def test_measured_states_and_one_start():
    m = model()
    safe = Box([-0.8, -0.8], [0.8, 0.8])
    c = adaptive_safety_controller(m, safe)
    rng = np.random.default_rng(3)
    X = rng.uniform(-1, 1, (400, 2))
    slow = [any(m.related(z[0], z[1], x) for z in c.starts) for x in X]
    assert c.contains(X).tolist() == slow and 0 < sum(slow) < 400
    x = X[np.flatnonzero(slow)]
    for _ in range(40):  # measure again at every step
        u = c.safe_input(x)[:, 0]
        assert np.all(np.isfinite(u))
        x = np.where((u == 1)[:, None], FLOWS[0](x), FLOWS[1](x))
        assert np.all(np.abs(x) <= 0.8)
    assert np.isnan(c.safe_input([[5.0, 5.0], [np.nan, 0.0]])).all()
    one = adaptive_safety_controller(m, safe, start=X[slow][:3], one_start=True)
    assert 1 <= len(one.starts) <= 3 and one.contains(X[slow][:3]).all()
    assert set(one.moves) <= set(c.moves) or one.n_states < c.n_states
    two = SwitchingRule(((1, 0), (-1, 0)))
    with pytest.raises(ValueError, match="memory"):
        adaptive_safety_controller(m, safe, rule=two).safe_input(X)


def test_record_of_the_controlled_part():
    from ddma.core import DiscreteTimeSystem, FiniteSet

    m = model()
    c = adaptive_safety_controller(m, Box([-0.8, -0.8], [0.8, 0.8]))
    part = c.controlled_part()
    assert part.n_states == c.n_states and len(set(part.radii)) > 1
    X = Box([-1, -1], [1, 1])

    def step(x, u, w):
        return np.where(u == 1, FLOWS[0](x), FLOWS[1](x))

    rec = part.as_abstraction(DiscreteTimeSystem(step, X, FiniteSet([[1.0], [2.0]])))
    assert rec.guarantees[0].status == "published"
    R = rec.relation.witness
    rng = np.random.default_rng(1)
    for x in rng.uniform(-0.8, 0.8, (20, 2)):
        near = {i for i, z in enumerate(part.states) if m.related(z[0], z[1], x)}
        assert set(R.related(x)) == near
        assert all(R.contains(x, i) == (i in near) for i in range(part.n_states))
    assert np.allclose(R.halfwidths([3])[0], m.halfwidths(part.states[3][0]))
    # every move from every related pair ends in a related pair
    for x in rng.uniform(-0.8, 0.8, (20, 2)):
        for i in R.related(x):
            for p in np.flatnonzero(part.successor[i] >= 0):
                assert R.contains(FLOWS[p](x[None])[0], part.successor[i, p])


def printed_explore(m, safe, starts, fix_unsafe=False, fix_todo=False):
    """Algorithms 1 and 2 of the source as printed (coarse = false), or with the corrections."""
    M, n1, n2 = m.n_modes, m.min_depth, m.max_depth
    good, u1, u2 = set(), set(), set()

    def coarser(z):
        return {(j, z[1] % M**j) for j in range(n1, z[0] + 1)}

    def explore(z, path):
        if z in good or z in path:
            return True
        if z in u1 or coarser(z) & u2:
            return False
        x, h = m.point(*z), m.halfwidths(z[0])
        if not (np.all(x - h >= safe.lo) and np.all(x + h <= safe.hi)):
            if np.any(x + h < safe.lo) or np.any(x - h > safe.hi):
                u2.add(z)
            elif fix_unsafe:
                u1.add(z)
            return False
        found = refine = False
        todo = {
            m.successor(*z, p, n) for p in range(1, M + 1) for n in range(n1, min(z[0] + 1, n2) + 1)
        }
        todo = {t for t in todo if (fix_todo or t not in u1) and not coarser(t) & u2}
        while todo:
            level = [t for t in todo if not (coarser(t) - {t}) & todo]
            refine = False
            for t in sorted(level):
                todo.discard(t)
                if explore(t, path | {z}):
                    todo = {r for r in todo if t not in coarser(r)}
                    good.add(z)
                    found = True
                elif coarser(t) & u2:
                    todo = {r for r in todo if t not in coarser(r)}
                elif t in u1:
                    refine = True
        if not found:
            (u1 if refine else u2).add(z)
        return found

    todo = list(starts)
    first = set()
    while todo:
        z = todo.pop()
        if explore(z, frozenset()):
            first.add(z)
        elif z[0] < n2 and not coarser(z) & u2:
            todo += [(z[0] + 1, p * M ** z[0] + z[1]) for p in range(M)]
    return first


def test_the_printed_algorithm_can_miss_start_states():
    """The counts of the R-0150 page, "Corrections of the search algorithm"."""
    m = model()
    count = {"ours": 0, (False, False): 0, (True, False): 0, (True, True): 0}
    for a, c in itertools.product(np.linspace(0.5, 1.1, 41), (1, 1.4)):
        safe = Box([-c * a, -a], [a, a])
        ours = {z[:2] for z in adaptive_safety_controller(m, safe, coarsest=False).starts}
        count["ours"] += len(ours)
        for fixes in ((False, False), (True, False), (True, True)):
            found = printed_explore(m, safe, [(2, s) for s in range(4)], *fixes)
            assert found <= ours
            count[fixes] += len(found)
    assert count == {"ours": 905, (False, False): 700, (True, False): 865, (True, True): 905}


def test_long_sequences_and_an_equilibrium():
    slow = [lambda X: 0.985 * X + 0.015, lambda X: 0.985 * X - 0.015]
    c = switched_certificate([0.985 * np.eye(1)] * 2, P=np.eye(1), time="discrete")
    m = adaptive_sequences(slow, c, [0.0], min_depth=4, max_depth=300)
    ctrl = adaptive_safety_controller(m, Box([-0.2], [0.2]), start=[[0.0]], one_start=True)
    assert ctrl.lengths[1] > 64  # numbers beyond 64 bits
    x = np.zeros((1, 1))
    for p in ctrl.plan([0.0], 400):
        x = slow[p - 1](x)
        assert abs(x[0, 0]) <= 0.2
    # the source state is an equilibrium of every mode: gap 0
    c = switched_certificate([0.5 * np.eye(1)], P=np.eye(1), time="discrete")
    m = adaptive_sequences([lambda X: 0.5 * X], c, [0.0], min_depth=1, max_depth=2)
    ctrl = adaptive_safety_controller(m, Box([-1], [1]))
    half = ctrl.controlled_part().relation().witness.halfwidths()
    assert np.array_equal(half, np.zeros_like(half)) and ctrl.contains([[0.0]])[0]


@pytest.mark.parametrize("shift", [0.0, 1e6])
def test_start_states_on_the_edge_are_found_again(shift):
    flows = [lambda X, f=f: f(X - shift) + shift for f in FLOWS]
    m = model(flows=flows, xs=(0.1 + shift, 0.2 + shift))
    safe = Box([shift - 1.1] * 2, [shift + 1.1] * 2)
    L = np.linalg.inv(np.linalg.cholesky(CERT.P[0])).T
    n = 0
    for k, s, _ in adaptive_safety_controller(m, safe).starts:
        for angle in np.linspace(0, 6, 40):
            x = m.point(k, s) + m.radius(k) * L @ [np.cos(angle), np.sin(angle)]
            ctrl = adaptive_safety_controller(m, safe, start=x, one_start=True)
            if ctrl.starts:
                assert len(ctrl.plan(x, 2)) == 2
                n += 1
    assert n > 20


def test_status_and_region():
    assert model(2, 4).is_published() and not model(1, 4).is_published()
    box = Box([-1.0], [1.0])
    c = switched_certificate(
        [(np.array([[0.4]]), np.array([[0.6]]))], P=np.eye(1), time="discrete", region=box
    )
    with pytest.raises(ValueError, match="region"):
        adaptive_sequences([lambda X: 0.5 * X], c, [0.0], min_depth=1, max_depth=2)


def test_refusals():
    with pytest.raises(ValueError, match="min_depth"):
        model(0, 3)
    with pytest.raises(ValueError, match="min_depth"):
        model(4, 3)
    with pytest.raises(ValueError, match="max_states"):
        adaptive_sequences(FLOWS, CERT, [0, 0], min_depth=8, max_depth=9, tau=TAU, max_states=100)
    with pytest.raises(ValueError, match="common"):
        two = switched_certificate(A, P=[np.eye(2), np.diag([1.0, 1.1])])
        model(cert=two)
    m = model()
    with pytest.raises(ValueError, match="numbers of modes"):
        adaptive_safety_controller(m, Box([-1, -1], [1, 1]), rule=SwitchingRule(((0,),)))
    with pytest.raises(ValueError, match="dimensions"):
        adaptive_safety_controller(m, Box([-1], [1]))
    with pytest.raises(ValueError, match="max_explored"):
        adaptive_safety_controller(m, Box([-0.7, -0.7], [0.7, 0.7]), max_explored=3)
    with pytest.raises(ValueError):
        SwitchingRule(((0, 3),))
    with pytest.raises(ValueError):
        SwitchingRule.without_modes(2, [3])


def test_a_rule_without_a_way_on_wins_nowhere():
    c = adaptive_safety_controller(
        model(), Box([-9, -9], [9, 9]), rule=SwitchingRule(((1, 1), (-1, -1)))
    )
    assert c.starts == () and c.moves == {} and c.lengths is None
