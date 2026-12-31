"""Announced changes of the mode (Liu and Ozay 2019): promises, sets, controller (R-0409)."""

import itertools
import json
import math
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

import ddma
from ddma.core import (
    Box,
    DiscreteTime,
    ExplicitTransitions,
    Frame,
    LinearSystem,
    Polytope,
    PreviewAutomaton,
    PreviewBroken,
    PreviewPhase,
    SwitchedSystem,
    Uncertainty,
)
from ddma.methods.preview_control import NoSafeInput, _same_reading, preview_safe_sets

NONE = Box(np.zeros(0), np.zeros(0))


def model(table):
    """``table[q][p]``: the successors (an empty list: input not enabled)."""
    n, k = len(table), len(table[0])
    rows = [table[q][p] for q in range(n) for p in range(k)]
    enabled = np.array([bool(r) for r in rows]).reshape(n, k)
    return ExplicitTransitions(
        enabled, np.cumsum([0] + [len(r) for r in rows]), np.concatenate(rows).astype(int)
    )


# --------------------------------------------------------------------------------- the promises


def test_preview_automaton_reads_names_numbers_and_ranges():
    P = PreviewAutomaton(
        ["flat", "hill", "end"], {("hill", "flat"): 0, (0, 1): (2, math.inf), (1, 2): 3}, [1, 4, 1]
    )
    assert P.targets("hill") == (0, 2) and P.targets("end") == ()
    assert P.least_notice("flat", "hill") == 2
    assert P.least_stay("flat") == 2  # the notice comes after the last change
    assert P.least_stay("hill") == 4 and P.least_stay("end") == math.inf
    assert set(P.without_notice().notice.values()) == {(0, 0)}
    assert pickle.loads(pickle.dumps(P)).to_dict() == P.to_dict()


@pytest.mark.parametrize(
    "notice, stay",
    [
        ({(0, 0): 1}, 1),
        ({(0, 1): -1}, 1),
        ({(0, 1): 1.5}, 1),
        ({(0, 1): (3, 2)}, 1),
        ({(0, 1): 1}, 0),
        ({(0, 1): math.inf}, 1),
        ({(0, 1): 1}, math.inf),
        ({(0, 1): 1}, [1, 1, 1]),
        ({(0, 1): math.nan}, 1),
        ({(0, 1): 1, ("0", 1): 2}, 1),
    ],
)
def test_preview_automaton_refuses(notice, stay):
    with pytest.raises(ValueError):
        PreviewAutomaton(2, notice, stay)


def test_watch_follows_a_run():
    w = PreviewAutomaton(2, {(0, 1): (2, 4), (1, 0): 0}, stay=3).watch()
    assert w.see(0) == PreviewPhase(0, 3)
    assert w.see(0, (1, 2)) == PreviewPhase(0, 2, 1, 2)  # exactly the least stay
    assert w.see(0) == PreviewPhase(0, 1, 1, 1)
    assert w.see(1) == PreviewPhase(1, 3)
    assert [w.see(m).left for m in (1, 1, 0)] == [2, 1, 3]
    w.reset()
    assert w.see(1) == PreviewPhase(1, 3)


@pytest.mark.parametrize(
    "seen, words",
    [
        ([(0, None), (1, None)], "not announced"),
        ([(0, (1, 2))], "too early"),
        ([(0, (1, 1))], "promised"),
        ([(0, (1, 5))], "promised"),  # (least, most) was given
        ([(0, (0, 2))], "can't follow"),
        ([(0, (1, 3)), (1, None)], "was announced"),
        ([(0, (1, 3)), (0, None), (0, None), (0, None)], "was announced"),
        ([(0, (1, 3)), (0, (1, 2))], "second notice"),
        ([(1, None), (1, None), (0, None)], "too early"),
        ([(2, None), (0, None)], "can't follow"),
    ],
)
def test_watch_raises_when_a_promise_is_broken(seen, words):
    w = PreviewAutomaton(3, {(0, 1): (2, 4), (1, 0): 0}, stay=3).watch()
    with pytest.raises(PreviewBroken, match=words):
        for s in seen:
            w.see(*s)


@pytest.mark.parametrize("eager", [0.3, 1.0])
def test_sampled_runs_keep_the_promises(eager):
    P = PreviewAutomaton(
        3, {(0, 1): (1, 3), (1, 2): 0, (2, 0): (2, math.inf), (2, 1): (0, 2)}, [1, 2, 4]
    )
    rng = np.random.default_rng(0)
    for _ in range(20):
        w = P.watch()
        modes, notices = P.sample(rng, 60, start=int(rng.integers(3)), eager=eager)
        assert len(modes) == len(notices) == 60
        for m, a in zip(modes, notices):
            w.see(m, a)


# --------------------------------------------------------------- against the game, written out


def game(tables, notice, stay, safe):
    """The winning starts from the definition: a game on (state, mode, age, notice), solved by
    removing losing positions. Nothing of the method is used."""
    n, M = len(tables[0]), len(tables)
    far = max([0, *stay, *(hi for _, hi in notice.values())]) + 1
    after = {m: [j for i, j in notice if i == m] for m in range(M)}

    def news(m, age):
        """What the controller can have heard in mode ``m`` after ``age`` steps in it."""
        yield None
        for j in after[m]:
            lo, hi = notice[m, j]
            for s in range(max(lo, 1), hi + 1):
                if age + s >= stay[m]:
                    yield (j, s)

    def later(m, age, told):
        """The next (mode, age, notice) that the environment can choose."""
        if told and told[1] > 1:
            return [(m, min(age + 1, far), (told[0], told[1] - 1))]
        if told:
            return [(told[0], 0, a) for a in news(told[0], 0)]
        old = min(age + 1, far)
        out = [(m, old, a) for a in news(m, old)]
        for j in after[m]:
            if notice[m, j][0] == 0 and age + 1 >= stay[m]:
                out += [(j, 0, a) for a in news(j, 0)]
        return out

    todo = [(m, 0, a) for m in range(M) for a in news(m, 0)]
    places = set(todo)
    while todo:
        new = [p for p in later(*todo.pop()) if p not in places]
        places.update(new)
        todo += new
    good = {(q, *p) for p in places for q in range(n) if safe[p[0]][q]}
    while True:
        bad = {
            (q, *p)
            for q, *p in good
            if not any(
                row and all((s, *z) in good for s in row for z in later(*p))
                for row in tables[p[0]][q]
            )
        }
        if not bad:
            break
        good -= bad
    return [[all((q, m, 0, a) in good for a in news(m, 0)) for q in range(n)] for m in range(M)]


def random_case(rng):
    n, M = int(rng.integers(3, 7)), int(rng.integers(2, 4))
    tables = [
        [
            [sorted(set(rng.integers(0, n, rng.integers(0, 3)).tolist())) for _ in range(3)]
            for _ in range(n)
        ]
        for _ in range(M)
    ]
    notice = {}
    for i, j in itertools.permutations(range(M), 2):
        if rng.random() < 0.75:
            lo = int(rng.integers(0, 4))
            notice[i, j] = (lo, lo + int(rng.integers(0, 3)))
    safe = [rng.random(n) < 0.85 for _ in range(M)]
    return tables, notice, [int(s) for s in rng.integers(1, 5, M)], safe


@pytest.mark.parametrize("seed", range(6))
def test_largest_sets_on_random_finite_systems(seed):
    rng = np.random.default_rng(seed)
    some = 0
    for _ in range(40):
        tables, notice, stay, safe = random_case(rng)
        P = PreviewAutomaton(len(tables), notice, stay)
        r = preview_safe_sets([model(t) for t in tables], P, safe)
        want = game(tables, notice, stay, safe)
        assert [w.tolist() for w in r.start] == want
        some += 0 < np.sum(want) < np.size(want)
    assert some >= 8  # neither all nor nothing


def test_finite_runs_stay_safe():
    rng = np.random.default_rng(5)
    runs = 0
    while runs < 60:
        tables, notice, stay, safe = random_case(rng)
        P = PreviewAutomaton(len(tables), notice, stay)
        r = preview_safe_sets([model(t) for t in tables], P, safe)
        starts = [(m, q) for m in range(len(tables)) for q in np.flatnonzero(r.start[m])]
        if not starts:
            continue
        runs += 1
        m, q = starts[rng.integers(len(starts))]
        c = r.controller()
        for now, a in zip(*P.sample(rng, 40, start=m, eager=rng.choice([0.4, 1.0]))):
            assert safe[now][q]
            q = rng.choice(tables[now][q][c.step(q, now, a)])


def test_examples_3_and_4_of_the_paper():
    f1 = model([[[0], [1]], [[2], [2]], [[2], [2]]])
    f2 = model([[[2], [2]], [[1], [0]], [[2], [2]]])
    P = PreviewAutomaton(["1", "2"], {(0, 1): 1, (1, 0): 1}, stay=3)
    r = preview_safe_sets([f1, f2], P, np.array([True, True, False]))
    assert [np.flatnonzero(w).tolist() for w in r.start] == [[0], [1]]
    r = preview_safe_sets([f1, f2], P.without_notice(), np.array([True, True, False]))
    assert not np.any(r.start)
    assert r.guarantee is None and "no relation" in r.reason


def test_the_safe_set_of_a_mode_also_counts_while_it_waits():
    """The printed Algorithm 2 forgets it when no change is announced (F-1291): it would call
    state 0 safe in mode 0, where the only move leads to state 1, which is not safe there."""
    go, back = model([[[1]], [[1]]]), model([[[0]], [[0]]])
    P = PreviewAutomaton(2, {(0, 1): 0, (1, 0): 0}, stay=1)
    r = preview_safe_sets([go, back], P, [np.array([True, False]), np.array([True, True])])
    assert not r.start[0].any()


# --------------------------------------------------------------------------------- linear modes


def line(c, u=2.0, w=None):
    """x+ = 2x + u + c (+ w)."""
    extra = {} if w is None else {"E": [[1.0]], "disturbance": Box([-w], [w])}
    return LinearSystem([[2.0]], [[1.0]], Box([-50.0], [50.0]), Box([-u], [u]), c=[c], **extra)


def ends(S):
    b = S.box_hull()
    return [float(b.lo[0]), float(b.hi[0])]


@pytest.mark.parametrize(
    "a, start, waiting",
    [
        (0, ([-2, 1.5], [-2.5, 1]), ([-2, 1], [-2, 1])),
        (1, ([-2, 1.5], [-2.5, 1]), ([-2, 1.5], [-2.5, 1])),
        (2, ([-2, 1.75], [-2.75, 1]), ([-2, 1.75], [-2.75, 1])),
        (3, ([-2, 1.875], [-2.875, 1]), ([-2, 1.875], [-2.875, 1])),
    ],
)
def test_two_modes_by_hand(a, start, waiting):
    """x+ = 2x + u and x+ = 2x + u + 1, |u| <= 2, |x| <= 3 (guide, "Example by hand")."""
    P = PreviewAutomaton(2, {(0, 1): a, (1, 0): a})
    r = preview_safe_sets([line(0.0), line(1.0)], P, Box([-3.0], [3.0]))
    for got, want in zip((*r.start, *r.waiting), (*start, *waiting)):
        assert np.allclose(ends(got), want, atol=2e-5)
        assert want[0] <= ends(got)[0] and ends(got)[1] <= want[1]  # never too large
    g = r.guarantee
    assert g.status == "published" and "R-0409" in g.results
    assert "announced" in g.assumptions[0].statement
    json.dumps(r.to_dict(), default=str)


def test_borders():
    P = PreviewAutomaton(2, {(0, 1): 2, (1, 0): 2})
    r = preview_safe_sets([line(0.0), line(1.0)], P, Box([-3.0], [3.0]))
    assert r.contains([1.7499], 0) and not r.contains([1.75], 0)  # the margin
    assert not r.contains([1.7501], 0)
    u = r.controller().step([1.7499], 0, (1, 2))
    assert u[0] == pytest.approx(-2, abs=1e-3)
    with pytest.raises(NoSafeInput):
        r.controller().step([1.7501], 0, (1, 2))
    # without a notice the same state may wait
    assert r.controller().step([1.7499], 0)[0] <= 1.75 - 2 * 1.7499
    assert r.controller().step([0.0], 0, prefer=[0.25]) == pytest.approx([0.25])
    assert r.controller().step([0.0], 0, prefer=[9.0])[0] == pytest.approx(1.75, abs=1e-4)


def test_a_mode_that_is_never_left_and_a_mode_without_safe_start():
    P = PreviewAutomaton(3, {(0, 1): 1}, stay=1)
    r = preview_safe_sets([line(0.0), line(1.0), line(5.0)], P, Box([-3.0], [3.0]))
    assert np.allclose(ends(r.start[1]), [-3, 1], atol=1e-5)
    assert np.allclose(ends(r.start[0]), [-2, 1.5], atol=1e-5)
    assert r.start[2].is_empty() and not r.contains([0.0], 2)
    bad = preview_safe_sets(
        [line(0.0), line(5.0)], PreviewAutomaton(2, {(0, 1): 1}), Box([-3.0], [3.0])
    )
    assert bad.start[0].is_empty()  # the change to the bad mode can't be avoided


def two_dim(d, B):
    A = [[1.0, 0.2], [0.1, 1.1]]
    U = Box([-1.0] * len(B[0]), [1.0] * len(B[0]))
    return LinearSystem(
        A,
        B,
        Box([-9.0] * 2, [9.0] * 2),
        U,
        c=[0.0, d],
        E=np.eye(2),
        disturbance=Box([-0.05] * 2, [0.05] * 2),
    )


@pytest.mark.parametrize("B", [[[0.1], [1.0]], [[0.5, 0.0], [0.1, 0.4]]])
def test_runs_of_linear_modes_stay_safe(B):
    P = PreviewAutomaton(2, {(0, 1): (1, 3), (1, 0): (2, 2)}, stay=[2, 1])
    modes = [two_dim(d, B) for d in (-0.2, 0.2)]
    safe = [
        Box([-1.0, -1.0], [1.0, 1.0]),
        Polytope([[1, 1], [-1, -1], [1, -1], [-1, 1]], [1.2] * 4),
    ]
    switched = SwitchedSystem(2, modes, chosen_by="environment")
    r = preview_safe_sets(switched, P, safe)
    rng = np.random.default_rng(1)
    for k in range(40):
        V = r.start[k % 2].vertices()
        x = V[rng.integers(len(V))] * (1 - 1e-6)
        c = r.controller()
        for m, a in zip(*P.sample(rng, 30, start=k % 2, eager=[0.4, 1.0][k // 2 % 2])):
            assert safe[m].contains(x)
            u = c.step(x, m, a, prefer=None if k % 3 else rng.uniform(-1, 1, len(B[0])))
            assert np.all(np.abs(u) <= 1)
            x = modes[m].step(x, u, rng.choice([-0.05, 0.05], 2))


def test_two_inputs_against_one_combined_input():
    """u1 + u2 with |u1|, |u2| <= 1 can do the same as one input up to 2."""
    P = PreviewAutomaton(2, {(0, 1): 2, (1, 0): 2})
    two = [
        LinearSystem([[2.0]], [[1.0, 1.0]], Box([-50.0], [50.0]), Box([-1, -1], [1, 1]), c=[c])
        for c in (0.0, 1.0)
    ]
    r = preview_safe_sets(two, P, Box([-3.0], [3.0]))
    assert np.allclose(ends(r.start[0]), [-2, 1.75], atol=2e-5)
    x, c = np.array([1.7499]), r.controller()
    assert (2 * x + c.step(x, 0, (1, 2)).sum())[0] <= 1.5


def test_more_notice_and_longer_stays_never_hurt():
    def mode(c):
        A, U = [[1.3, 0.2], [0.1, 1.4]], Box([-0.8], [0.8])
        return LinearSystem(A, [[0.3], [1.0]], Box([-9.0] * 2, [9.0] * 2), U, c=[0.0, c])

    sizes = {}
    for a, h in [(0, 1), (1, 1), (0, 2), (2, 2), (2, 3)]:
        P = PreviewAutomaton(2, {(0, 1): a, (1, 0): a}, h)
        r = preview_safe_sets([mode(c) for c in (-0.2, 0.2)], P, Box([-1.0] * 2, [1.0] * 2))
        sizes[a, h] = r.start[0].volume()
    for (a, h), (b, k) in itertools.product(sizes, sizes):
        if a <= b and h <= k:
            assert sizes[a, h] <= sizes[b, k] + 1e-4
    assert sizes[2, 3] > sizes[0, 1] + 0.01


def test_refusals():
    P, S = PreviewAutomaton(2, {(0, 1): 1}), Box([-3.0], [3.0])
    good = line(0.0)
    with pytest.raises(ValueError, match="2 modes but 1"):
        preview_safe_sets([good], P, S)
    with pytest.raises(ValueError, match="controller chooses"):
        preview_safe_sets(SwitchedSystem(2, (good, good)), P, S)
    with pytest.raises(ValueError, match="bounded"):
        preview_safe_sets([good, good], P, Box([0.0], [0.0]))
    with pytest.raises(ValueError, match="input sets"):
        preview_safe_sets([good, line(0.0, u=np.inf)], P, S)
    for margin in (0.0, 1e-9):
        with pytest.raises(ValueError, match="margin"):
            preview_safe_sets([good, good], P, S, margin=margin)
    with pytest.raises(ValueError, match="rounding"):
        far = Box([1e10 - 3], [1e10 + 3])
        s = LinearSystem([[1.0]], [[1.0]], far, Box([-2.0], [2.0]))
        preview_safe_sets([s, s], P, far)
    with pytest.raises(TypeError, match="all linear"):
        preview_safe_sets([good, model([[[0]]])], P, S)
    with pytest.raises(ValueError, match="same states"):
        preview_safe_sets([model([[[0]]]), model([[[0]], [[1]]])], P, np.array([True]))
    with pytest.raises(RuntimeError, match="rounds"):
        preview_safe_sets([good, good], P, S, max_rounds=2)


# --------------------------------------------------------------------------------- learned modes


def learned(c, cells=30):
    """x+ = 1.2x + u + c + w learned from 400 transitions."""
    rng = np.random.default_rng(3)
    x, u = rng.uniform(-3, 3, (400, 1)), rng.uniform(-2, 2, (400, 1))
    y = 1.2 * x + u + c + rng.uniform(-0.02, 0.02, (400, 1))
    Z = ddma.RectangularPartition.uniform([-3, -2], [3, 2], [cells, 20])
    f = ddma.BoundedDerivativeModel.from_data(
        x, u, y, Z, [[1.1]], [[1.3]], [[0.95]], [[1.05]], -0.02, 0.02, method="growth"
    )
    X = ddma.RectangularPartition.uniform([-3], [3], [cells])
    return ddma.SymbolicAbstraction(X, ddma.RectangularPartition.uniform([-2], [2], [20]), f)


def test_learned_modes_carry_over_to_the_real_system():
    modes = [learned(c) for c in (-1.0, 1.0)]
    n = modes[0].n_states
    P = PreviewAutomaton(2, {(0, 1): 2, (1, 0): 2}, stay=3)
    r = preview_safe_sets(modes, P, np.ones(n, bool))
    none = preview_safe_sets(modes, P.without_notice(), np.ones(n, bool))
    assert none.waiting[0].sum() <= r.waiting[0].sum() and r.start[0].sum() > 5
    g = r.guarantee
    assert "R-0409" in g.results and any(a.name == "jacobian_bounds" for a in g.all_assumptions())
    rng = np.random.default_rng(4)
    for k in range(20):
        lo, hi = modes[0].X.cell_boxes(np.flatnonzero(r.start[k % 2]))
        i = rng.integers(len(lo))
        x, c = rng.uniform(lo[i], hi[i]), r.controller()
        for m, a in zip(*P.sample(rng, 40, start=k % 2)):
            assert abs(x[0]) <= 3
            x = 1.2 * x + c.step(x, m, a) + [-1.0, 1.0][m] + rng.uniform(-0.02, 0.02, 1)
    with pytest.raises(ValueError, match="same cells|same states"):
        preview_safe_sets([modes[0], learned(1.0, cells=15)], P, np.ones(n, bool))


@pytest.mark.parametrize("notice, stay", [(1, 2), (0, 1)])
def test_cruise_control_of_the_paper(notice, stay):
    """Sec. IV-A: no safe start if the grade is unknown, the whole safe set otherwise."""
    X, U = Box([31.95], [32.0]), Box([-0.65 * 16500], [0.66 * 16500])

    def grade(lo, hi):
        w = Box([np.sin(np.deg2rad(lo))], [np.sin(np.deg2rad(hi))])
        return LinearSystem([[1 - 0.5 / 1650]], [[0.1 / 1650]], X, U, c=[-0.01 / 1650],
                            E=[[-1.0]], disturbance=w)  # fmt: skip

    unknown = preview_safe_sets([grade(-30.5, 30.5)], PreviewAutomaton(1, {}), X)
    assert unknown.start[0].is_empty()
    near = {(0, 1): notice, (1, 0): notice, (1, 2): notice, (2, 1): notice}
    modes = [grade(-30.5, -29.5), grade(-0.5, 0.5), grade(29.5, 30.5)]
    r = preview_safe_sets(modes, PreviewAutomaton(3, near, stay=stay), X)
    for S in r.start:
        assert np.allclose(ends(S), [31.95, 32.0], atol=1e-6)


# ------------------------------------------------------------------- found by the reviews of 12-31


def test_start_in_the_middle_of_a_mode():
    """The promised stay of 6 steps may be over already, so the change can come at once."""
    P = PreviewAutomaton(2, {(0, 1): 0, (1, 0): 0}, stay=[6, 1])
    r = preview_safe_sets([line(0.0), line(1.0)], P, Box([-3.0], [3.0]))
    assert r.contains([0.99], 0, entered=False)
    u = r.controller(entered=False).step([0.99], 0, prefer=[0.0])[0]
    assert 2 * 0.99 + u <= 1  # a start of mode 1
    assert 2 * 0.99 + r.controller().step([0.99], 0, prefer=[0.0])[0] > 1  # stays for sure
    c = r.controller(entered=False)
    c.step([0.0], 0)
    c.step([0.0], 1)  # no alarm
    c.reset(entered=True)
    c.step([0.0], 0)
    with pytest.raises(PreviewBroken, match="too early"):
        c.step([0.0], 1)


@pytest.mark.parametrize("margin", [1e-7, 1e-6, 1e-4, 1e-2])
def test_waiting_sets_without_notice_fit_the_final_start_sets(margin):
    X = Box([-1.0], [1.0])
    f = LinearSystem([[1.25]], [[1.0]], X, Box([-1.5], [1.5]), c=[1.0])
    g = LinearSystem([[-2.0]], [[1.0]], X, Box([-1.25], [1.25]), c=[0.25])
    P = PreviewAutomaton(2, {(0, 1): 0, (1, 0): 0}, stay=[1, 2])
    r = preview_safe_sets([f, g], P, X, margin=margin)
    assert not r.start[0].is_empty()
    assert r.start[1].contains_set(r.waiting[0], tol=1e-9)


def test_no_input_for_an_unsafe_state():
    X, P = Box([-1.0], [1.0]), PreviewAutomaton(2, {(0, 1): 1, (1, 0): 1})
    f = LinearSystem([[0.5]], [[1.0]], X, Box([-1.0], [1.0]))
    r = preview_safe_sets([f, f], P, X)
    with pytest.raises(NoSafeInput):
        r.controller().step([1.5], 0)
    assert r.contains([1.0], 0) and r.controller().step([1.0], 0) is not None
    r = preview_safe_sets([model([[[0]], [[0]]])] * 2, P, np.array([True, False]))
    with pytest.raises(NoSafeInput):
        r.controller().step(1, 0)


def test_an_earlier_notice_is_welcome():
    P = PreviewAutomaton(2, {(0, 1): 2, (1, 0): 0})
    r = preview_safe_sets([line(0.0), line(1.0)], P, Box([-3.0], [3.0]))
    c, x = r.controller(), 0.0
    modes = [0] * 6 + [1] * 3 + [0]
    notices = {0: (1, 6), 6: (0, 3)}
    for t, m in enumerate(modes):
        x = 2 * x + m + c.step([x], m, notices.get(t))[0]
        assert abs(x) <= 3


def test_switched_systems_are_read_by_name_or_refused():
    S, U = Box([-3.0], [3.0]), Box([-2.0], [2.0])

    def one(c, w):
        E = dict(E=[[1.0]], disturbance=Box([-w], [w]))
        return LinearSystem([[2.0]], [[1.0]], S, U, c=[c], **E)

    flat, hill = one(0.0, 0.1), one(1.0, 0.1)
    by_env = dict(chosen_by="environment")
    P = PreviewAutomaton(["flat", "hill"], {(0, 1): 2, (1, 0): 2})
    want = preview_safe_sets([flat, hill], P, S)
    got = preview_safe_sets(SwitchedSystem(["hill", "flat"], (hill, flat), **by_env), P, S)
    assert np.allclose([ends(a) for a in got.start], [ends(a) for a in want.start], atol=0)
    with pytest.raises(ValueError, match="other names"):
        preview_safe_sets(SwitchedSystem(["a", "flat"], (hill, flat), **by_env), P, S)
    for more, words in (
        (dict(mode_disturbance=Uncertainty(support=Box([-0.5], [0.5]))), "mode_disturbance"),
        (dict(control_space=Box([-0.1], [0.1])), "control_space"),
        (dict(state_space=Box([-1.0], [1.0])), "state_space"),
    ):
        with pytest.raises(ValueError, match=words):
            preview_safe_sets(SwitchedSystem(P.modes, (flat, hill), **by_env, **more), P, S)


def test_modes_with_an_empty_or_thin_safe_set_and_without_input():
    X = Box([-1.0, -1.0], [1.0, 1.0])
    f = LinearSystem(0.5 * np.eye(2), np.eye(2), X, Box([-1.0, -1.0], [1.0, 1.0]))
    P = PreviewAutomaton(2, {(0, 1): 1})
    for bad in (Polytope.empty(2), Box([0.0, 0.0], [1.0, 1e-9]), Box([5.0, 5.0], [6.0, 6.0])):
        r = preview_safe_sets([f, f], P, [bad, X])
        assert r.start[0].is_empty() and r.start[1].contains([0.9, 0.9])
        r = preview_safe_sets([f, f], P, [X, bad])
        assert all(S.is_empty() for S in r.start)
    X = Box([-1.0], [1.0])
    f = LinearSystem([[0.5]], None, X, NONE, c=[0.2])
    r = preview_safe_sets([f, f], P, X)
    assert np.allclose(ends(r.start[0]), [-1, 1], atol=1e-5)
    assert r.controller().step([0.5], 0).size == 0


def test_modes_must_agree_in_time_and_cells():
    P, S = PreviewAutomaton(2, {(0, 1): 1}), Box([-3.0], [3.0])
    a = LinearSystem([[1.0]], [[1.0]], S, Box([-1.0], [1.0]), time=DiscreteTime(period=0.1))
    b = LinearSystem([[1.0]], [[1.0]], S, Box([-1.0], [1.0]), time=DiscreteTime(period=0.5))
    with pytest.raises(ValueError, match="same time"):
        preview_safe_sets([a, b], P, S)
    a, b = (LinearSystem([[1.0]], [[1.0]], S, S, state_names=(name,)) for name in "pv")
    with pytest.raises(ValueError, match="state_names"):
        preview_safe_sets([a, b], P, S)


def test_frames_of_the_modes_must_agree():
    grid = ddma.RectangularPartition.uniform([-2, -2], [2, 2], [4, 4])
    X = Box([-1.0, -1.0], [1.0, 1.0])

    def reads(M, domain=X):
        return SimpleNamespace(X=grid, frame=Frame.linear(M), domain=domain)

    a = reads([[1.0, 1.0], [1.0, -1.0]])
    assert _same_reading(a, reads([[1.0, 1.0], [1.0, -1.0]]))
    assert not _same_reading(a, reads([[1.0, -1.0], [1.0, 1.0]]))
    assert not _same_reading(a, reads([[1.0, 1.0], [1.0, -1.0]], Box([-1.0, -1.0], [1.0, 0.5])))
    assert not _same_reading(a, SimpleNamespace(X=grid))
    assert not _same_reading(SimpleNamespace(periodic=(0,)), SimpleNamespace())


@pytest.mark.parametrize("weak", [1e-6, 3e-10, 1e-12, 0.0])
@pytest.mark.parametrize("prefer", [None, [1.0, 1.0], [900.0, -900.0]])
def test_an_input_with_hardly_any_effect_raises_no_false_alarm(weak, prefer):
    X, P = Box([-1.0], [1.0]), PreviewAutomaton(2, {(0, 1): 1, (1, 0): 1})
    for size in (1.0, 1e3):
        U = Box([-1.0, -size], [1.0, size])
        f = LinearSystem([[1.0]], [[0.05, weak / size]], X, U)
        c = preview_safe_sets([f, f], P, X).controller()
        for x in (0.98, -0.98, 0.5):
            c.reset()
            u = c.step([x], 0, prefer=prefer)
            assert U.contains(u) and abs(x + 0.05 * u[0] + weak / size * u[1]) <= 1


def test_corners_and_inputs_at_their_limits():
    X, P = Box([-3.0], [3.0]), PreviewAutomaton(2, {(0, 1): 1, (1, 0): 1})
    f = LinearSystem([[0.1]], [[0.1]], X, Box([-2.34], [3.9]))
    c = preview_safe_sets([f, f], P, X).controller()
    assert c.step([0.0], 0, prefer=[9.0])[0] <= 3.9
    with pytest.raises(ValueError, match="finite"):
        c.step([0.0], 0, prefer=[math.nan])
    S = Polytope([[1, 0], [-1, 0], [0, 1], [0, -1], [-2.3, -0.2], [-1.2, -0.7]], np.ones(6))
    two = Box([-1.0, -1.0], [1.0, 1.0])
    f = LinearSystem(0.3 * np.eye(2), np.eye(2), two, two)
    r = preview_safe_sets([f, f], P, S)
    for x in r.start[0].vertices():
        assert r.contains(x, 0) and r.controller().step(x, 0) is not None


def test_a_notice_from_before_the_run():
    P = PreviewAutomaton(2, {(0, 1): 2, (1, 0): 2})
    r = preview_safe_sets([line(0.0), line(1.0)], P, Box([-3.0], [3.0]))
    c = r.controller(entered=False)
    assert c.step([1.4], 0, notice=(1, 1))[0] + 2.8 <= 1
    c.reset()
    with pytest.raises(NoSafeInput):  # in the waiting set, but the notice is too short
        c.step([1.7], 0, notice=(1, 1))
    c.reset()
    c.step([0.0], 0)
    with pytest.raises(PreviewBroken, match="promised"):
        c.step([0.0], 0, notice=(1, 1))
    assert None in P.to_dict()["notice"][0]


def test_time_of_a_switched_system_and_of_learned_models():
    P, S = PreviewAutomaton(2, {(0, 1): 1}), Box([-3.0], [3.0])

    def one(tau):
        U, T = Box([-1.0], [1.0]), DiscreteTime(period=tau)
        return LinearSystem([[1.0]], [[1.0]], S, U, time=T)

    env = dict(chosen_by="environment")
    pair = SwitchedSystem(2, (one(0.1), one(0.1)), state_space=Box([-3.0], [3.0]), **env)
    assert not preview_safe_sets(pair, P, S).start[0].is_empty()  # the same box again is fine
    pair = SwitchedSystem(2, (one(0.1), one(0.1)), time=DiscreteTime(period=0.5), **env)
    with pytest.raises(ValueError, match="same time"):
        preview_safe_sets(pair, P, S)
    X = ddma.RectangularPartition.uniform([-3], [3], [20])
    U = ddma.RectangularPartition.uniform([-1], [1], [4])
    grids = [ddma.SymbolicAbstraction(X, U, one(tau)) for tau in (0.1, 0.5)]
    with pytest.raises(ValueError, match="same time"):
        preview_safe_sets(grids, P, np.ones(20, bool))
