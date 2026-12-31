"""Can the others keep their promises, whatever I do? (ddma.synthesis.players, R-0355)."""

import itertools
import re
from pathlib import Path

import numpy as np
import pytest

from ddma.core import (
    Box,
    DataDrivenSystem,
    DiscreteTime,
    DiscreteTimeSystem,
    FiniteSet,
    LinearSystem,
    Players,
    goal_given_promises,
    read_hoa,
    time_scope,
)
from ddma.methods.symbolic import build_box_abstraction
from ddma.synthesis.players import win_with_promises


def hoa(aps, states, acc, body):
    names = " ".join(f'"{a}"' for a in aps)
    return read_hoa(
        f"HOA: v1\nStates: {states}\nStart: 0\nAcceptance: {acc}\nAP: {len(aps)} {names}\n"
        f"properties: trans-labels explicit-labels trans-acc deterministic\n"
        f"--BODY--\n{body}--END--\n"
    )


def again(a):
    """``a`` again and again."""
    return hoa([a], 1, "1 Inf(0)", "State: 0\n[0] 0 {0}\n[!0] 0\n")


def stays(a):
    """``a`` at some time, and from then on always (no edge when it is lost)."""
    return hoa([a], 2, "1 Inf(0)", "State: 0\n[0] 1 {0}\n[!0] 0\nState: 1\n[0] 1 {0}\n")


def once(a):
    """``a`` at some time."""
    return hoa([a], 2, "1 Inf(0)", "State: 0\n[0] 1 {0}\n[!0] 0\nState: 1\n[t] 1 {0}\n")


NO_CRASH = hoa(["crash", "merged"], 2, "0 t", "State: 0\n[1] 1\n[!1 & !0] 0\nState: 1\n[t] 1\n")

# two cars: gap g in [0, 10], my sideways position y in [0, 4] (lane from 3 on)
W, RATE = 1.4, 0.7
LO, HI = np.array([0.0, 0.0]), np.array([10.0, 4.0])
SETS = {
    "open": Box([6, 0], [10, 4]),
    "crash": Box([0, 1.5], [4, 3]),
    "merged": Box([0, 3], [10, 4]),
}


def step(x, u, w=None):
    """u = (my push on the gap, my steering, the other's push)."""
    g = np.clip(x[..., 0] + u[..., 0] + u[..., 2], 0, 10)
    y = np.clip(u[..., 1], x[..., 1] - RATE, x[..., 1] + RATE)
    return np.stack([g, y], -1)


def image(x_lo, x_hi, u_lo, u_hi):  # the step grows with every argument
    return step(x_lo, u_lo), step(x_hi, u_hi)


def cars(squeeze):
    s = DiscreteTimeSystem(step, Box(LO, HI), Box([-2, 0, -W], [0, 4, W]), name="two cars")
    limits = {"me": Box([-squeeze, 0], [0, 4])}
    return Players(s, {"me": [0, 1], "other": [2]}, limits)


def two_cars(squeeze, promise, cells=(50, 80), other_cells=None, squeezing=None):
    P = cars(squeeze)
    a = squeeze if squeezing is None else squeezing
    mine = np.array(list(itertools.product(sorted({-a, 0.0}), (0.025, 1.325, 3.975))))
    X = Box(LO, HI)

    def model(name, U, cells):
        return build_box_abstraction(
            P.box_image(name, image), X, U, cells, assume_invariant=True, system=P.view(name)
        )

    me = model("me", mine, cells)
    other = model("other", np.array([[-W], [0.0], [W]]), other_cells or cells)
    return win_with_promises(
        P, "me", me, once("merged"), {"other": (other, promise)}, SETS, always=NO_CRASH
    )


def ramp(answer):
    X = answer.abstraction.X
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    return (lo + hi)[:, 1] / 2 < 1.5


# ---------------------------------------------------------------------- the design's numbers
def test_with_a_limit_of_1_m_the_other_can_always_open_the_gap():
    a = two_cars(1.0, stays("open"))
    start = ramp(a)
    assert a.keepers["other"].winning_cells().all()
    assert a.can_always_keep("other")
    assert start.sum() == 1500
    assert round(100 * a.proven_cells()[start].mean(), 1) == 98.6
    assert a.guarantee is not None and a.guarantee.claim.promised_by == ("other",)
    assert "R-0355" in a.guarantee.results
    assert "other can keep its promise from all of them" in a.in_words(start)


def test_with_a_limit_of_2_m_the_win_is_a_block():
    a = two_cars(2.0, again("open"))
    start = ramp(a)
    assert round(100 * a.controller.winning_cells()[start].mean(), 1) == 98.6
    assert not a.keepers["other"].winning_cells().any()
    assert not a.proven_cells().any() and not a.can_always_keep("other")
    hollow = a.hollow_cells()[start].mean()
    assert 0.5 < hollow < a.blocked_cells("other")[start].mean()
    text = a.in_words(start)
    assert "can't be kept while me uses this controller" in text
    assert "wins only because a promise gets broken" in text


def test_not_proven_is_not_blocked():
    # by hand the gap still grows by 1.4 - 1.2 = 0.2 m per step, the grid proves 40 % only
    a = two_cars(1.2, again("open"))
    assert round(100 * a.keepers["other"].winning_cells().mean(), 1) == 40.0
    assert not a.can_always_keep("other")
    assert not a.blocked_cells("other").any()


# ---------------------------------------------------------------------- the real system
def test_both_controllers_together_meet_promise_and_goal():
    a = two_cars(1.0, stays("open"))
    me, other = a.controller, a.keepers["other"]
    rng = np.random.default_rng(0)
    x = rng.uniform(LO, [10, 1.49], (200, 2))
    x = x[a.contains(x)]
    assert len(x) > 150
    for x0 in x[:60]:
        z, s, t, opened, merged = x0, me.initial_state, other.initial_state, False, False
        for _ in range(60):
            p = me.input[a.abstraction.cell_of(z)[0], s]
            q = other.input[a.keeper_abstractions["other"].cell_of(z)[0], t]
            assert p >= 0 and q >= 0
            s, t = me.next_memory(s, z, p), other.next_memory(t, z, q)
            merged |= z[1] >= 3
            assert merged or not (z[0] <= 4 and z[1] >= 1.5)
            assert not opened or z[0] >= 6
            opened |= z[0] >= 6
            u = np.r_[a.abstraction.U.points[p], a.keeper_abstractions["other"].U.points[q]]
            z = step(z, u)
        assert merged and opened


def test_the_promise_is_kept_against_any_move_within_the_limits():
    a = two_cars(1.0, stays("open"))
    other, abst = a.keepers["other"], a.keeper_abstractions["other"]
    rng = np.random.default_rng(1)
    for k in range(60):
        z, t, was_open = rng.uniform(LO, HI), other.initial_state, False
        for _ in range(40):
            q = other.input[abst.cell_of(z)[0], t]
            t = other.next_memory(t, z, q)  # raises when the promise is broken
            was_open |= z[0] >= 6
            mine = [-1.0, 4.0] if k % 2 else [rng.uniform(-1, 0), rng.uniform(0, 4)]
            z = step(z, np.r_[mine, abst.U.points[q]])
        assert was_open


def test_blocked_cells_are_blocked_against_every_move_tried():
    a = two_cars(2.0, again("open"))
    c, abst = a.controller, a.abstraction
    q0 = np.flatnonzero(a.blocked_cells("other") & ramp(a))
    lo, hi = abst.X.cell_boxes(q0)
    rng = np.random.default_rng(2)
    for i in rng.choice(len(q0), 40, replace=False):
        z, s = rng.uniform(lo[i], hi[i]), c.initial_state
        late = 0
        for k in range(150):
            late += k >= 75 and z[0] >= 6
            p = c.input[abst.cell_of(z)[0], s]
            s = c.next_memory(s, z, p)
            z = step(z, np.r_[abst.U.points[p], W if i % 2 else rng.uniform(-W, W)])
        assert late == 0


def test_grids_may_differ():
    a = two_cars(1.0, stays("open"), other_cells=(100, 3))
    b = two_cars(1.0, stays("open"))
    assert a.keepable_cells("other").all()
    np.testing.assert_array_equal(a.proven_cells(), b.proven_cells())
    c = two_cars(1.2, again("open"), other_cells=(40, 5))
    mask = c.keepable_cells("other")
    lo, hi = c.abstraction.X.cell_boxes(np.flatnonzero(mask))
    assert 0 < mask.sum() < mask.size
    for v in (lo + 1e-6, hi - 1e-6, (lo + hi) / 2):
        assert c.can_keep("other", v).all()


# ---------------------------------------------------------------------- views
def gap_line(limit=1.0, **kw):
    s = LinearSystem(
        [[1.0]], [[-1.0, 1.0]], Box([0], [10]), Box([0, -1.4], [2, 1.4]), E=[[1.0]],
        disturbance=Box([-0.1], [0.1]), c=[0.5], input_names=("squeeze", "open"), **kw,
    )  # fmt: skip
    return Players(s, {"me": [0], "other": [1]}, {"me": Box([0], [limit])})


def test_a_view_is_the_same_system():
    P = gap_line()
    me, other = P.view("me"), P.view("other")
    assert P.view("me") is me and me.input_names == ("squeeze",)
    rng = np.random.default_rng(0)
    for _ in range(20):
        x, a, b, w = rng.uniform(0, 10, 1), rng.uniform(0, 1, 1), rng.uniform(-1.4, 1.4, 1), [0.05]
        z = P.system.step(x, np.r_[a, b], w)
        np.testing.assert_allclose(me.step(x, a, np.r_[b, w]), z)
        np.testing.assert_allclose(other.step(x, b, np.r_[a, w]), z)
    np.testing.assert_allclose(other.disturbance.support.lo, [0, -0.1])
    np.testing.assert_allclose(other.disturbance.support.hi, [1, 0.1])
    lo, hi = P.box_image("other")(np.array([[5.0]]), np.array([[5.2]]), np.array([[1.4]]))
    np.testing.assert_allclose(
        [lo[0, 0], hi[0, 0]], [5 + 0.5 + 1.4 - 1 - 0.1, 5.2 + 0.5 + 1.4 + 0.1]
    )
    np.testing.assert_allclose(
        np.ravel(other.successor_box([5.0], [5.2], [1.4], [1.4])), [lo[0, 0], hi[0, 0]]
    )


def test_a_view_of_a_point_system_and_of_a_learned_model():
    P = cars(1.0)
    x, mine, w = np.array([5.0, 1.0]), np.array([-0.5, 3.0]), np.array([1.2])
    z = step(x, np.array([-0.5, 3.0, 1.2]))
    np.testing.assert_allclose(P.view("me").step(x, mine, w), z)
    np.testing.assert_allclose(P.view("other").step(x, w, mine), z)

    class Learned:
        successor_box = staticmethod(image)

    s = DataDrivenSystem(Box(LO, HI), Box([-2, 0, -W], [0, 4, W]), model=Learned())
    Q = Players(s, {"me": [0, 1], "other": [2]}, {"me": Box([-1, 0], [0, 4])})
    lo, hi = Q.view("other").successor_box(x, x, [W], [W])
    np.testing.assert_allclose(lo[0], step(x, np.array([-1, 0, W])))
    np.testing.assert_allclose(hi[0], step(x, np.array([0, 4, W])))


def test_three_players_each_promise_needs_its_own_check():
    # two gates, each opened by its owner; I pass when both are open
    s = LinearSystem(
        np.eye(2),
        [[1.0, 0, -0.5], [0, 1.0, -0.5]],
        Box([0, 0], [4, 4]),
        Box([-1, -1, 0], [1, 1, 0.8]),
    )
    P = Players(s, {"a": [0], "b": [1], "me": [2]})
    X = Box([0, 0], [4, 4])
    sets = {"a_open": Box([3, 0], [4, 4]), "b_open": Box([0, 3], [4, 4])}

    def clipped(x_lo, x_hi, u_lo, u_hi):
        lo, hi = s.successor_box(x_lo, x_hi, u_lo, u_hi)
        return np.clip(lo, 0, 4), np.clip(hi, 0, 4)

    def model(p, U):
        img = P.box_image(p, clipped)
        return build_box_abstraction(img, X, U, (8, 8), assume_invariant=True, system=P.view(p))

    U = [[-1.0], [0.0], [1.0]]
    body = "State: 0\n[0 & !1] 1\n[!0] 0\n[0 & 1] 0 {0}\nState: 1\n[1] 0 {0}\n[!1] 1\n"
    both = hoa(["a_open", "b_open"], 2, "1 Inf(0)", body)
    promises = {"a": (model("a", U), again("a_open")), "b": (model("b", U), again("b_open"))}
    a = win_with_promises(P, "me", model("me", [[0.0], [0.8]]), both, promises, sets)
    assert a.controller.winning_cells().all()  # both again and again: follows from the promises
    assert a.proven_cells().all() and a.can_always_keep("a") and a.can_always_keep("b")
    assert a.guarantee.claim.promised_by == ("a", "b")


def line(promises, goal, sets, mine=0.0, time=None):
    """x+ = clip(x + me + a + b, 0, 4) on 8 cells."""
    kw = {} if time is None else {"time": time}

    def f(x, u, w=None):
        return np.clip(x + u.sum(-1, keepdims=True), 0, 4)

    s = DiscreteTimeSystem(f, Box([0], [4]), Box([-mine, -1, -1], [mine, 1, 1]), **kw)
    P = Players(s, {"me": [0], "a": [1], "b": [2]})

    def model(p):
        B = P.limits[p]
        img = P.box_image(p, lambda xl, xh, ul, uh: (f(xl, ul), f(xh, uh)))
        U = np.unique([B.lo, B.hi, 0 * B.lo], axis=0)
        return build_box_abstraction(
            img, s.state_space, U, (8,), assume_invariant=True, system=P.view(p)
        )

    promises = {p: (model(p), A) for p, A in promises.items()}
    return win_with_promises(P, "me", model("me"), goal, promises, sets)


def test_promises_that_only_fail_together_are_reported():
    sets = {"high": Box([3], [4]), "low": Box([0], [1]), "never": Box([9], [9.5])}
    promises = {"a": stays("high"), "b": stays("low")}
    a = line(promises, once("never"), sets, time=DiscreteTime(0.1))
    assert a.hollow_cells().all()  # x can't stay high and low
    assert not a.blocked_cells("a").any() and not a.blocked_cells("b").any()
    assert "8 of 8 cells (100.0 %) this controller never reaches the goal" in a.in_words()
    assert a.guarantee.time_scope.describe() == time_scope(a.players.system).describe()


def test_the_end_of_a_periodic_grid_is_read_as_its_start():
    # the state stays put; 4.0 is in my last cell and in the first cell of the other's grid
    s = DiscreteTimeSystem(lambda x, u, w=None: x, Box([0], [4]), Box([0, 0], [1, 1]))
    P = Players(s, {"me": [0], "a": [1]})

    def model(p, **kw):
        img = P.box_image(p, lambda xl, xh, ul, uh: (xl + 0.1, xh - 0.1))
        return build_box_abstraction(img, s.state_space, [[0.0]], (4,), system=P.view(p), **kw)

    sets = {"first": Box([0], [0.5]), "all": Box([0], [4])}
    never = hoa(["first"], 1, "0 t", "State: 0\n[!0] 0\n")
    a = win_with_promises(
        P, "me", model("me"), once("all"), {"a": (model("a", periodic=(0,)), never)}, sets
    )
    np.testing.assert_array_equal(a.contains([[1.5], [3.9], [4.0]]), [True, True, False])
    np.testing.assert_array_equal(a.proven_cells(), [False, False, True, False])


def test_nothing_is_said_when_nothing_is_won():
    text = line(
        {"a": again("all")}, once("never"), {"all": Box([0], [4]), "never": Box([9], [9.5])}
    )
    text = text.in_words()
    assert "from 0 of 8 cells" in text and "nothing is said here about the promises" in text
    assert "from all of them" not in text


# ---------------------------------------------------------------------- joined goals
def accepts(A, prefix, cycle):
    """Whether the deterministic automaton accepts prefix cycle^omega."""
    s = A.initial[0][0]
    for v in prefix:
        e = A.step(s, v)
        if not e:
            return False
        s = e[0].dst[0]
    seen = {}
    colours = []
    while s not in seen:
        seen[s] = len(colours)
        here = set()
        for v in cycle:
            e = A.step(s, v)
            if not e:
                return False
            here |= e[0].acc
            s = e[0].dst[0]
        colours.append(here)
    return A.acceptance.accepts(set().union(*colours[seen[s] :]))


def test_joined_automaton_accepts_the_right_words():
    never = hoa(
        ["p"], 1, "0 t", "State: 0\n[!0] 0\n"
    )  # accepted without colours: needs a sink colour
    finally_not = hoa(["q"], 1, "1 Fin(0)", "State: 0\n[0] 0 {0}\n[!0] 0\n")
    letters = [frozenset(c) for k in range(4) for c in itertools.combinations("pqr", k)]
    rng = np.random.default_rng(0)
    parts = [again("p"), stays("q"), once("r"), never, finally_not]
    count = 0
    for P1, P2, G in itertools.product(parts, repeat=3):
        for always in (None, stays("r"), never):
            J = goal_given_promises([P1, P2], G, always)
            assert J.automaton.is_deterministic()
            for _ in range(6):
                pre = [letters[i] for i in rng.integers(0, 8, rng.integers(0, 4))]
                cyc = [letters[i] for i in rng.integers(0, 8, rng.integers(1, 4))]
                kept = accepts(P1, pre, cyc) and accepts(P2, pre, cyc)
                want = (not kept or accepts(G, pre, cyc)) and (
                    always is None or accepts(always, pre, cyc)
                )
                assert accepts(J.automaton, pre, cyc) == want
                count += want
    assert 200 < count < 2000


# ---------------------------------------------------------------------- refused
def test_what_is_refused():
    s = gap_line().system
    with pytest.raises(ValueError, match="exactly one owner"):
        Players(s, {"me": [0], "other": [0]})
    with pytest.raises(ValueError, match="beyond the input set"):
        Players(s, {"me": [0], "other": [1]}, {"me": Box([0], [3])})
    with pytest.raises(ValueError, match="at least two players"):
        Players(s, {"me": [0, 1]})
    few = DiscreteTimeSystem(step, Box(LO, HI), FiniteSet([[0, 0, 0], [-1, 1, 1]]))
    with pytest.raises(ValueError, match="must be a Box"):
        Players(few, {"me": [0, 1], "other": [2]}, {"me": Box([-1, 0], [0, 1])})
    with pytest.raises(ValueError, match="measure the whole state"):
        gap_line(measurement_noise=Box([-0.1], [0.1]))
    P, Q = cars(1.0), cars(1.0)
    X, U = Box(LO, HI), np.array([[-W], [W]])

    def model(P, name, U, **kw):
        return build_box_abstraction(
            P.box_image(name, image), X, U, (5, 4), assume_invariant=True, **kw
        )

    me = model(P, "me", [[0.0, 0.0]], system=P.view("me"))
    other = model(P, "other", U, system=P.view("other"))
    G, A = once("merged"), again("open")
    for bad in (model(P, "other", U), model(Q, "other", U, system=Q.view("other"))):
        with pytest.raises(ValueError, match="same system"):
            win_with_promises(P, "me", me, G, {"other": (bad, A)}, SETS)
    greedy = model(P, "me", [[-2.0, 0.0]], system=P.view("me"))
    with pytest.raises(ValueError, match="not in the concrete input set"):
        win_with_promises(P, "me", greedy, G, {"other": (other, A)}, SETS)
    with pytest.raises(ValueError, match="no sets of states"):
        win_with_promises(P, "me", me, G, {"other": (other, again("brakes"))}, SETS)
    two = read_hoa(A.to_hoa().replace("[!0] 0", "[!0] 0\n[0] 0"))
    with pytest.raises(ValueError, match="deterministic"):
        goal_given_promises([two], G)


def test_the_guide_runs():
    page = Path(__file__).parents[1] / "docs" / "guides" / "players.md"
    code = "\n".join(re.findall(r"```python\n(.*?)```", page.read_text(), re.S))
    ns = {}
    exec(code, ns)
    a, start = ns["answer"], ns["on_ramp"]
    assert round(100 * a.proven_cells()[start].mean(), 1) == 98.6
    assert a.can_always_keep("other") and not a.blocked_cells("other").any()
    # the table of the page, right column
    b = two_cars(2.0, again("open"))
    shares = [m[start].mean() for m in (b.blocked_cells("other"), b.hollow_cells())]
    assert [round(100 * s, 1) for s in shares] == [98.6, 64.9]
