"""Reach my goal on a real system without blocking the others (without_blocking, R-0400)."""

import copy
import itertools

import numpy as np
import pytest
from test_players import (
    HI,
    LO,
    NO_CRASH,
    SETS,
    W,
    again,
    cars,
    hoa,
    image,
    once,
    stays,
    step,
    two_cars,
)

from ddma.core import Box, LinearSystem, NeverBlocked, Players
from ddma.methods.symbolic import build_box_abstraction
from ddma.synthesis.without_blocking import win_without_blocking

ANY = hoa([], 1, "0 t", "State: 0\n[t] 0\n")


def models(P, cells, answers=(-W, 0.0, W), squeezing=1.0, own=None):
    X = Box(LO, HI)
    mine = np.array(list(itertools.product((-squeezing, 0.0), (0.025, 1.325, 3.975))))
    both = np.array([[*u, v] for u in (mine if own is None else own) for v in answers])
    m = build_box_abstraction(
        P.box_image("me", image), X, mine, cells, assume_invariant=True, system=P.view("me")
    )
    t = build_box_abstraction(
        lambda lo, hi, u: image(lo, hi, u, u), X, both, cells, assume_invariant=True,
        system=P.system,
    )  # fmt: skip
    return m, t


def friendly(squeeze, promise, cells=(50, 80), **kw):
    P = cars(squeeze)
    m, t = models(P, cells, squeezing=squeeze)
    kw = {"always": NO_CRASH, **kw}
    return win_without_blocking(P, "me", m, t, once("merged"), {"other": promise}, SETS, **kw)


def from_the_ramp(c):
    lo, hi = c.mine.X.cell_boxes(np.arange(c.mine.X.n_cells))
    return c.winning_cells()[(lo + hi)[:, 1] / 2 < 1.5].mean()


@pytest.fixture(scope="module")
def wild():
    """I may squeeze by 2 m per step, more than the other car can give back."""
    return friendly(2.0, stays("open"))


def test_wins_where_the_strict_check_proves_nothing(wild):
    assert from_the_ramp(wild) == pytest.approx(0.986)
    assert wild.winning_cells().mean() == pytest.approx(0.82725)
    strict = two_cars(2.0, stays("open"), (25, 40))
    assert not strict.can_always_keep("other")


def test_guarantee(wild):
    g = wild.guarantee
    assert isinstance(g.claim, NeverBlocked) and g.results == ("R-0400",)
    d = g.claim.to_dict()
    assert d["kind"] == "never_blocked" and d["promised_by"] == ["other"]
    assert d["limits"]["me"][0][0] == -2.0


def test_by_hand(wild):
    # a gap of 5.1 m: squeezing for ever would block (5.1 + 1.4 - 2 = 4.5, 3.9, ...)
    x, m, xs = np.array([5.1, 0.5]), wild.start, []
    for _ in range(8):
        u, other, m = wild.decide(m, x)
        x = step(x, np.r_[u, other])
        xs.append(x)
    assert xs[0][0] == pytest.approx(6.5)  # it does not squeeze now, and the other gives 1.4
    assert min(x[0] for x in xs) >= 6 and xs[3][1] >= 3  # merged after 4 steps


def test_real_runs(wild):
    """The others do anything for a while, then what the controller says is still possible."""
    rng = np.random.default_rng(0)
    starts = rng.uniform(LO, [10, 1.49], (120, 2))
    starts = starts[wild.contains(starts)]
    kept = 0
    for x in starts:
        m, wait = wild.start, rng.integers(0, 12)
        opened = merged = broken = False
        for k in range(wait + 40):
            broken |= opened and x[0] < 6
            opened |= x[0] >= 6
            merged |= x[1] >= 3
            assert merged or not (x[0] <= 4 and x[1] >= 1.5)  # no crash, promise or not
            u, other, m = wild.decide(m, x)
            assert (other is None) == broken
            if broken and k > wait + 10:
                break
            v = other if k >= wait and not broken else rng.uniform(-W, W, 1)
            x = step(x, np.r_[u, v])
        assert broken or (merged and opened)
        kept += not broken
    assert kept > 30


def test_again_and_again():
    c = friendly(2.0, again("open"))
    assert from_the_ramp(c) == pytest.approx(0.1213, abs=1e-3)


def test_heuristic_and_no_always():
    c = friendly(1.0, stays("open"), cells=(20, 32))
    h = friendly(1.0, stays("open"), cells=(20, 32), pairs="same")
    assert c.winning_cells().any() and not (h.winning_cells() & ~c.winning_cells()).any()
    free = friendly(1.0, stays("open"), cells=(20, 32), always=None)
    assert not (c.winning_cells() & ~free.winning_cells()).any()


def line(V=(-0.25, 0.0, 0.25), a=0.5):
    """x+ = a x + mine + other on [-1, 1], both at most 0.25; 8 cells."""
    s = LinearSystem([[a]], [[1.0, 1.0]], Box([-1], [1]), Box([-0.25] * 2, [0.25] * 2))
    P, X = Players(s, {"me": [0], "a": [1]}), Box([-1], [1])
    own = np.array([[-0.25], [0.0], [0.25]])
    both = np.array([[u[0], v] for u in own for v in V])
    m = build_box_abstraction(P.box_image("me"), X, own, [8], system=P.view("me"))
    t = build_box_abstraction(
        lambda lo, hi, u: s.successor_box(lo, hi, u, u), X, both, [8], system=s
    )
    return P, m, t


def test_goal_on_a_border():
    # the sets touch the borders of cells; every state on a border is read as one cell and letter
    P, m, t = line()
    sets = {"right": Box([0.25], [1]), "left": Box([-1], [-0.25])}
    c = win_without_blocking(P, "me", m, t, ANY, {"a": again("right")}, sets)
    assert c.guarantee is not None and c.solution.added == (0,)
    assert c.contains([[0.25], [-1.0], [1.0]]).all()
    rng = np.random.default_rng(1)
    for x in (0.25, -1.0, 1.0, 0.0, -0.25):
        x, mem, visits = np.array([x]), c.start, 0
        for k in range(60):
            u, v, mem = c.decide(mem, x)
            if k < 20:
                v = rng.choice([-0.25, 0.25], 1)
            x = 0.5 * x + u + v
            visits += k >= 20 and x[0] >= 0.25
        assert visits >= 5


def test_the_others_need_an_answer_in_the_model():
    # with the one answer -0.25 the other can't get to the right against my push to the left, but
    # I can push to the right myself, as far as 0.5 x + 0.25 - 0.25: not to 0.25 from the left
    P, m, t = line(V=(-0.25,))
    c = win_without_blocking(P, "me", m, t, ANY, {"a": once("right")}, {"right": Box([0.25], [1])})
    assert not c.contains([[-0.6]])[0] and c.contains([[0.6]])[0]


def test_nothing_known_about_the_real_system():
    P, m, t = line()
    record = m.as_abstraction()
    bare = copy.copy(record)
    relation = copy.copy(record.relation)
    object.__setattr__(relation, "witness", None)
    object.__setattr__(bare, "relation", relation)
    m.as_abstraction = lambda: bare
    c = win_without_blocking(P, "me", m, t, ANY, {"a": ANY}, {})
    assert c.guarantee is None and "real system" in c.no_guarantee


def test_states_outside():
    P, m, t = line()
    c = win_without_blocking(P, "me", m, t, ANY, {"a": ANY}, {})
    assert c.contains([[0.3], [1.01], [np.nan]]).tolist() == [True, False, False]
    with pytest.raises(ValueError, match="not won"):
        c.decide(c.start, [1.01])


def test_refusals():
    P = cars(1.0)
    m, t = models(P, (10, 16))
    goal, promise = once("merged"), {"other": stays("open")}

    def run(P=P, m=m, t=t, goal=goal, promise=promise, sets=SETS, **kw):
        return win_without_blocking(P, "me", m, t, goal, promise, sets, **kw)

    with pytest.raises(TypeError, match="Players"):
        run(P=P.system)
    with pytest.raises(ValueError, match="other players"):
        run(promise={"me": promise["other"]})
    with pytest.raises(ValueError, match="other players"):
        run(promise={"nobody": promise["other"]})
    with pytest.raises(ValueError, match="no set of states"):
        run(sets={"open": SETS["open"]})
    with pytest.raises(ValueError, match="same grid"):
        run(t=models(P, (16, 10))[1])
    with pytest.raises(ValueError, match="beyond their limits"):
        weak = {"me": Box([-1, 0], [0, 4]), "other": Box([-1], [1])}  # not all the system can do
        weak = Players(P.system, {"me": [0, 1], "other": [2]}, weak)
        run(P=weak, m=models(weak, (10, 16))[0])
    with pytest.raises(ValueError, match="input of mine"):
        run(t=models(P, (10, 16), own=np.array([[-0.5, 0.025]]))[1])
    with pytest.raises(ValueError, match="abstraction of players.system"):
        run(t=models(cars(1.0), (10, 16))[1])
    with pytest.raises(ValueError, match="visited again and again"):
        run(goal=hoa(["open"], 1, "1 Fin(0)", "State: 0\n[0] 0\n[!0] 0 {0}\n"))
    with pytest.raises(ValueError, match="safety"):
        run(always=again("open"))
    around = copy.copy(t)
    around.periodic = (0,)
    with pytest.raises(ValueError, match="periodic"):
        run(t=around)
