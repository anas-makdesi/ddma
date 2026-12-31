"""Waiting times of event-triggered control on cones (Sharifi Kolarijani and Mazo 2018; R-0277)."""

import numpy as np
import pytest

from ddma.core import (
    Box,
    ContinuousTime,
    EventRule,
    LinearSystem,
    OutputInclusion,
    RelativeErrorTrigger,
    event_system,
)
from ddma.core.relation.falsify import check_relation
from ddma.methods import event_cones as ec
from ddma.methods.event_cones import HeldLinearLoop, cone_model, faces_cover, planar_cover
from ddma.methods.timed_automata import TimedAutomaton, TimedEdge, check

A, B, K = np.array([[0, 1], [-2, 3.0]]), np.array([[0], [1.0]]), np.array([[1, -4.0]])
A3, B3, K3 = [[0, 1, 0], [0, 0, 1], [1, -1, -1.0]], [[0], [0], [1.0]], [[-2, -1, -1.0]]


@pytest.fixture(scope="module")
def loop():
    return HeldLinearLoop.relative_error(A, B, K, 0.05)


@pytest.fixture(scope="module")
def model(loop):
    return cone_model(loop, planar_cover(10), 1.0)


def states(count, n=2, seed=0):
    return np.random.default_rng(seed).standard_normal((count, n))


# ------------------------------------------------------------------ the loop


def test_waiting_times_against_the_event_system_of_the_core(loop):
    """The same loop simulated by ddma.core.event_system, with the input held."""
    rule = EventRule(RelativeErrorTrigger(0.05), 1e-3, 0.5)
    plant = LinearSystem(
        A, B, state_space=Box([-9, -9], [9, 9]), input_space=Box([-99], [99]), time=ContinuousTime()
    )
    x = states(20)
    y, t = event_system(plant, rule).dynamics.run(x, x @ K.T)
    np.testing.assert_allclose(loop.waiting_time(x, 1.0), t, atol=1e-7)
    np.testing.assert_allclose(loop.step(x, 1.0), y, atol=1e-6)


def test_waiting_time_depends_on_the_line_only(loop):
    x = states(20)
    t = loop.waiting_time(x, 1.0)
    np.testing.assert_allclose(loop.waiting_time(-1e6 * x, 1.0), t, rtol=1e-9)
    np.testing.assert_allclose(loop.step(-3 * x, 1.0), -3 * loop.step(x, 1.0), rtol=1e-7)


def test_a_wait_by_hand():
    """x' = u, u = -x held: xi = (1 - t) x, and |t x|^2 >= 0.25 |(1 - t) x|^2 from t = 1/3."""
    one = HeldLinearLoop.relative_error([[0.0]], [[1.0]], [[-1.0]], 0.25)
    assert one.waiting_time([[7.0]], 1.0)[0] == pytest.approx(1 / 3)
    both = HeldLinearLoop.relative_error(np.zeros((2, 2)), np.eye(2), -np.eye(2), 0.25)
    M = cone_model(both, planar_cover(3), 1.0)
    np.testing.assert_allclose(M.lower, 1 / 3, atol=2e-6)
    np.testing.assert_allclose(M.upper, 1 / 3, atol=2e-6)
    # the state only shrinks: it stays in its cone, or on its border
    assert all(q in s for q, s in enumerate(M.successors))


def test_no_event_by_the_time_given(loop):
    assert np.isinf(loop.waiting_time([[1.0, 0.0]], 0.01)[0])
    with pytest.raises(ValueError, match="no event"):
        loop.step([[1.0, 0.0]], 0.01)
    with pytest.raises(ValueError, match="how long"):
        loop.waiting_time([[1.0, 0.0]])


def test_bad_loops_and_states(loop):
    with pytest.raises(ValueError, match="same size"):
        HeldLinearLoop(np.eye(2), np.eye(3), np.eye(4))
    with pytest.raises(ValueError, match="right after"):
        HeldLinearLoop(A, B @ K, np.eye(4))
    with pytest.raises(ValueError, match="cap"):
        HeldLinearLoop.relative_error(A, B, K, 0.05, cap=-1)
    with pytest.raises(ValueError, match="not zero"):
        loop.waiting_time([[0.0, 0.0]], 1.0)


# ------------------------------------------------------------------ the cones


@pytest.mark.parametrize(
    "cones",
    [planar_cover(2), planar_cover(7), faces_cover(2, 3), faces_cover(3, 2), faces_cover(4, 1)],
)
def test_covers(cones):
    """The cones cover the space; both descriptions agree; -R_i is R_{i + q/2}."""
    x = states(500, cones.dim)
    q = cones.locate(x)
    assert (cones.depth(x).max(axis=1) >= -1e-12).all()
    np.testing.assert_array_equal(cones.locate(-x), (q + len(cones) // 2) % len(cones))
    for i, G in enumerate(cones.generators):
        inside = np.random.default_rng(i).random((20, len(G))) @ G
        assert (cones.depth(inside)[:, i] >= -1e-12).all()


def test_the_cones_are_numbered_as_in_the_source():
    x = np.array([[0.1, 1.0], [1.0, 0.01], [1.0, -0.01], [-0.1, -1.0], [-0.1, 1.0]])
    np.testing.assert_array_equal(planar_cover(10).locate(x) + 1, [1, 5, 6, 11, 20])


def test_bad_covers():
    with pytest.raises(ValueError, match="pointed"):
        planar_cover(1)
    with pytest.raises(ValueError, match="whole"):
        faces_cover(1, 2)


# ------------------------------------------------------------------ the numbers of the source


def test_bounds_of_fig_2(model):
    """Every interval lies in the source's, and touches the true extremes."""
    low = [0.107, 0.106, 0.107, 0.116, 0.136, 0.172, 0.241, 0.201, 0.142, 0.117] * 2
    high = [0.12, 0.11, 0.12, 0.14, 0.18, 0.25, 0.32, 0.32, 0.21, 0.15] * 2
    assert (model.lower >= low).all() and (model.lower <= np.add(low, 0.0015)).all()
    assert (model.upper <= high).all() and (model.upper >= np.subtract(high, 0.01)).all()
    assert model.precision == pytest.approx(0.1133, abs=1e-4)


def test_next_cones_of_fig_6(loop, model):
    """The figure lacks 6 -> 6 and 16 -> 16; one state shows that the arrow exists."""
    for q, s in enumerate(model.successors):
        assert set(s) == {q, (q + 1) % 20}
    x = np.array([[1.0, -0.05]])
    y = loop.step(x, 1.0)
    assert model.cones.locate(x)[0] == model.cones.locate(y)[0] == 5


def test_an_upper_bound_of_fig_4_is_too_small(loop):
    """Cone 75 of 100 has 0.27 in the figure."""
    a = 0.74 * np.pi
    assert loop.waiting_time([[np.sin(a), np.cos(a)]], 1.0)[0] == pytest.approx(0.270205, abs=1e-6)


# ------------------------------------------------------------------ soundness


def assert_right(loop, model, x, look):
    t, y, q = loop.waiting_time(x, look), loop.step(x, look), model.cones.locate(x)
    assert (model.lower[q] <= t).all() and (t <= model.upper[q]).all()
    for a, b in zip(q, model.cones.locate(y)):
        assert b in model.successors[a]


def test_random_loops_in_the_plane():
    rng = np.random.default_rng(3)
    done = 0
    for _ in range(12):
        try:
            loop = HeldLinearLoop.relative_error(
                rng.normal(size=(2, 2)), np.eye(2), -np.eye(2) * 2 + rng.normal(size=(2, 2)), 0.1
            )
            M = cone_model(loop, planar_cover(6), 1.5, pieces=40, tol=1e-4)
        except ValueError as e:
            assert "no event was proven" in str(e)
            continue
        done += 1
        assert_right(loop, M, states(500, seed=done), 1.5)
    assert done >= 4


def test_three_state_variables():
    pytest.importorskip("cvxpy")
    loop = HeldLinearLoop.relative_error(A3, B3, K3, 0.05, cap=0.6)
    M = cone_model(loop, faces_cover(3, 2), pieces=30, tol=1e-3, slice_length=0.05)
    assert M.n_states == 24 and M.upper.max() <= 0.6
    x = states(1500, 3)
    assert_right(loop, M, x, 0.6)
    t, q = loop.waiting_time(x), M.cones.locate(x)
    slack = [t[q == s].min() - M.lower[s] for s in range(24)]
    assert max(slack) < 0.03  # the inequalities are not exact here, but close


def test_a_longest_wait():
    """A stable plant whose input does nothing in one direction may never trigger there."""
    args = np.diag([-1.0, 0.0]), np.eye(2), np.diag([0.0, -1.0]), 0.5
    with pytest.raises(ValueError, match="no event was proven"):
        cone_model(HeldLinearLoop.relative_error(*args), planar_cover(4), 0.3)
    loop = HeldLinearLoop.relative_error(*args, cap=0.3)
    M = cone_model(loop, planar_cover(4))
    np.testing.assert_allclose(M.upper, 0.3)
    np.testing.assert_allclose(M.lower, 0.3)
    assert_right(loop, M, states(200), 0.3)
    with pytest.raises(ValueError, match="cap"):
        cone_model(loop, planar_cover(4), 0.1)


def test_the_rest_of_the_polynomials_is_bounded(loop):
    """Lemma 2: the true matrices lie in the hull of the few, up to the rest."""
    pieces = ec._Pieces(loop, 2)
    S, rest = pieces.form(0.2, 0.1)
    s = np.linspace(0, 0.1, 21)
    for r in s:
        w = (r / 0.1) ** np.arange(4)
        w[-1] = 0.0
        inside = np.einsum("i,ijk->jk", w[:-1] - w[1:], S)
        assert np.linalg.norm(loop.form(0.2 + r) - inside, 2) <= rest
    assert rest < 0.1


def test_sign_on_a_cone():
    """-a^2 + 4ab - b^2 is not negative for all a, b >= 0; -a^2 + ab - b^2 is, and
    -a^2 - 4ab - b^2 is although the form has both signs."""
    first = ec._SignTest(np.eye(2), np.eye(2))
    for middle, yes in ((2.0, False), (0.5, True), (-2.0, True), (1.0, False)):
        assert first.negative(np.array([[-1, middle], [middle, -1.0]]), 0.0) is yes
    assert not first.negative(np.array([[-1, 0.5], [0.5, -1.0]]), 0.6)


def test_two_ways_to_find_the_next_cones(loop, model, monkeypatch):
    monkeypatch.setattr(ec, "_planar_hits", ec._cone_hits)
    other = cone_model(loop, planar_cover(10), 1.0)
    for a, b in zip(model.successors, other.successors):
        np.testing.assert_array_equal(a, b)


# ------------------------------------------------------------------ what comes out


def test_record(loop, model):
    A = model.as_abstraction()
    assert isinstance(A.relation.output_match, OutputInclusion)
    assert A.concrete.time.shortest == model.lower.min()
    report = check_relation(
        A,
        simulator=lambda x, u, rng: loop.step(x, 1.0)[0],
        states=states(40),
        n=40,
        rng=np.random.default_rng(0),
    )
    assert report.n_moves > 0 and not any(report.n_violations.values())
    w = A.relation.witness
    assert w.contains([0.0, 1.0], 0) and w.contains([0.0, 1.0], 19)  # on the border of both
    assert not w.contains([0.0, 0.0], 0) and not w.contains([0.0, 1.0], 5)
    with pytest.raises(ValueError, match="origin"):
        w.abstract_state([0.0, 0.0])
    low, high = model.interval_of([1.0, -0.05])
    assert (low, high) == (model.lower[5], model.upper[5])


def test_a_smaller_interval_is_refuted(loop, model):
    from dataclasses import replace

    wrong = replace(model, upper=model.lower + 0.3 * (model.upper - model.lower))
    report = check_relation(
        wrong.as_abstraction(),
        simulator=lambda x, u, rng: loop.step(x, 1.0)[0],
        states=states(40),
        n=40,
        rng=np.random.default_rng(0),
    )
    assert report.n_violations["output"] > 0


def test_average_waiting_time(loop):
    M = cone_model(loop, planar_cover(40), 1.0, tol=1e-4)
    low, high = M.average_waiting_time()
    x, total = np.array([[1.0, 0.3]]), 0.0
    for _ in range(200):
        total += loop.waiting_time(x, 0.5, 50)[0]
        x = loop.step(x, 0.5, 50)
    assert low - 0.002 <= total / 200 <= high + 0.002
    assert 0.1 < low < high < 0.32


def test_timed_automaton(model):
    """Every measurement comes within 0.32 s; not every one within 0.3 s."""
    T = model.timed_automaton()
    assert len(T.locations) == 20 and len(T.edges) == 40 and not T.is_empty()

    def within(bound):
        return TimedAutomaton(
            ("ok",), "ok", ("z",), (TimedEdge("ok", "ok", "measure", f"z <= {bound}", "z"),)
        )

    assert check(T, within("0.32"))
    late = check(T, within("0.3"))
    assert not late
    first = model.timed_automaton(initial=3)
    assert first.initial == ("R4",)
    # outward rounding
    for e in T.edges:
        q = int(e.source[1:]) - 1
        assert not e.guard.evaluate({"c": model.lower[q] - 0.002})
        assert e.guard.evaluate({"c": model.lower[q]}) and e.guard.evaluate({"c": model.upper[q]})


def test_bad_arguments(loop):
    with pytest.raises(ValueError, match="state variables"):
        cone_model(loop, faces_cover(3, 1), 1.0)
    with pytest.raises(ValueError, match="longest"):
        cone_model(loop, planar_cover(4))
    with pytest.raises(ValueError, match="at least 1"):
        cone_model(loop, planar_cover(4), 1.0, order=0)


def test_a_wide_reachable_set_misses_no_cone():
    """The widened set is wider than half a turn: every cone a point of it lies in is named."""
    points = np.array([[-1.39, -0.714], [-0.604, -1.007], [-1.143, -0.845], [-1.043, -1.066]])
    cones = planar_cover(6)
    facets = np.concatenate([cones.facets, -cones.facets])
    hits = ec._planar_hits(points, 1.12892, facets)
    a = np.linspace(0, 2 * np.pi, 400)
    near = (points[:, None] + 1.1289 * np.stack([np.cos(a), np.sin(a)], axis=1)).reshape(-1, 2)
    assert hits[np.unique(cones.locate(near))].all()


def test_a_long_look_changes_neither_bounds_nor_simulation():
    fast = HeldLinearLoop.relative_error([[0, 1], [-400, 0]], [[0], [1]], [[-1, -1]], 0.5)
    short, long = (cone_model(fast, planar_cover(20), t) for t in (1.0, 300.0))
    np.testing.assert_allclose(short.upper, long.upper, atol=1e-5)
    x = states(400)
    t, q = long.as_system().output_map(x).ravel(), long.cones.locate(x)
    assert np.all((t >= long.lower[q] - 1e-9) & (t <= long.upper[q] + 1e-9))


def test_an_unstable_loop_with_a_far_cap():
    loop = HeldLinearLoop.relative_error(A, B, K, 0.05, cap=1e4)
    assert cone_model(loop, planar_cover(10)).upper.max() < 0.35


def test_the_automaton_keeps_the_cap():
    M = cone_model(HeldLinearLoop.relative_error(A, B, K, 0.05, cap=0.3), planar_cover(10))
    assert M.upper.max() == 0.3
    text = str([edge.guard for edge in M.timed_automaton().edges])
    assert "Fraction(3, 10)" in text and "301" not in text


def test_a_loop_that_ends_at_the_origin_is_refused():
    loop = HeldLinearLoop(np.zeros((2, 2)), -np.eye(2), -np.eye(4), cap=1.0)
    with pytest.raises(ValueError, match="origin"):
        cone_model(loop, planar_cover(3))
    # the same condition, but the state is not moved: x stays x
    still = HeldLinearLoop(np.zeros((2, 2)), np.zeros((2, 2)), -np.eye(4), cap=1.0)
    assert cone_model(still, planar_cover(3)).upper.max() == 1.0


def test_a_gain_of_the_wrong_shape():
    with pytest.raises(ValueError, match="row per"):
        HeldLinearLoop.relative_error(np.eye(3), np.ones((3, 2)), np.ones((3, 2)), 0.05)


def test_an_infinite_matrix_proves_nothing():
    cones = planar_cover(3)
    test = ec._SignTest(cones.generators[0], cones.facets[0])
    assert not test.negative(np.array([[-np.inf, 0], [0, -1.0]]), 0.0)
    assert not test.negative(-np.eye(2), np.inf)
