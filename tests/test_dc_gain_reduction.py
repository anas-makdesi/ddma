"""Smaller models of monotone systems from their steady states (Kawano et al. 2020, R-0169)."""

import numpy as np
import pytest

from ddma.core import Box, LinearSystem
from ddma.core.system.statespace import ContinuousTimeSystem, DiscreteTimeSystem, rk4_step
from ddma.core.system.timedomain import ContinuousTime, DiscreteTime, is_continuous_time
from ddma.methods import dc_gain_reduction as dg

pytest.importorskip("scipy")


def orthant(n):
    return Box(np.zeros(n), np.full(n, np.inf))


def network(seed=1, n=8, m=2):
    """A small network with the equations of the source, Sec. V, and fast enough decay."""
    rng = np.random.default_rng(seed)
    W = (rng.random((n, n)) < 0.35) * 1.0
    np.fill_diagonal(W, 0)
    r, lam = rng.uniform(0.5, 2, n), rng.uniform(0.5, 2, n)
    V = np.eye(n)[:, :m]

    def f(x, u, w=None):
        z = x @ W.T + u @ V.T
        return r * z / (1 + z) - lam * x

    return ContinuousTimeSystem(f, orthant(n), orthant(m))


def linear(seed=0, n=6, m=2, p=2, discrete=False):
    rng = np.random.default_rng(seed)
    A = rng.random((n, n)) * (rng.random((n, n)) < 0.6)
    A = 0.8 * A / np.abs(np.linalg.eigvals(A)).max()
    if not discrete:
        A = A - np.eye(n)
    B, C = rng.random((n, m)), rng.random((p, n))
    time = DiscreteTime() if discrete else ContinuousTime()
    return LinearSystem(A=A, B=B, C=C, state_space=orthant(n), input_space=orthant(m), time=time)


def run(system, x, inputs, dt=0.1):
    """The states of a run, one row per input."""
    out = [x]
    for u in inputs:
        u = u[None]
        if is_continuous_time(system.time):
            x = rk4_step(lambda a, b, c: system.rhs(a, b), x, u, None, dt, 4)
        else:
            x = system.step(x, u)
        out.append(x)
    return np.vstack(out)


AMPS = np.linspace(0.2, 2, 10)


# ------------------------------------------------------------------------ steady states


def test_steady_states_of_a_linear_system():
    for discrete in (False, True):
        s = linear(discrete=discrete)
        M = np.eye(6) - s.A if discrete else -s.A
        w = np.linalg.solve(M, s.B.sum(axis=1))
        got = dg.nonlinear_dc_gain(s, [1.0, 2.0], 200)
        assert np.allclose(got.states, [w, 2 * w], rtol=1e-9)
        assert np.allclose(got.average, w)
        above = dg.steady_upper_bounds(s, got, 200)
        assert np.all(above.states >= got.states) and np.allclose(above.states, got.states)


def test_finite_runs_are_below_and_bounds_above_the_steady_states():
    s = network()
    exact = dg.nonlinear_dc_gain(s, AMPS, 200).states
    short = dg.nonlinear_dc_gain(s, AMPS, 4)
    warm = dg.nonlinear_dc_gain(s, AMPS, 4, next_horizon=1)
    above = dg.steady_upper_bounds(s, short, 4)
    assert np.all(short.states <= exact + 1e-9) and np.max(exact - short.states) > 1e-3
    assert np.all(warm.states <= exact + 1e-9)
    assert np.all(above.states >= exact) and np.all(np.diff(above.states, axis=0) >= 0)
    U = np.repeat(AMPS[:, None], 2, axis=1)
    assert np.all(s.rhs(above.states, U) <= 1e-9)


def test_no_upper_bound_when_the_state_grows_without_limit():
    s = ContinuousTimeSystem(lambda x, u, w=None: u, orthant(1), orthant(1))
    with pytest.raises(ValueError, match="no upper bound"):
        dg.steady_upper_bounds(s, dg.SteadyStates([1.0], [[1.0]]), 1.0, doublings=20)


def test_every_level_is_reached_although_the_steady_state_jumps():
    """R-0169, item 2: "only if" of Thm. 3.5 of the source is false."""
    c = 1.8
    s = ContinuousTimeSystem(
        lambda x, u, w=None: -x + c * x**2 / (1 + x**2) + u, orthant(1), orthant(1)
    )
    a = np.linspace(0.01, 0.4, 118)
    w = dg.nonlinear_dc_gain(s, a, 2000, step=0.1).states[:, 0]
    k = int(np.argmax(np.diff(w)))
    assert w[k + 1] - w[k] > 0.3  # the values in between belong to no constant input
    z = 0.5 * (w[k] + w[k + 1])
    hold = z - c * z**2 / (1 + z**2)
    assert 0 < hold < a[k + 1]  # yet a nonnegative input holds the state there
    x = run(s, np.zeros((1, 1)), np.full((200, 1), 1.0))
    assert x.max() > z  # and an input leads past it from 0
    assert abs(s.rhs(np.array([[z]]), np.array([[hold]]))[0, 0]) < 1e-12


# ------------------------------------------------------------------------ truncation


@pytest.mark.parametrize("kind", ["ct", "dt", "ct_linear", "dt_linear"])
def test_output_of_the_truncated_model_stays_below(kind):
    if kind == "ct":
        s = network()
    elif kind == "dt":
        c = network()
        s = DiscreteTimeSystem(lambda x, u, w=None: x + 0.2 * c.rhs(x, u), orthant(8), orthant(2))
    else:
        s = linear(discrete=kind == "dt_linear")
    m = dg.truncate(s, [4, 1, 2])
    rng = np.random.default_rng(3)
    for _ in range(5):
        x0 = rng.random((1, s.n_x))
        u = rng.random((60, s.n_u)) * 2
        x, xr = run(s, x0, u), run(m.reduced, m.pair(x0), u)
        assert np.all(m.lift(xr) <= x + 1e-9)
        y, yr = dg._output(s, x), dg._output(m.reduced, xr)
        assert np.all(yr <= y + 1e-9) and np.max(y - yr) > 1e-3


@pytest.mark.parametrize("discrete", [False, True])
def test_exact_error_of_linear_truncation(discrete):
    s = linear(discrete=discrete)
    m = dg.truncate(s, [0, 2, 3])
    assert isinstance(m.reduced, LinearSystem)
    u_max = np.array([1.0, 0.5])
    eps = dg.truncation_error(m, u_max)
    rng = np.random.default_rng(0)

    def gap(u):
        x0 = np.zeros((1, 6))
        return run(s, x0, u) @ s.C.T - run(m.reduced, m.pair(x0), u) @ m.reduced.C.T

    for _ in range(5):
        g = gap(rng.random((100, 2)) * u_max)
        assert np.all(g >= -1e-12) and np.all(g <= eps)
    # the constant largest input comes as close as one likes
    assert np.allclose(gap(np.tile(u_max, (1500, 1)))[-1], eps, rtol=1e-6)
    assert np.allclose(dg.truncation_error(dg.truncate(s, range(6)), 1.0), 0, atol=1e-12)


def test_relation_of_the_truncated_model():
    from ddma.core import ErrorBound, RelationHolds

    s = linear()
    m = dg.truncate(s, [0, 1])
    U = Box([0, 0], [1, 1])
    a = m.as_abstraction(Box(np.zeros(6), np.zeros(6)), U)
    r = a.relation
    assert r.two_sided and r.left == "concrete" and r.kind == "simulation"
    assert isinstance(a.guarantees[0].claim, RelationHolds)
    assert isinstance(a.guarantees[1].claim, ErrorBound)
    eps = dg.truncation_error(m, 1.0)
    y = np.array([1.0, 2.0])
    assert r.output_match.matches(y + 0.9 * eps, y, r.precision)
    assert not r.output_match.matches(y - 0.1, y, r.precision)  # the order has a direction
    assert not r.output_match.matches(y + 1.1 * eps, y, r.precision)
    a.to_dict()
    # another start or a nonlinear system: the order remains, the size of the error is open
    for b in (
        m.as_abstraction(Box(np.zeros(6), np.ones(6)), U),
        dg.truncate(network(), [0, 1]).as_abstraction(Box(np.zeros(8), np.ones(8)), U),
    ):
        assert np.all(np.isinf(b.guarantees[1].claim.value))
    mono = [g for g in b.guarantees[0].assumptions if g.name == "monotone"][0]
    assert not mono.certified
    with pytest.raises(ValueError, match="nonnegative"):
        m.as_abstraction(Box(-np.ones(6), np.ones(6)), U)
    with pytest.raises(ValueError, match="dimension"):
        m.as_abstraction(Box([0], [1]), U)


def test_choice_of_states():
    g = [0.1, 3.0, 0.5, 2.0]
    assert dg.select_states(g).tolist() == [1, 3]
    assert dg.select_states(g, always=[0]).tolist() == [0, 1, 3]
    assert dg.select_states(g, 2, always=[0]).tolist() == [0, 1]
    assert dg.select_states(g, 3).tolist() == [1, 2, 3]
    with pytest.raises(ValueError, match="order"):
        dg.select_states(g, 5)
    s = linear()
    M = np.linalg.inv(-s.A)
    want = (s.C @ M).sum(axis=0) * (M @ s.B).sum(axis=1)
    assert np.allclose(dg.output_weighted_gain(s), want)


# ------------------------------------------------------------------------ clustering


def test_cluster_states():
    W = np.array([[1.0, 1.1, 3.0, 3.05, 9.0]])
    s = dg.SteadyStates([1.0], W)
    assert dg.cluster_states(s, clusters=3).tolist() == [0, 0, 1, 1, 2]
    lab = dg.cluster_states(s, distance=0.2)
    assert len(set(lab.tolist())) == 3 and lab[0] == lab[1] and lab[2] == lab[3]
    assert len(set(dg.cluster_states(s, distance=0.07).tolist())) == 4
    with pytest.raises(ValueError, match="either"):
        dg.cluster_states(s)
    with pytest.raises(ValueError, match="1..n"):
        dg.cluster_states(s, clusters=6)


def test_interpolation_meets_the_conditions_of_the_source():
    s = network()
    G = dg.nonlinear_dc_gain(s, AMPS, 100)
    lab = dg.cluster_states(G, clusters=3)
    P = dg.SteadyStateInterpolation(G, lab)
    gamma = (lab == np.arange(3)[:, None]).astype(float)
    assert np.allclose(P(G.states @ gamma.T), G.states, atol=1e-12)
    assert np.all(P(np.zeros(3)) == 0) and P.matrix is None
    z = np.random.default_rng(0).random((200, 3)) * 1.5 * (G.states @ gamma.T).max(axis=0)
    assert np.allclose(P(z) @ gamma.T, z)
    more = z.copy()
    more[:, 1] += 0.3
    d = P(more) - P(z)
    assert np.all(d >= -1e-12) and np.all(d[:, lab != 1] == 0)


def test_one_amplitude_gives_a_matrix_and_keeps_the_dc_gain():
    """Remark 4.9 of the source: exact steady state for the linear system."""
    s = linear()
    G = dg.nonlinear_dc_gain(s, [1.0], 300)
    m = dg.cluster_model(s, G, [0, 0, 1, 1, 1, 0])
    assert isinstance(m.reduced, LinearSystem) and m.projection.matrix.shape == (6, 2)
    small = dg.nonlinear_dc_gain(m.reduced, [1.0, 3.0], 300).states
    big = dg.nonlinear_dc_gain(s, [1.0, 3.0], 300).states
    assert np.allclose(m.lift(small), big, rtol=1e-6)


def test_clustered_model_is_bounded_only_from_points_above():
    """R-0169, item 6: end states of finite runs give no bound, points from above do."""
    s = network()
    short = dg.nonlinear_dc_gain(s, AMPS, 3)
    lab = dg.cluster_states(short, clusters=3)
    low = dg.cluster_model(s, short, lab)
    above = dg.steady_upper_bounds(s, short, 20)
    high = dg.cluster_model(s, above, lab)
    rng = np.random.default_rng(1)
    for k in (0, 4, 9):
        a = AMPS[k]
        assert not low.bounded_by(a, short.states[k])
        assert high.bounded_by(a, above.states[k])
        x = run(high.reduced, np.zeros((1, 3)), a * rng.random((200, 2)))
        assert np.all(x <= high.pair(above.states[k]) + 1e-9)
        x = run(low.reduced, np.zeros((1, 3)), np.full((400, 2), a))
        assert np.any(x[-1] > low.pair(short.states[k]) + 1e-3)
    own = dg.cluster_model(s, above, lab, projection=high.projection)
    assert np.allclose(own.reduced.rhs(np.ones((1, 3)), np.ones((1, 2))),
                       high.reduced.rhs(np.ones((1, 3)), np.ones((1, 2))))  # fmt: skip


def test_a_state_that_the_input_never_reaches():
    f = ContinuousTimeSystem(
        lambda x, u, w=None: np.column_stack([u[:, 0] - x[:, 0], -x[:, 1], -x[:, 2]]),
        orthant(3), orthant(1),
    )  # fmt: skip
    G = dg.nonlinear_dc_gain(f, [1.0, 2.0], 30)
    P = dg.SteadyStateInterpolation(G, [0, 1, 1])
    assert np.allclose(P(np.array([1.0, 4.0]))[1:], [2, 2])


# ------------------------------------------------------------------------ refusals


def test_wrong_input_is_refused():
    s = linear()
    bad = LinearSystem(A=-np.eye(2), B=[[1.0], [-1.0]], C=np.eye(2), state_space=orthant(2),
                       input_space=orthant(1))  # fmt: skip
    with pytest.raises(ValueError, match="not monotone"):
        dg.truncate(bad, [0])
    shifted = ContinuousTimeSystem(lambda x, u, w=None: 1 - x + u, orthant(1), orthant(1))
    with pytest.raises(ValueError, match="f\\(0, 0\\) = 0"):
        dg.nonlinear_dc_gain(shifted, [1.0], 1.0)
    grows = LinearSystem(A=[[1.1]], B=[[1.0]], C=[[1.0]], state_space=orthant(1),
                         input_space=orthant(1))  # fmt: skip
    with pytest.raises(ValueError, match="not stable"):
        dg.output_weighted_gain(grows)
    for keep in ([], [0, 0], [9], [0.5]):
        with pytest.raises(ValueError, match="keep"):
            dg.truncate(s, keep)
    with pytest.raises(TypeError, match="linear"):
        dg.truncation_error(dg.truncate(network(), [0]), 1.0)
    with pytest.raises(ValueError, match="nonnegative"):
        dg.truncation_error(dg.truncate(s, [0]), -1.0)
    with pytest.raises(ValueError, match="increasing"):
        dg.nonlinear_dc_gain(s, [2.0, 1.0], 1.0)
    for a, W in (([1.0], [[-1.0]]), ([0.0], [[1.0]]), ([1.0, 2.0], [[1.0]])):
        with pytest.raises(ValueError):
            dg.SteadyStates(a, W)
    G = dg.SteadyStates([1.0, 2.0], [[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(ValueError, match="fall"):
        dg.SteadyStateInterpolation(G, [0, 1])
    with pytest.raises(ValueError, match="gap"):
        dg.SteadyStateInterpolation(dg.SteadyStates([1.0], [[1.0, 2.0]]), [0, 2])


# ------------------------------------------------------------------------ control


def test_control_through_a_model_that_keeps_states():
    from ddma.benchmarks.building_control import benchmark_bas7_control
    from ddma.methods import reduced_control as rc

    b = benchmark_bas7_control()
    s, X0, U, W = b.system, b.sets["X0"], b.sets["U"], b.sets["W"]
    u, w = 0.5 * (U.lo + U.hi), 0.5 * (W.lo + W.hi)
    I = np.eye(7)  # noqa: E741
    whole = rc.projected_reduction(s, I, I, u, w)
    lo, hi = rc.error_range(whole, X0, U, W, steps=6)
    spread = np.maximum(-lo, hi).max()  # the disturbance only
    keep = [0, 2]
    m = rc.projected_reduction(s, I[keep], I[:, keep], u, w)
    lo, hi = rc.error_range(m, X0, U, W, steps=6)
    err = np.maximum(-lo, hi).max()
    bt = rc.balanced_reduction(s, 2, u, w)
    lo, hi = rc.error_range(bt, X0, U, W, steps=6)
    assert spread < err < np.maximum(-lo, hi).max()  # 0.173 against 0.228 kelvin
    pts, safe = np.linspace(15, 22, 8)[:, None], b.spec.sets["safe_output"]
    kw = dict(cells=(20, 20), inputs=pts)
    res = rc.control_through_reduction(s, X0, U, W, safe, 6, model=m, **kw)
    assert res.info["order"] == 2 and res.info["hsv"] is None
    same = rc.control_through_reduction(s, X0, U, W, safe, 6, model=bt, **kw)
    ref = rc.control_through_reduction(s, X0, U, W, safe, 6, order=2, **kw)
    assert np.array_equal(same.error[0], ref.error[0])
    with pytest.raises(ValueError, match="order"):
        rc.control_through_reduction(s, X0, U, W, safe, 6, **kw)
    with pytest.raises(ValueError, match="order"):
        rc.control_through_reduction(s, X0, U, W, safe, 6, model=m, order=3, **kw)
    with pytest.raises(ValueError, match="another plant"):
        rc.control_through_reduction(
            benchmark_bas7_control().system, X0, U, W, safe, 6, model=m, **kw
        )
    with pytest.raises(ValueError, match="shape"):
        rc.projected_reduction(s, I[keep], I, u, w)


def test_comparison_entries():
    from ddma import comparison as cmp

    names = [m.name for m in cmp.methods("output_safety_control") if "dc_gain" in m.name]
    r = cmp.compare(benchmarks=["bas7_control"], methods=names, raise_errors=True)
    by = {x.method.removeprefix("ddma.dc_gain_reduction.truncate."): x.metrics for x in r.runs}
    assert all(m["violation_rate"] == 0 for m in by.values())
    for k in ("k2", "k3"):
        assert by[k + ".least_error"]["largest_error"] <= by[k]["largest_error"]
    assert by["k2"]["certified_fraction"] > 0.8


# ------------------------------------------------------------------------ after the review


def cascade(**kw):
    return LinearSystem(
        A=[[-1.0, 0], [3, -1]], B=[[1.0], [0]], C=[[0.0, 1]], state_space=orthant(2),
        input_space=orthant(1), time=ContinuousTime(), **kw,
    )  # fmt: skip


def test_upper_bounds_of_cascades_and_near_the_smallest_steady_state():
    s = cascade()
    for horizon in (5, 50):
        w = dg.nonlinear_dc_gain(s, [1.0], horizon)
        z = dg.steady_upper_bounds(s, w, 50).states
        assert np.all(z >= [1, 3]) and np.allclose(z, [1, 3], atol=1e-4)
    square = ContinuousTimeSystem(
        lambda x, u, w=None: np.column_stack([u[:, 0] - x[:, 0], 10 * x[:, 0] ** 2 - x[:, 1]]),
        orthant(2), orthant(1),
    )  # fmt: skip
    z = dg.steady_upper_bounds(square, dg.nonlinear_dc_gain(square, [1.0], 40), 40).states
    assert np.all(z >= [1, 10]) and np.allclose(z, [1, 10], atol=1e-3)
    fold = ContinuousTimeSystem(
        lambda x, u, w=None: -x + 1.8 * x**2 / (1 + x**2) + u, orthant(1), orthant(1)
    )
    w = dg.nonlinear_dc_gain(fold, [0.15], 500)
    z = dg.steady_upper_bounds(fold, w, 500).states
    assert w.states[0, 0] <= z[0, 0] < 0.3  # not the larger steady state 1.24


@pytest.mark.parametrize("b", [1.0, 1e-10])
def test_no_upper_bound_for_an_integrator_in_discrete_time(b):
    est = dg.SteadyStates([1.0], [[1.0]])
    kw = dict(state_space=orthant(1), input_space=orthant(1), time=DiscreteTime())
    with pytest.raises(ValueError, match="not stable"):
        dg.steady_upper_bounds(LinearSystem(A=[[1.0]], B=[[b]], C=[[1.0]], **kw), est, 10)
    s = DiscreteTimeSystem(lambda x, u, w=None: x + b * u, orthant(1), orthant(1))
    with pytest.raises(ValueError, match="no upper bound"):
        dg.steady_upper_bounds(s, est, 10)


def test_the_clustered_model_can_settle_below_the_steady_state():
    """R-0169, item 6: also with exact points."""

    def f(x, u, w=None):
        g = 10 * x[:, 0] ** 8 / (0.5**8 + x[:, 0] ** 8)
        return np.column_stack([u[:, 0] - x[:, 0], g - x[:, 1]])

    s = ContinuousTimeSystem(f, orthant(2), orthant(1))
    a = np.linspace(0.1, 1, 10)
    exact = dg.SteadyStates(a, np.column_stack([a, 10 * a**8 / (0.5**8 + a**8)]))
    m = dg.cluster_model(s, exact, [0, 0])
    end = dg.nonlinear_dc_gain(m.reduced, [0.5], 200).states[0, 0]
    assert end < 1 and m.pair(exact.states[4])[0] == pytest.approx(5.5)


def test_edge_cases_found_by_the_review():
    s = cascade()
    with pytest.raises(NotImplementedError, match="other than C x"):
        dg.truncate(cascade(output_map=lambda x: 10 * x[..., 1:]), [1])
    assert dg.select_states([0.1, 0.1, 0.1]).tolist() == [0, 1, 2]
    with pytest.raises(ValueError, match="positive"):
        dg.nonlinear_dc_gain(s, [1.0], 0)
    with pytest.raises(ValueError, match="whole number"):
        dg.nonlinear_dc_gain(linear(discrete=True), [1.0], 0.9)
    grows = LinearSystem(A=[[0.1, 0], [1, -1]], B=[[1.0], [0]], C=[[0.0, 1]],
                         state_space=orthant(2), input_space=orthant(1),
                         time=ContinuousTime())  # fmt: skip
    a = dg.truncate(grows, [1]).as_abstraction(Box([0, 0], [0, 0]), Box([0], [1]))
    assert np.all(np.isinf(a.guarantees[1].claim.value))
    a = dg.truncate(network(), [0]).as_abstraction(
        Box(np.zeros(8), np.ones(8)), Box([0, 0], [1, 1])
    )
    assert [q.certified for q in a.guarantees[0].assumptions if q.name == "complete"] == [False]
    m = dg.cluster_model(s, dg.SteadyStates([1.0], [[1.0, 3.0]]), [0, 1])
    with pytest.raises(ValueError, match="nonnegative"):
        m.bounded_by(1.0, [-1.0, 0.0])


def test_methods_do_not_apply_when_the_output_reads_many_states():
    from types import SimpleNamespace

    from ddma.methods.dc_gain_reduction_recipe import _applies

    s = linear(discrete=True, m=1)
    view = SimpleNamespace(system=s, n_u=1, n_x=6, sets={})
    assert "reads more than 2" in _applies(view, 2)
    assert "does not reduce" in _applies(view, 6)
    s = LinearSystem(
        A=np.diag([1.0, 0.5, 0.5]), B=np.ones((3, 1)), C=[[1.0, 0, 0]],
        state_space=orthant(3), input_space=orthant(1), time=DiscreteTime(),
    )  # fmt: skip
    view = SimpleNamespace(system=s, n_u=1, n_x=3, sets={})
    assert "not stable" in _applies(view, 2)


def test_projected_model_works_with_the_measuring_interface():
    from ddma.benchmarks.building_control import benchmark_bas7_control
    from ddma.methods import reduced_control as rc

    b = benchmark_bas7_control()
    s, U, W = b.system, b.sets["U"], b.sets["W"]
    V = np.eye(7)[:, [0, 2]]
    m = rc.projected_reduction(s, V.T, V, 0.5 * (U.lo + U.hi), 0.5 * (W.lo + W.hi))
    rc.balanced_interface(m, rc.lqr_gain(s, 10.0))
    with pytest.raises(ValueError, match="references"):
        rc.control_through_reduction(
            s, b.sets["X0"], U, W, b.spec.sets["safe_output"], 6, cells=(5, 5),
            inputs=np.array([[15.0]]), model=m, u_ref=[18.0],
        )  # fmt: skip


def nonlinear(f, n, discrete=False):
    record = DiscreteTimeSystem if discrete else ContinuousTimeSystem
    return record(lambda x, u, w=None: np.column_stack(f(*x.T, u[:, 0])), orthant(n), orthant(1))


@pytest.mark.parametrize(
    "f, n, discrete, amplitude",
    [
        (lambda x, u: [u - x / (1 + x)], 1, False, 1.0),
        (lambda x, u: [u - 2 * x / (1 + x)], 1, False, 2.0),
        (lambda x, y, u: [y + u - x, x - y], 2, False, 1.0),
        (lambda *z: [sum(z[:-1]) / 184 + z[-1]] * 184, 184, True, 1.0),
    ],
)
def test_rounding_gives_no_bound_when_the_runs_are_unbounded(f, n, discrete, amplitude):
    s = nonlinear(f, n, discrete)
    with pytest.raises(ValueError, match="no upper bound"):
        dg.steady_upper_bounds(s, dg.nonlinear_dc_gain(s, [amplitude], 20), 20)


@pytest.mark.parametrize(
    "f, n, discrete",
    [
        # a slow state that feeds another one: found with a longer run
        (lambda x, y, z, u: [0.5 * x + u, 0.9 * y + x**2, 0.5 * z + y**2], 3, True),
        (lambda x, y, z, u: [u - x, x**2 - 0.05 * y, y**2 - z], 3, False),
        # a state that the input does not reach stays at 0
        (lambda x, y, u: [u - x, y**2], 2, False),
        (lambda x, y, u: [0.5 * x + u, y], 2, True),
    ],
)
def test_bounds_of_cascades_and_of_states_at_rest(f, n, discrete):
    s = nonlinear(f, n, discrete)
    amplitudes = [0.1, 0.5, 1.0]
    exact = dg.nonlinear_dc_gain(s, amplitudes, 2000).states
    z = dg.steady_upper_bounds(s, dg.nonlinear_dc_gain(s, amplitudes, 50), 50).states
    # the slow state (time constant 20) has not settled after 50, so its bound is less tight
    assert np.all(z >= exact - 1e-12) and np.allclose(z, exact, rtol=0.08, atol=1e-6)


def test_more_wrong_arguments_are_refused():
    s = linear()
    for step in (0, -1, np.nan):
        with pytest.raises(ValueError, match="step"):
            dg.nonlinear_dc_gain(s, [1.0], 2, step=step)
    kw = dict(A=-np.eye(1), B=[[1.0]], C=[[1.0]], state_space=orthant(1), input_space=orthant(1))
    cut = LinearSystem(**kw, time=ContinuousTime(), output_map=lambda x: np.minimum(x, 1))
    with pytest.raises(NotImplementedError, match="output"):
        dg.nonlinear_dc_gain(cut, [1.0], 2)
