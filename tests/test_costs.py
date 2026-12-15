"""Costs on finite abstractions (CR-5): Reissig and Rungger 2019, Algorithm 1 and the upper
bound on the closed-loop cost."""

import numpy as np
import pytest

import ddma
from ddma import RectangularPartition
from ddma.core import (
    Box,
    CostBound,
    CostProblem,
    ExplicitTransitions,
    FiniteCosts,
    OnDemandTransitions,
    optimal_stopping,
    value_iteration,
)
from ddma.methods.symbolic import build_box_abstraction


def _random_system(rng, n, m, stale=False):
    en = rng.random((n, m)) < 0.7
    rows, ptr = [], [0]
    for q in range(n):
        for p in range(m):
            if en[q, p] or (stale and rng.random() < 0.5):
                s = np.unique(rng.integers(0, n, rng.integers(1, 4)))
                rows.append(s)
                ptr.append(ptr[-1] + s.size)
            else:
                ptr.append(ptr[-1])
    idx = np.concatenate(rows) if rows else np.zeros(0, np.int64)
    return ExplicitTransitions(en, np.array(ptr), idx)


def _random_costs(rng, n, m):
    G = np.where(rng.random(n) < 0.4, rng.integers(0, 5, n).astype(float), np.inf)
    g = rng.integers(0, 4, (n, m)).astype(float)
    g[rng.random((n, m)) < 0.1] = np.inf
    return FiniteCosts(G, g)


def _closed_loop_worst(T, costs, res):
    """Worst-case cost of the controller (policy or stop) by recursion; fails on a cycle."""
    memo, busy = {}, set()

    def J(q):
        if q in memo:
            return memo[q]
        assert q not in busy, "the controller cycles"
        busy.add(q)
        p = int(res.policy[q])
        if p < 0:
            out = costs.terminal[q]
        else:
            ys = T.successors(q, p)
            out = max(costs.step_costs(q, p, ys)[i] + J(int(y)) for i, y in enumerate(ys))
        busy.discard(q)
        memo[q] = out
        return out

    return np.array([J(q) if np.isfinite(res.value[q]) else np.inf for q in range(T.n_states)])


@pytest.mark.parametrize("stale", [False, True])
def test_dijkstra_equals_value_iteration_and_is_attained(stale):
    """Algorithm 1 gives the maximal fixed point of the operator (Thm. IV.1, VII.3), and its
    controller attains it, settling successors first (it stops within |Q| steps). Rows
    stored for disabled pairs are ignored."""
    rng = np.random.default_rng(1)
    for _ in range(200):
        n, m = int(rng.integers(2, 9)), int(rng.integers(1, 4))
        T = _random_system(rng, n, m, stale)
        c = _random_costs(rng, n, m)
        res = optimal_stopping(T, c)
        np.testing.assert_array_equal(res.value, value_iteration(T, c))
        np.testing.assert_array_equal(_closed_loop_worst(T, c, res), res.value)
        rank = np.full(n, n)
        rank[res.order] = np.arange(res.order.size)
        for q in np.flatnonzero(res.policy >= 0):
            assert T.enabled_mask[q, res.policy[q]]
            assert (rank[T.successors(q, int(res.policy[q]))] < rank[q]).all()
        assert not (res.stop & (res.policy >= 0)).any()
        assert (res.stop == (np.isfinite(res.value) & (res.policy < 0))).all()


def test_minimum_time_equals_reach_avoid_steps():
    """Time to target with step 1 is the reach-avoid value (worst-case number of steps)."""
    rng = np.random.default_rng(2)
    for _ in range(100):
        n, m = int(rng.integers(2, 12)), int(rng.integers(1, 4))
        T = _random_system(rng, n, m)
        target = rng.random(n) < 0.3
        avoid = (rng.random(n) < 0.2) & ~target
        g = np.ones((n, m))
        g[avoid] = np.inf
        res = optimal_stopping(T, FiniteCosts(np.where(target, 0.0, np.inf), g))
        ra = T.reach_avoid(target, avoid)
        np.testing.assert_array_equal(res.value, ra.value)


def test_successor_dependent_costs_and_on_demand_form():
    """A running cost that depends on the successor, on a form computed on demand."""
    rng = np.random.default_rng(3)
    for _ in range(50):
        n, m = int(rng.integers(2, 8)), int(rng.integers(1, 3))
        E = _random_system(rng, n, m)
        T = OnDemandTransitions(n, m, lambda q, p, E=E: E.successors(q, p))
        weights = rng.integers(0, 3, (n, m, n)).astype(float)
        c = FiniteCosts(
            np.where(rng.random(n) < 0.4, 0.0, np.inf),
            lambda q, p, ys, w=weights: w[q, p, ys],
        )
        res = optimal_stopping(T, c)
        np.testing.assert_array_equal(res.value, value_iteration(T, c))
        np.testing.assert_array_equal(_closed_loop_worst(T, c, res), res.value)


def test_finite_horizon():
    """value_iteration with a horizon k is the best cost when stopping within k steps."""
    # chain 0 -> 1 -> 2 (target), cost 1 per step; 0 also has a direct move of cost 5
    en = np.array([[True, True], [True, False], [False, False]])
    ptr = np.array([0, 1, 2, 3, 3, 3, 3])
    idx = np.array([1, 2, 2])
    T = ExplicitTransitions(en, ptr, idx)
    c = FiniteCosts([np.inf, np.inf, 0.0], np.array([[1.0, 5.0], [1.0, 0.0], [0.0, 0.0]]))
    np.testing.assert_array_equal(value_iteration(T, c, horizon=1), [5.0, 1.0, 0.0])
    np.testing.assert_array_equal(value_iteration(T, c), [2.0, 1.0, 0.0])
    for bad in (-1, 2.5):
        with pytest.raises(ValueError):
            value_iteration(T, c, horizon=bad)
    res = optimal_stopping(T, c)
    assert res.policy.tolist() == [0, 0, -1] and res.stop.tolist() == [False, False, True]


def test_records_validate():
    with pytest.raises(ValueError):
        FiniteCosts([-1.0], np.zeros((1, 1)))
    with pytest.raises(ValueError):
        FiniteCosts([0.0], np.full((1, 1), np.nan))
    with pytest.raises(ValueError):
        FiniteCosts([0.0], np.zeros((2, 1)))
    with pytest.raises(ValueError):
        FiniteCosts([0.0], np.zeros((1, 1)), side="lower")
    with pytest.raises(ValueError):
        CostBound("x", side="sideways")
    with pytest.raises(ValueError):
        CostProblem.minimum_time(Box([0], [1]), step=0.0)
    T = ExplicitTransitions(np.ones((2, 1), bool), np.array([0, 1, 2]), np.array([1, 1]))
    with pytest.raises(ValueError):
        optimal_stopping(T, FiniteCosts([0.0], np.zeros((1, 1))))
    bad = FiniteCosts([np.inf, 0.0], lambda q, p, ys: -np.ones(len(ys)))
    with pytest.raises(ValueError):
        optimal_stopping(T, bad)


def test_cost_problem_run_cost():
    P = CostProblem.minimum_time(Box([0.4], [0.7]), avoid=Box([0.0], [0.1]), step=0.5)
    xs = np.array([[0.2], [0.3], [0.5]])
    us = np.zeros((2, 1))
    assert P.run_cost(xs, us) == pytest.approx(1.0)
    assert P.run_cost(np.array([[0.05], [0.5]]), np.zeros((1, 1))) == np.inf
    assert P.run_cost(np.array([[0.2]]), np.zeros((0, 1))) == np.inf  # stopped off target
    R = CostProblem.minimum_time(Box([0.4], [0.7]), avoid=Box([0.6], [0.8]))
    assert R.run_cost(np.array([[0.5], [0.65]]), np.zeros((1, 1))) == np.inf  # stops in avoid
    Q = CostProblem.reach_avoid(Box([0.4], [0.7]), running=lambda x, y, u: u[:, 0] ** 2)
    assert Q.run_cost(xs, np.array([[1.0], [2.0]])) == pytest.approx(5.0)


def _logistic_box(lo, hi, u):
    f = lambda x: 4 * x * (1 - x)  # noqa: E731
    a, b = f(lo), f(hi)
    yhi = np.where((lo <= 0.5) & (hi >= 0.5), 1.0, np.maximum(a, b))
    return np.minimum(a, b), yhi


def _logistic_abstraction(N):
    """The cover of reissig2019symbolic, Sec. VIII-A: cells (i/N + [-1/(2N), 1/(2N)]) on
    [0, 1], i = 0..N."""
    edges = np.concatenate([[0.0], (np.arange(N) + 0.5) / N, [1.0]])
    return build_box_abstraction(
        _logistic_box,
        Box([0.0], [1.0]),
        np.zeros((1, 1)),
        RectangularPartition([edges]),
        assume_invariant=True,
    )


def test_logistic_map_upper_bound_holds_on_samples():
    """Minimum-time problem of reissig2019symbolic, Sec. VIII-A: the abstract value bounds
    the time to the target of every sampled closed-loop run (Thm. V.6, VI.4)."""
    D = Box([0.415], [0.69])
    P = CostProblem.minimum_time(D)
    A = _logistic_abstraction(85)
    lo, hi = A.X.cell_boxes(np.arange(A.n_states))
    target = (lo[:, 0] >= 0.415) & (hi[:, 0] <= 0.69)
    C = ddma.optimal_control(A, ddma.cell_costs(A, target, step=1.0), "minimum_time")
    x0 = np.random.default_rng(4).uniform(0, 1, (400, 1))
    bound = C.cost_bound(x0)
    assert np.isfinite(bound).mean() > 0.5
    step = lambda x, u, rng: 4 * x * (1 - x)  # noqa: E731
    for x, b in zip(x0, bound):
        if not np.isfinite(b):
            continue
        xs, us = ddma.simulate(step, C, x, 50)
        assert C.stops_at(xs[-1])
        assert P.run_cost(xs, us) <= b
    g = C.guarantee
    assert isinstance(g.claim, CostBound) and g.claim.side == "upper"
    assert g.results == ("R-0067", "R-0068")  # cells cover a domain only: R-0068 (H1)
    assert g.assumptions[0].certified and g.assumptions[1].name == "target_and_obstacle_cells"
    hand = ddma.optimal_control(A, FiniteCosts(np.zeros(A.n_states), np.ones((A.n_states, 1))))
    assert hand.guarantee.assumptions[0].certified is False  # hand-made costs


def test_logistic_map_bounds_tighten_with_finer_covers():
    """Finer covers prove finite bounds on more states (reissig2019symbolic, Fig. 4)."""
    fractions = []
    for N in (40, 85, 400):
        A = _logistic_abstraction(N)
        lo, hi = A.X.cell_boxes(np.arange(A.n_states))
        target = (lo[:, 0] >= 0.415) & (hi[:, 0] <= 0.69)
        C = ddma.optimal_control(A, ddma.cell_costs(A, target, step=1.0))
        fractions.append(np.isfinite(C.cost_bound(np.linspace(0, 1, 2001)[:, None])).mean())
    assert fractions[0] < fractions[1] < fractions[2]


def test_input_cells_quadratic_cost_and_guarantee():
    """Input cells: the running cost is bounded over the whole cell (R-0068), and the
    guarantee of a data-driven grid rests on the data chain and on R-0068 (new)."""
    bound = ddma.quadratic_input_cost([1.0, 2.0])
    np.testing.assert_allclose(bound(np.array([[-1.0, 0.5]]), np.array([[0.5, 1.0]])), [3.0])
    with pytest.raises(ValueError):
        ddma.quadratic_input_cost([-1.0])

    rng = np.random.default_rng(5)
    Z = rng.uniform(0, 1, (400, 2))
    Y = np.clip(0.8 * Z[:, :1] + 0.3 * Z[:, 1:], 0, 1)  # x+ = 0.8 x + 0.3 u, monotone
    sm = ddma.MinimalSimulatingMap(Z, Y, 0.0, 0.0)
    Xp = RectangularPartition.uniform([0.0], [1.0], 20)
    Up = RectangularPartition.uniform([0.0], [1.0], 4)
    A = ddma.SymbolicAbstraction(Xp, Up, sm)
    target = np.zeros(A.n_states, bool)
    target[-4:] = True
    c = ddma.cell_costs(A, target, step=0.1, input_cost=ddma.quadratic_input_cost([1.0]))
    C = ddma.optimal_control(A, c, "time_and_effort")
    assert np.isfinite(C.value).any()
    g = C.guarantee
    assert g.claim.problem == "time_and_effort" and "R-0068" in g.results
    assert g.status == "new_unproven"
    assert not g.assumptions[0].parameters["origin"].endswith("user")
    given = ddma.cell_costs(A, target, running=np.ones((A.n_states, A.n_inputs)))
    gg = ddma.optimal_control(A, given).guarantee
    assert gg.assumptions[0].certified is False
    assert gg.assumptions[1].name == "target_and_obstacle_cells"
    own = ddma.cell_costs(A, target, input_cost=lambda lo, hi: np.zeros(len(lo)))
    assert ddma.optimal_control(A, own).guarantee.assumptions[0].certified is False
    with pytest.raises(ValueError):
        ddma.cell_costs(A, target[:-1])
    with pytest.raises(ValueError):
        ddma.cell_costs(A, target, step=-1.0)
    with pytest.raises(ValueError):
        ddma.cell_costs(A, target, running=np.ones((2, 2)))
    with pytest.raises(ValueError):
        ddma.cell_costs(A, target, input_cost=lambda lo, hi: -np.ones(len(lo)))
