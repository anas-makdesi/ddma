"""Robust predictive control with boxes for monotone systems (ddma.methods.monotone_mpc)."""

import numpy as np
import pytest

from ddma.benchmarks import reactor_cascade as rc
from ddma.core import (
    Box,
    ContinuousTimeSystem,
    DataDrivenSystem,
    LinearSystem,
    PieceInputs,
    PlanningController,
    PlanNotProven,
    Polytope,
    check_plan,
)

pytest.importorskip("casadi")
from ddma.methods.embedding import EmbeddingSystem, natural_inclusion  # noqa: E402
from ddma.methods.interval_reachability import (  # noqa: E402
    JacobianBounds,
    MixedMonotoneReachability,
)
from ddma.methods.monotone_mpc import (  # noqa: E402
    BoxCuts,
    BoxPlanner,
    decomposition_from_slopes,
)

W = Box([-0.9], [0.9])
DOUBLE = LinearSystem([[2.0]], [[1.0]], Box([-10], [10]), Box([-5], [5]), E=[[1.0]], disturbance=W)


def double(x, w, xh, wh, u):
    return [2 * x[:, 0] + u[:, 0] + w[:, 0]]


def planner(parts, **more):
    given = dict(
        horizon=4,
        stage=lambda x, u, before: x[:, 0] ** 2 + 0.1 * u[:, 0] ** 2,
        final=lambda x: 10 * x[:, 0] ** 2,
        cuts=[(0, parts)],
    )
    return BoxPlanner(
        double, state_space=DOUBLE.state_space, input_space=DOUBLE.input_space, disturbance=W,
        **given | more,
    )  # fmt: skip


# ------------------------------------------------------------------------------------- the cuts


def test_cuts_fill_the_box_without_overlap():
    cuts = BoxCuts(3, [(1, 2), (0, 3)])  # each half of axis 1 is cut in three at its own places
    assert cuts.pieces == 6 and cuts.n_cuts == 1 + 2 * 2 and cuts.size == 11
    z = cuts.even([0, 0, 0], [3, 2, 1])
    assert np.all(z[[i for i, _ in cuts.order]] <= z[[j for _, j in cuts.order]])
    z[cuts.lower[:, 0][1]] = 0.25  # moves one cut in the first half only
    lo, hi = z[cuts.lower], z[cuts.upper]
    assert np.sum(np.prod(hi - lo, axis=1)) == pytest.approx(6)
    rng = np.random.default_rng(0)
    x = rng.uniform([0, 0, 0], [3, 2, 1], (500, 3))[:, None]
    assert np.all(np.sum(np.all((lo <= x) & (x <= hi), axis=2), axis=1) == 1)
    axes = cuts.axes()
    for i in range(3):
        assert set(axes[cuts.lower[:, i]]) == set(axes[cuts.upper[:, i]]) == {i}
    for bad in [(3, 2)], [(0, 0)]:
        with pytest.raises(ValueError, match="a cut is"):
            BoxCuts(3, bad)


# ------------------------------------------------------------------------------ plans and proofs


@pytest.mark.parametrize("parts, found", [(1, False), (2, False), (3, True), (4, True)])
def test_cuts_are_what_makes_a_plan_possible(parts, found):
    """With p pieces a box of width s becomes one of width 2 s / p + 1.8: impossible for p = 2."""
    p = planner(parts)
    plan = p([3.0])
    assert (plan is not None) == found
    if not found:
        assert "nfeasible" in p.status
        return
    proven = check_plan(DOUBLE, plan)
    assert proven.guarantee.claim.specification == "safety"
    assert not proven.guarantee.conditional()  # the room covers the tolerance of the solver
    assert plan.loop == 4 and plan.steps == 5
    for k in range(plan.steps + 1):
        check_plan(DOUBLE, plan.rest(k))


@pytest.mark.parametrize("parts", [3, 4, 8])
def test_the_largest_box_that_is_kept(parts):
    """At the corner s the input is -5: 2 s - 5 + 0.9 = s, so s = 4.1 is the best."""
    plan = planner(parts).kept_box()
    assert not check_plan(DOUBLE, plan, tol=0).guarantee.conditional()
    assert plan.sets[0].hi[0] == pytest.approx(4.1, abs=1e-3)
    assert plan.sets[0].lo[0] == pytest.approx(-4.1, abs=1e-3) and plan.loop == 0


def test_no_box_is_kept_without_enough_pieces():
    assert planner(2).kept_box() is None


def test_a_solver_that_fails_does_no_harm():
    p, calls = planner(4), []

    def seldom(x):
        calls.append(1)
        return p(x) if len(calls) % 7 == 1 else None

    controller = PlanningController(DOUBLE, seldom)
    x, rng = np.array([3.0]), np.random.default_rng(0)
    for _ in range(40):
        step = controller.step(x)
        assert not step.unexpected
        x = DOUBLE.step(x, step.input, rng.choice([-0.9, 0.9], 1))
        assert abs(x[0]) <= 4.1
    assert controller.guarantee.claim.specification == "safety"


def test_a_wrong_decomposition_is_found_by_the_check():
    """The planner believes in half of the disturbance. The check does not."""
    p = planner(4)
    p.W = Box([-0.45], [0.45])
    p._build()
    with pytest.raises(PlanNotProven, match="next"):
        check_plan(DOUBLE, p([3.0]))


def test_exact_boxes_do_not_grow_to_please_the_cost():
    """x+ = 0.5 x + w and a cost that wants x = 5: a larger box has an upper corner nearer to 5."""
    half = LinearSystem([[0.5]], [[1.0]], Box([-10], [10]), Box([-1e-3], [1e-3]), E=[[1.0]],
                        disturbance=W)  # fmt: skip
    values = []
    for exact in (True, False):
        p = BoxPlanner(
            lambda x, w, xh, wh, u: [0.5 * x[:, 0] + u[:, 0] + w[:, 0]],
            state_space=half.state_space, input_space=half.input_space, disturbance=W, horizon=3,
            stage=lambda x, u, before: (x[:, 0] - 5) ** 2, exact=exact,
        )  # fmt: skip
        plan = p([0.0])
        check_plan(half, plan)
        values.append(plan.sets[1].hi[0])
    assert values[0] == pytest.approx(0.9, abs=2e-3) and values[1] == pytest.approx(5, abs=1e-2)
    assert planner(1).exact and not planner(3).exact
    with pytest.raises(ValueError, match="without cuts"):
        planner(3, exact=True)


def test_shared_input_limits():
    """x+ = 0.9 x + u in two dimensions, and both inputs together at most 1."""
    s = LinearSystem(0.9 * np.eye(2), np.eye(2), Box([0, 0], [5, 5]), Polytope(
        np.vstack([np.eye(2), -np.eye(2), [[1, 1]]]), [1, 1, 1, 1, 1]))  # fmt: skip
    p = BoxPlanner(
        lambda x, w, xh, wh, u: 0.9 * x + u, state_space=s.state_space, input_space=s.input_space,
        horizon=3, stage=lambda x, u, before: (x[:, 0] - 3) ** 2 + (x[:, 1] - 3) ** 2,
    )  # fmt: skip
    plan = p([1.0, 1.0])
    check_plan(s, plan)
    assert plan.rules[0].k0.sum() == pytest.approx(1, abs=1e-4)


def test_the_last_input_counts_and_reset_forgets_it():
    p = planner(1, horizon=2, cuts=(), stage=lambda x, u, before: (u[:, 0] - before[:, 0]) ** 2,
                final=None, first_input=[1.5])  # fmt: skip
    p.d = None  # not needed any more: the program is built once
    assert p([0.0]) is None  # one piece can keep no box
    calm = LinearSystem([[0.0]], [[1.0]], Box([-10], [10]), Box([-5], [5]))
    p = BoxPlanner(
        lambda x, w, xh, wh, u: [u[:, 0]], state_space=calm.state_space,
        input_space=calm.input_space, horizon=2, first_input=[1.5],
        stage=lambda x, u, before: (u[:, 0] - before[:, 0]) ** 2,
    )  # fmt: skip
    assert p([0.0]).rules[0].k0[0] == pytest.approx(1.5, abs=1e-4)
    assert p.last_input == [1.5]  # an answer is not yet an input that was used
    p.applied([-2.0])
    assert p([0.0]).rules[0].k0[0] == pytest.approx(-2, abs=1e-4)
    p.reset()
    assert p([0.0]).rules[0].k0[0] == pytest.approx(1.5, abs=1e-4)
    assert p([11.0]) is None and "state space" in p.status


def test_numbers_next_to_symbols():
    """The disturbance is a number, the state a symbol: np.sin must take both."""
    from casadi import DM, SX, Function

    d = decomposition_from_slopes(
        lambda x, u, w: np.stack([np.sin(x[:, 0]) + np.sin(w[:, 0])], 1),
        [[-1.0, -1.0]],
        [[1.0, 1.0]],
        1,
    )
    s = np.empty((1, 1), object)
    s[0, 0] = SX.sym("x")
    w = np.array([[0.5]])
    out = np.asarray(d(s, w, s, w, np.zeros((1, 1)))).reshape(-1)[0]
    assert float(Function("f", [s[0, 0]], [out])(DM(0.3))) == pytest.approx(
        np.sin(0.3) + np.sin(0.5)
    )


def test_refusals():
    box = Box([-1], [1])
    good = dict(state_space=box, input_space=box)
    for bad, text in [
        (dict(horizon=0), "horizon"),
        (dict(room=-1), "room"),
        (dict(state_space=Box([-1], [np.inf])), "bounded"),
        (dict(input_space=Polytope([[1.0]], [1.0])), "limit"),
        (dict(input_space=Box([1], [1])), "interior"),
    ]:
        with pytest.raises(ValueError, match=text):
            BoxPlanner(double, **good | bad)


# ----------------------------------------------------------------- a decomposition from slopes


def test_the_decomposition_from_slopes_contains_the_next_states():
    def f(x, u, w):
        return np.stack(
            [0.5 * x[:, 0] - 0.4 * np.sin(x[:, 1]) + u[:, 0], x[:, 0] * x[:, 1] - w[:, 0]], axis=1
        )

    X, V = Box([-1, -2], [1, 2]), Box([-0.1], [0.1])
    J = [[0.5, -0.4, 0], [-2, -1, -1]], [[0.5, 0.4, 0], [2, 1, -1]]
    d = decomposition_from_slopes(f, *J, n_w=1)
    p = BoxPlanner(d, state_space=X, input_space=Box([-1], [1]), disturbance=V)
    rng = np.random.default_rng(0)
    a, b = rng.uniform(X.lo, X.hi, (2, 200, 2))
    lo, hi, u = np.minimum(a, b), np.maximum(a, b), rng.uniform(-1, 1, (200, 1))
    below, above = (np.stack(e, axis=1) for e in p.bounds(lo, hi, u))
    for _ in range(50):
        y = f(rng.uniform(lo, hi), u, rng.uniform(-0.1, 0.1, (200, 1)))
        assert np.all(below <= y + 1e-12) and np.all(y <= above + 1e-12)
    x = rng.uniform(X.lo, X.hi, (9, 2))
    w = rng.uniform(-0.1, 0.1, (9, 1))
    np.testing.assert_allclose(np.stack(d(x, w, x, w, u[:9]), axis=1), f(x, u[:9], w))
    with pytest.raises(ValueError, match="slopes"):
        decomposition_from_slopes(f, *J)


@pytest.mark.parametrize("keep", [0.8, 1.0])
def test_a_kept_box_for_a_nonlinear_map(keep):
    """x1+ = keep x1 + 0.2 x2, and the input acts on x2. With keep = 1 (position and speed) no box
    can be kept: from its corner with x2 > 0 the position always leaves it."""

    def f(x, u, w):
        a, b = x[:, 0], x[:, 1]
        return np.stack([keep * a + 0.2 * b, b + 0.2 * (np.sin(a) + u[:, 0]) + w[:, 0]], axis=1)

    X, U, V = Box([-1, -1], [1, 1]), Box([-3], [3]), Box([-0.02], [0.02])
    low, high = np.array([[keep, 0.2], [0.1, 1]]), np.array([[keep, 0.2], [0.2, 1]])
    g = np.array([[0.0], [1.0]])
    d = decomposition_from_slopes(f, np.hstack([low, g]), np.hstack([high, g]), n_w=1)
    p = BoxPlanner(d, state_space=X, input_space=U, disturbance=V, cuts=[(1, 4)])
    plan = p.kept_box()
    if keep == 1.0:
        assert plan is None
        return
    model = MixedMonotoneReachability(f, JacobianBounds(low, high, g, g), (V.lo, V.hi))
    proven = check_plan(DataDrivenSystem(X, U, model=model), plan)
    assert proven.guarantee.claim.specification == "safety"
    assert np.all(plan.sets[0].hi - plan.sets[0].lo > 1.99)  # all of the state space


# --------------------------------------------------------------------------------- the reactor


def test_the_decomposition_of_the_reactor():
    rng = np.random.default_rng(0)
    for n in (1, 3):
        s = rc.cascade(n)
        assert isinstance(s, ContinuousTimeSystem) and s.n_x == 5 * n
        X, D = s.state_space, s.disturbance.support
        a, b = rng.uniform(X.lo, X.hi, (2, 300, 5 * n))
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        u = rng.uniform(0, 1, (300, 3 * n)) * np.repeat([1.5 / n, 1.5 / n, 80], n)
        W_lo, W_hi = (np.tile(e, (300, 1)) for e in (D.lo, D.hi))
        x, w = rng.uniform(lo, hi), rng.uniform(W_lo, W_hi)
        for i in range(5 * n):  # on a face of the box the field is bounded by the decomposition
            for side, d in (
                (lo, rc.decomposition(lo, W_lo, hi, W_hi, u)),
                (hi, rc.decomposition(hi, W_hi, lo, W_lo, u)),
            ):
                y = x.copy()
                y[:, i] = side[:, i]
                gap = rc.field(y, u, w)[:, i] - d[:, i]
                assert np.all(gap >= -1e-9) if side is lo else np.all(gap <= 1e-9)


def test_a_plan_for_the_reactor_is_proven_by_another_model():
    """Five hours are enough for one tank. The check only knows the field, not the decomposition."""
    s = rc.cascade(1)
    stage, final = rc.costs(1)
    D = s.disturbance.support
    model = EmbeddingSystem(
        natural_inclusion(rc.field, 5, 3, 4), time="continuous", tau=1.0, W=D, substeps=20
    ).box_dynamics()
    sampled = DataDrivenSystem(s.state_space, s.input_space, model=model)
    given = dict(
        state_space=s.state_space, input_space=s.input_space, disturbance=D, horizon=5,
        stage=stage, final=final, tau=1.0, first_input=[0, 0, 60],
    )  # fmt: skip
    good = BoxPlanner(rc.decomposition, room=1e-4, elements=2, **given)
    proven = check_plan(sampled, good(rc.start(1)))
    assert proven.guarantee.claim.specification == "safety"
    # without room the error of the collocation is enough to be refused
    with pytest.raises(PlanNotProven):
        check_plan(sampled, BoxPlanner(rc.decomposition, room=0, **given)(rc.start(1)))


def test_cut_plans_carry_one_input_per_piece():
    plan = planner(3)([3.0])
    assert all(isinstance(r, PieceInputs) and len(r.lo) == 3 for r in plan.rules[1:])
    assert plan.rules[0].k0.shape == (1,)
