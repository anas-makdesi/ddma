"""Neural networks as certificate functions: the proof of inequalities on boxes, the rule
"expressions", several steps at once, the search (R-0337)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.core import (
    AffineFeedback,
    Box,
    CertificateNotProven,
    ContinuousTime,
    Decrease,
    DiscreteTimeSystem,
    Ellipsoid,
    ExpressionFeedback,
    ExpressionFunction,
    LinearSystem,
    PolynomialSystem,
    SystemPair,
    barrier_decrease,
    check_certificate,
)
from ddma.methods.neural_certificates import (
    CertificateNetwork,
    ClippedFeedback,
    best_feedback,
    check_k_inductive,
    find_barrier,
    find_safe_set,
    system_from_run,
)
from ddma.numerics.inequalities import largest_value, prove_nonpositive

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproductions"))
NONE = Box(np.zeros(0), np.zeros(0))


def rng(seed=0):
    return np.random.default_rng(seed)


# ------------------------------------------------------------------ inequalities on a box


def test_side_condition_by_hand():
    # z <= 0.6 where 2 z <= 1; without the condition it fails at 1
    p = prove_nonpositive(lambda z: z - 0.6, [0], [1], when=lambda z: 2 * z - 1)
    assert p.proven and p.pieces == 1 and 0.0999 <= p.slacks[0] <= 0.1
    q = prove_nonpositive(lambda z: z - 0.6, [0], [1])
    assert not q.proven and q.point[0] > 0.6 and q.failed == 0


def test_slacks_are_below_the_truth():
    r = rng()
    for _ in range(20):
        W, c, h = r.normal(size=(5, 2)), r.normal(size=5), r.normal(size=2)
        a = r.normal(size=5)

        def g(z, W=W, c=c, a=a):
            return np.tanh(z @ W.T + c) @ a[:, None]

        z = r.uniform(-1, 1, (4000, 2))
        z = z[z @ h <= -0.1]
        top = float(g(z).max())
        p = prove_nonpositive(
            lambda z, top=top: g(z) - top - 0.05,
            [-1, -1],
            [1, 1],
            when=lambda z, h=h: z @ h[:, None] + 0.1,
        )
        assert p.proven or p.point is not None
        if p.proven:
            assert p.slacks[0] <= 0.05 + 1e-9
        else:  # the samples missed the top
            assert g(p.point[None])[0, 0] > top + 0.05 and p.point @ h <= -0.1


def test_no_state_and_no_budget():
    empty = prove_nonpositive(lambda z: z, [1], [2], when=lambda z: z)
    assert empty.proven and empty.slacks[0] == np.inf
    poor = prove_nonpositive(lambda z: np.sin(9 * z) ** 2 - 1.0001, [0], [3], max_pieces=3)
    assert not poor.proven and poor.point is None


def test_equality_is_not_proven():
    p = prove_nonpositive(lambda z: z - 1, [0], [1], max_pieces=2000)
    assert not p.proven and p.point is None


def test_functions_that_cannot_be_enclosed_everywhere():
    # 1/z has no bound on a box around 0: never "proven" there
    assert not prove_nonpositive(lambda z: 1 / z - 100, [-1], [1], max_pieces=3000).proven
    assert prove_nonpositive(lambda z: 1 / z - 3, [0.5], [1]).proven


def test_an_equality_with_exact_zeros_is_not_proven():
    p = prove_nonpositive(lambda z: 0 * z, [0], [1], max_pieces=100)
    assert not p.proven and p.point is None


def test_undefined_values_are_failures():
    with np.errstate(invalid="ignore"):
        p = prove_nonpositive(lambda z: np.sqrt(z) - 2, [-1], [1])
        assert not p.proven and p.point[0] < 0
        q = prove_nonpositive(lambda z: z - 2, [-1], [1], when=lambda z: np.sqrt(z) - 2)
        assert not q.proven and q.point[0] < 0
        s = DiscreteTimeSystem(lambda x, u, w: 0.5 * np.sqrt(x), Box([-1], [1]), NONE)
        V = ExpressionFunction(lambda x: x[:, 0] ** 2 - 0.9, 1)
        with pytest.raises(CertificateNotProven):
            check_certificate(s, V, barrier_decrease(0.0), rule="expressions")


def test_largest_value():
    top = largest_value(lambda z: np.sin(z[:, 0]) * z[:, 1], [0, 0], [3, 2])
    assert 2.0 <= top <= 2.01


def test_largest_value_of_a_function_that_needs_small_boxes():
    f = lambda z: np.log(1 + z[:, 0] ** 2 - 0.9 * z[:, 0])  # noqa: E731
    top = largest_value(f, [0], [2.2])
    assert np.log(3.86) <= top <= np.log(3.86) + 0.01


def test_bad_boxes_are_refused():
    for lo, hi in (([1], [0]), ([0], [np.inf]), ([0, 0], [1])):
        with pytest.raises(ValueError):
            prove_nonpositive(lambda z: z, lo, hi)


# ------------------------------------------------------------------ the rule of the shared check


def example(**kw):
    """x+ = 0.5 x + 0.4 sin x on [-3, 3]."""
    return DiscreteTimeSystem(lambda x, u, w: 0.5 * x + 0.4 * np.sin(x), Box([-3], [3]), NONE, **kw)


V1 = CertificateNetwork([[[1], [1]], [[1, -1]]], [[-1, 1], [2]], ["tanh"])


@pytest.mark.parametrize("level", [0.6, 1.0, 1.5])
def test_the_example_of_the_page(level):
    assert V1(np.array([1.0])) == pytest.approx(2 - np.tanh(2))
    c = check_certificate(example(), V1, barrier_decrease(level))
    assert c.rule == "expressions" and min(c.slacks.values()) > 0
    x = rng().uniform(-3, 3, (500, 1))
    x = x[V1(x) <= level]
    assert np.all(c.contains(x))
    assert np.all(V1(0.5 * x + 0.4 * np.sin(x)) <= level)


def test_a_wrong_claim_gives_a_state():
    grows = DiscreteTimeSystem(lambda x, u, w: 1.2 * x, Box([-3], [3]), NONE)
    with pytest.raises(CertificateNotProven) as e:
        check_certificate(grows, V1, barrier_decrease(1.0))
    at = e.value.counterexample
    assert V1(at["state"]) <= 1.0 < V1(at["successor"])


def test_empty_level_is_refused():
    with pytest.raises(CertificateNotProven, match="no state"):
        check_certificate(example(), V1, barrier_decrease(0.1))


def test_leaving_the_state_set_is_found():
    s = DiscreteTimeSystem(lambda x, u, w: x + 0.5, Box([-3], [3]), NONE)
    flat = ExpressionFunction(lambda x: 0.0 * x[:, 0] - 1.0, 1)
    with pytest.raises(CertificateNotProven, match="stays") as e:
        check_certificate(s, flat, barrier_decrease(0.0))
    assert e.value.counterexample["successor"][0] > 3


def pushed(U, K):
    """x+ = 1.1 x + u + w, |w| <= 0.05, with u = -K tanh(x)."""
    s = DiscreteTimeSystem(
        lambda x, u, w: 1.1 * x + u + w, Box([-3], [3]), Box([-U], [U]),
        disturbance=Box([-0.05], [0.05]),
    )  # fmt: skip
    return s, ExpressionFeedback(lambda x: -K * np.tanh(x))


def test_neural_controller_disturbance_and_input_limits():
    s, F = pushed(1.0, 0.6)
    c = check_certificate(s, V1, barrier_decrease(1.0), F)
    assert set(c.slacks) == {"decrease", "stays", "input"}
    s, F = pushed(0.3, 0.6)
    with pytest.raises(CertificateNotProven, match="input"):
        check_certificate(s, V1, barrier_decrease(1.0), F)
    s, F = pushed(1.0, 0.05)  # too weak
    with pytest.raises(CertificateNotProven, match="decrease"):
        check_certificate(s, V1, barrier_decrease(1.0), F)


def test_free_input_counts_as_worst_case():
    s = DiscreteTimeSystem(lambda x, u, w: 0.5 * x + u, Box([-3], [3]), Box([-0.2], [0.2]))
    check_certificate(s, V1, barrier_decrease(1.0))
    s = DiscreteTimeSystem(lambda x, u, w: 0.5 * x + u, Box([-3], [3]), Box([-2], [2]))
    with pytest.raises(CertificateNotProven):
        check_certificate(s, V1, barrier_decrease(1.0))


def test_linear_system_and_affine_controller():
    s = LinearSystem([[1.2]], [[1.0]], Box([-3], [3]), Box([-3], [3]))
    check_certificate(s, V1, barrier_decrease(1.0), AffineFeedback([[-0.6]]), rule="expressions")


def test_a_pair_of_systems():
    # the gap x - y shrinks by 0.5 and gets the disturbance 0.1 each step
    a = DiscreteTimeSystem(
        lambda x, u, w: 0.5 * x + w, Box([-3], [3]), NONE,
        disturbance=Box([-0.1], [0.1]),
    )  # fmt: skip
    b = DiscreteTimeSystem(lambda x, u, w: 0.5 * x, Box([-3], [3]), NONE)
    gap = ExpressionFunction(lambda z: np.abs(z[:, 0] - z[:, 1]), 2)
    check_certificate(SystemPair(a, b), gap, Decrease(0.5, 0.101), rule="expressions")
    with pytest.raises(CertificateNotProven):
        check_certificate(SystemPair(a, b), gap, Decrease(0.5, 0.09), rule="expressions")


def test_a_point_outside_the_disturbance_set_is_no_counterexample():
    disc = Ellipsoid.ball([0.0, 0.0], 1.0)
    s = DiscreteTimeSystem(
        lambda x, u, w: 0.5 * x + 0.1 * (w[:, :1] + w[:, 1:]), Box([-3], [3]), NONE,
        disturbance=disc,
    )  # fmt: skip
    V = ExpressionFunction(
        lambda x: x[:, 0], 1
    )  # at most 0.5 V + 0.1414 on the disc, 0.2 on the box
    with pytest.raises(CertificateNotProven, match="says nothing about the sets") as e:
        check_certificate(s, V, Decrease(0.5, 0.15), rule="expressions")
    assert e.value.counterexample is None
    check_certificate(s, V, Decrease(0.5, 0.21), rule="expressions")
    start, avoid = Box([-0.5], [0.5]), Box([2.5], [3])
    find_barrier(s, start, avoid, rng=rng(), rounds=10)


def test_polynomial_systems():
    s = PolynomialSystem.of(
        lambda x, u, w: [0.5 * x[0] + 0.02 * x[0] ** 3 + w[0]], Box([-3], [3]),
        disturbance=Box([-0.05], [0.05]),
    )  # fmt: skip
    c = check_certificate(s, V1, barrier_decrease(1.0))
    assert c.rule == "expressions"


def test_the_comparison_with_a_level_decides_what_a_bound_leaves_open():
    c = check_certificate(example(), V1, barrier_decrease(1.0))
    grid = np.linspace(0.9, 1.0, 100001)
    x = grid[V1(grid[:, None]) < 1][-1]  # V1 is just below 1 there
    c.safety(start=Box([-x + 1e-5], [x - 1e-5]), avoid=Box([x + 1e-4], [3]))
    with pytest.raises(CertificateNotProven):
        c.safety(start=Box([-x], [x + 1e-4]))


def test_functions_that_are_not_known_are_named():
    s = DiscreteTimeSystem(lambda x, u, w: np.floor(x), Box([-3], [3]), NONE)
    with pytest.raises(TypeError, match="does not take"):
        check_certificate(s, V1, barrier_decrease(1.0), rule="expressions")


# --------------------------------------------------------------------------- the network


def test_network_shapes_and_plain_data():
    net = CertificateNetwork(
        [rng().normal(size=(4, 2)), rng(1).normal(size=(3, 4)), rng(2).normal(size=(1, 3))],
        [np.zeros(4), np.ones(3), [0.5]],
        [("sin", "cos", "square", "relu"), "tanh"],
    )
    again = CertificateNetwork.from_dict(json.loads(json.dumps(net.to_dict())))
    x = rng().normal(size=(7, 2))
    assert np.array_equal(net(x), again(x))
    assert net.n_parameters == 8 + 4 + 12 + 3 + 3 + 1
    assert net.shifted(1.0)(x) == pytest.approx(net(x) + 1)
    lo, hi = net.bounds(x - 0.1, x + 0.1)
    for _ in range(20):
        v = net(x + rng(3).uniform(-0.1, 0.1, x.shape))
        assert np.all((lo <= v) & (v <= hi))
    with pytest.raises(ValueError):
        CertificateNetwork([[[1.0]], [[1.0]]], [[0.0], [0.0]], ["softplus"])
    with pytest.raises(ValueError):
        CertificateNetwork([[[1.0]], [[1.0], [1.0]]], [[0.0], [0.0, 0.0]], ["tanh"])


def test_gradient_of_the_training():
    from ddma.methods.neural_certificates import _backward, _forward

    net = CertificateNetwork(
        [rng().normal(size=(3, 2)), rng(1).normal(size=(2, 3)), rng(2).normal(size=(1, 2))],
        [np.zeros(3), np.ones(2), [0.5]],
        [("sin", "cos", "square"), "tanh"],
    )
    P = [p for pair in zip(net.weights, net.biases) for p in pair]
    x, g = rng().normal(size=(6, 2)), rng(4).normal(size=6)
    grads = _backward(P, net.activations, _forward(P, net.activations, x)[1], g)
    for p, d in zip(P, grads):
        for i in np.ndindex(p.shape):
            old = p[i]
            p[i] = old + 1e-6
            up = g @ _forward(P, net.activations, x)[0]
            p[i] = old - 1e-6
            down = g @ _forward(P, net.activations, x)[0]
            p[i] = old
            assert d[i] == pytest.approx((up - down) / 2e-6, abs=1e-6)


# ------------------------------------------------------------------------- several steps


TURN = DiscreteTimeSystem(
    lambda x, u, w: np.stack([-0.8 * x[:, 1], 0.8 * x[:, 0]], axis=1), Box([-2, -2], [2, 2]), NONE
)
#: |x1| + 0.6 |x2| - 1 in smooth form: grows from (0, 1.2) to (0.96, 0), shrinks over two
#: steps
WIDE = ExpressionFunction(lambda x: x[:, 0] ** 2 + 0.6 * x[:, 1] ** 2 - 1, 2)
START, AVOID = Box([-0.5, -0.5], [0.5, 0.5]), Box([1.5, -1], [2, 1])


def test_one_step_fails_and_two_steps_hold():
    with pytest.raises(CertificateNotProven):  # from (0, 1.29) to V = 0.0667
        check_k_inductive(TURN, WIDE, 1, 0.0, START, AVOID)
    c = check_k_inductive(TURN, WIDE, 2, 0.25, START, AVOID)
    assert min(c.slacks.values()) >= 0 and c.level == 0.25
    assert "stays, step 2" in c.slacks
    g = c.safety()
    assert not g.assumptions and "R-0337" in g.results
    json.dumps(c.to_dict())
    # the level that is claimed is never crossed
    x = TURN.state_space.sample(rng(), 2000)
    x = x[WIDE(x) <= 0]
    for _ in range(10):
        x = TURN.dynamics(x, None, None)
        assert np.all(WIDE(x) <= 0.25)


def test_a_state_at_rest_makes_the_printed_condition_tight():
    # f(0) = 0, so V(f(f(0))) <= V(0) holds with equality: no room, not proven, not refuted
    with pytest.raises(CertificateNotProven, match="k steps; no failing state") as e:
        check_k_inductive(
            TURN, WIDE, 2, 0.25, START, AVOID, conditions="printed", max_pieces=20_000
        )
    assert e.value.counterexample is None


def test_too_small_growth_is_refuted():
    with pytest.raises(CertificateNotProven) as e:
        check_k_inductive(TURN, WIDE, 2, 0.05, START, AVOID)
    at = e.value.counterexample
    assert at["condition"] == "on the way, step 1"
    assert WIDE(at["state"]) <= 0 and WIDE(at["successor"]) > 0.05


def test_runs_that_leave_are_named():
    drift = DiscreteTimeSystem(
        lambda x, u, w: x + np.array([0.0, 0.5]), Box([-2, -2], [2, 2]), NONE
    )
    first, avoid = Box([-1, -1], [-0.5, 0]), Box([0.5, -1], [1, 1])
    # falls a little with x2, so that there is room
    down = ExpressionFunction(lambda x: x[:, 0] - 0.01 * x[:, 1], 2)
    with pytest.raises(CertificateNotProven, match="stays"):
        check_k_inductive(drift, down, 1, 0.0, first, avoid)
    c = check_k_inductive(drift, down, 1, 0.0, first, avoid, leaves=True)
    (left,) = c.safety().assumptions
    assert left.name == "stays_in_state_set" and not left.certified


def test_a_function_that_only_reaches_the_level_on_the_unsafe_set():
    # V = min(x - 0.4, 0.1) equals (k - 1) epsilon there, not more: 0.1 goes to 0.9, unsafe
    s = DiscreteTimeSystem(
        lambda x, u, w: 0.55 - 0.35 * np.tanh(10 * (x - 0.55)), Box([0], [1]), NONE
    )
    V = CertificateNetwork([[[-1.0]], [[-1.0]]], [[0.5], [0.1]], ["relu"])
    assert s.dynamics(np.array([[0.1]]), None, None)[0, 0] > 0.8
    for leaves in (False, True):
        with pytest.raises(CertificateNotProven, match="avoid"):
            check_k_inductive(s, V, 2, 0.1, Box([0], [0.2]), Box([0.8], [1]), leaves=leaves)


def test_runs_that_overflow_above_zero_do_not_matter():
    s = DiscreteTimeSystem(lambda x, u, w: 0.5 * x + x**3, Box([-2], [2]), NONE)
    V = ExpressionFunction(lambda x: np.cos(0.6) - np.cos(x[:, 0]), 1)
    with np.errstate(all="ignore"):
        assert np.isnan(V(np.array([[np.inf]])))[0]
        for conditions, k, leaves in (("needed", 8, False), ("needed", 8, True)):
            c = check_k_inductive(
                s, V, k, 0.05, Box([-0.1], [0.1]), Box([1.5], [2]), conditions=conditions,
                leaves=leaves,
            )  # fmt: skip
            assert min(c.slacks.values()) > 0


def test_a_vector_field_is_refused():
    s = LinearSystem([[0.5]], None, Box([-2], [2]), NONE, time=ContinuousTime())
    V = ExpressionFunction(lambda x: x[:, 0] ** 2 - 1, 1)
    with pytest.raises(TypeError, match="discrete time"):
        check_k_inductive(s, V, 1, 0.0, Box([-0.5], [0.5]), Box([1.5], [2]))


def test_wrong_questions_are_refused():
    s, _ = pushed(1.0, 0.6)
    with pytest.raises(ValueError, match="close the loop"):
        check_k_inductive(s, V1, 2, 0.1, Box([0], [1]), Box([2], [3]))
    with pytest.raises(ValueError, match="at least 1"):
        check_k_inductive(TURN, WIDE, 0, 0.1, START, AVOID)
    with pytest.raises(ValueError, match="inside"):
        check_k_inductive(TURN, WIDE, 2, 0.1, START, Box([1], [3]))
    with pytest.raises(ValueError, match="conditions"):
        check_k_inductive(TURN, WIDE, 2, 0.1, START, AVOID, conditions="other")


# ------------------------------------------------------------------------------ the search


def test_find_an_ordinary_barrier():
    c = find_barrier(TURN, START, AVOID, rng=rng(), hidden=(8,), rounds=10)
    assert c.rule == "expressions"
    assert np.all(c.problem.V(START.sample(rng(), 500)) <= 0)
    assert np.all(c.problem.V(AVOID.sample(rng(), 500)) > 0)


def test_find_over_two_steps_and_a_search_without_success():
    c = find_barrier(TURN, START, AVOID, rng=rng(), k=2, rounds=10)
    assert c.k == 2 and not c.leaves
    with pytest.raises(CertificateNotProven, match="says nothing"):
        find_barrier(  # from (0.5, 0) the run enters (0, 0.4)
            TURN, START, Box([-0.1, 0.3], [0.1, 0.5]), rng=rng(), hidden=(2,), rounds=2, steps=50
        )


def test_safe_set_with_a_clipped_feedback():
    s = DiscreteTimeSystem(
        lambda x, u, w: np.stack(
            [x[:, 0] + 0.1 * x[:, 1], x[:, 1] + 0.1 * (np.sin(x[:, 0]) + u[:, 0])], axis=1
        ),
        Box([-1, -1], [1, 1]), Box([-3], [3]),
    )  # fmt: skip
    F = best_feedback(s, rng())
    assert isinstance(F, ClippedFeedback)
    u = F.answer(rng().uniform(-9, 9, (200, 2)))
    assert np.all(np.abs(u) < 3) and np.max(np.abs(u)) > 2.99
    c = find_safe_set(s, F, rng=rng(), iterations=1500)
    x = s.state_space.sample(rng(5), 4000)
    x = x[c.contains(x)]
    assert len(x) > 1000
    for _ in range(100):
        x = s.dynamics(x, F.answer(x), np.zeros((len(x), 0)))
        assert np.all(np.abs(x) <= 1)
    json.dumps(c.to_dict())


# ---------------------------------------------------------------------- the reproduced paper


def test_model_from_one_run():
    import neus2026_wooding as paper

    s = paper.model("polynomial")
    assert s.matrix == pytest.approx(
        np.array([[1, 0.1, 0.2, 0, 0], [-0.1, 1, 0, 0.2, -0.2]]), abs=1e-7
    )
    (exact,) = s.guarantee.assumptions
    assert exact.name == "exact_data" and not exact.certified
    run = [[0.5, -2.0], [0.4, -1.0]]
    with pytest.raises(ValueError, match="full rank"):
        system_from_run(run, paper.SYSTEMS["polynomial"]["terms"], paper.X)
    x = rng().normal(size=(9, 2))
    with pytest.raises(ValueError, match="no combination"):
        system_from_run(x, lambda x: x, paper.X)


def test_the_printed_networks_fail_the_last_condition():
    import neus2026_wooding as paper

    for name, V in (("oscillation", paper.B_FIRST), ("polynomial", paper.b_second)):
        rooms, x, growth = paper.printed_conditions(name, V)
        assert min(rooms) > 0 and growth > 0.04
        _, before, then = paper.refuted_where_runs_stay(name, V)
        assert before <= 0 < then
    late = check_k_inductive(
        paper.true_system("oscillation"),
        paper.B_FIRST,
        14,
        0.15 / 13,
        *paper.boxes("oscillation"),
        leaves=True,
    )
    assert late.k == 14
    # the first one by hand: (0.5, -2) is an allowed first state
    f = paper.oscillation
    x = np.array([[0.5, -2.0]])
    assert paper.B_FIRST(x)[0] == pytest.approx(-0.1508, abs=1e-4)
    assert paper.B_FIRST(f(f(x)))[0] == pytest.approx(-0.1346, abs=1e-4)
    assert min(paper.first_for_every_rounding([0.3, -2.0])) > 0.02
    assert min(paper.second_for_every_rounding([2.0, -1.1])) > 0.1
    for name, V in (
        ("oscillation", paper.B_FIRST),
        ("polynomial", ExpressionFunction(paper.b_second, 2)),
    ):
        k = paper.SYSTEMS[name]["k"]
        with pytest.raises(CertificateNotProven, match="k steps; it fails at a state"):
            check_k_inductive(
                paper.true_system(name),
                V,
                k,
                0.1,
                *paper.boxes(name),
                conditions="printed",
                leaves=True,
            )


@pytest.mark.parametrize("name", ["oscillation", "polynomial", "pendulum"])
def test_own_networks_for_the_systems_of_the_paper(name):
    import neus2026_wooding as paper

    k = paper.SYSTEMS[name]["k"]
    found = paper.search(name, paper.model(name), k=k, conditions="printed")
    assert found.leaves and found.k == k
    plain = paper.search(name, paper.model(name), k=1, conditions="printed")
    assert plain.level == 0
    names = [a.name for a in found.safety().depends_on[0].assumptions]
    assert names == ["exact_data"]
