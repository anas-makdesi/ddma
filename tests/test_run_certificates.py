"""Statements about one new run, from whole recorded runs (R-0322; rickard2026datadriven)."""

import numpy as np
import pytest

from ddma.core import (
    Box,
    CertificateNotProven,
    Ellipsoid,
    EmptySet,
    FiniteSet,
    PolynomialFunction,
    RunGoal,
    SatisfiedOnNewRun,
    TransitionData,
    UnionSet,
    as_runs,
    compression_bound,
    count_bound,
    count_runs,
    product,
)
from ddma.methods.run_certificates import (
    RunCertificate,
    check_run_certificate,
    find_run_certificate,
    least_value,
    train_run_certificate,
)
from ddma.numerics.polynomials import polynomial_variables

START, AVOID = Box([-1, 4], [1, 4.5]), Box([-5, -1], [-4.5, 1])
NEAR = Box([-5, -2], [-4, 2])
AREA, TARGET = Box([-5, -5], [5, 5]), Ellipsoid(np.eye(2), [0, 0])


def spiral(n, steps, seed, dt=0.5):
    rng = np.random.default_rng(seed)
    x = np.c_[rng.uniform(-1, 1, n), rng.uniform(4, 4.5, n)]
    out = [x]
    for _ in range(steps):
        x = np.c_[x[:, 0] - dt * x[:, 1], x[:, 1] + dt * (x[:, 0] - x[:, 1])]
        out.append(x)
    return np.stack(out, 1)


def line(*coefficients):
    """A polynomial of one state from its coefficients, constant first."""
    (x,) = polynomial_variables(1)
    p = x * 0 + coefficients[0]
    for k, a in enumerate(coefficients[1:], 1):
        p = p + a * x**k
    return PolynomialFunction(p)


# ------------------------------------------------------------------------------ the two bounds
def test_bounds_against_known_numbers():
    assert count_bound(0, 1000, 1e-5) == pytest.approx(1 - 1e-5 ** (1 / 1000), rel=1e-6)
    assert count_bound(3, 3, 0.1) == 1.0 == compression_bound(3, 3, 0.1)
    # by hand, N = 1: beta / (1 - eps) = 1
    assert compression_bound(0, 1, 0.25) == pytest.approx(0.75, rel=1e-6)
    # Theorem 4 of the compression paper, N = 1000 and beta = 1e-5, just below its Theorem 7, whose
    # numbers 0.01782, 0.02039, 0.02271 are in the results of the paper's authors
    e = [compression_bound(k, 1000, 1e-5) for k in range(4)]
    assert np.allclose(e, [0.01406, 0.01706, 0.01959, 0.02188], atol=6e-6)
    assert all(count_bound(k, 1000, 1e-5) < e[k] for k in range(4))
    for bad in ((-1, 5), (6, 5), (0, 0)):
        with pytest.raises(ValueError):
            count_bound(*bad, 0.1)
        with pytest.raises(ValueError):
            compression_bound(*bad, 0.1)
    with pytest.raises(ValueError):
        count_bound(0, 5, 1.0)


def test_count_holds_as_often_as_promised():
    rng, p, N, beta = np.random.default_rng(0), 0.2, 30, 0.1
    bad = rng.binomial(N, p, 4000)
    wrong = np.mean([count_bound(int(k), N, beta) < p for k in bad])
    assert wrong <= beta + 0.015


# ------------------------------------------------------------------------------ goals and runs
def test_goal_by_hand():
    X = np.array([[0.0, 1, 2], [0, 3, 0], [0, 0, 0], [0, -4, 2], [0, np.nan, 2]])[..., None]
    goal = RunGoal(2, avoid=Box([3], [4]), target=Box([2], [2.5]), state_set=Box([-3], [5]))
    assert goal.met(X).tolist() == [True, False, False, False, False]
    assert RunGoal(1, avoid=Box([1.5], [2])).met(X).tolist() == [True, True, True, True, False]
    c = count_runs(X[:4], goal, 0.1)
    assert (c.bad, c.n_runs) == (3, 4)
    g = c.guarantee
    assert isinstance(g.claim, SatisfiedOnNewRun) and g.claim.steps == 2
    assert g.claim.probability == pytest.approx(1 - c.risk) and g.confidence == 0.9
    assert [a.name for a in g.assumptions] == ["independent_runs"]
    for wrong in ({"steps": 0, "avoid": Box([0], [1])}, {"steps": 3}):
        with pytest.raises(ValueError):
            RunGoal(**wrong)


def test_runs_from_transition_data():
    R = spiral(4, 6, 0)
    X, Y = R[:, :-1].reshape(-1, 2), R[:, 1:].reshape(-1, 2)
    run, step = np.repeat(np.arange(4), 6), np.tile(np.arange(6), 4)
    empty = np.empty((24, 0))
    data = TransitionData(X, empty, Y, run=run, step=step)
    assert np.array_equal(as_runs(data), R)
    assert np.array_equal(as_runs(data, 3), R[:, :4])
    with pytest.raises(ValueError, match="steps"):
        as_runs(data, 7)
    keep = np.arange(24) != 8
    with pytest.raises(ValueError, match="gap"):
        as_runs(TransitionData(X[keep], empty[keep], Y[keep], run=run[keep], step=step[keep]))
    with pytest.raises(ValueError):
        as_runs([R[0], R[1][:4]])


# ------------------------------------------------------------------------------ certificates
def test_least_value_is_below_every_value():
    V = line(0.3, -1.0, 0.0, 1.0)
    low, at = least_value(V, Box([-1], [1]), tol=1e-4)
    true = 0.3 - 2 / (3 * np.sqrt(3))
    assert true - 1e-4 <= low <= true and abs(at[0] - 1 / np.sqrt(3)) < 0.02
    low, _ = least_value(V, Box([-1], [1]), [Box([0.2], [2])], tol=1e-4)  # without x > 0.2
    assert low == pytest.approx(0.3 - 0.2 + 0.008, abs=2e-4)
    assert least_value(V, Box([0.3], [1]), [Box([0], [2])]) == (np.inf, None)


def test_safety_by_hand():
    # V = x: from [0, 1] to [3, 4] is a climb of 2, so in 4 steps each may rise by less than 0.5
    c = RunCertificate.of(line(0.0, 1.0), Box([0], [1]), RunGoal(4, avoid=Box([3], [4])))
    assert c.start_high == pytest.approx(1.0, abs=5e-3) and c.start_high >= 1.0
    assert c.avoid_low == pytest.approx(3.0, abs=5e-3) and c.avoid_low <= 3.0
    runs = np.array([[1, 1.4, 1.8, 2.2, 2.6], [1, 1.6, 1.6, 1.6, 1.6], [2, 2, 2, 2, 2],
                     [0, 0, np.inf, 0, 0]])[..., None]  # fmt: skip
    assert c.explains(runs).tolist() == [True, False, False, False]  # third: not from the start
    r = check_run_certificate(c, runs, 0.1)
    assert r.missed == (1, 2, 3) and r.used == () and r.count.bad == 1
    assert r.risk == count_bound(3, 4, 0.1) > r.count.risk
    with pytest.raises(CertificateNotProven):
        RunCertificate.of(line(0.0, -1.0), Box([0], [1]), RunGoal(4, avoid=Box([3], [4])))


@pytest.mark.filterwarnings("ignore:overflow", "ignore:invalid value")
def test_levels_of_unusual_sets():
    start, far, near = Box([0], [1]), Box([1e110], [4e110]), Box([3], [4])
    V = line(0.0, 2.0, 200.0, 2.0, -1.0)  # overflows on the far set
    for avoid in ([near, far], [far, near]):
        with pytest.raises(CertificateNotProven):
            RunCertificate.of(V, start, RunGoal(4, avoid=avoid))
    points = RunGoal(2, target=FiniteSet([[0.0], [1.0]]), state_set=Box([0], [2]))
    with pytest.raises(ValueError, match="convex"):  # corners inside say nothing about the middle
        RunCertificate.of(line(0.0, 1.0), Box([1.5], [2]), points)
    assert RunGoal(2, avoid=[EmptySet(1), near]).avoid == (near,)
    with pytest.raises(ValueError, match="empty"):
        RunGoal(2, avoid=near, target=EmptySet(1))
    holes = product(Box([0], [1]), UnionSet([Box([0], [1]), Box([2], [3])]))
    goal = RunGoal(2, target=holes, state_set=Box([0, 0], [4, 4]))
    with pytest.raises(ValueError, match="convex"):
        RunCertificate.of(PolynomialFunction.of(lambda x, y: x, 2), Box([3, 3], [4, 4]), goal)


def test_a_target_in_two_touching_boxes():
    V, start, area = line(-2.0, 0.0, 1.0), Box([1.2], [1.3]), Box([-3], [3])
    parts = RunGoal(2, target=[Box([-1], [0.3]), Box([0.3], [1])], state_set=area)
    whole = RunGoal(2, target=Box([-1], [1]), state_set=area)
    a, b = (RunCertificate.of(V, start, goal).delta for goal in (parts, whole))
    assert a == pytest.approx(b, abs=2e-3) and b == pytest.approx(1.0, abs=2e-3)


def test_bad_runs_count_but_are_not_learned_from():
    goal, R = RunGoal(50, avoid=NEAR), spiral(200, 50, 3)
    R[:60, 10] = [-4.5, 0.0]  # 60 more bad runs, with a huge jump
    r = find_run_certificate(R, START, goal, degree=4, beta=1e-3, most=30)
    bad = np.flatnonzero(~goal.met(R))
    assert set(bad.tolist()) <= set(r.missed) and not set(bad.tolist()) & set(r.used)
    good = goal.met(R)
    assert np.mean(r.certificate.explains(R)[good]) == 1.0


def test_network_with_a_round_set_in_six_states():
    rng = np.random.default_rng(0)
    start = Box([1.0] * 6, [1.2] * 6)
    runs = rng.uniform(1.0, 1.2, (50, 1, 6)) * 0.99 ** np.arange(4)[None, :, None]
    goal = RunGoal(3, avoid=Ellipsoid(np.eye(6), [-1.0] * 6))
    r = train_run_certificate(runs, start, goal, beta=0.1, iterations=200)
    assert r.risk < 0.5 and r.count.bad == 0


def test_a_run_that_leaves_the_state_set_is_not_explained():
    """Whatever V does, a run must stay in the state set."""
    goal = RunGoal(2, avoid=Box([5], [6]), target=Box([-1], [1]), state_set=Box([-3], [6]))
    c = RunCertificate.of(line(-1.2, 0.0, 0.2), Box([1.5], [2.4]), goal)
    runs = np.array([[2.0, 0.0, 1.0], [2.0, 0.0, -3.1], [2.0, 1.9, 1.8]])[..., None]
    assert c.explains(runs).tolist() == [True, False, False]


GOALS = {
    "avoid": (RunGoal(100, avoid=AVOID), 2),
    "reach": (RunGoal(100, target=TARGET, state_set=AREA), 2),
    "both": (RunGoal(100, avoid=AVOID, target=TARGET, state_set=AREA), 6),
}


@pytest.mark.parametrize("name", GOALS)
def test_polynomial_explains_new_runs(name):
    goal, degree = GOALS[name]
    R, new = spiral(300, 100, 1), spiral(3000, 100, 2)
    r = find_run_certificate(R, START, goal, degree=degree, beta=1e-3)
    assert not r.missed and len(r.used) <= 12
    assert r.risk == compression_bound(len(r.used), 300, 1e-3) > r.count.risk
    explained = r.certificate.explains(new)
    assert np.mean(~explained) <= r.risk
    assert np.all(goal.met(new)[explained])
    g = r.guarantee
    assert g.claim.specification == goal.name and "plain count" in g.note
    # the facts about the sets, by random points
    P = np.random.default_rng(0).uniform(-5, 5, (20000, 2))
    v = r.V(P).reshape(-1)
    c = r.certificate
    assert np.all(v[START.contains(P)] <= c.start_high)
    if goal.avoid:
        assert np.all(v[AVOID.contains(P)] >= c.avoid_low)
    if goal.target:
        assert np.all(v[~TARGET.contains(P)] > -c.delta)


def test_only_the_used_runs_shape_the_function():
    goal, R = RunGoal(50, avoid=NEAR), spiral(300, 50, 3)
    assert 0 < count_runs(R, goal).bad < 20
    r = find_run_certificate(R, START, goal, degree=4, beta=1e-3)
    P = np.random.default_rng(0).uniform(-5, 5, (50, 2))
    again = find_run_certificate(R[sorted(r.used)], START, goal, degree=4, beta=1e-3)
    order = np.random.default_rng(1).permutation(300)
    mixed = find_run_certificate(R[order], START, goal, degree=4, beta=1e-3)
    assert np.array_equal(again.V(P), r.V(P)) and np.array_equal(mixed.V(P), r.V(P))
    assert {int(order[i]) for i in mixed.used} == set(r.used)
    bad = set(np.flatnonzero(~goal.met(R)).tolist())
    assert bad <= set(r.missed)  # no function explains a bad run
    assert r.count.bad == len(bad) and r.risk > r.count.risk


def test_several_degrees_share_beta():
    goal, R = RunGoal(100, avoid=AVOID), spiral(200, 100, 4)
    one = find_run_certificate(R, START, goal, degree=2, beta=1e-3)
    two = find_run_certificate(R, START, goal, degree=(1, 2), beta=2e-3)
    assert two.beta == 2e-3 and two.risk <= one.risk
    # with no degree shared, the same function would have a smaller number
    size = len(two.used) + len(two.missed)
    assert two.risk == compression_bound(size, 200, 1e-3) > compression_bound(size, 200, 2e-3)


def test_statement_holds_as_often_as_promised():
    """With 40 runs and beta = 0.2 the chance that a new run is not explained is above the bound in
    at most a fifth of the cases."""
    goal, new = RunGoal(30, avoid=NEAR), spiral(4000, 30, 99)
    wrong = 0
    for seed in range(20):
        r = find_run_certificate(spiral(40, 30, 100 + seed), START, goal, degree=2, beta=0.2)
        wrong += np.mean(~r.certificate.explains(new)) > r.risk
    assert wrong <= 6


def test_errors_of_the_search():
    R = spiral(10, 5, 0)
    with pytest.raises(CertificateNotProven):
        find_run_certificate(R, START, RunGoal(5, avoid=Box([0, 4], [2, 5])))
    with pytest.raises(ValueError, match="state set"):
        find_run_certificate(R, START, RunGoal(5, target=TARGET))
    with pytest.raises(ValueError, match="first states"):
        find_run_certificate(R, [], RunGoal(5, avoid=AVOID))
    with pytest.raises(ValueError):
        find_run_certificate(R, START, RunGoal(5, avoid=AVOID), degree=0)
    with pytest.raises(ValueError, match="needs sets"):
        train_run_certificate(R, START, RunGoal(5, state_set=AREA))
    R[0, 3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        train_run_certificate(R, START, RunGoal(5, avoid=AVOID))
    r = find_run_certificate(R, START, RunGoal(5, avoid=AVOID), beta=0.1)
    assert 0 in {*r.used, *r.missed} and r.count.bad == 1


# ------------------------------------------------------------------------------ networks
def test_network_explains_new_runs():
    goal, R, new = RunGoal(40, avoid=AVOID), spiral(200, 40, 5), spiral(2000, 40, 6)
    r = train_run_certificate(R, START, goal, beta=1e-3, seed=1, iterations=500)
    c = r.certificate
    assert np.mean(~c.explains(new)) <= r.risk < 0.3
    assert np.all(goal.met(new)[c.explains(new)])
    assert r.risk == compression_bound(len(r.used) + len(r.missed), 200, 1e-3)
    P = np.random.default_rng(0).uniform(-5, 5, (20000, 2))
    v = c.V(P).reshape(-1)
    assert np.all(v[START.contains(P)] <= c.start_high)
    assert np.all(v[AVOID.contains(P)] >= c.avoid_low)
    # a run that was never chosen has no influence
    again = train_run_certificate(R[list(r.used)], START, goal, beta=1e-3, seed=1, iterations=500)
    assert np.allclose(again.V(P), c.V(P), atol=1e-6)


def test_network_for_a_target():
    goal, R = RunGoal(40, target=TARGET, state_set=AREA), spiral(200, 40, 7)
    r = train_run_certificate(R, START, goal, beta=1e-3, seed=0)
    new = spiral(2000, 40, 8)
    assert np.mean(~r.certificate.explains(new)) <= r.risk < 0.4
    assert np.all(goal.met(new)[r.certificate.explains(new)])
