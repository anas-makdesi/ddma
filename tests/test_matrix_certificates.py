"""Certificates by matrix inequalities (R-0307): the rule "matrix", ellipsoids, exact matrices."""

import math
from fractions import Fraction

import numpy as np
import pytest

from ddma.core import (
    AffineFeedback,
    Box,
    CertificateNotProven,
    Decrease,
    Ellipsoid,
    LinearSystem,
    Polytope,
    Quadratic,
    SystemPair,
    barrier_decrease,
    certificate_rules,
    check_certificate,
    register_certificate_rule,
)
from ddma.core.certificate import matrix_check
from ddma.core.geometry._exact_matrices import (
    Dyadic,
    _eliminate,
    combine,
    is_psd,
    quadratic_forms,
    schur_value,
    sqrt_up,
)

NONE = Box(np.zeros(0), np.zeros(0))
ONE = Box([-1.0], [1.0])


def whole(n):
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


def halving(domain=None, W=ONE):
    """x+ = 0.5 x + w."""
    return LinearSystem([[0.5]], None, domain or whole(1), NONE, E=[[1.0]], disturbance=W)


SQUARE = Quadratic([[1.0]])


# ------------------------------------------------------------------- without a disturbance


def test_two_states_by_hand():
    """A = [0.5 1; 0 0.5], P = diag(1, 4): 0.75 P - A'PA = [0.5 -0.5; -0.5 1], determinant 0.25."""
    A, P = np.array([[0.5, 1.0], [0.0, 0.5]]), np.diag([1.0, 4.0])
    gap = 0.75 * P - A.T @ P @ A
    assert np.array_equal(gap, [[0.5, -0.5], [-0.5, 1.0]])
    assert np.linalg.det(gap) == pytest.approx(0.25)
    s = LinearSystem(A, None, whole(2), NONE)
    c = check_certificate(s, Quadratic(P), Decrease(0.75), tol=0)
    assert c.rule == "matrix" and c.slacks == {"decrease": 0.0}
    assert not c.safety(Box([-10, -10], [10, 10]), level=100.0).assumptions
    # from V = 100 to V <= 1 (inside the unit box): 100 * 0.75^17 = 0.75
    claim = c.settles(Box([-1, -1], [1, 1]), start=100.0).claim
    assert claim.steps == 17 and 100 * 0.75**16 > 1 > 100 * 0.75**17
    # the smallest factor for this P: the determinant (k - 1/4)(4k - 2) - 1/4 is 0
    least = 0.375 + math.sqrt(0.375**2 - 0.0625)
    assert least == pytest.approx(0.6545085)
    assert check_certificate(s, Quadratic(P), Decrease(least + 1e-9), tol=0)
    with pytest.raises(CertificateNotProven) as e:
        check_certificate(s, Quadratic(P), Decrease(least - 1e-9), tol=0)
    assert e.value.slacks["decrease"] < 0 or not math.isfinite(e.value.slacks["decrease"])


def test_equality_everywhere_is_proven():
    """A rotation by a right angle keeps x'x: the matrix is 0, no room at all."""
    s = LinearSystem([[0.0, -1.0], [1.0, 0.0]], None, whole(2), NONE)
    assert check_certificate(s, Quadratic(np.eye(2)), Decrease(1.0), tol=0).slacks["decrease"] == 0
    with pytest.raises(CertificateNotProven):
        check_certificate(s, Quadratic(np.eye(2)), Decrease(1.0 - 1e-15), tol=0)


def test_fifty_states():
    n = 50
    rng = np.random.default_rng(0)
    A = rng.normal(size=(n, n))
    A *= 0.9 / np.linalg.norm(A, 2)  # then |x+| <= 0.9 |x|
    V = Quadratic(np.eye(n))
    s = LinearSystem(A, None, whole(n), NONE)
    assert check_certificate(s, V, Decrease(0.81 + 1e-6), tol=0).rule == "matrix"
    with pytest.raises(CertificateNotProven):
        check_certificate(s, V, Decrease(0.81 - 1e-6), tol=0)
    # with a disturbance |w| <= 1 and x in a box: |x+| <= 0.9 * 10 + 1 = 10
    s = LinearSystem(A, None, Box(-11 * np.ones(n), 11 * np.ones(n)), NONE, E=np.eye(n),
                     disturbance=Ellipsoid.ball(np.zeros(n)))  # fmt: skip
    c = check_certificate(s, V, barrier_decrease(100.001), tol=0)
    assert c.slacks["stays"] > 0
    assert c.inside(Box(-10.1 * np.ones(n), 10.1 * np.ones(n)), 100.001)
    # the smallest level that is kept, whatever A does inside this bound, is 100
    B = LinearSystem(0.9 * np.eye(n), None, whole(n), NONE, E=np.eye(n),
                     disturbance=Ellipsoid.ball(np.zeros(n)))  # fmt: skip
    with pytest.raises(CertificateNotProven):
        check_certificate(B, V, barrier_decrease(99.99), tol=0)


# ---------------------------------------------------------------------- with a disturbance


@pytest.mark.parametrize("W", [ONE, Ellipsoid.ball([0.0]), Polytope.from_box(ONE)])
@pytest.mark.parametrize("multipliers", ["formula", "auto"])
def test_smallest_constant_by_hand(W, multipliers):
    """(0.5 x + w)^2 <= 0.5 x^2 + c for all x and |w| <= 1: the difference is largest at x = 2 w,
    where it is 4 - 2 = 2. So c = 2 is the smallest."""
    s = halving(W=W)
    c = check_certificate(s, SQUARE, Decrease(0.5, 2.0), tol=0, multipliers=multipliers)
    assert c.slacks["decrease"] == 0
    assert c.decrease.limit() == 4.0  # runs settle in [-2, 2], the true limit
    with pytest.raises(CertificateNotProven) as e:
        check_certificate(s, SQUARE, Decrease(0.5, 1.999), tol=0, multipliers=multipliers)
    assert e.value.slacks["decrease"] == pytest.approx(-0.001, rel=1e-3)


def test_levels_that_are_never_left():
    """[-2, 2] is the smallest interval that is never left: 0.5 * 2 + 1 = 2."""
    s = halving(Box([-10], [10]))
    assert check_certificate(s, SQUARE, barrier_decrease(4.0), tol=0).slacks["decrease"] == 0
    # from |x| <= 4 to |x| <= 3: the room is 16 - 9
    c = check_certificate(s, SQUARE, barrier_decrease(16.0), tol=0)
    assert c.slacks["decrease"] == pytest.approx(7, abs=1e-9) and c.slacks["decrease"] <= 7
    assert c.safety(Box([-4], [4])).claim.specification == "safety"
    with pytest.raises(CertificateNotProven) as e:
        check_certificate(s, SQUARE, barrier_decrease(3.99), tol=0)
    ce = e.value.counterexample
    assert ce is not None and ce["successor"][0] ** 2 > 3.99 >= ce["state"][0] ** 2


def test_a_constant_and_a_disturbance_off_centre():
    """x+ = 0.5 x + w + 1, w in [-2, 0] is the same system."""
    s = LinearSystem([[0.5]], None, whole(1), NONE, E=[[1.0]], disturbance=Box([-2], [0]), c=[1.0])
    assert check_certificate(s, SQUARE, Decrease(0.5, 2.0), tol=1e-9)
    with pytest.raises(CertificateNotProven):
        check_certificate(s, SQUARE, Decrease(0.5, 1.999))
    # one value only: x+ = 0.5 x + 1, (0.5 x + 1)^2 <= 0.5 x^2 + 2
    fixed = halving(W=Box([1], [1]))
    assert check_certificate(fixed, SQUARE, Decrease(0.5, 2.0), tol=0).slacks["decrease"] == 0
    with pytest.raises(CertificateNotProven):
        check_certificate(fixed, SQUARE, Decrease(0.5, 1.999), tol=0)


def test_the_state_set_helps_and_is_checked():
    """x+ = 2x: never a decrease on the line, but V+ <= 4 on [-1, 1]; then the state leaves."""
    s = LinearSystem([[2.0]], None, ONE, NONE)
    pytest.importorskip("cvxpy")
    with pytest.raises(CertificateNotProven) as e:
        check_certificate(s, SQUARE, Decrease(0.0, 4.0))
    assert e.value.slacks["decrease"] == pytest.approx(0, abs=1e-5)
    assert e.value.slacks["stays"] == pytest.approx(-1)


def test_maximum_form():
    """max{0.5 V, 4}: at x = 2, w = 1 the next value is 4; 3.9 fails there."""
    pytest.importorskip("cvxpy")
    assert check_certificate(halving(), SQUARE, Decrease(0.5, 12.0, form="max"))
    with pytest.raises(CertificateNotProven):
        check_certificate(halving(), SQUARE, Decrease(0.5, 3.9, form="max"))


# ------------------------------------------------------------------------ inputs and pairs


def test_input_as_a_gain():
    """(0.5 x + v)^2 <= 0.5 x^2 + g |v| for |v| <= 3: 2 v^2 <= g |v| needs g = 6."""
    s = LinearSystem([[0.5]], [[1.0]], whole(1), Box([-3], [3]))
    assert check_certificate(s, SQUARE, Decrease(0.5, gain=6.0), tol=0).slacks["decrease"] == 0
    with pytest.raises(CertificateNotProven):
        check_certificate(s, SQUARE, Decrease(0.5, gain=5.9))
    held = LinearSystem([[0.5]], [[1.0]], whole(1), Box([2], [2]))
    assert check_certificate(held, SQUARE, Decrease(0.5, 8.0), tol=0)


def test_feedback_and_its_limits():
    """x+ = 2x + u with u = -1.5 x and |u| <= 3: right on |x| <= 2, where u reaches 3."""
    s = LinearSystem([[2.0]], [[1.0]], whole(1), Box([-3], [3]))
    c = check_certificate(s, SQUARE, Decrease(0.25, level=4.0), AffineFeedback([[-1.5]]), tol=0)
    assert c.slacks == {"decrease": 0.0, "input": 0.0}
    with pytest.raises(CertificateNotProven) as e:
        check_certificate(s, SQUARE, Decrease(0.25, level=4.41), AffineFeedback([[-1.5]]))
    assert e.value.slacks["input"] == pytest.approx(3 - 1.5 * 2.1)


def test_two_systems():
    """The gap e = x - x_hat of the guide: e+ = 0.5 e + w, V = e^2, never above 4."""
    plant = LinearSystem([[0.5]], [[1.0]], Box([-100], [100]), Box([-9], [9]), E=[[1.0]],
                         disturbance=ONE)  # fmt: skip
    model = LinearSystem([[0.5]], [[1.0]], Box([-90], [90]), Box([-5], [5]))
    V = Quadratic([[1.0, -1.0], [-1.0, 1.0]])
    c = check_certificate(SystemPair(plant, model), V, Decrease(0.5, 2.0, level=4.0), tol=0)
    assert c.rule == "matrix" and c.slacks["decrease"] == 0
    assert c.precision() == pytest.approx(2.0, abs=1e-12)
    assert c.as_abstraction().relation.kind == "alternating_simulation"
    with pytest.raises(CertificateNotProven):
        check_certificate(SystemPair(plant, model), V, Decrease(0.5, 1.9, level=4.0))


# ------------------------------------------------------------- nothing wrong gets through


@pytest.mark.parametrize("seed", range(12))
def test_never_yes_where_a_sample_says_no(seed):
    """Random problems near the border: a yes agrees with 20,000 drawn steps."""
    rng = np.random.default_rng(seed)
    n, q = int(rng.integers(1, 4)), int(rng.integers(1, 3))
    A = rng.normal(size=(n, n))
    A *= rng.uniform(0.3, 1.0) / np.max(np.abs(np.linalg.eigvals(A)))
    G = rng.normal(size=(n, n))
    V = Quadratic(G @ G.T + 0.1 * np.eye(n))
    lo = -rng.uniform(0, 1, q)
    W = [Box(lo, lo + rng.uniform(0.1, 2, q)), Ellipsoid.ball(rng.normal(size=q), 0.7)][seed % 2]
    s = LinearSystem(A, None, whole(n), NONE, E=rng.normal(size=(n, q)), disturbance=W,
                     c=0.1 * rng.normal(size=n))  # fmt: skip
    kappa, level = rng.uniform(0.2, 1.1), [np.inf, 5.0][seed % 3 == 0]
    x = rng.normal(size=(20000, n)) * rng.choice([0.3, 3, 30], size=(20000, 1))
    w = W.sample(rng, 20000)
    v, nxt = V(x), V(s.step(x, np.zeros((20000, 0)), w))
    ok = v <= level
    need = float(np.max((nxt - kappa * v)[ok]))
    for c in need * np.array([0.5, 0.99, 1.0, 1.01, 1.5]):
        try:
            check_certificate(s, V, Decrease(kappa, c, level=level), tol=0)
        except CertificateNotProven:
            continue
        assert c >= need


def test_wrong_proposals_of_a_solver_prove_nothing(monkeypatch):
    s = halving()
    good = matrix_check._by_formula

    def try_with(change):
        def proposal(t):
            mu, theta, share = good(t)
            return change(np.asarray(mu)), theta, share

        monkeypatch.setattr(matrix_check, "_by_solver", proposal)
        return check_certificate(s, SQUARE, Decrease(0.5, 1.9), tol=0, multipliers="solver")

    for change in (lambda m: 0 * m, lambda m: -m, lambda m: 1e9 * m, lambda m: 0.5 * m):
        with pytest.raises(CertificateNotProven):
            try_with(change)
    monkeypatch.setattr(matrix_check, "_by_solver", lambda t: None)
    with pytest.raises(CertificateNotProven):
        check_certificate(s, SQUARE, Decrease(0.5, 2.0), tol=0, multipliers="solver")


def test_boxes_and_the_matrix_agree():
    a = 0.95 * np.array([[0.8, -0.6], [0.6, 0.8]])
    s = LinearSystem(a, None, Box([-1, -1], [1, 1]), NONE)
    V = Quadratic(np.eye(2))
    slack = {r: check_certificate(s, V, barrier_decrease(0.9), rule=r).slacks["decrease"]
             for r in ("matrix", "boxes")}  # fmt: skip
    assert slack["matrix"] == pytest.approx(0.9 * (1 - 0.95**2), abs=1e-9)
    assert 0 <= slack["boxes"] <= slack["matrix"] + 1e-12


def test_what_the_rule_does_not_take():
    s = halving()
    with pytest.raises(ValueError, match="multipliers"):
        check_certificate(s, SQUARE, Decrease(0.5, 2.0), rule="matrix", multipliers="guess")
    with pytest.raises(TypeError, match="does not take"):
        check_certificate(s, SQUARE, Decrease(0.5, 2.0), rule="vertices")
    with pytest.raises(CertificateNotProven, match="no state"):
        check_certificate(s, SQUARE, Decrease(0.5, 2.0, level=-1.0), rule="matrix")
    assert certificate_rules()[:9] == (
        "linear", "vertices", "matrix", "sos", "pieces", "expressions", "samples", "slopes",
        "boxes",
    )  # fmt: skip
    with pytest.raises(ValueError, match="come before"):
        register_certificate_rule("another", lambda p: False, None, before="unknown")


# ----------------------------------------------------------------------- the building blocks


def test_exact_matrices():
    assert is_psd(Dyadic.of([[1.0, 1.0], [1.0, 1.0]]).ints)
    assert not is_psd(Dyadic.of([[1.0, 1.0], [1.0, 1.0 - 2.0**-53]]).ints)
    assert not is_psd(Dyadic.of([[0.0, 1.0], [1.0, 1.0]]).ints)
    assert is_psd(np.zeros((3, 3), dtype=object))
    # largest s with [2 - s, 1; 1, 4] >= 0: 2 - 1/4
    ints, scale = combine([(Fraction(1), Dyadic.of([[2.0, 1.0], [1.0, 4.0]]))])
    assert schur_value(ints, scale) == Fraction(7, 4)
    assert 0 < Fraction(7, 4) - schur_value(ints, scale, quick=True) < 1e-6
    # 0.1 + 0.2 in exact arithmetic is not 0.3
    total = Dyadic.of([[0.1]]) + Dyadic.of([[0.2]])
    assert total.row(0)[0] == Fraction(0.1) + Fraction(0.2) != Fraction(0.3)
    assert sqrt_up(Fraction(9, 4)) == Fraction(3, 2)
    r = sqrt_up(Fraction(2))
    assert r * r >= 2 and float(r) == pytest.approx(math.sqrt(2), rel=1e-15)
    with pytest.raises(ValueError):
        sqrt_up(Fraction(-1))


def test_elimination_against_numpy():
    rng = np.random.default_rng(3)
    for n in (1, 3, 6):
        for rank in range(n + 1):
            G = rng.integers(-4, 5, size=(n, rank)).astype(float)
            M = G @ G.T
            R = np.vstack([rng.integers(-3, 4, size=(2, n)) @ M, rng.normal(size=(1, n))])
            q = quadratic_forms(Dyadic.of(M), Dyadic.of(R))
            pinv = np.linalg.pinv(M, rcond=1e-10)
            for a, r in zip(q[:2], R[:2]):
                assert float(a) == pytest.approx(r @ pinv @ r, abs=1e-7)
            assert (q[2] is None) == (np.linalg.matrix_rank(M) < n)
            if n > 1:
                M[0, 0] -= float(np.trace(M)) + 1
                assert _eliminate(Dyadic.of(M).ints, np.zeros((0, n), dtype=object)) is None


def test_least_diagonal():
    """Two columns with the angle 60 degrees, X = [1 0.5; 0.5 1]: 1.5 each. Three in a plane at
    120 degrees, X = 1.5 I - 0.5 (ones): the largest eigenvalue is 1.5, row sums give 2."""
    from ddma.core.certificate.matrix_check import _least_diagonal

    Z = np.array([[1.0, 0.5], [0.0, math.sqrt(0.75)]])
    assert _least_diagonal(Z, [0, 1, 2]) == pytest.approx([1.5, 1.5])
    a = 2 * np.pi * np.arange(3) / 3
    Z = np.array([np.cos(a), np.sin(a)])
    assert _least_diagonal(Z, [0, 1, 2, 3]) == pytest.approx([1.5] * 3)
    rng = np.random.default_rng(2)
    for _ in range(20):
        Z = rng.normal(size=(4, 6))
        at = [0, 1, 3, 6]
        m = _least_diagonal(Z, at)
        assert np.linalg.eigvalsh(np.diag(np.repeat(m, [1, 2, 3])) - Z.T @ Z)[0] > -1e-9
        rows = [sum(np.linalg.norm(Z[:, a:b].T @ Z[:, c:d], 2) for c, d in ((0, 1), (1, 3), (3, 6)))
                for a, b in ((0, 1), (1, 3), (3, 6))]  # fmt: skip
        assert m.sum() <= sum(rows) + 1e-9


def test_ellipsoid():
    E = Ellipsoid(np.diag([1.0, 0.25]), [1.0, 0.0])  # half axes 1 and 2
    assert E.contains([2.0, 0.0]) and not E.contains([2.1, 0.0])
    assert np.array_equal(E.contains([[1.0, 2.0], [1.0, 2.1]]), [True, False])
    assert np.array_equal(E.box_hull().lo, [0, -2]) and np.array_equal(E.box_hull().hi, [2, 2])
    assert E.support([[3.0, 2.0]])[0] == pytest.approx(3 + 5)
    x = E.sample(np.random.default_rng(0), 4000)
    assert E.contains(x).all()
    assert np.mean(x, axis=0) == pytest.approx([1, 0], abs=0.06)
    # uniform: a share of 1/4 in the ellipsoid of half the size
    assert np.mean(Ellipsoid(4 * E.shape, E.center).contains(x)) == pytest.approx(0.25, abs=0.03)
    ball = Ellipsoid.ball([0.0, 0.0], 0.1)
    assert 1 / Fraction(ball.shape[0, 0]) >= Fraction(0.1) ** 2  # never smaller than asked
    assert E == Ellipsoid(E.shape, E.center) and E != ball
    assert E.to_dict()["type"] == "ellipsoid" and "Ellipsoid" in repr(E)
    for bad in ([[1.0, 2.0], [2.0, 1.0]], [[0.0]], [[np.nan]]):
        with pytest.raises(ValueError):
            Ellipsoid(bad)
    with pytest.raises(ValueError):
        Ellipsoid([[1.0]], [1.0, 2.0])
    with pytest.raises(ValueError):
        Ellipsoid.ball([0.0], 0.0)


def test_bounds_on_ellipsoids():
    V = Quadratic(np.diag([1.0, 4.0]))
    # x1 + x2 on x1^2 + 4 x2^2 <= 5: sqrt(5 (1 + 1/4)) = 2.5
    assert matrix_check.largest_on_ellipsoid(V, 5.0, [1.0, 1.0])[0] == 2.5
    flat = Quadratic([[1.0, -1.0], [-1.0, 1.0]])  # (x1 - x2)^2
    out = matrix_check.largest_on_ellipsoid(flat, 4.0, [[1.0, -1.0], [1.0, 0.0]])
    assert out[0] == 2.0 and out[1] == np.inf
    assert matrix_check.largest_on_ellipsoid(V, -1.0, [1.0, 1.0])[0] == -np.inf
    # the corner (1, -2) of a box
    assert matrix_check.largest_quadratic(V, Box([0, -2], [1, 1])) == 17.0
    assert matrix_check.largest_quadratic(V, Ellipsoid.ball([0.0, 0.0], 3.0)) == pytest.approx(36)
    saddle = Quadratic(np.diag([1.0, -1.0]))
    assert 1 <= matrix_check.largest_quadratic(saddle, Box([-1, -1], [1, 1])) <= 2 + 1e-12
    assert matrix_check.largest_quadratic(saddle, Ellipsoid.ball([0.0, 0.0])) is None
    n = 12
    top = matrix_check.largest_quadratic(Quadratic(np.eye(n)), Box(-np.ones(n), np.ones(n)))
    assert n <= top <= n * (1 + 1e-9)


# ------------------------------------------------------- what a certificate says about its sets


def test_negative_level_of_an_indefinite_function():
    """x+ = 2x, V = -x^2, V+ = 4 V: the set V <= -1 is |x| >= 1, not empty, and runs diverge."""
    s = LinearSystem([[2.0]], None, whole(1), NONE)
    c = check_certificate(s, Quadratic([[-1.0]]), Decrease(2.0, level=-1.0), tol=0)
    assert not c.inside(ONE, -1.0) and c.contains([5.0], -1.0)
    with pytest.raises(CertificateNotProven):
        c.settles(ONE, start=Box([5], [6]), level=-1.0)
    pair = check_certificate(SystemPair(s, s), Quadratic([[-1.0, 1.0], [1.0, -1.0]]),
                             Decrease(2.0, level=-1.0), tol=0)  # fmt: skip
    assert not pair.precision(-1.0) < np.inf
    # the same on a bounded set, where boxes answer
    half = LinearSystem([[0.5]], None, Box([-10], [10]), NONE)
    c = check_certificate(half, Quadratic([[-1.0]]), Decrease(0.125, level=-1.0), rule="boxes")
    assert not c.inside(Box([-9], [9]), -1.0)


def test_empty_level_sets_are_noticed():
    """x+ = x on [1, inf): no state has x^2 <= 0.25."""
    s = LinearSystem([[1.0]], None, Box([1], [np.inf]), NONE)
    c = check_certificate(s, SQUARE, Decrease(1.0), tol=0)
    for ask in (lambda q: c.safety(Box([-3], [3]), level=q), lambda q: c.as_abstraction(level=q)):
        with pytest.raises(CertificateNotProven, match="no state"):
            ask(0.25)
        ask(4.0)
    near = LinearSystem([[1.0]], None, Box([5e-10], [1]), NONE)
    c = check_certificate(near, SQUARE, Decrease(1.0), tol=0)
    with pytest.raises(CertificateNotProven, match="no state"):
        c.safety(ONE, level=1e-20)


def test_largest_values_are_not_rounded_down():
    rng = np.random.default_rng(0)
    M = np.diag([0.1, -0.3])
    V = Quadratic(M)
    for _ in range(200):
        x = rng.normal(size=2)
        exact = sum(Fraction(M[i, i]) * Fraction(x[i]) ** 2 for i in range(2))
        assert Fraction(matrix_check.largest_quadratic(V, Box(x, x))) >= exact
    a = np.array([17.0, 28.0, 9.0])
    with pytest.raises(ValueError, match="positive definite"):
        Ellipsoid(np.outer(a, a))


def test_boxes_help_where_the_matrix_does_not():
    """On [-1, 1]^2: V = x1^2 - 0.1 x2^2 has negative values, so the formula does not apply."""
    s = LinearSystem([[0.5, 0.1], [0.0, 0.5]], None, Box([-1, -1], [1, 1]), NONE)
    V = Quadratic(np.diag([1.0, -0.1]))
    with pytest.raises(CertificateNotProven):
        check_certificate(s, V, Decrease(0.9, 0.2), rule="matrix", multipliers="formula")
    monkey = pytest.MonkeyPatch()
    with monkey.context() as m:
        m.setattr(matrix_check, "_solver_there", lambda: False)
        assert check_certificate(s, V, Decrease(0.9, 0.2)).rule == "boxes"
    # an option that only the boxes know chooses them
    ball = Quadratic(np.eye(2))
    assert check_certificate(s, ball, Decrease(0.9), max_boxes=10_000).rule == "boxes"


def test_level_set_cut_by_the_state_set():
    """|x| <= 1 on [-1, 1] x [-0.5, 0.5]: x1 + x2 is at most sqrt(0.75) + 0.5 = 1.366, less than
    sqrt(2) on the disc and 1.5 on the box."""
    s = LinearSystem(0.5 * np.eye(2), None, Box([-1, -0.5], [1, 0.5]), NONE)
    c = check_certificate(s, Quadratic(np.eye(2)), Decrease(0.5), tol=0)
    assert c.inside(Polytope([[1.0, 1.0]], [1.4]), 1.0)
    assert not c.inside(Polytope([[1.0, 1.0]], [1.36]), 1.0)


def test_largest_value_with_twelve_states():
    V = Quadratic(np.diag(np.r_[1.0, np.full(11, 1e-3)]))
    top = matrix_check.largest_quadratic(V, Box(-np.ones(12), np.ones(12)))
    assert 1.011 <= top <= 1.011 * (1 + 1e-9)


def test_boxes_do_not_accept_what_only_rounding_hides():
    # V(0.7, 0.3) = 0.58, but the large terms cancel and floats give 0.5275
    P = np.array([[9.0, -21.0], [-21.0, 49.0]]) * 1e14 + np.eye(2)
    x = np.array([0.7, 0.3])
    none = Box(np.zeros(0), np.zeros(0))
    s = LinearSystem(np.zeros((2, 2)), None, Box([-1, -1], [1, 1]), none, c=x)
    assert abs(float(Quadratic(P)(x[None])[0]) - 0.58) > 0.01
    for rule in (None, "matrix", "boxes"):
        with pytest.raises(CertificateNotProven):
            check_certificate(s, Quadratic(P), Decrease(0.0, 0.53), rule=rule)
    # one last digit, without any allowance: 1.1 * 0.7^2 is larger than the given constant
    w = LinearSystem([[0.0]], None, Box([-9], [9]), none, E=[[1.0]], disturbance=Box([-0.7], [0.7]))
    with pytest.raises(CertificateNotProven):
        check_certificate(w, Quadratic([[1.1]]), Decrease(0.0, 0.5389999999999999), tol=0.0)
    ok = check_certificate(w, Quadratic([[1.1]]), Decrease(0.0, 0.54), rule="boxes", tol=0.0)
    assert ok.slacks["decrease"] > 0 and "rounding is counted" in ok.note


def test_the_bound_on_a_cut_level_set_is_never_too_small():
    from fractions import Fraction

    s = LinearSystem(0.5 * np.eye(2), None, Box([-0.8, -0.2], [0.8, 0.2]), Box([], []))
    c = check_certificate(s, Quadratic(np.eye(2)), Decrease(0.25, 0.0))
    h = np.array([0.8, 1.1])
    top = c._largest_on(h, 0.6800680000000001)[0]
    true = sum(Fraction(a) * Fraction(b) for a, b in zip(h, (0.8, 0.2)))  # a corner of the box
    assert Fraction(top) >= true and top < 0.8601
