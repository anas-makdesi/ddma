"""Sums of squares proven exactly, polynomial systems and the rule "sos" (R-0314)."""

import math
from dataclasses import replace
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
    PolynomialFeedback,
    PolynomialFunction,
    PolynomialSystem,
    Polytope,
    Quadratic,
    SystemPair,
    UnionSet,
    barrier_decrease,
    certificate_rules,
    check_certificate,
)
from ddma.core.certificate import sum_of_squares as sos
from ddma.numerics.polynomials import as_polynomial, polynomial_variables

pytest.importorskip("cvxpy")
if not sos.solver_available():
    pytest.skip("no solver for semidefinite programs", allow_module_level=True)

SQUARE = PolynomialFunction.of(lambda x: x**2, 1)


def cubic(W=0.25, X=2.0):
    """x+ = 0.5 x + 0.125 x^3 + w."""
    return PolynomialSystem.of(
        lambda x, u, w: [Fraction(1, 2) * x[0] + Fraction(1, 8) * x[0] ** 3 + w[0]],
        Box([-X], [X]),
        disturbance=Box([-W], [W]),
    )


# ------------------------------------------------------------------------------ the proofs


def test_the_example_by_hand():
    """3 - x >= 1 on [-2, 2]: 2 - x = (4 - x^2) / 4 + (x - 2)^2 / 4."""
    (x,) = polynomial_variables(1)
    p, g = 3 - x, 4 - x * x
    found = sos.lower_bound(p, [g], box=([-2], [2]))
    assert 0.99 < found.bound <= 1
    assert found.verify(p, [g])
    assert not found.verify(p + Fraction(1, 10**9), [g])
    assert not found.verify(p, [g * 2])


@pytest.mark.parametrize(
    "p, least",
    [
        (lambda x: x**4 - x**2, -0.25),
        (lambda x: (x - 1) ** 2 + 3, 3.0),
        (lambda x: -(x**2), -math.inf),
    ],
)
def test_smallest_values_of_one_variable(p, least):
    (x,) = polynomial_variables(1)
    found = sos.lower_bound(p(x))
    if least == -math.inf:
        assert found is None
    else:
        assert least - 0.02 < found.bound <= least and found.verify(p(x), [])


def test_a_nonnegative_polynomial_that_is_no_sum_of_squares():
    """Motzkin's polynomial is >= 0 but no sum of squares: nothing may be claimed."""
    x, y = polynomial_variables(2)
    p = x**4 * y**2 + x**2 * y**4 - 3 * x**2 * y**2 + 1
    assert sos.lower_bound(p, degree=6) is None


def test_never_above_the_smallest_value():
    rng = np.random.default_rng(0)
    x, y = polynomial_variables(2)
    monomials = [1, x, y, x * x, x * y, y * y, x**3, x * y * y, x**4, y**4]
    sides = [1 - x * x, 1 - y * y]
    points = rng.uniform(-1, 1, (4000, 2))
    for _ in range(6):
        p = sum(m * float(c) for m, c in zip(monomials, rng.normal(size=10))) + 0 * x
        found = sos.lower_bound(p, sides, box=([-1, -1], [1, 1]))
        assert found.verify(p, sides)
        assert found.bound <= p(points).min() + 1e-9
        assert found.bound > p(points).min() - 0.2


@pytest.mark.parametrize("lie", ["zero", "random", "large", "negative"])
def test_a_wrong_solver_proves_nothing_wrong(monkeypatch, lie):
    """Whatever the solver returns, a returned bound is true."""
    (x,) = polynomial_variables(1)
    p, sides = x**4 - x**2, [1 - x * x]
    rng = np.random.default_rng(1)
    real = sos._Program.solve

    def solve(self, s=None):
        out = real(self, s)
        if out is None:
            return None
        size, found = out
        change = {
            "zero": lambda X: 0 * X,
            "random": lambda X: X + rng.normal(size=X.shape),
            "large": lambda X: X * 100,
            "negative": lambda X: -X,
        }[lie]
        return (0.5 if s is None else 1.0), [change(np.asarray(X)) for X in found]

    monkeypatch.setattr(sos._Program, "solve", solve)
    found = sos.lower_bound(p, sides, box=([-1], [1]))
    assert found is None or (found.bound <= Fraction(-1, 4) and found.verify(p, sides))


# --------------------------------------------------------------------------- the system record


def test_polynomial_systems_step_as_written():
    s = PolynomialSystem.of(
        lambda x, u, w: [x[0] * x[1] + u[0], x[1] ** 2 - w[0]],
        Box([-1, -1], [1, 1]),
        Box([-1], [1]),
        Box([0], [1]),
    )
    out = s.dynamics(np.array([[0.5, -0.5]]), np.array([[0.25]]), np.array([[1.0]]))
    assert out.tolist() == [[0.0, -0.75]]
    rng = np.random.default_rng(0)
    lo, hi = np.array([[-0.5, 0.0]]), np.array([[0.25, 0.5]])
    a, b = s.successor_box(lo, hi, np.array([[0.1]]), np.array([[0.2]]))
    x = rng.uniform(lo, hi, (2000, 2))
    y = s.dynamics(x, rng.uniform(0.1, 0.2, (2000, 1)), rng.uniform(0, 1, (2000, 1)))
    assert np.all(y >= a) and np.all(y <= b)


def test_limits_make_the_disturbance_depend_on_the_state():
    """x+ = 0.5 x + w with |w| <= 0.25 |x|: V = x^2 shrinks by (0.75)^2 = 0.5625."""
    s = PolynomialSystem.of(
        lambda x, u, w: [Fraction(1, 2) * x[0] + w[0]],
        Box([-1], [1]),
        disturbance=Box([-0.25], [0.25]),
    )
    x, w = polynomial_variables(2)
    with pytest.raises(CertificateNotProven):
        check_certificate(s, SQUARE, Decrease(0.6))
    limited = PolynomialSystem(
        maps=s.maps, limits=(x * x / 16 - w * w,), state_space=s.state_space,
        input_space=s.input_space, disturbance=s.disturbance,
    )  # fmt: skip
    assert check_certificate(limited, SQUARE, Decrease(0.5626)).rule == "sos"
    with pytest.raises(CertificateNotProven) as err:
        check_certificate(limited, SQUARE, Decrease(0.55))
    ce = err.value.counterexample
    assert abs(ce["disturbance"][0]) <= 0.25 * abs(ce["state"][0]) + 1e-12
    a, b = limited.successor_box(np.array([[-0.1]]), np.array([[0.1]]), *[np.zeros((1, 0))] * 2)
    assert b[0, 0] < 0.08  # 0.05 + 0.025, not 0.05 + 0.25


# ----------------------------------------------------------------------------------- the rule


def test_the_rule_is_known():
    assert "sos" in certificate_rules()


def test_cubic_example_by_hand():
    """From V <= 1: x = 1, w = 0.25 gives 0.875, V = 0.765625, so the slack is 0.234375."""
    found = check_certificate(cubic(), SQUARE, barrier_decrease(1.0))
    assert found.rule == "sos"
    assert 0.23 < found.slacks["decrease"] <= 0.234375
    found.safety(Box([-1.01], [1.01]), avoid=[Box([1.5], [2])])
    with pytest.raises(CertificateNotProven):
        found.safety(avoid=[Box([0.9], [2])])
    with pytest.raises(CertificateNotProven) as err:
        check_certificate(cubic(W=0.5), SQUARE, barrier_decrease(1.0))
    assert err.value.counterexample is not None  # 0.625 + 0.5 > 1


def test_same_answer_as_the_matrix_rule():
    whole = Box([-np.inf] * 2, [np.inf] * 2)
    s = LinearSystem([[0.5, 1], [0, 0.5]], None, whole, Box(np.zeros(0), np.zeros(0)))
    V = Quadratic(np.diag([1.0, 4.0]))
    assert check_certificate(s, V, Decrease(0.75)).rule == "matrix"
    assert check_certificate(s, V, Decrease(0.75), rule="sos").slacks["decrease"] >= 0
    with pytest.raises(CertificateNotProven):  # 0.6545 is the limit
        check_certificate(s, V, Decrease(0.65), rule="sos")


def test_polynomial_feedback_and_its_limits():
    """x+ = x + x^2 + u with u = -x^2 - 0.5 x gives x+ = 0.5 x; |u| <= 1.5 on [-1, 1]."""
    (x,) = polynomial_variables(1)
    F = PolynomialFeedback((-x * x - x / 2,))

    def system(limit):
        return PolynomialSystem.of(
            lambda x, u, w: [x[0] + x[0] ** 2 + u[0]], Box([-1], [1]), Box([-limit], [limit])
        )

    found = check_certificate(system(1.6), SQUARE, Decrease(0.25, level=1.0), F)
    assert found.rule == "sos" and 0 < found.slacks["input"] <= 0.1
    with pytest.raises(CertificateNotProven):
        check_certificate(system(1.4), SQUARE, Decrease(0.25, level=1.0), F)


def test_a_pair_of_systems():
    """Both systems follow 0.5 x + u; the gap shrinks by 0.5, V = gap^2 by 0.25."""
    one = PolynomialSystem.of(
        lambda x, u, w: [Fraction(1, 2) * x[0] + u[0]], Box([-9], [9]), Box([-2], [2])
    )
    V = PolynomialFunction.of(lambda x, y: (x - y) ** 2, 2)
    found = check_certificate(SystemPair(one, one), V, Decrease(0.25), rule="sos")
    assert found.slacks["decrease"] >= 0
    with pytest.raises(CertificateNotProven):
        check_certificate(SystemPair(one, one), V, Decrease(0.2), rule="sos")


def test_random_steps_never_break_a_proof():
    rng = np.random.default_rng(3)
    s = PolynomialSystem.of(
        lambda x, u, w: [0.75 * x[0] + 0.25 * x[0] * x[1], 0.5 * x[1] - 0.25 * x[0] ** 2 + w[0]],
        Box([-2, -2], [2, 2]),
        disturbance=Box([-0.125], [0.125]),
    )
    V = PolynomialFunction.of(lambda x, y: x**2 + y**2, 2)
    found = check_certificate(s, V, Decrease(0.9, 0.1, level=1.0))
    x = rng.uniform(-1, 1, (20000, 2))
    x = x[V(x) <= 1]
    y = s.dynamics(x, np.zeros((len(x), 0)), rng.uniform(-0.125, 0.125, (len(x), 1)))
    assert np.all(V(y) <= 0.9 * V(x) + 0.1 - found.slacks["decrease"] + 1e-9)


def test_what_the_rule_does_not_take():
    s = LinearSystem([[0.5]], [[1.0]], Box([-9], [9]), Box([-3], [3]))
    with pytest.raises(TypeError):
        check_certificate(s, lambda x: x, Decrease(0.5), rule="sos")
    F = AffineFeedback([[-0.25]])
    assert check_certificate(s, SQUARE, Decrease(0.0625), F, rule="sos").rule == "sos"


# ------------------------------------------------------- faults that other rules once had


def test_the_level_is_compared_exactly():
    """1e8 + x - 1e8 with rounded sums: 1e-9 is lost, and V looks like 0."""
    V = PolynomialFunction.of(lambda x, y: x**2 - y**2, 2)
    x, y = 1e8 + 2.0**-20, 1e8
    exact = Fraction(x) ** 2 - Fraction(y) ** 2
    assert V.at_most([[x, y]], float(exact) * 1.0001).tolist() == [True]
    assert V.at_most([[x, y]], float(exact) * 0.9999).tolist() == [False]
    assert V.at_most([[np.nan, 0.0], [np.inf, 0.0]], 1.0).tolist() == [False, False]


def test_a_zonotope_is_never_made_smaller():
    """Every corner c + G s, computed exactly, satisfies all sides."""
    from ddma.core import Zonotope
    from ddma.core.certificate.polynomial_check import set_sides

    rng = np.random.default_rng(0)
    for _ in range(10):
        c, G = rng.normal(size=2) * 1e3, rng.normal(size=(2, 3))
        sides = set_sides(Zonotope(c, G), list(polynomial_variables(2)))
        for s in np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T:
            x = [Fraction(float(a)) + sum(Fraction(float(g)) * int(t) for g, t in zip(row, s))
                 for a, row in zip(c, G)]  # fmt: skip
            assert all(_value(g, x) >= 0 for g in sides)


def test_a_polytope_keeps_its_rows_exactly():
    from ddma.core import Polytope
    from ddma.core.certificate.polynomial_check import set_sides

    P = Polytope([[3.0, 0.0], [-3.0, 0.0], [1.0, 1.0]], [1.0, 1.0, 0.5])  # |x1| <= 1/3
    sides = set_sides(P, list(polynomial_variables(2)))
    assert _value(sides[1], [Fraction(1, 3), Fraction(0)]) == 0
    assert _value(sides[1], [Fraction(1, 3) + Fraction(1, 10**20), Fraction(0)]) < 0


def _value(p, x):
    return sum((c * math.prod(v**k for v, k in zip(x, e)) for e, c in p.terms.items()), Fraction(0))


@pytest.mark.parametrize("size", [1e-170, 1e-60, 1e60])
def test_very_small_and_very_large_numbers(size):
    """x+ = 1.1 x in tiny or huge units: x^2 underflows or is huge, V still grows."""
    s = PolynomialSystem.of(lambda x, u, w: [x[0] * 1.1], Box([-size], [size]))
    with pytest.raises(CertificateNotProven):
        check_certificate(s, SQUARE, Decrease(1.0), rule="sos", tol=0.0)
    if size < 1e-100:
        return  # too small for the solver: nothing is claimed
    s = PolynomialSystem.of(lambda x, u, w: [x[0] * 0.5], Box([-size], [size]))
    assert check_certificate(s, SQUARE, Decrease(0.3), rule="sos").slacks["decrease"] >= 0


def test_a_false_claim_by_a_little_is_refused():
    """x+ = 0.5 x + w, |w| <= 1 with V = x^2 needs c = 2 for the factor 0.5."""
    s = PolynomialSystem.of(
        lambda x, u, w: [x[0] / 2 + w[0]], Box([-50], [50]), disturbance=Box([-1], [1])
    )
    assert check_certificate(s, SQUARE, Decrease(0.5, 2.0001), rule="sos").slacks["decrease"] < 1e-4
    with pytest.raises(CertificateNotProven):
        check_certificate(s, SQUARE, Decrease(0.5, 1.99999), rule="sos", tol=0.0)


# ------------------------------------------------- false claims next to the exact proof (PR 374)

NONE = Box(np.zeros(0), np.zeros(0))
HALF = PolynomialFunction.of(lambda x: x, 1)


def corner_set(corners, H, k):
    """The polytope that from_vertices finds for the corners with one version of SciPy.

    Other versions round the rows otherwise, so the tests below fix them.
    """
    P = Polytope(H, k)
    P._points = np.array(corners)
    return P


def test_state_set_from_corners_is_read_by_its_rows():
    """The stored rows reach 2e-8 past the box around the corners, so V+ reaches c + 4.9e-9."""
    corners = [[-0.056748214617625574, -0.05642399905403759],
               [-0.07444206931826267, -0.07401677761516869],
               [-0.38046696666540597, -0.37829351238675424]]  # fmt: skip
    S = corner_set(
        corners,
        [[0.7050784347874589, -0.7091293258621216], [-0.7050784297688504, 0.7091293308520614],
         [-0.7050784350776266, 0.7091293255736114]],
        [-2.992794354129077e-08, 2.936159414732839e-08, 3.014748432945527e-08],
    )  # fmt: skip
    A = [[0.21273879771657586, 0.0], [0.2115235304785399, 0.0]]
    s = PolynomialSystem.from_linear(
        LinearSystem(A, None, S, NONE, c=[-0.0896123507067844, -0.08910039912345656])
    )
    V = PolynomialFunction.of(lambda x, y: x * x + y * y, 2)
    with pytest.raises(CertificateNotProven):
        check_certificate(s, V, Decrease(0.0, 0.05784487377806297), rule="sos", tol=0.0)


def test_first_states_in_the_level_set_stay_an_assumption():
    s = PolynomialSystem.of(
        lambda x, u, w: [x[0] + u[0]], Box([0], [4]), Box([-1], [1]), initial=Box([1 + 1e-9], [2])
    )
    zero = AffineFeedback([[0.0]])
    c = check_certificate(s, HALF, Decrease(1.0, level=1.0), zero, rule="sos", tol=0.0)
    names = [a.name for a in c.as_abstraction().guarantees[0].assumptions]
    assert "first_states" in names


def test_relation_of_a_polynomial_is_the_proven_level_set():
    a = LinearSystem([[1.0]], None, Box([-4], [4]), NONE)
    V = PolynomialFunction.of(lambda x, y: (x - y) ** 2, 2)
    c = check_certificate(SystemPair(a, a), V, Decrease(1.0, level=1.0), rule="sos")
    pairs = c.as_abstraction().relation.witness
    assert pairs.contains([1.0], [0.0]) and not pairs.contains([1 + 9e-10], [0.0])


def test_infinite_allowances_prove_nothing():
    whole = Box([-math.inf], [math.inf])
    s = PolynomialSystem.of(lambda x, u, w: [x[0] * 100000], whole)
    for level in (1e308, 1e300, math.inf):
        with pytest.raises(CertificateNotProven):
            check_certificate(s, HALF, Decrease(10.0, 0.0, level=level), rule="sos")


def test_products_that_underflow_are_seen():
    V = PolynomialFunction.of(lambda x: x * x * 1e300, 1)
    assert not V.at_most([[1e-170]], 1e-50)[0] and V.at_most([[1e-170]], 1e-39)[0]
    low, high = V.bounds([[1e-170]], [[1e-170]])
    assert low[0] <= 1e-40 <= high[0]
    s = PolynomialSystem.of(lambda x, u, w: [x[0] * 1.001], Box([-1e-200], [1e-200]))
    for rule in ("sos", "boxes"):
        with pytest.raises(CertificateNotProven):
            square = PolynomialFunction.of(lambda x: x * x, 1)
            check_certificate(s, square, Decrease(1.0), rule=rule, tol=0.0)


def test_half_infinite_disturbances():
    s = PolynomialSystem.of(
        lambda x, u, w: [x[0] / 2 + w[0]], Box([-math.inf], [9]),
        disturbance=Box([-math.inf], [3]),
    )  # fmt: skip
    check_certificate(s, HALF, Decrease(0.5, 3.0), rule="sos")
    for V, c in ((HALF, 2.999), (PolynomialFunction.of(lambda x: -x, 1), 1e6)):
        with pytest.raises(CertificateNotProven):
            check_certificate(s, V, Decrease(0.5, c), rule="sos")


# --------------------------------------------------------- faults that the reviews of PR 376 found


def test_next_state_is_not_taken_for_the_state():
    """Without disturbance and free input the rows of the state set must not prove "stays"."""
    X = Box([-1], [1])
    jump = PolynomialSystem.of(lambda x, u, w: [x[0] * -5], X)
    shift = PolynomialSystem.of(lambda x, u, w: [x[0] + 1, x[1] / 2], Box([0, -1], [10, 1]))
    push = PolynomialSystem.of(lambda x, u, w: [x[0] + u[0]], X, Box([-1], [1]))
    linear = LinearSystem([[2.0]], None, X, NONE)
    nothing = PolynomialFunction.of(lambda x: x * 0, 1)
    second = PolynomialFunction.of(lambda x, y: y * y, 2)
    cases = [
        (jump, SQUARE, barrier_decrease(100.0), None),
        (shift, second, barrier_decrease(0.25), None),
        (push, nothing, barrier_decrease(1.0), AffineFeedback([[1.0]])),
        (linear, SQUARE, barrier_decrease(100.0), None),
        (linear, Quadratic([[1.0]]), barrier_decrease(100.0), None),
    ]
    for s, V, d, controller in cases:
        for tol in (0.0, 1e-9):
            with pytest.raises(CertificateNotProven, match="stays"):
                check_certificate(s, V, d, controller, rule="sos", tol=tol)
    pair = SystemPair(linear, linear)
    with pytest.raises(CertificateNotProven, match="stays"):
        zero = PolynomialFunction.of(lambda x, y: x * 0, 2)
        check_certificate(pair, zero, barrier_decrease(1.0), rule="sos")


CORNERS = [[0.8277017908357535, -0.7118640288862412],
           [-0.29160679300777886, 0.2507961072035259],
           [-1.2324553065807682, 1.059971855130446]]  # fmt: skip
CORNER_ROWS = (
    [[0.6520605887293648, 0.7581668606750853], [-0.652060588280209, -0.7581668610613814],
     [-0.6520605892637166, -0.7581668602155166]],
    [1.0165112258650845e-09, -3.697535287028231e-10, 1.2918357844650436e-10],
)  # fmt: skip


@pytest.mark.parametrize("quadratic", [False, True])
def test_first_and_forbidden_states_from_corners(quadratic):
    """A point that satisfies the stored rows, 4e-7 further than the corners."""
    P, p = corner_set(CORNERS, *CORNER_ROWS), [0.8277021756995367, -0.7118643598879218]
    s = LinearSystem(np.eye(2), None, Box([0, -9] if quadratic else [-9, -9], [9, 9]), NONE)
    V = Quadratic([[1.0, 0], [0, 0]]) if quadratic else PolynomialFunction.of(lambda x, y: x, 2)
    level = CORNERS[0][0] ** 2 if quadratic else CORNERS[0][0]
    c = check_certificate(s, V, Decrease(1.0, level=level), tol=0.0)
    with pytest.raises(CertificateNotProven):
        c.safety(start=P)
    if not quadratic:
        c = check_certificate(
            s, PolynomialFunction.of(lambda x, y: -x, 2), Decrease(1.0, level=-p[0]), tol=0.0
        )
        assert c.contains(p)
        with pytest.raises(CertificateNotProven):
            c.safety(avoid=P)


def test_gain_with_inputs_from_corners():
    P = corner_set(
        [[0.9999999980662944, 1.0000000357575816], [-0.455436569676401, -0.4554365807046331],
         [0.026057510184214285, 0.026057514353203564]],
        [[-0.7071067930214506, 0.7071067693516441], [0.7071067933555637, -0.7071067690175313],
         [0.7071067923456235, -0.7071067700274714]],
        [2.9819579562865632e-09, -2.3137319544733185e-09, -2.366365034368334e-09],
    )  # fmt: skip
    reach = 1.000000449584767
    s = PolynomialSystem.of(
        lambda x, u, w: [(u[0] ** 2 + u[1] ** 2) / 2 / Fraction(reach) * (1 - Fraction(1, 10**8))],
        Box([-math.inf], [math.inf]), P,
    )  # fmt: skip
    c = check_certificate(s, HALF, Decrease(0.0, 1e-8, gain=1.0), rule="sos", tol=0.0)
    assert c.problem.numbers.c >= 1.0000003  # V+ at the corner of the stored rows


def test_a_set_with_other_coordinates_is_refused():
    s = LinearSystem(np.eye(2) / 2, None, Box([-3, -3], [3, 3]), NONE)
    c = check_certificate(s, Quadratic(np.eye(2) / 4), barrier_decrease(1.0))
    with pytest.raises(ValueError, match="coordinates"):
        c.safety(avoid=Box([1.5], [2.0]))


def test_sets_to_avoid_in_many_dimensions():
    n = 20
    s = LinearSystem(np.eye(n) / 2, None, Box([-3] * n, [3] * n), NONE)
    c = check_certificate(s, Quadratic(np.eye(n)), barrier_decrease(1.0))
    c.safety(avoid=Box([0.5] * n, [2] * n))  # smallest value 5
    with pytest.raises(CertificateNotProven):
        c.safety(avoid=Box([0.2] * n, [2] * n))


def test_values_on_the_set_itself():
    """The box around the unit disc has the corner (1, 1), the disc has not."""
    s = LinearSystem(np.eye(2) * 0.9, None, Box([-2, -2], [2, 2]), NONE)
    V = PolynomialFunction.of(lambda x, y: x * x + y * y, 2)
    c = check_certificate(s, V, barrier_decrease(1.1))
    assert 1 <= c.largest_value(Ellipsoid(np.eye(2))) < 1.0001
    diamond = Polytope([[1, 1], [1, -1], [-1, 1], [-1, -1]], [1, 1, 1, 1])
    assert 1 <= c.largest_value(diamond) < 1.01
    half = Polytope([[-1.0, -1.0]], [-3.0])  # x + y >= 3, without an end
    assert 4 < c.smallest_value(half) <= 4.5


def test_no_counterexample_outside_the_disturbance_set():
    s = PolynomialSystem(
        maps=(polynomial_variables(2)[1],), state_space=Box([-9], [9]),
        input_space=NONE, disturbance=Box([1.0], [1.5]),
        limits=(4 - polynomial_variables(2)[1] ** 2,),
    )  # fmt: skip
    V = PolynomialFunction.of(lambda x: -x, 1)
    with pytest.raises(CertificateNotProven) as e:
        check_certificate(s, V, Decrease(0.0, -1.000001), rule="sos", tol=0.0)
    found = e.value.counterexample
    assert found is None or 1.0 <= np.ravel(found["disturbance"])[0] <= 1.5


def test_bound_of_a_polynomial_that_is_zero_at_zero():
    x = polynomial_variables(1)[0]
    found = sos.lower_bound(x, [1 - x * x])
    assert -1.01 < found.bound <= -1 and found.verify(x, [1 - x * x])


def test_a_copy_moves_like_its_own_maps():
    s = PolynomialSystem.of(lambda x, u, w: [x[0] / 2], Box([-1], [1]))
    t = replace(s, maps=(polynomial_variables(1)[0] / 4,))
    assert np.ravel(t.step([1.0], np.zeros(0)))[0] == 0.25


def test_numbers_that_are_too_large():
    s = PolynomialSystem.of(lambda x, u, w: [as_polynomial(1e200, 1)], Box([-1], [1]))
    with pytest.raises(CertificateNotProven):
        check_certificate(s, SQUARE, Decrease(1.0), rule="sos")


def test_eight_states_that_touch_the_level():
    n = 8
    s = PolynomialSystem.of(lambda x, u, w: [a / 2 for a in x], Box([-2] * n, [2] * n))
    V = PolynomialFunction.of(lambda *x: sum(a * a for a in x), n)
    c = check_certificate(s, V, Decrease(0.5, level=8.0), rule="sos")
    c.safety(start=Box([-1] * n, [1] * n))


def test_unions_and_empty_sets_to_avoid():
    s = LinearSystem(np.eye(2) / 2, None, Box([-3, -3], [3, 3]), NONE)
    c = check_certificate(s, Quadratic(np.eye(2)), barrier_decrease(1.0))
    two = UnionSet([Box([1, 1], [2, 2]), Box([-2, -2], [-1, -1])])  # their box holds the origin
    c.safety(avoid=[two, Polytope([[1.0, 0], [-1, 0]], [-1, -1])])
    with pytest.raises(CertificateNotProven):
        c.safety(avoid=UnionSet([Box([1, 1], [2, 2]), Box([0.5, 0.5], [2, 2])]))
