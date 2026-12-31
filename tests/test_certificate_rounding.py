"""Claims that are false by a little: rounding must not make the shared check accept them."""

import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from ddma.core import (
    AffineFeedback,
    Box,
    BoxUnion,
    CertificateNotProven,
    ConstrainedZonotope,
    Decrease,
    LinearSystem,
    MaxAffine,
    Polytope,
    ProductSet,
    Quadratic,
    SystemPair,
    UnionSet,
    Zonotope,
    check_certificate,
)
from ddma.core.geometry._outward import outward

NONE = Box([], [])
RULES = ("matrix", "boxes", None)


def interval(a, b):
    return Box([a], [b])


def exact_sum(a, b):
    return sum(Fraction(float(p)) * Fraction(float(q)) for p, q in zip(a, b))


def names(guarantee):
    return [a.name for a in guarantee.assumptions]


def test_row_whose_terms_cancel_keeps_its_boxes():
    """The state (a, b, 31.2) of the set gives V+ = 35667075.2; its box was once left out."""
    h1, a, b, top = 30000000409.0, 1248648.6225169061, 3745945.918620444, 6000.0
    states = Polytope([[h1, -1e10, -1], [-1, 0, 0], [0, 1, 0], [0, 0, 1]], [0, -a, b, top])
    s = LinearSystem(np.diag([0, 0, -0.25]), None, states, NONE, c=[a + 8e-8, b - 8e-8, top - 20])
    x = math.nextafter(float(Fraction(h1) * Fraction(a) - 10**10 * Fraction(b)), math.inf)
    late = (Fraction(top - 20) - Fraction(x) / 4) ** 2
    assert late > 35667075
    for c in (35663508.522265404, 35667073.44643462):
        for rule in RULES:
            for tol in (0.0, 1e-9):
                with pytest.raises(CertificateNotProven):
                    check_certificate(
                        s, Quadratic(np.diag([0, 0, 1.0])), Decrease(0.0, c), tol=tol, rule=rule
                    )


def test_products_that_underflow():
    """V+ is 2e-30 in the first system and 1e-340 in the second: both products are 0 as floats."""
    s = LinearSystem(np.zeros((2, 2)), None, Box([-1, -1], [1, 1e301]), NONE, c=[1e-30, 1e300])
    V = Quadratic([[0, 1e-300], [1e-300, 0]])
    tiny = LinearSystem([[0.0]], None, interval(-1, 1), NONE, c=[1e-170])
    for rule in RULES:
        with pytest.raises((CertificateNotProven, ValueError)):
            check_certificate(s, V, Decrease(0.0, 1.5e-30), tol=0.0, rule=rule)
        with pytest.raises((CertificateNotProven, ValueError)):
            check_certificate(tiny, Quadratic([[1.0]]), Decrease(0.0, 0.0), tol=0.0, rule=rule)


def test_zonotope_is_not_made_smaller():
    """x+ = -1e16 + w with w = 1e16 +- 0.9: V+ = 0.81, but 1e16 + 0.9 is 1e16 as a float."""
    w = Zonotope([1e16], [[0.9]])
    s = LinearSystem([[0.0]], None, interval(-9, 9), NONE, E=[[1.0]], c=[-1e16], disturbance=w)
    for V in (Quadratic([[1.0]]), MaxAffine([[1.0], [-1.0]])):
        with pytest.raises(CertificateNotProven):
            check_certificate(s, V, Decrease(0.0, 0.0), tol=0.0)
    rng = np.random.default_rng(4)
    for _ in range(40):
        c, g = rng.uniform(-1e3, 1e3), rng.uniform(0.05, 0.2)
        s = LinearSystem([[0.0]], None, interval(-9, 9), NONE, E=[[1.0]], c=[-c],
                         disturbance=Zonotope([c], [[g]]))  # fmt: skip
        with pytest.raises(CertificateNotProven):
            check_certificate(s, Quadratic([[1.0]]), Decrease(0.0, g * g * (1 - 1e-14)), tol=0.0)
        assert check_certificate(s, Quadratic([[1.0]]), Decrease(0.0, g * g * (1 + 1e-10)))


def test_outward_sets():
    rng = np.random.default_rng(1)
    for p in (1, 2, 4):
        c, G = rng.normal(size=2) * 1e6, rng.normal(size=(2, p))
        free = Zonotope(c, G)
        A = np.ones((1, p))
        tied = ConstrainedZonotope(c, G, A, [0.25 * p])
        for Z, factors in ((free, rng.choice([-1.0, 1.0], (30, p))), (tied, np.full((1, p), 0.25))):
            P = outward(Z)
            assert not len(P.k_eq)
            for f in factors:
                x = [exact_sum([v, *g], [1.0, *f]) for v, g in zip(c, G)]
                for h, k in zip(P.H, P.k):
                    assert sum(Fraction(float(a)) * b for a, b in zip(h, x)) <= Fraction(float(k))
            assert np.all(P.k <= as_top(Z, P.H) + 1e-7 * (1 + np.abs(P.k)))
    many = Zonotope([0.0, 0.0], rng.normal(size=(2, 40)))
    assert len(outward(many).k) == 4  # the box around it


def as_top(Z, H):
    if isinstance(Z, Zonotope):
        return Z.support(H)
    P = Z.to_polytope()
    return P.support(H)


def test_level_minus_offset_is_rounded_upwards():
    """V = x - 1e16 <= 1 allows x = 1e16 + 1, where V+ = 1."""
    s = LinearSystem([[1.0]], None, interval(0, 4e16), NONE)
    with pytest.raises(CertificateNotProven):
        check_certificate(s, MaxAffine([[1.0]], [-1e16]), Decrease(0.0, 0.0, level=1.0), tol=0.0)


def test_level_that_is_passed_by_less_than_a_digit():
    """x+ = x + w, w in [0, 0.9]: 1e16 + 0.9 is 1e16 as a float, but the runs grow."""
    s = LinearSystem([[1.0]], None, interval(-1, 2e16), NONE, E=[[1.0]],
                     disturbance=interval(0, 0.9))  # fmt: skip
    c = check_certificate(s, MaxAffine([[1.0]]), Decrease(1.0, 0.9, level=1e16), tol=0.0)
    assert "rounding" in names(c.safety(safe=interval(-1, 1e16)))
    ok = check_certificate(
        LinearSystem([[0.5]], None, interval(-4, 4), NONE, E=[[1.0]], disturbance=interval(-1, 1)),
        MaxAffine([[1.0], [-1.0]]), Decrease(0.5, 1.0, level=2.0), tol=0.0,
    )  # fmt: skip
    assert names(ok.safety(safe=interval(-2, 2))) == []


def test_number_of_steps_is_exact():
    """x+ = 0.75 x, V = x^2: after n steps V is (9/16)^n, which no float reaches from above."""
    k = Fraction(9, 16)
    s = LinearSystem([[0.75]], None, interval(-2, 2), NONE)
    c = check_certificate(s, Quadratic([[1.0]]), Decrease(0.5625, level=4.0), tol=0.0)
    for n in range(12, 40):
        level = float(k**n)
        g = c.settles(interval(-1.5, 1.5), start=1.0, level=level)
        assert names(g) == []
        assert k**g.claim.steps <= Fraction(level) and g.claim.steps <= n + 1


def test_misses_of_the_sets_are_named():
    still = LinearSystem([[1.0]], None, interval(-1, 1), NONE)
    c = check_certificate(still, MaxAffine([[1.0], [-1.0]]), Decrease(1.0, 0.0, level=1.0))
    assert names(c.safety(safe=interval(-1, 1))) == []
    r = 1 - 5e-10
    assert "rounding" in names(c.safety(safe=interval(-r, r)))
    wide = check_certificate(still, MaxAffine([[1.0], [-1.0]]), Decrease(1.0, 0.0, level=4.0))
    r = 1 + 5e-10
    assert "rounding" in names(wide.safety(start=interval(-r, r)))
    with pytest.raises(CertificateNotProven):
        wide.safety(start=interval(-1.1, 1.1))


def test_zonotope_as_state_set_is_named():
    s = LinearSystem([[0.5]], None, Zonotope([0.1], [[0.7]]), NONE)
    c = check_certificate(s, MaxAffine([[1.0], [-1.0]]), Decrease(1.0, 0.0, level=0.5))
    assert "rounded_set" in names(c.safety())


def test_membership_near_the_level():
    """V(0.7, 0.3) is 0.58 exactly and less than 0.55 in floats."""
    P = np.array([[9, -21], [-21, 49]]) * 1e14 + np.eye(2)
    s = LinearSystem(np.zeros((2, 2)), None, Box([-1, -1], [1, 1]), NONE)
    c = check_certificate(s, Quadratic(P), Decrease(1.0, 0.0, level=0.55), rule="matrix")
    assert not c.contains([0.7, 0.3])
    assert c.contains([0.0, 0.0])


def test_feedback_with_usual_numbers_is_still_proven_by_boxes():
    s = LinearSystem([[2.0]], [[1.0]], interval(-3, 3), interval(-5, 5), E=[[1.0]],
                     disturbance=interval(-1, 1))  # fmt: skip
    c = check_certificate(s, Quadratic([[1.0]]), Decrease(0.0, 9.0, level=9.0),
                          AffineFeedback([[-1.5]]), rule="boxes")  # fmt: skip
    assert c.slacks["decrease"] > 0


def test_settling_needs_a_region_that_is_not_left():
    """x+ = 2 x + 2e-17, V = x + 1: 0.1 + 0.9 as stored is more than 1, so a run leaves V <= 1,
    where the inequality is known, although the float limit is 1."""
    s = LinearSystem([[2.0]], None, interval(-math.inf, 1e6), NONE, c=[2e-17])
    c = check_certificate(s, MaxAffine([[1.0]], [1.0]), Decrease(0.1, 0.9, level=1.0), tol=0.0)
    for start in (None, 1.0, interval(0, 0)):
        g = c.settles(interval(-math.inf, 0.5), start=start, level=1.5)
        assert "rounding" in names(g)


def test_start_value_that_is_no_number():
    """V at the start is 3e320, computed as inf - inf."""
    s = LinearSystem(np.eye(2), None, Box([-1e11] * 2, [1e11] * 2), NONE)
    c = check_certificate(s, Quadratic(1e300 * np.diag([1.0, -1.0])), Decrease(1.0), tol=0.0)
    start = Box([2e10, 1e10], [2e10, 1e10])
    assert c.largest_value(start) == math.inf
    with pytest.raises(CertificateNotProven):
        c.safety(start=start, level=1e300)


def test_sets_inside_unions_and_products():
    Z = Zonotope([1e16], [[0.9]])
    for W in (UnionSet([Z]), ProductSet([Z])):
        s = LinearSystem([[0.0]], None, interval(-9, 9), NONE, E=[[1.0]], c=[-1e16], disturbance=W)
        for V in (Quadratic([[1.0]]), MaxAffine([[1.0], [-1.0]])):
            with pytest.raises(CertificateNotProven):
                check_certificate(s, V, Decrease(0.0, 0.0))


def test_given_corners_lie_in_the_outer_polytope():
    corners = [[78758822.24618055, 84407866.63108535], [78758822.03554185, 84407867.28834456],
               [78758820.74784517, 84407868.31631199]]  # fmt: skip
    W = Polytope.from_vertices(corners)
    P = outward(W)
    assert all(exact_sum(h, x) <= Fraction(float(k)) for h, k in zip(P.H, P.k) for x in corners)
    h, b = W.H[0], -float(W.k[0])
    s = LinearSystem([[0.0]], None, interval(-9, 9), NONE, E=[h], c=[b], disturbance=W)
    top = max(exact_sum(h, x) for x in corners) + Fraction(b)
    if top > Fraction(1e-12):
        with pytest.raises(CertificateNotProven):
            check_certificate(s, MaxAffine([[1.0]]), Decrease(0.0, 1e-12), tol=0.0)


def test_boxes_count_the_rounding_of_affine_functions():
    """V+ reaches 1e16 + 0.9, which is 1e16 as a float."""
    s = LinearSystem([[0.0]], None, interval(-1e17, 1e17), NONE, E=[[1.0]], c=[1e16],
                     disturbance=interval(0, 0.9))  # fmt: skip
    with pytest.raises(CertificateNotProven):
        check_certificate(s, MaxAffine([[1.0]]), Decrease(0.0, 1e16), tol=0.0, rule="boxes")


def test_extreme_values():
    s = LinearSystem(np.zeros((2, 2)), None, Box([-1, -1], [1, 1]), NONE)
    V = Quadratic([[0, 1e-150], [1e-150, 0]])
    wide = LinearSystem(np.eye(2), None, whole(2), NONE)
    c = check_certificate(wide, V, Decrease(1.0), tol=0.0)
    assert not c.contains([1e-200, 1e300], 1.5e-50)  # V is 2e-50
    c = check_certificate(s, Quadratic(1e300 * np.eye(2)), Decrease(1.0), rule="matrix")
    assert c.largest_value(Box([-1e10] * 2, [1e10] * 2)) == math.inf


def whole(n):
    return Box(np.full(n, -math.inf), np.full(n, math.inf))


def test_state_set_from_corners():
    """The stored rows reach 2e-8 past the box around the corners: the rows count."""
    corners = [[-0.056748214617625574, -0.05642399905403759],
               [-0.07444206931826267, -0.07401677761516869],
               [-0.38046696666540597, -0.37829351238675424]]  # fmt: skip
    S = Polytope.from_vertices(corners)
    A = [[0.21273879771657586, 0.0], [0.2115235304785399, 0.0]]
    s = LinearSystem(A, None, S, NONE, c=[-0.0896123507067844, -0.08910039912345656])
    with pytest.raises(CertificateNotProven):  # V+ reaches c + 4.9e-9
        check_certificate(s, Quadratic(np.eye(2)), Decrease(0.0, 0.05784487377806297), tol=0.0)


def test_first_state_must_exist():
    def first(initial, V, level):
        s = LinearSystem([[1.0]], [[0.0]], interval(0, 4e16), interval(-1, 1), initial=initial)
        zero = AffineFeedback([[0.0]])
        c = check_certificate(s, V, Decrease(1.0, 0.0, level=level), zero, tol=0.0)
        return names(c.as_abstraction().guarantees[0])

    V = MaxAffine([[1.0]])
    assert "first_states" in first(interval(1 + 1e-9, 2), V, 1.0)
    assert "first_states" in first(interval(1e16 + 2, 1e16 + 4), MaxAffine([[1.0]], [-1e16]), 1.5)
    for initial in (interval(1, 2), interval(0.3, 0.3), interval(0.1, 0.7)):
        assert not first(initial, V, 1.0)


def test_relation_is_the_proven_level_set():
    s = LinearSystem([[2.0]], None, interval(1, 4), NONE, c=[-1.0])
    c = check_certificate(s, MaxAffine([[1.0]]), Decrease(2.0, -1.0, level=1.0))
    cells = c.as_abstraction().relation.witness
    assert cells.abstract_state([1.0]) == 0 and cells.abstract_state([1 + 9e-10]) == 1
    a = LinearSystem([[1.0]], None, interval(-4, 4), NONE)
    c = check_certificate(
        SystemPair(a, a), MaxAffine.gap([[1.0]], [[1.0]]), Decrease(1.0, level=1.0)
    )
    pairs = c.as_abstraction().relation.witness
    assert pairs.contains([1.0], [0.0]) and not pairs.contains([1 + 9e-10], [0.0])
    s = LinearSystem(np.eye(2), None, Box([0, 0], [4e16, 4e16]), NONE)
    c = check_certificate(s, MaxAffine([[1.0, 1.0]]), Decrease(1.0, 0.0, level=1e16), tol=0.0)
    assert c.contains([1e16, 0.0]) and not c.contains([1e16, 0.9])


class HalfLine:
    """A disturbance set of another kind, w <= 3."""

    dim = 1

    def box_hull(self):
        return interval(-math.inf, 3)


def test_other_sets_keep_their_infinite_sides():
    box = outward(HalfLine())
    assert box.lo[0] == -math.inf and 3 < box.hi[0] < 3 + 1e-12
    s = LinearSystem([[0.5]], None, interval(-math.inf, 9), NONE, E=[[1.0]], disturbance=HalfLine())
    check_certificate(s, MaxAffine([[1.0]]), Decrease(0.5, 3.0))


def test_an_infinite_allowance_proves_nothing():
    s = LinearSystem([[1e5]], None, whole(1), NONE)
    with pytest.raises(CertificateNotProven):
        check_certificate(s, MaxAffine([[1.0]]), Decrease(10.0, 0.0, level=1e308), rule="linear")


#: Three corners and the rows that from_vertices found for them with one version of SciPy (other
#: versions round otherwise): they also allow ``PAST``, 4e-7 further than the corners.
THIN = [[0.8277017908357535, -0.7118640288862412],
        [-0.29160679300777886, 0.2507961072035259],
        [-1.2324553065807682, 1.059971855130446]]  # fmt: skip
THIN_ROWS = (
    [
        [0.6520605887293648, 0.7581668606750853],
        [-0.652060588280209, -0.7581668610613814],
        [-0.6520605892637166, -0.7581668602155166],
    ],
    [1.0165112258650845e-09, -3.697535287028231e-10, 1.2918357844650436e-10],
)
PAST = [0.8277021756995367, -0.7118643598879218]


def thin() -> Polytope:
    P = Polytope(*THIN_ROWS)
    P._points = np.array(THIN)
    assert P.box_hull().hi[0] < PAST[0] - 3e-7 and P.contains(PAST, tol=1e-15)
    return P


@pytest.mark.parametrize("quadratic", [False, True])
def test_first_states_from_corners(quadratic):
    P = thin()
    s = LinearSystem(np.eye(2), None, Box([-9, -9], [9, 9]), NONE)
    V = Quadratic([[0, 0], [0, 1.0]]) if quadratic else MaxAffine([[0, 1.0]])
    top = THIN[2][1] + 1e-7  # y of the last corner; the rows allow 2.7e-7
    c = check_certificate(s, V, Decrease(1.0, level=top**2 if quadratic else top), tol=0.0)
    with pytest.raises(CertificateNotProven):
        c.safety(start=P)
    check_certificate(s, V, Decrease(1.0, level=1.13), tol=0.0).safety(start=P)


@pytest.mark.parametrize("rule", ["linear", "boxes", "matrix", "pieces"])
def test_disturbances_from_corners(rule):
    """x+ = w_1 reaches PAST[0]; the box around the corners ends before."""
    W, top = thin(), THIN[0][0] + 1e-7
    s = LinearSystem([[0.0]], None, interval(-9, 9), NONE, E=[[1.0, 0]], disturbance=W)
    V = Quadratic([[1.0]]) if rule == "matrix" else MaxAffine([[1.0]])
    level = 0.0 if rule == "pieces" else math.inf
    if rule == "pieces":  # the set x <= top would never be left
        V, top = BoxUnion([-9.0], [top]), 0.0
    if rule == "matrix":  # shifted, so that the square is largest at the same end
        s, top = replace(s, c=[1.0]), (1 + top) ** 2
    with pytest.raises(CertificateNotProven):
        check_certificate(s, V, Decrease(0.0, top, level=level), tol=0.0, rule=rule)


def test_free_inputs_from_corners():
    U = thin()
    s = LinearSystem([[0.0]], [[1.0, 0]], interval(-9, 9), U)
    for V in (MaxAffine([[1.0]], [0.0]), Quadratic([[1.0]])):
        p = check_certificate(s, V, Decrease(0.0, 0.0, gain=2.0)).problem
        assert p.nu >= -min(x[0] for x in THIN)
        assert p._free_hull.hi[0] >= PAST[0]


@pytest.mark.parametrize("scale", [1.0, 1e-9, 1e6])
def test_a_far_side_does_not_hide_a_miss_at_the_near_one(scale):
    """x+ = u with u = 1.9 on [-1e9, 1]: once 0.9 too far, and accepted as a rounding error of the
    side -1e9 (F-1181). The same for inputs up to 1 of which 1.9 is used."""
    long, wide = interval(-1e9 * scale, scale), interval(-1e10 * scale, 1e10 * scale)
    V = MaxAffine([[1.0]], [0.0])
    state = LinearSystem([[0.0]], None, long, NONE, c=[1.9 * scale])
    steered = LinearSystem([[0.0]], [[1.0]], wide, long)
    u = AffineFeedback([[0.0]], [1.9 * scale])
    for rule in ("linear", "boxes", None):
        with pytest.raises(CertificateNotProven, match="stays"):
            check_certificate(state, V, Decrease(0.0, 2 * scale), rule=rule)
        with pytest.raises(CertificateNotProven, match="input"):
            check_certificate(steered, V, Decrease(0.0, 2 * scale), controller=u, rule=rule)
    # a miss in the last digits is still one of rounding
    near = LinearSystem([[0.0]], None, long, NONE, c=[scale * (1 + 1e-10)])
    assert check_certificate(near, V, Decrease(0.0, 2 * scale)).slacks["stays"] < 0


@pytest.mark.parametrize("lo", [0.0, 1e-6, 1e-3])
def test_a_short_side_keeps_room_for_rounding(lo):
    """x+ = 0.5 (x + lo) on [lo, 1] up to the rounding of the stored numbers, as an affine feedback
    gives it, and a set that is reached with equality and has a side far away."""
    s = LinearSystem(
        [[1.0]], [[26.6]], interval(lo, 1), interval(-1e4, 1e4), c=[-26.6 * 71.8 + lo / 2]
    )
    u = AffineFeedback([[-0.5 / 26.6]], [71.8])
    for rule in ("linear", None) if lo == 1e-6 else ("linear", "boxes", None):
        done = check_certificate(s, MaxAffine([[1.0]], [0.0]), Decrease(0.0, 1.0), u, rule=rule)
        assert done.slacks["stays"] >= -1e-9
    box = Box([-1e9, 1e9], [1, 1e9 + 1])
    shift = LinearSystem([[0.0, 1.0], [0.0, 1.0]], None, box, NONE, c=[-1e9, 0])
    check_certificate(shift, MaxAffine([[0.0, 0.0]], [0.0]), Decrease(0.0, 0.0), rule="boxes")
