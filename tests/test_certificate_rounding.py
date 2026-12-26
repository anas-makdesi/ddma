"""Claims that are false by a little: rounding must not make the shared check accept them."""

import math
from fractions import Fraction

import numpy as np
import pytest

from ddma.core import (
    AffineFeedback,
    Box,
    CertificateNotProven,
    ConstrainedZonotope,
    Decrease,
    LinearSystem,
    MaxAffine,
    Polytope,
    Quadratic,
    Zonotope,
    check_certificate,
)
from ddma.core._outward import outward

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
