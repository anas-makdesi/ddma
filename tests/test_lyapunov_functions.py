"""Settling at a point: rule "slopes", Certificate.settles_at, functions on a mesh (R-0328)."""

import itertools
from fractions import Fraction

import numpy as np
import pytest

from ddma.core import (
    AffineFeedback,
    Box,
    CertificateNotProven,
    Decrease,
    LinearSystem,
    MaxAffine,
    PolynomialSystem,
    Polytope,
    Quadratic,
    SettlesAt,
    SystemWithSlopes,
    certificate_rules,
    check_certificate,
)
from ddma.methods.lyapunov_functions import (
    MeshFunction,
    find_lyapunov,
    linear_program_function,
    run_values,
    settling_region,
)

NONE = np.zeros((1, 0))


def cubic(half=1.0):
    return PolynomialSystem.of(
        lambda x, u, w: [0.5 * x[0] + 0.125 * x[0] ** 3], Box([-half], [half])
    )


def giesl(half=0.6):
    """The example of Giesl and Hafstein 2014, Sec. 5."""
    return PolynomialSystem.of(
        lambda x, u, w: [x[0] * 0.5 + x[0] * x[0] - x[1] * x[1], x[1] * -0.5 + x[0] * x[0]],
        Box([-half] * 2, [half] * 2),
    )


def sine(gain=0.5, half=1.0, **fields):
    """x+ = gain sin(x), with the slopes gain cos(x)."""

    def slopes(lo, hi):
        far = np.maximum(np.abs(lo), np.abs(hi))
        near = np.where(lo * hi <= 0, 0.0, np.minimum(np.abs(lo), np.abs(hi)))
        return (gain * np.cos(far) - 1e-15)[:, :, None], (gain * np.cos(near) + 1e-15)[:, :, None]

    return SystemWithSlopes(
        lambda x, u, w: gain * np.sin(x), Box([-half], [half]), slopes=slopes, **fields
    )


# --------------------------------------------------------------------------- the rule


def test_hand_example():
    c = check_certificate(cubic(), Quadratic([[1.0]]), Decrease(0.765625, level=1.0), rule="slopes")
    assert c.slacks["decrease"] == 0.0
    # the true factor is 0.625^2 = 0.390625, at x = 1
    V = Quadratic([[1.0]])
    check_certificate(cubic(), V, Decrease(0.4, level=1.0), rule="slopes")
    with pytest.raises(CertificateNotProven) as e:
        check_certificate(cubic(), V, Decrease(0.39, level=1.0), rule="slopes")
    assert e.value.counterexample is not None


@pytest.mark.parametrize("kappa, ok", [(0.25 + 1e-9, True), (0.25 - 1e-9, False)])
def test_the_factor_at_zero_is_sharp(kappa, ok):
    # x+ = 0.5 x - 0.125 x^3 has the slope 0.5 only at 0, so 0.25 is the limit there
    s = PolynomialSystem.of(lambda x, u, w: [0.5 * x[0] - 0.125 * x[0] ** 3], Box([-1], [1]))
    if ok:
        c = check_certificate(s, Quadratic([[1.0]]), Decrease(kappa, level=1.0), rule="slopes")
        assert c.slacks["decrease"] == 0.0 and not c.settles_at().assumptions
    else:
        with pytest.raises(CertificateNotProven):
            check_certificate(s, Quadratic([[1.0]]), Decrease(kappa, level=1.0), rule="slopes")


def test_boxes_alone_cannot_prove_it_at_zero():
    V = Quadratic([[1.0]])
    with pytest.raises(CertificateNotProven):
        check_certificate(sine(), V, Decrease(0.3), rule="boxes", tol=0.0, max_boxes=2000)
    c = check_certificate(sine(), V, Decrease(0.3))
    assert c.rule == "slopes"
    g = c.settles_at(Box([-1], [1]))
    assert [a.name for d in g.depends_on for a in d.assumptions] == ["jacobian_bounds"]


def test_what_the_rule_does_not_take():
    V, assume = Quadratic([[1.0]]), Decrease(0.8, level=1.0)
    moved = PolynomialSystem.of(lambda x, u, w: [0.5 * x[0] + 0.1], Box([-1], [1]))
    pushed = PolynomialSystem.of(
        lambda x, u, w: [0.5 * x[0] + w[0]], Box([-1], [1]), disturbance=Box([-0.1], [0.1])
    )
    for s, d in ((moved, assume), (pushed, assume), (cubic(), Decrease(0.8, 0.1, level=1.0))):
        with pytest.raises(TypeError, match="does not take"):
            check_certificate(s, V, d, rule="slopes")
    with pytest.raises(TypeError, match="does not take"):  # V has negative values
        check_certificate(giesl(), Quadratic(np.diag([1.0, -1.0])), assume, rule="slopes")
    assert certificate_rules().index("slopes") < certificate_rules().index("boxes")


def test_controller_and_input_limits():
    s = PolynomialSystem.of(
        lambda x, u, w: [1.5 * x[0] + 0.1 * x[0] ** 2 + u[0]], Box([-1], [1]), Box([-0.8], [0.8])
    )
    V, F = Quadratic([[1.0]]), AffineFeedback([[-1.0]])
    c = check_certificate(s, V, Decrease(0.5, level=0.6399), F, rule="slopes")
    assert c.settles_at().claim.kappa == 0.5
    with pytest.raises(CertificateNotProven, match="input"):
        check_certificate(s, V, Decrease(0.5, level=0.7), F, rule="slopes")
    with pytest.raises(TypeError):  # with an offset 0 is no equilibrium
        check_certificate(s, V, Decrease(0.5), AffineFeedback([[-1.0]], [0.1]), rule="slopes")


def test_many_varying_slopes_are_refused():
    n = 4
    s = PolynomialSystem.of(
        lambda x, u, w: [0.1 * x[i] + 0.01 * sum(a * a for a in x) for i in range(n)],
        Box([-1] * n, [1] * n),
    )
    with pytest.raises(CertificateNotProven, match="entries of the slopes vary"):
        check_certificate(s, Quadratic(np.eye(n)), Decrease(0.02), rule="slopes", max_boxes=50)


def test_slopes_are_checked():
    with pytest.raises(ValueError, match="slopes"):
        SystemWithSlopes(lambda x, u, w: x, Box([-1], [1]))
    bad = SystemWithSlopes(lambda x, u, w: x, Box([-1], [1]), slopes=lambda a, b: (1.0, 0.0))
    with pytest.raises(ValueError, match="lower limits"):
        bad.slope_box([[0.0]], [[1.0]])


def test_boxes_of_a_system_with_slopes_contain_the_steps():
    s, rng = sine(), np.random.default_rng(0)
    ends = np.sort(rng.uniform(-1, 1, (200, 2)), axis=1)
    lo, hi = s.successor_box(ends[:, :1], ends[:, 1:], NONE, NONE)
    x = ends[:, :1] + rng.uniform(0, 1, (200, 1)) * (ends[:, 1:] - ends[:, :1])
    y = s.step(x, np.zeros((200, 0)))
    assert np.all((lo <= y) & (y <= hi))


# --------------------------------------------------------------------------- the claim


def test_settles_at():
    c = check_certificate(giesl(), Quadratic(np.eye(2)), Decrease(0.8, level=0.05), rule="slopes")
    g = c.settles_at(Box([-0.1] * 2, [0.1] * 2))
    assert isinstance(g.claim, SettlesAt) and g.claim.point == (0.0, 0.0)
    assert g.claim.to_dict()["kind"] == "settles_at"
    assert g.claim.steps == 0 and 0.02 <= g.claim.level <= 0.0201
    assert "R-0328" in g.results and g.status == "published"
    with pytest.raises(CertificateNotProven, match="only known up to"):
        c.settles_at(Box([-0.2] * 2, [0.2] * 2))


def test_settles_at_needs_the_right_inequality():
    V, X = Quadratic([[1.0]]), Box([-1], [1])
    half = LinearSystem([[0.5]], None, X, Box(np.zeros(0), np.zeros(0)))
    still = LinearSystem([[1.0]], None, X, Box(np.zeros(0), np.zeros(0)))
    assert check_certificate(half, V, Decrease(0.25)).settles_at(1.0).claim.level == 1.0
    with pytest.raises(CertificateNotProven, match="kappa < 1"):
        check_certificate(still, V, Decrease(1.0)).settles_at(1.0)
    with pytest.raises(CertificateNotProven, match="kappa < 1"):
        check_certificate(half, V, Decrease(0.5, 0.1)).settles_at(1.0)
    with pytest.raises(CertificateNotProven, match="not only"):
        flat = LinearSystem(np.diag([0.5, 1.0]), None, Box([-1] * 2, [1] * 2), half.input_space)
        check_certificate(flat, Quadratic(np.diag([1.0, 0.0])), Decrease(0.5)).settles_at(1.0)
    with pytest.raises(TypeError):
        check_certificate(half, MaxAffine.distance([0.0]), Decrease(0.5)).settles_at(1.0)
    apart = LinearSystem([[0.5]], None, Box([-1], [1]), half.input_space)
    outer = check_certificate(apart, V, Decrease(0.25))
    with pytest.raises(ValueError, match="different systems"):
        check_certificate(half, V, Decrease(0.25)).settles_at(1.0, after=outer)
    for bad in ({"kappa": 1.0}, {"kappa": 0.5, "level": -1.0}):
        with pytest.raises(ValueError):
            SettlesAt((0.0,), **{"level": 1.0, **bad})


def test_two_functions_one_after_the_other():
    s = cubic(1.9)  # settles at 0 from |x| < 2
    near = check_certificate(s, Quadratic([[1.0]]), Decrease(0.8, level=1.0), rule="slopes")
    outer = check_certificate(s, MaxAffine.distance([0.0]), Decrease(0.96, 0.01), rule="boxes")
    g = near.settles_at(Box([-1.9], [1.9]), after=outer, through=Box([-0.9], [0.9]))
    x = np.array([[1.9]])
    for _ in range(g.claim.steps):
        x = s.step(x, NONE)
    assert abs(x[0, 0]) <= 0.9 and g.claim.level <= 0.8101
    assert g.depends_on[-1].claim.kind == "settles_in"
    with pytest.raises(CertificateNotProven):  # not inside the first level set
        near.settles_at(1.9, after=outer, through=Box([-1.1], [1.1]))


# --------------------------------------------------------------------------- functions on a mesh


@pytest.mark.parametrize("n", [1, 2, 3])
def test_mesh_function(n):
    rng = np.random.default_rng(n)
    below, above = rng.integers(1, 5, n), rng.integers(1, 5, n)
    V = MeshFunction(rng.uniform(0.1, 1, n), below, above, rng.normal(size=below + above + 1))
    P = V.points()
    assert np.allclose(V(P), V.values.reshape(-1))
    x = rng.uniform(V.box.lo, V.box.hi, (500, n))
    index, weight = V.weights(x)
    assert np.all(weight >= 0) and np.allclose(weight.sum(axis=1), 1)
    assert np.allclose(np.einsum("ki,kij->kj", weight, P[index]), x)
    assert np.isinf(V(V.box.hi + 0.1))
    # boxes: bounds hold and get sharp
    for size in (1.0, 0.1, 1e-3):
        lo = rng.uniform(V.box.lo, V.box.hi, (300, n))
        hi = np.minimum(lo + size * rng.uniform(0, 1, (300, n)), V.box.hi)
        low, high = V.bounds(lo, hi)
        for t in (*itertools.product((0.0, 1.0), repeat=n), *rng.uniform(0, 1, (40, n))):
            v = V(lo + np.asarray(t) * (hi - lo))
            assert np.all((low <= v + 1e-12) & (v <= high + 1e-12))
        if size == 1e-3:
            assert np.max(high - low) < 0.5
    assert V.bounds(V.box.lo - 1, V.box.hi)[1][0] == np.inf


def test_mesh_covers_the_box():
    for h in (0.011, 0.033, 0.1):
        box = Box([-0.396, -0.3], [0.396, 0.7])
        V = MeshFunction.over(box, h)
        assert np.all(V.box.lo <= box.lo) and np.all(V.box.hi >= box.hi)
        assert np.all(np.isfinite(V(np.array([box.lo, box.hi]))))
    with pytest.raises(ValueError, match="contain 0"):
        MeshFunction.over(Box([1], [2]), 0.1)


def test_run_values():
    # x+ = 0.5 x: sum of (0.5 / 0.8)^k |x| = |x| / (1 - 0.625)
    v = run_values(lambda x: 0.5 * x, [[0.3], [-1.0]], 0.8, Quadratic([[1.0]]))
    assert np.allclose(v, np.array([0.3, 1.0]) / 0.375, rtol=1e-5)
    assert run_values(lambda x: 2 * x, [[1.0]], 0.8, Quadratic([[1.0]]), cap=50.0)[0] == 50.0


# --------------------------------------------------------------------------- the searches


def runs_settle(system, X, steps=400):
    x = np.array(X)
    for _ in range(steps):
        x = np.clip(system.step(x, np.zeros((len(x), 0))), -1e3, 1e3)
    return np.max(np.abs(x), axis=1) < 1e-6


def test_find_lyapunov():
    s = giesl()
    c = find_lyapunov(s)
    radius = np.sqrt(c.decrease.level * np.min(np.diag(np.linalg.inv(c.V.M))))
    assert radius > np.sqrt(5) / 10  # the ball of the paper for a quadratic function
    X = np.random.default_rng(1).uniform(-0.6, 0.6, (4000, 2))
    assert np.all(runs_settle(s, X[c.contains(X)]))
    with pytest.raises(CertificateNotProven, match="linear part"):
        find_lyapunov(PolynomialSystem.of(lambda x, u, w: [x[0] - x[0] ** 3], Box([-0.5], [0.5])))
    with pytest.raises(ValueError, match="equilibrium"):
        find_lyapunov(PolynomialSystem.of(lambda x, u, w: [0.5 * x[0] + 1], Box([-3], [3])))


def test_find_lyapunov_with_a_feedback():
    s = PolynomialSystem.of(
        lambda x, u, w: [x[0] + 0.1 * x[1], x[1] + 0.1 * (x[0] - x[0] ** 3 / 6 + u[0])],
        Box([-1, -2], [1, 2]),
        Box([-5], [5]),
    )
    c = find_lyapunov(s, design=True)
    assert c.slacks["input"] >= 0 and c.settles_at().claim.kappa < 1
    F = c.problem.controller
    x = np.random.default_rng(0).uniform([-1, -2], [1, 2], (2000, 2))
    x = x[c.contains(x)]
    for _ in range(3000):
        u = F.answer(x)
        assert np.all(np.abs(u) <= 5)
        x = s.step(x, u)
    assert len(x) and np.max(np.abs(x)) < 1e-6


def test_settling_region():
    s = giesl()
    near = find_lyapunov(s, kappa=0.625)
    r = settling_region(s, near)
    X = np.random.default_rng(2).uniform(-0.6, 0.6, (5000, 2))
    inside = r.contains(X)
    assert np.mean(inside) > 1.3 * np.mean(near.contains(X))
    assert np.all(runs_settle(s, X[inside]))
    assert r.guarantee.claim.kind == "settles_at" and r.guarantee.claim.steps > 0
    # from every start the run is in the level set of the first function after the claimed steps
    x = X[r.outer.contains(X, r.level)]
    for _ in range(r.guarantee.claim.steps):
        x = s.step(x, np.zeros((len(x), 0)))
    assert np.all(near.contains(x))
    small = MeshFunction.over(Box([-0.3] * 2, [0.3] * 2), 0.1)
    with pytest.raises(ValueError, match="cover"):
        settling_region(s, near, mesh=small)


def test_linear_program():
    s = giesl(0.396)
    near = find_lyapunov(s, kappa=0.625)
    mesh = MeshFunction.over(s.state_space, 0.018)
    V = linear_program_function(s, mesh, near, 0.09, region=Box([-0.324] * 2, [0.324] * 2))
    # the inequality of the program holds inside the simplices too, not only at the corners
    X = np.random.default_rng(3).uniform(-0.324, 0.324, (20000, 2))
    X = X[np.max(np.abs(X), axis=1) > 0.108]
    after = V(s.step(X, np.zeros((len(X), 0))))
    assert np.all(after <= V(X) - 0.05 * np.sqrt(near.V(X)) + 1e-7)
    assert settling_region(s, near, mesh=V, kappa=0.9).outer is not None
    with pytest.raises(CertificateNotProven, match="no solution"):
        linear_program_function(
            giesl(), MeshFunction.over(Box([-0.6] * 2, [0.6] * 2), 0.1), near, 0.2
        )


# ------------------------------------------------------------------------- found by the reviews


def test_a_miss_within_rounding_does_not_settle_at_zero():
    # the runs settle at 2e-6; the inequality is missed by less than the allowance for rounding
    shifted = PolynomialSystem.of(lambda x, u, w: [x[0] / 2 + Fraction(1, 10**6)], Box([-1], [1]))
    c = check_certificate(shifted, Quadratic([[1.0]]), Decrease(0.5, level=1.0))
    with pytest.raises(CertificateNotProven, match="rounding"):
        c.settles_at()


def test_another_controller_first_is_not_called_stable():
    s = PolynomialSystem.of(lambda x, u, w: [x[0] / 2 + u[0]], Box([-9], [9]), Box([-1], [1]))
    near = check_certificate(
        s, Quadratic([[1.0]]), Decrease(0.3), AffineFeedback([[0.0]]), rule="slopes"
    )
    claims = []
    for push in (0.2, 0.0):
        outer = check_certificate(
            s, MaxAffine.distance([2 * push]), Decrease(0.6, 0.05, level=8.0),
            AffineFeedback([[0.0]], [push]), rule="boxes",
        )  # fmt: skip
        g = near.settles_at(8.0, after=outer, through=Box([-1], [1]))
        claims.append(g.claim.stable)
    assert claims == [False, True]


def test_only_slopes_that_vary_are_counted():
    s = PolynomialSystem.of(
        lambda x, u, w: [x[0] / 2 + x[0] * x[0] / 10, x[1] / 2, x[2] / 2, x[3] / 2],
        Box([-1] * 4, [1] * 4),
    )
    a, b = s.slope_box(-np.ones((1, 4)), np.ones((1, 4)))
    assert np.sum(a < b) == 1 and a[0, 1, 1] == b[0, 1, 1] == 0.5
    assert check_certificate(s, Quadratic(np.eye(4)), Decrease(0.8, level=0.5), rule="slopes")
    third = PolynomialSystem.of(lambda x, u, w: [x[0] * Fraction(1, 3)], Box([-1], [1]))
    a, b = third.slope_box([[0.0]], [[1.0]])
    assert Fraction(float(a[0, 0, 0])) < Fraction(1, 3) < Fraction(float(b[0, 0, 0]))


def test_boxes_are_tried_after_the_slopes():
    s = PolynomialSystem.of(  # all 16 slopes vary
        lambda x, u, w: [
            0.1 * x[i] + 0.01 * (x[0] + x[1] + x[2] + x[3]) * (x[0] + x[1] + x[2] + x[3])
            for i in range(4)
        ],
        Box([-1] * 4, [1] * 4),
    )
    V = Quadratic(np.eye(4))
    with pytest.raises(CertificateNotProven, match="more than 10"):
        check_certificate(s, V, Decrease(0.9, level=1.0), rule="slopes", max_boxes=2000)
    c = check_certificate(s, V, Decrease(0.9, level=1.0), max_boxes=20_000)
    assert c.rule == "boxes"


def test_state_sets_that_are_not_boxes_and_levels_without_states():
    H = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1.0]])
    s = PolynomialSystem.of(
        lambda x, u, w: [x[0] / 2 + x[1] * x[1] / 10, x[1] / 2], Polytope(H, np.ones(4))
    )
    c = check_certificate(s, Quadratic(np.eye(2)), Decrease(0.6), rule="slopes")
    assert c.settles_at(after=c).claim.steps >= 0
    assert settling_region(s, c).guarantee.claim.kind == "settles_at"
    away = PolynomialSystem.of(lambda x, u, w: [x[0] / 2 + x[0] ** 2 / 8], Box([0.5], [1]))
    for level in (0.0, 0.01):
        with pytest.raises(CertificateNotProven, match="level"):
            check_certificate(away, Quadratic([[1.0]]), Decrease(0.9, level=level), rule="slopes")


def test_units_do_not_matter():
    big = PolynomialSystem.of(  # the system of Giesl and Hafstein, second state times 1000
        lambda x, u, w: [
            x[0] / 2 + x[0] * x[0] - x[1] * x[1] * Fraction(1, 10**6),
            -x[1] / 2 + 1000 * x[0] * x[0],
        ],
        Box([-0.6, -600], [0.6, 600]),
    )
    usual, scaled = find_lyapunov(giesl()), find_lyapunov(big)
    assert scaled.decrease.level == pytest.approx(usual.decrease.level, rel=1e-3)
    assert settling_region(big, scaled).outer is not None


def test_a_slow_part_that_no_input_reaches_and_an_input_that_rests():
    s = PolynomialSystem.of(
        lambda x, u, w: [
            x[0] * Fraction(97, 100), x[1] * Fraction(6, 5) + x[1] ** 2 / 10 + u[0]
        ],
        Box([-1] * 2, [1] * 2), Box([-1], [1]),
    )  # fmt: skip
    assert find_lyapunov(s, design=True).settles_at()
    heater = PolynomialSystem.of(
        lambda x, u, w: [x[0] / 2 + x[0] ** 2 / 10 + u[0]], Box([-1], [1]), Box([0], [1])
    )
    assert find_lyapunov(heater).decrease.level > 0.9


def test_a_fine_mesh_still_gives_a_region():
    s = PolynomialSystem.of(lambda x, u, w: [x[0] * x[0] * 0.7], Box([-1.375], [1.375]))
    assert settling_region(s, step=0.001).contains([1.36])


def test_successors_of_a_system_with_slopes():
    s = sine()
    box = s.successors(Box([-1], [1]), s.input_space)
    assert box.contains([0.5 * np.sin(1.0)])


def test_level_zero_says_nothing_about_runs_near_zero():
    none = Box(np.zeros(0), np.zeros(0))
    doubling = LinearSystem([[2.0]], None, Box([-1], [1]), none)
    c = check_certificate(doubling, Quadratic([[1.0]]), Decrease(0.5, level=0.0))
    with pytest.raises(CertificateNotProven, match="level 0"):
        c.settles_at()


def test_a_state_that_refutes_is_kept_when_the_slopes_give_up():
    s = PolynomialSystem.of(
        lambda x, u, w: [2 * x[i] + (x[0] + x[1] + x[2] + x[3]) ** 2 for i in range(4)],
        Box([-1] * 4, [1] * 4),
    )
    with pytest.raises(CertificateNotProven, match="more than 10") as e:
        check_certificate(s, Quadratic(np.eye(4)), Decrease(0.9, level=1.0), max_boxes=3000)
    assert e.value.counterexample is not None


def test_a_level_set_without_bounds():
    none = Box(np.zeros(0), np.zeros(0))
    strip = LinearSystem(np.eye(2) / 2, None, Polytope([[1, 1], [-1, -1.0]], [1, 1]), none)
    c = check_certificate(strip, Quadratic(np.eye(2)), Decrease(0.3))
    with pytest.raises(CertificateNotProven, match="through"):
        c.settles_at(1.0, after=c)
