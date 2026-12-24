"""Tests of ddma.methods.lifted_systems (Aspeel and Ozay 2024; R-0156)."""

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from ddma.core import Box, compose
from ddma.methods.lifted_systems import (
    AffineLiftedSystem,
    PolynomialSystem,
    Refinement,
    check_lifted_system,
    compare_lifted_systems,
    find_counterexample,
    find_refinement,
    fit_lifted_system,
    lifted_abstraction,
    refinement_abstraction,
)

LIFTINGS = {1: None, 2: lambda x: [x[0] ** 2], 3: lambda x: [x[0] ** 2, x[0] ** 3]}


@pytest.fixture(scope="module")
def duffing():
    def step(x, u):
        return [x[0] + 0.1 * x[1], x[1] + 0.1 * (2 * x[0] - 2 * x[0] ** 3 - 0.5 * x[1] + u[0])]

    return PolynomialSystem(step, Box([-2, -3], [2, 3]), Box([-50], [50]))


@pytest.fixture(scope="module")
def models(duffing):
    return {i: fit_lifted_system(duffing, psi).model for i, psi in LIFTINGS.items()}


def scalar(a, w, extra=None, A=None, B=None, W=None, X=1.0):
    """x+ = a x + u + [-w, w] on [-X, X], or a lifted system from the matrices."""
    if A is None:
        A, B, W = [[a]], [[1.0]], Box([-w], [w])
    return AffineLiftedSystem(Box([-X], [X]), Box([-1], [1]), extra, A, B, W)


# ----------------------------------------------------------------- models that contain a system


def test_costs_are_the_known_optima(duffing):
    # x^3 on [-2, 2] is best met by 3 x, error 2 (Chebyshev), times 0.2; the bounds for the
    # other two rows are those of R-0156, item 7
    for method in ("cutting", "sos"):
        for (_, psi), cost in zip(LIFTINGS.items(), (0.8, 3.2, 6.0), strict=True):
            r = fit_lifted_system(duffing, psi, method=method)
            assert r.objective == pytest.approx(cost, abs=1e-5)
            assert r.solver_objective == pytest.approx(cost, abs=1e-5)
            assert check_lifted_system(duffing, r.model)


def test_known_first_model(models):
    m = models[1]
    np.testing.assert_allclose(m.A, [[1, 0.1], [-0.4, 0.95]], atol=1e-8)
    np.testing.assert_allclose(m.B, [[0], [0.1]], atol=1e-8)
    assert m.W.lo[0] == m.W.hi[0] == 0


def test_model_contains_samples(duffing, models):
    rng = np.random.default_rng(0)
    x, u = duffing.X.sample(rng, 5000), duffing.U.sample(rng, 5000)
    for m in models.values():
        e = m.lift(duffing.step(x, u)) - m.lift(x) @ m.A.T - u @ m.B.T
        assert np.all(e >= m.W.lo - 1e-9) and np.all(e <= m.W.hi + 1e-9)


def test_check_refuses_a_box_that_is_too_small(duffing, models):
    m = models[1]
    small = replace(m, W=Box(m.W.lo, m.W.hi * 0.999))
    assert not check_lifted_system(duffing, small)
    with pytest.raises(ValueError, match="not proven"):
        lifted_abstraction(duffing, small)


def test_exact_lifting():
    """x1+ = x1 / 2, x2+ = x2 / 4 + x1^2 + u: with x1^2 as a coordinate the model is exact."""
    s = PolynomialSystem(
        lambda x, u: [0.5 * x[0], 0.25 * x[1] + x[0] ** 2 + u[0]],
        Box([-1, -1], [1, 1]),
        Box([-1], [1]),
    )
    r = fit_lifted_system(s, lambda x: [x[0] ** 2])
    assert r.exact_rows == (0, 1, 2) and r.objective == 0
    np.testing.assert_array_equal(r.model.A, [[0.5, 0, 0], [0, 0.25, 1], [0, 0, 0.25]])
    plain = fit_lifted_system(s)
    assert plain.objective > 0.9
    assert compare_lifted_systems(plain.model, r.model, runs=2000).answer == "no"
    c = compare_lifted_systems(r.model, plain.model, runs=2000)
    # x1^2 started at x1^2 stays there, which no affine map sees: yes or undecided, never no
    assert c.answer != "no"


# --------------------------------------------------------------------------- the comparisons


def test_paper_experiment(models):
    """Sec. 5: model i is simulated by the enlarged model j for i in {2, 3}, j <= i."""
    for i in (2, 3):
        for j in range(1, i + 1):
            r = find_refinement(models[i], models[j].inflate(10))
            assert r is not None and r.theorem == 7 and r.check()


def test_pairs_the_paper_leaves_open(models):
    want = {(1, 2): "yes", (2, 1): "yes", (1, 3): "no", (2, 3): "no", (3, 1): "no", (3, 2): "no"}
    for (i, j), answer in want.items():
        assert compare_lifted_systems(models[i], models[j]).answer == answer
    for i in (1, 2):
        r = find_refinement(models[i], models[3].inflate(10))
        assert r.theorem == 6 and r.check()


def _track(r, rng, runs=200, steps=8):
    """Play Y against Z: for every step of Y find a step of Z that keeps y in rho(z)."""
    Y, Z = r.Y, r.Z
    n = Y.n_x
    done = 0
    for _ in range(runs):
        x = Y.X.sample(rng, 1)[0]
        y, z = Y.lift(x), Z.lift(x)
        assert r.contains(y, z, 1e-9)
        for _ in range(steps):
            u = Y.U.sample(rng, 1)[0]
            w = np.where(rng.random(Y.n) < 0.5, Y.W.lo, Y.W.hi)
            y2 = Y.A @ y + Y.B @ u + w
            if not Y.X.contains(y2[:n]):
                break
            if r.theorem == 6:
                z2 = Z.lift(y2[:n])
            else:
                const, S = (np.array(a, float) for a in r.selection)
                j = Z.relevant()
                rho = y[r.kept] - r.R.astype(float) @ z
                v = np.r_[z[:n], u, rho, w[Y.relevant()]]
                wz = (Z.W.lo + Z.W.hi) / 2
                wz[j[n:]] = const + S @ v
                z2 = Z.A @ z + Z.B @ u + wz
                z2[:n] = y2[:n]
            e = z2 - Z.A @ z - Z.B @ u
            assert np.all(e >= Z.W.lo - 1e-8) and np.all(e <= Z.W.hi + 1e-8)
            assert r.contains(y2, z2, 1e-8)
            y, z = y2, z2
            done += 1
    assert done > runs


def test_runs_of_the_refining_system_are_tracked(models):
    rng = np.random.default_rng(3)
    for i, j, by in ((3, 1, 10), (3, 3, 10), (1, 3, 10), (2, 1, 0)):
        _track(find_refinement(models[i], models[j].inflate(by)), rng)


def test_a_wrong_certificate_fails(models):
    r = find_refinement(models[3], models[1].inflate(10))
    assert not replace(r, Z=models[1].inflate(9)).check()
    assert not replace(r, W_rho=Box(r.W_rho.lo, r.W_rho.hi / 4)).check()
    R = r.R.copy()
    R[0, 0] += 5
    assert not replace(r, R=R).check()
    with pytest.raises(ValueError, match="check"):
        refinement_abstraction(replace(r, Z=models[1]))
    six = find_refinement(models[1], models[3].inflate(10))
    assert not replace(six, Z=models[3]).check()


def test_scalar_cases_by_hand():
    a, b = scalar(0.5, 0.1), scalar(0.5, 0.2)
    assert compare_lifted_systems(a, b).answer == "yes"
    c = find_counterexample(b, a)
    assert c.check() and len(c.inputs) == 1 and c.gap == pytest.approx(0.1)
    assert not replace(c, Z=b).check()
    assert not replace(c, errors=c.errors * 1.01).check()  # not a run of Y any more
    # 0.5 x + [-0.1, 0.1] lies in 0.4 x + [-0.2, 0.2] on [-1, 1] with nothing to spare
    # (up to the rounding of the numbers)
    assert compare_lifted_systems(a, scalar(0.4, 0.2 + 1e-12)).answer == "yes"
    assert compare_lifted_systems(a, scalar(0.4, 0.2 - 1e-3), steps=1).answer == "no"


def test_extra_coordinate_with_memory():
    """Y: y1+ = u + y2, y2+ = 0.5 y2 + w with y2(0) = 0, |w| <= 1/4, so |y2| < 1/2."""
    Y = scalar(0, 0, lambda x: [0 * x[0]], [[0, 1], [0, 0.5]], [[1.0], [0]],
               Box([0, -0.25], [0, 0.25]))  # fmt: skip
    r = find_refinement(Y, scalar(0, 0.51))
    assert r.check() and r.W_rho.lo[0] <= -0.5 and r.W_rho.hi[0] >= 0.5
    assert find_refinement(Y, scalar(0, 0.49)) is None
    assert find_counterexample(Y, scalar(0, 0.4), steps=6).check()
    _track(r, np.random.default_rng(0))


def test_irrelevant_coordinates_are_left_free():
    """An extra coordinate that grows without bound but influences no output."""
    Y = scalar(0, 0, lambda x: [x[0] ** 2], [[0.5, 0], [1, 2]], [[1.0], [0]],
               Box([-0.1, -1], [0.1, 1]))  # fmt: skip
    np.testing.assert_array_equal(Y.relevant(), [0])
    for P, Q in ((Y, scalar(0.5, 0.1)), (scalar(0.5, 0.1), Y)):
        r = find_refinement(P, Q)
        assert r.check()
    assert find_refinement(Y, scalar(0.5, 0.1)).contains([0.5, 1e6], [0.5])


def test_equation_8d_is_exact():
    """Thm. 7 asks for an equality: a coupling of 1e-12 to an unbounded coordinate counts."""
    Z = scalar(0, 0, lambda x: [x[0] ** 2], [[0.5, 1e-12], [0, 0.5]], [[1.0], [0]],
               Box([-0.2, -9], [0.2, 9]))  # fmt: skip
    r = find_refinement(scalar(0.5, 0.1), Z)
    assert r.theorem == 6 and r.check()


def test_records_chain(models):
    """Thm. 2 (transitivity) through the core's composition: 2 by 1, and 1 by the enlarged 3."""
    a = refinement_abstraction(find_refinement(models[2], models[1]))
    b = refinement_abstraction(find_refinement(models[1], models[3].inflate(10)))
    c = compose(a, b)
    assert c.relation.kind == "alternating_simulation" and "control" in c.relation.transfers
    x = np.array([0.5, -1.0])
    y, z = models[2].lift(x), models[3].lift(x)
    assert a.relation.witness.contains(y, x) and b.relation.witness.contains(x, z)
    assert [s.relation.witness for s in c.steps] == [a.relation.witness, b.relation.witness]


def test_refused_input(models):
    m = models[1]
    with pytest.raises(ValueError, match="same sets X"):
        find_refinement(m, replace(m, X=Box([-1, -3], [2, 3])))
    with pytest.raises(ValueError, match="shape"):
        replace(m, A=np.eye(3))
    with pytest.raises(ValueError, match="bounded"):
        replace(m, W=Box([-np.inf, 0], [np.inf, 0]))
    with pytest.raises(ValueError, match="coordinates"):
        PolynomialSystem(lambda x, u: [x[0]], m.X, m.U)
    with pytest.raises(ValueError, match="method"):
        fit_lifted_system(PolynomialSystem(lambda x, u: x, m.X, m.U), method="edmd")


# ------------------------------------------------------------------------------- the records


def test_records(duffing, models):
    a = lifted_abstraction(duffing, models[3])
    assert "control" in a.relation.transfers and a.guarantee.results == ("R-0156",)
    x = np.array([0.5, -1.0])
    z = a.relation.witness.abstract_state(x)
    assert a.relation.witness.contains(x, z) and a.abstract.initial.contains(z)
    np.testing.assert_array_equal(a.abstract.output(z), x)
    assert not a.relation.witness.contains(x, z + 1e-3)
    with pytest.raises(ValueError, match="outside"):
        a.relation.witness.abstract_state([5.0, 0.0])
    b = refinement_abstraction(find_refinement(models[3], models[1].inflate(10)))
    y = models[3].lift(x)
    assert b.relation.witness.contains(y, x)
    assert not b.relation.witness.contains(y, x + [0.1, 0])
    for r in (a, b):
        assert r.to_dict()["relation"]["kind"] == "alternating_simulation"
        assert not r.conditional()


def test_controller_transfers(duffing, models):
    """Cor. 5 on one controller: |x| <= 2 and |x + 0.1 x'| <= 2 is kept on model 1 by hand."""
    k = np.array([[-6.0], [-10.5]])
    rng = np.random.default_rng(0)
    x = duffing.X.sample(rng, 500)
    x = x[np.abs(x @ [1, 0.1]) <= 2]
    for _ in range(50):
        x = duffing.step(x, x @ k)
        assert np.all(np.abs(x) <= [2, 2.4 + 1e-6])


def test_fraction_entries_survive(models):
    r = find_refinement(models[3], models[2].inflate(10))
    assert all(isinstance(v, Fraction) for v in r.R.ravel())


def _toy(extra, A, U=1.0):
    n = len(A)
    zero = np.zeros(n)
    return AffineLiftedSystem(
        Box([-1], [1]), Box([-U], [U]), extra, A, np.zeros((n, 1)), Box(zero, zero)
    )


def test_checks_refuse_wrong_certificates():
    # 0.1 * 10 is 1 as floats, but not as the numbers stored: Y <= Z is false by a hair
    Y = _toy(lambda x: [0.1 * x[0]], [[0, 10], [0, 0.5]])
    Z = _toy(lambda x: [x[0]], [[0, 1], [0, 0.5]])
    r = Refinement(Y, Z, np.array([[0.0, 0.1]]), Box([0], [0]), np.array([1]), 0.0,
                   (np.zeros(1), np.zeros((1, 5))))  # fmt: skip
    assert not r.check()
    with pytest.raises(ValueError, match="check"):
        refinement_abstraction(r)


def test_checks_look_at_every_field():
    Y = _toy(lambda x: [x[0] ** 2], [[0.5, 0.1], [0, 0.5]])
    Z = Y.inflate(1)
    r = find_refinement(Y, Z)
    assert r.check()
    wide = replace(Z, U=Box([-5], [5]))
    assert not replace(r, Z=wide).check()
    assert not replace(r, Z=replace(Z, X=Box([-2], [2]))).check()
    assert not replace(r, theorem=5).check()
    assert not replace(r, kept=np.array([0])).check()
    assert not replace(r, W_rho=None).check()
    assert not replace(r, selection=None).check()
    c = find_counterexample(Y, replace(Y, A=np.array([[0.1, 0.0], [0, 0.5]])))
    assert c.check()
    assert not replace(c, Z=replace(c.Z, U=Box([-5], [5]))).check()
    assert not replace(c, errors=c.errors[:, :1]).check()


def test_fit_does_not_depend_on_units():
    f = PolynomialSystem(
        lambda x, u: [0.5 * x[0] + 1e6 * x[0] ** 2 + 0 * u[0]], Box([-1e-7], [1e-7]), Box([-1], [1])
    )
    for method in ("cutting", "sos"):
        r = fit_lifted_system(f, method=method, exact_rows=False)
        assert r.objective == pytest.approx(1e-8, abs=3e-9)
        assert r.model.A[0, 0] == pytest.approx(0.5, abs=1e-2)


def test_constant_drift_costs_what_the_docs_say():
    f = PolynomialSystem(lambda x, u: [x[0] + 10 + 0 * u[0]], Box([-1], [1]), Box([-1], [1]))
    r = fit_lifted_system(f)
    assert (r.objective, r.solver_objective) == (20, 10)


def test_one_state_takes_rows_only():
    f = PolynomialSystem(lambda x, u: [x[0] * x[0] + u[0]], Box([-1], [1]), Box([-1], [1]))
    with pytest.raises(ValueError, match="one row per point"):
        f.step(np.array([0.1, 0.2, 0.3]), [0.0])
    assert f.step([0.5], [[0.0], [1.0]]).tolist() == [[0.25], [1.25]]
    assert f.step([0.5], [0.0]).tolist() == [0.25]


def test_certificates_cannot_be_changed():
    Y = _toy(lambda x: [x[0] ** 2], [[0.5, 0.1], [0, 0.5]])
    r = find_refinement(Y, Y.inflate(1))
    with pytest.raises(ValueError, match="read-only"):
        r.R[0, 0] = 0.1
    with pytest.raises(ValueError, match="read-only"):
        r.selection[1][0, 0] = np.nan


def test_fit_reaches_its_tolerance(duffing):
    r = fit_lifted_system(duffing, LIFTINGS[2])
    assert r.objective == pytest.approx(3.2, abs=5e-8)
    assert 0.85 - 1e-4 <= r.model.A[2, 2] <= 1.15 + 1e-4  # the price on entries costs a little


def test_fit_warns_when_rounds_run_out(duffing):
    with pytest.warns(UserWarning, match="rounds"):
        r = fit_lifted_system(duffing, LIFTINGS[2], max_rounds=1)
    assert check_lifted_system(duffing, r.model)


@pytest.mark.parametrize("a", [1e-6, 1e-2, 1.0, 1e6])
def test_best_cost_in_any_unit(a):
    f = PolynomialSystem(
        lambda x, u: [0.5 * x[0] - 0.3 / a**2 * x[0] ** 3 + a * u[0]],
        Box([-a], [a]),
        Box([-1], [1]),
    )
    for method in ("cutting", "sos"):
        assert fit_lifted_system(f, method=method).objective == pytest.approx(0.15 * a, rel=5e-3)
