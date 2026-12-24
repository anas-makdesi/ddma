"""Positivity-preserving reduction (reis2009positivity) and theory page R-0168."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm

from ddma.core import (
    Box,
    ContinuousTime,
    DiscreteTime,
    LinearDescriptorSystem,
    LinearSystem,
)

pytest.importorskip("cvxpy")
from ddma.methods.positive_reduction import (  # noqa: E402
    VARIANTS,
    diagonal_gramian,
    is_positive_system,
    positive_balanced_truncation,
    positive_form,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproductions"))
import sicon2009_reis as reis  # noqa: E402

CT, DT = ContinuousTime(), DiscreteTime()


def free(n):
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


def ordinary(A, B, C, D, time, lo=0.0):
    m = np.shape(B)[1]
    return LinearSystem(
        A=A,
        B=B,
        C=C,
        D=D,
        state_space=free(len(A)),
        input_space=Box([lo] * m, [1.0] * m),
        time=time,
    )


def random_positive(rng, time, n=5, m=2, p=2, lo=0.0):
    """A stable positive system with some zero entries."""
    A = rng.random((n, n)) * (rng.random((n, n)) < 0.6)
    if time is CT:
        np.fill_diagonal(A, 0.0)
        A -= np.diag(A.sum(axis=1) + 0.1 + rng.random(n))
    else:
        A *= 0.9 / max(A.sum(axis=1).max(), 1e-3)
    B, C = rng.random((n, m)), rng.random((p, n))
    return ordinary(A, B * (rng.random(B.shape) < 0.7), C, rng.random((p, m)), time, lo)


def points(time):
    w = np.linspace(0, 30, 400) if time is CT else np.linspace(0, np.pi, 200)
    return 1j * w if time is CT else np.exp(1j * w)


def hinf_error(full, reduced, time):
    def at(s, z):
        return s.C @ np.linalg.solve(z * np.eye(len(s.A)) - s.A, s.B.astype(complex)) + s.D

    return max(np.linalg.norm(at(full, z) - at(reduced, z), 2) for z in points(time))


def outputs(s, inputs, h=0.1):
    """Outputs at the steps, inputs held constant on each step in continuous time."""
    n, m = s.B.shape
    A, B = s.A, s.B
    if isinstance(s.time, ContinuousTime):
        F = expm(h * np.block([[A, B], [np.zeros((m, n + m))]]))
        A, B = F[:n, :n], F[:n, n:]
    x, out = np.zeros(n), []
    for u in inputs:
        out.append(s.C @ x + s.D @ u)
        x = A @ x + B @ u
    return np.array(out)


def lhs(A, B, p, time):
    P = np.diag(p)
    return A @ P + P @ A.T + B @ B.T if time is CT else A @ P @ A.T - P + B @ B.T


# ------------------------------------------------------------------ ordinary systems


@pytest.mark.parametrize("time", [CT, DT], ids=["continuous", "discrete"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_random_systems_keep_every_promise(time, variant):
    rng = np.random.default_rng(1)
    for _ in range(6):
        s = random_positive(rng, time, lo=-0.5)
        keep = sorted(rng.choice(5, size=int(rng.integers(1, 5)), replace=False).tolist())
        r = positive_balanced_truncation(s, keep=keep, variant=variant)
        red = r.reduced
        assert is_positive_system(red) and list(r.kept) == keep and r.order == len(keep)
        assert np.linalg.eigvalsh(lhs(s.A, s.B, r.p, time))[-1] <= 1e-12
        assert np.linalg.eigvalsh(lhs(s.A.T, s.C.T, r.q, time))[-1] <= 1e-12
        err = hinf_error(s, red, time)
        assert err <= r.lyapunov_bound * (1 + 1e-9)  # any removed set (item 1)
        assert err <= r.gain_bound * (1 + 1e-9) and r.energy_bound <= r.gain_bound
        if variant == "truncation":
            assert err == pytest.approx(r.gain_bound, rel=1e-9)
        lo, hi = r.error_interval()
        for u in (rng.uniform(-0.5, 1, (60, 2)), np.ones((400, 2)), rng.choice([-0.5, 1], (60, 2))):
            e = outputs(s, u) - outputs(red, u)
            assert np.all(e >= lo - 1e-12) and np.all(e <= hi + 1e-12)
        if variant == "truncation":  # the ends are reached in the limit by constant inputs
            e = outputs(s, np.ones((3000, 2))) - outputs(red, np.ones((3000, 2)))
            np.testing.assert_allclose(e[-1], hi, rtol=1e-6)


@pytest.mark.parametrize("time", [CT, DT], ids=["continuous", "discrete"])
def test_gains_for_constant_inputs(time):
    s = random_positive(np.random.default_rng(3), time)
    z = 0.0 if time is CT else 1.0
    G = positive_form(s).transfer(z).real
    sp = positive_balanced_truncation(s, 2, variant="singular_perturbation")
    tr = positive_balanced_truncation(s, 2)
    np.testing.assert_allclose(positive_form(sp.reduced).transfer(z).real, G, rtol=1e-10)
    np.testing.assert_allclose(G - positive_form(tr.reduced).transfer(z).real, tr.gap, atol=1e-10)
    # order keeps the largest sigma of the first (trace) solution
    p = diagonal_gramian(s.A, s.B, continuous=time is CT)
    q = diagonal_gramian(s.A.T, s.C.T, continuous=time is CT)
    assert set(tr.kept) == set(np.argsort(-(p * q))[:2])


def test_nonnegative_input_gives_a_lower_model():
    s = random_positive(np.random.default_rng(4), CT)
    r = positive_balanced_truncation(s, 2)
    lo, hi = r.error_interval()
    assert np.all(lo == 0) and np.all(hi > 0)
    lo, hi = r.error_interval(Box([-1.0, -1.0], [0.0, 0.0]))
    assert np.all(hi == 0) and np.all(lo < 0)


def test_solver_failure_still_gives_a_solution(monkeypatch):
    import ddma.methods.positive_reduction as module

    monkeypatch.setattr(module, "_solve_inequality", lambda *a: None)
    for time in (CT, DT):
        s = random_positive(np.random.default_rng(5), time)
        p = diagonal_gramian(s.A, s.B, continuous=time is CT)
        assert np.linalg.eigvalsh(lhs(s.A, s.B, p, time))[-1] <= 0


def test_uncontrolled_and_unseen_states_cost_nothing():
    A = np.array([[-1.0, 0.0, 0.0], [0.0, -2.0, 0.0], [1.0, 0.0, -3.0]])
    s = ordinary(A, [[1.0], [0.0], [0.0]], [[1.0, 1.0, 0.0]], [[0.0]], CT)
    r = positive_balanced_truncation(s, 1)
    assert r.kept == (0,) and r.gain_bound == 0
    assert r.lyapunov_bound < 1e-3


def test_refusals():
    s = ordinary([[-1.0, 0.0], [1.0, -1.0]], [[1.0], [0.0]], [[0.0, 1.0]], [[0.0]], CT)
    with pytest.raises(ValueError, match="either order or keep"):
        positive_balanced_truncation(s)
    with pytest.raises(ValueError, match="either order or keep"):
        positive_balanced_truncation(s, 1, keep=[0])
    with pytest.raises(ValueError, match="variant"):
        positive_balanced_truncation(s, 1, variant="other")
    for order in (0, 2):
        with pytest.raises(ValueError, match="order"):
            positive_balanced_truncation(s, order)
    for keep in ([], [0, 0], [2], [-1], [0, 1]):
        with pytest.raises(ValueError, match="keep"):
            positive_balanced_truncation(s, keep=keep)
    unstable = ordinary([[0.5, 0.0], [1.0, -1.0]], [[1.0], [0.0]], [[0.0, 1.0]], [[0.0]], CT)
    with pytest.raises(ValueError, match="stable"):
        positive_balanced_truncation(unstable, 1)
    mixed = ordinary([[-1.0, -0.1], [1.0, -1.0]], [[1.0], [0.0]], [[0.0, 1.0]], [[0.0]], CT)
    assert not is_positive_system(mixed)
    with pytest.raises(ValueError, match="not positive"):
        positive_balanced_truncation(mixed, 1)
    with pytest.raises(ValueError, match="weights"):
        diagonal_gramian(s.A, s.B, continuous=True, weights=[1.0])
    with pytest.raises(TypeError):
        positive_form("system")


# ------------------------------------------------------------------ descriptor systems


def random_descriptor(rng, time, degree):
    """(ordinary system, P_1..P_degree, descriptor system with copies, mixed rows, new units)."""
    s = random_positive(rng, time, n=4)
    m = 2
    copies = rng.random((2, 4)) + 0.1
    n = 4 + 2 + (degree + 1) * m
    M, A, B = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, m))
    M[:4, :4], A[:4, :4], B[:4] = np.eye(4), s.A, s.B
    A[4:6, :4], A[4:6, 4:6] = copies, -np.eye(2)  # 0 = copies x - x_a
    A[6:, 6:] = np.eye(n - 6)
    B[6 : 6 + m] = -np.eye(m)
    for k in range(1, degree + 1):
        M[6 + k * m : 6 + (k + 1) * m, 6 + (k - 1) * m : 6 + k * m] = np.eye(m)
    P = [rng.random((2, m)) for _ in range(degree)]
    Ca = rng.random((2, 2))
    C = np.hstack([s.C, Ca, np.zeros((2, m)), *P])
    order, t = rng.permutation(n), rng.uniform(0.5, 2, n)
    R = rng.normal(size=(n, n)) + 3 * np.eye(n)
    d = LinearDescriptorSystem(
        M=R @ (M * t)[:, order], A=R @ (A * t)[:, order], B=R @ B, C=(C * t)[:, order], D=s.D,
        state_space=free(n), input_space=s.input_space, time=time,
    )  # fmt: skip
    return ordinary(s.A, s.B, s.C + Ca @ copies, s.D, time), P, d


@pytest.mark.parametrize("time", [CT, DT], ids=["continuous", "discrete"])
@pytest.mark.parametrize("degree", [0, 1, 2])
def test_descriptor_systems(time, degree):
    rng = np.random.default_rng(10 + degree)
    s, P, d = random_descriptor(rng, time, degree)
    form = positive_form(d)
    assert form.degree == degree and form.finite.A.shape == (4, 4)
    assert is_positive_system(form.finite)
    assert np.all(form.V >= 0) and np.all(form.W >= 0)
    np.testing.assert_allclose(form.W.T @ form.V, np.eye(4), atol=1e-8)
    np.testing.assert_allclose(form.V @ form.W.T, form.projector, atol=1e-8)
    for z in (0.3 + 1j, 2.0):
        expected = s.C @ np.linalg.solve(z * np.eye(4) - s.A, s.B.astype(complex)) + s.D
        expected = expected + sum(Pk * z**k for k, Pk in enumerate(P, start=1))
        np.testing.assert_allclose(form.transfer(z), expected, rtol=1e-6)
    r = positive_balanced_truncation(d, 2, variant="singular_perturbation")
    assert hinf_error(form.finite, r.reduced_finite, time) <= r.energy_bound
    if degree == 0:
        assert r.reduced is r.reduced_finite
        r.as_abstraction()
        return
    back = positive_form(r.reduced)  # the reduced model is a positive descriptor system again
    assert back.degree == degree and back.index == degree + 1
    np.testing.assert_allclose(back.transfer(2.0) - form.transfer(2.0),
                               positive_form(r.reduced_finite).transfer(2.0)
                               - positive_form(form.finite).transfer(2.0), atol=1e-8)  # fmt: skip
    with pytest.raises(ValueError, match="derivatives"):
        r.as_abstraction()


def ones_system(M, A=None, C=None, time=CT, B=None):
    n = len(M)
    A = -np.eye(n) if A is None else np.array(A, float)
    B = np.ones((n, 1)) if B is None else np.array(B, float)
    C = np.ones((1, n)) if C is None else np.array(C, float)
    return reis.descriptor(np.array(M, float), A, B, C, time)


def test_units_do_not_hide_anything():
    """Found by the reviews: small numbers that are not rounding."""
    # negative entries of any size in an ordinary system
    with pytest.raises(ValueError, match="not positive"):
        positive_form(ones_system(np.eye(2), B=[[1], [1e10]], C=[[1, 0], [0, -1e-10]]))
    A = [[-1, 0, 0], [-1e-5, -1, 0], [0, 1e5, -1]]
    with pytest.raises(ValueError, match="not positive"):
        positive_form(ones_system(np.eye(3), A, np.eye(3), B=np.eye(3)[:, :1]))
    # x1' = -x1 + u / k, 0 = x2 - u, x2' = x3, y = k x1 + x3: the unit of x1 changes nothing
    M = np.zeros((3, 3))
    M[0, 0] = M[2, 1] = 1
    for k in (1.0, 1e6, 1e10):
        d = ones_system(M, np.diag([-1.0, 1, 1]), [[k, 0, 1]], B=[[1 / k], [-1], [0]])
        form = positive_form(d)
        assert form.degree == 1 and form.transfer(1.0).real.item() == pytest.approx(1.5)
        assert form.finite.C.item() == pytest.approx(k)
    # a small derivative term is kept or refused, never dropped
    for c in (1e-3, 1e-8):
        M[2, 1] = c
        form = positive_form(ones_system(M, np.diag([-1.0, 1, 1]), [[1, 0, 1]], B=[[1], [-1], [0]]))
        assert form.polynomial[1].item() == pytest.approx(c, rel=1e-5)
    M[2, 1] = 1e-13
    with pytest.raises(ValueError, match="told apart"):
        positive_form(ones_system(M, np.diag([-1.0, 1, 1]), [[1, 0, 1]], B=[[1], [-1], [0]]))


def test_units_of_the_algebraic_equations():
    """Found by the second review: a large number in an algebraic row."""
    M = np.diag([1.0, 1, 0])
    for k in (1.0, 1e7, 1e13, 1e14):
        A = [[0.5, 0, 0], [0.01, 0.4, 0], [0, 0, -k]]
        d = ones_system(M, A, time=DT, B=[[1], [0], [k]])
        form = positive_form(d)
        np.testing.assert_allclose(form.finite.A, [[0.5, 0], [0.01, 0.4]], rtol=1e-9, atol=1e-12)
        assert positive_balanced_truncation(d, 1).gap.item() == pytest.approx(1 / 30)
    # the units of inputs and outputs do not hide a derivative
    M = np.array([[1.0, 0, 0], [0, 0, 1], [0, 0, 0]])
    for k in (1.0, 1e6, 1e9):
        d = ones_system(M, np.diag([-1.0, 1, 1]), [[k, 1e-8, 0]], B=[[1 / k], [0], [-1]])
        assert positive_form(d).polynomial[1].item() == pytest.approx(1e-8, rel=1e-4)


def test_an_output_that_is_exactly_zero():
    rng = np.random.default_rng(0)
    for time in (CT, DT):
        for _ in range(40):
            R = rng.random((2, 2))
            if abs(np.linalg.det(R)) < 1e-2:
                continue
            A = R @ np.diag([-1.0, -3.0] if time is CT else [0.5, 0.3])
            form = positive_form(ones_system(R, A, np.eye(2), time, R[:, :1]))
            assert form.transfer(2.0)[1, 0] == 0


@pytest.mark.parametrize("time", [CT, DT], ids=["continuous", "discrete"])
def test_inequalities_with_very_different_rates(time):
    rng = np.random.default_rng(2)
    for _ in range(10):
        s = random_positive(rng, time)
        A = s.A
        if time is CT:
            A = A * 10.0 ** rng.uniform(-6, 6, 5)[:, None]
        t = 10.0 ** rng.uniform(-3, 3, 5)
        A, B = A * t / t[:, None], s.B / t[:, None]
        p = diagonal_gramian(A, B, continuous=time is CT)
        w = np.linalg.solve((-A if time is CT else np.eye(5) - A).T, np.ones(5)) ** 0.5
        S = lhs(A, B, p, time) * w * w[:, None]
        assert np.linalg.eigvalsh(S)[-1] <= 1e-9 * np.abs(S).max()


def test_fast_states_are_kept_or_refused():
    for fast in (1e-3, 1e-6, 1e-8):
        form = positive_form(ones_system(np.diag([1.0, fast, 0.0])))
        assert form.finite.A.shape == (2, 2) and form.degree == 0
        s = 1j / fast
        true = 1 / (s + 1) + 1 / (fast * s + 1) + 1
        assert form.transfer(s).item() == pytest.approx(true, rel=1e-5)
    M, A = np.diag([1.0, 1e-6, 0.0, 0.0]), np.diag([-1.0, -1, 1, 1])
    M[3, 2] = 1
    form = positive_form(ones_system(M, A, [[1, 1, 0, 1]], B=[[1], [1], [-1], [0]]))
    assert form.finite.A.shape == (2, 2) and form.degree == 1
    for time in (CT, DT):
        with pytest.raises(ValueError):
            positive_form(ones_system(np.diag([1.0, 1e-12, 0.0]), time=time))


def test_zero_blocks_of_the_finite_part():
    q = np.array([[1, 0.37, 0.11], [0.21, 0.9, 0.3], [0.13, 0.4, 0.7]])
    M, A = q @ np.diag([1.0, 1, 0]), np.diag([0.0, 0, -1])
    form = positive_form(ones_system(M, q @ A, time=DT, B=q @ np.ones((3, 1))))
    assert not np.any(form.finite.A) and form.transfer(2.0).real.item() == pytest.approx(2.0)
    form = positive_form(ones_system(M, q @ np.diag([-1.0, -1, -1]), B=q @ [[0.0], [0], [1]]))
    assert not np.any(form.finite.B)


def test_descriptor_refusals():
    eye, one = np.eye(2), np.ones((2, 1))
    with pytest.raises(ValueError, match="not regular"):
        positive_form(reis.descriptor(np.diag([1.0, 0.0]), np.diag([-1.0, 0.0]), one, one.T, CT))
    with pytest.raises(ValueError, match="no dynamics"):
        positive_form(reis.descriptor(0 * eye, -eye, one, one.T, CT))
    # x_2 = -x_1: the projector has a negative entry
    with pytest.raises(NotImplementedError, match="output map"):
        d = LinearDescriptorSystem(
            M=np.diag([1.0, 0.0]), A=-eye, B=one, state_space=free(2),
            input_space=Box([0.0], [1.0]), time=CT, output_map=lambda x: x[:1] * x[1:],
        )  # fmt: skip
        positive_form(d)
    bad = np.array([[-1.0, 0.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="projector"):
        positive_form(reis.descriptor(np.diag([1.0, 0.0]), bad, np.eye(2)[:, :1], one.T, CT))


# ------------------------------------------------------------------ records


def test_abstraction_record():
    s = random_positive(np.random.default_rng(6), CT)
    r = positive_balanced_truncation(s, 2)
    a = r.as_abstraction()
    np.testing.assert_allclose(a.relation.precision.epsilon, r.gap @ np.ones(2))
    assert a.abstract.A.shape == (2, 2) and a.relation.two_sided
    energy = a.guarantees[2].claim
    assert energy.value == r.energy_bound
    d = positive_balanced_truncation(reis.squirrels(), 5).as_abstraction()
    assert any(x.name == "finite_part" for x in d.guarantees[0].assumptions)


def test_record_refuses_what_the_bounds_do_not_cover():
    def system(X, U=(0.0, 1.0), **more):
        return LinearSystem(
            A=[[0.5, 0.0], [0.2, 0.4]], B=[[1.0], [0.0]], C=[[0.0, 2.0]], state_space=X,
            input_space=Box([U[0]], [U[1]]), time=DT, **more,
        )  # fmt: skip

    limited, orthant = Box([0.0, 0.0], [0.5, 0.5]), Box([0.0, 0.0], [np.inf, np.inf])
    with pytest.raises(ValueError, match="state space"):
        positive_balanced_truncation(system(limited), 1).as_abstraction()
    positive_balanced_truncation(system(orthant), 1).as_abstraction()
    with pytest.raises(ValueError, match="state space"):
        positive_balanced_truncation(system(orthant, (-1.0, 1.0)), 1).as_abstraction()
    with pytest.raises(ValueError, match="first states"):
        r = positive_balanced_truncation(system(free(2), initial=Box([1, 1], [2, 2])), 1)
        r.as_abstraction()
    r = positive_balanced_truncation(system(free(2), initial=Box([0, 0], [0, 0])), 1)
    r.as_abstraction()


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("C", [None, [[1, 0, 0.5], [0, 1, 0.5]]])
def test_record_with_an_identity_output(variant, C):
    A = [[0.5, 0.1, 0.0], [0.1, 0.3, 0.2], [0.0, 0.1, 0.2]]
    s = LinearSystem(
        A=A, B=np.ones((3, 1)), C=C, state_space=free(3), input_space=Box([0.0], [1.0]), time=DT
    )
    positive_balanced_truncation(s, keep=[0, 1], variant=variant).as_abstraction()


# ------------------------------------------------------------------ the paper


def test_examples_of_the_paper():
    for system, bound, name in ((reis.reservoirs(), 0.0162, "reservoirs"),
                                (reis.squirrels(), None, "squirrels")):  # fmt: skip
        r = positive_balanced_truncation(system, 5, variant="singular_perturbation")
        assert r.kept == (0, 1, 2, 3, 4) and r.form.degree == 0
        if bound:
            assert r.lyapunov_bound == pytest.approx(bound, rel=0.01)
        t = 1 / reis.printed_scaling(r.form)[:5]
        A, b, c = (np.array(x) for x in reis.PRINTED[name])
        red = r.reduced_finite
        np.testing.assert_allclose(red.A * t / t[:, None], A, rtol=0.05, atol=1e-9)
        np.testing.assert_allclose(red.B[:, 0] / t, b, rtol=0.05, atol=1e-9)
        np.testing.assert_allclose(red.C[0] * t, c, rtol=0.05)


def test_theorem_4_1_has_a_counterexample():
    """R-0168, item 4 (a): no diagonal X solves (4.1a), in the solver's view too."""
    import cvxpy as cp

    form = positive_form(reis.algebraic_copy())
    Af, Bf, _ = reis.source_matrices(form)
    np.testing.assert_allclose(Af, [[-1, 0], [-2, 0]], atol=1e-12)
    np.testing.assert_allclose(Bf, [[1], [2]], atol=1e-12)
    assert np.all(form.projector >= 0)  # the hypotheses of Theorem 2.3
    X = cp.diag(cp.Variable(2, nonneg=True))
    problem = cp.Problem(cp.Minimize(0), [Af @ X + X @ Af.T + Bf @ Bf.T << 0])
    problem.solve(solver=cp.CLARABEL)
    assert problem.status == "infeasible"
    assert is_positive_system(form.finite) and form.finite.C.item() == pytest.approx(2)


def test_discrete_reduction_of_the_paper_has_a_counterexample():
    """R-0168, item 4 (b): (4.16) with the truncated projector is not positive."""
    form = positive_form(reis.discrete_copy())
    np.testing.assert_allclose(form.projector, [[1, 0, 0], [0, 1, 0], [0, 1, 0]], atol=1e-12)
    E, A, B, C = reis.source_reduction(form, [1])
    steady = np.linalg.solve(E - A, B)
    np.testing.assert_allclose(steady.ravel(), [2, -0.2])
    assert (C @ steady).item() == pytest.approx(1.8)
    r = positive_balanced_truncation(reis.discrete_copy(), 1)
    assert positive_form(r.reduced).transfer(1.0).real.item() == pytest.approx(2.0)
