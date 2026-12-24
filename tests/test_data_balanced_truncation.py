"""Balanced truncation from noisy data (``ddma.methods.data_balanced_truncation``, theory register
R-0170; Burohman, Besselink, Scherpen, Camlibel 2023)."""

import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ddma.core import Box, FiniteSet
from ddma.core.statespace import LinearSystem
from ddma.core.timedomain import ContinuousTime
from ddma.numerics.certificates import CertificateError

pytest.importorskip("cvxpy")

from ddma.methods import data_balanced_truncation as dbt  # noqa: E402
from ddma.methods.data_balanced_truncation import (  # noqa: E402
    ReducedPlanController,
    common_gramians,
    consistent_linear_systems,
    data_balanced_truncation,
)
from ddma.methods.reduction import balanced_truncation, hankel_singular_values  # noqa: E402

A = np.array([[0.8, 0.2, 0.0], [0.0, 0.5, 0.3], [0.1, 0.0, -0.3]])
B = np.array([[1.0, 0.0], [0.5, 1.0], [0.0, 0.7]])
C = np.array([[1.0, 0.0, 0.2]])
D = np.array([[0.1, 0.0]])
TRUE = np.block([[A, B], [C, D]])
T = 60
EPS = 0.02  # every noise vector (w, z) has norm at most EPS


def _record(rng, eps=EPS, samples=T):
    X, U = rng.uniform(-1, 1, (samples, 3)), rng.uniform(-1, 1, (samples, 2))
    E = rng.normal(size=(samples, 4))
    E *= eps * rng.uniform(0, 1, (samples, 1)) / np.linalg.norm(E, axis=1, keepdims=True)
    Z = np.hstack([X, U]) @ TRUE.T + E
    return X, U, Z[:, :3], Z[:, 3:]


@pytest.fixture(scope="module")
def data():
    return consistent_linear_systems(*_record(np.random.default_rng(0)), noise_energy=T * EPS**2)


@pytest.fixture(scope="module")
def model(data):
    return data_balanced_truncation(data, 1)


def _distance(S, R, points=800):
    z = np.exp(1j * np.linspace(0, np.pi, points))

    def response(M):
        k = M.shape[0] - 1
        a, b, c, d = M[:k, :k], M[:k, k:], M[k:, :k], M[k:, k:]
        return c @ np.linalg.solve(z[:, None, None] * np.eye(k) - a, b[None] + 0j) + d

    return np.linalg.norm(response(S) - response(R), 2, axis=(1, 2)).max()


# ---------------------------------------------------------------- the sets


def _qmi(data):
    """The matrix N of the source, eq. (9), rebuilt from the ellipsoid."""
    Fi = np.linalg.inv(data.F)
    S = data.center
    return np.block([[data.G - S @ Fi @ S.T, S @ Fi], [Fi @ S.T, -Fi]])


def test_consistent_set_is_the_quadratic_inequality_of_the_source():
    rng = np.random.default_rng(3)
    X, U, Xn, Y = _record(rng)
    data = consistent_linear_systems(X, U, Xn, Y, noise_energy=T * EPS**2)
    left = np.block([[np.eye(4), np.hstack([Xn, Y]).T], [np.zeros((5, 4)), -np.hstack([X, U]).T]])
    Phi = np.diag(np.r_[np.full(4, T * EPS**2), -np.ones(T)])
    np.testing.assert_allclose(_qmi(data), left @ Phi @ left.T, atol=1e-9)
    assert data.contains(TRUE)
    for S in data.sample(rng, 5):
        stack = np.vstack([np.eye(4), S.T])
        low = np.linalg.eigvalsh(stack.T @ _qmi(data) @ stack)
        assert abs(low).max() < 1e-7  # on the boundary
        assert not data.contains(data.center + 1.01 * (S - data.center))


def test_general_noise_model():
    rng = np.random.default_rng(4)
    X, U, Xn, Y = _record(rng)
    e0 = rng.normal(size=(T, 4)) * 0.1  # a known offset and unequal weights of the samples
    q = rng.uniform(0.5, 2.0, T)
    Phi22 = -np.diag(q)
    Phi12 = (e0 * q[:, None]).T
    Phi11 = T * 2 * EPS**2 * np.eye(4) - Phi12 @ e0
    off = consistent_linear_systems(
        X, U, Xn + e0[:, :3], Y + e0[:, 3:], noise_model=(Phi11, Phi12, Phi22)
    )
    r = np.sqrt(q)[:, None]
    plain = consistent_linear_systems(X * r, U * r, Xn * r, Y * r, noise_energy=T * 2 * EPS**2)
    for a in ("center", "G", "F"):
        np.testing.assert_allclose(getattr(off, a), getattr(plain, a), atol=1e-10)
    assert off.contains(TRUE)
    with pytest.raises(ValueError, match="negative definite"):
        consistent_linear_systems(X, U, Xn, Y, noise_model=(Phi11, Phi12, -Phi22))


def test_projection_is_the_set_of_projected_systems(data, model):
    """Theorem 1: same support function in every direction, so the two convex sets agree."""
    rng = np.random.default_rng(5)
    small, L = model.reduced_set, dbt._with_identity(model.W, 1)
    R = dbt._with_identity(model.V, 2)
    for _ in range(20):
        M = rng.normal(size=small.center.shape)
        full = L @ M @ R.T  # <M, L^T S R> = <L M R^T, S>

        def support(d, N):
            s = dbt._root(d.G) @ N @ dbt._root(d.F)
            return np.sum(N * d.center) + np.linalg.svd(s, compute_uv=False).sum()

        assert support(small, M) == pytest.approx(support(data, full), rel=1e-9)
    for S in data.sample(rng, 10):
        assert small.contains(L.T @ S @ R)
    with pytest.raises(ValueError, match="identity"):
        data.project(model.W, 2 * model.V)


# ---------------------------------------------------------------- Gramians


def test_common_gramians_hold_for_every_member(data):
    P, Q = common_gramians(data)
    rng = np.random.default_rng(6)
    for S in [TRUE, *data.sample(rng, 200)]:
        a, b, c, _ = data.split(S)
        assert np.linalg.eigvalsh(P - a @ P @ a.T - b @ b.T)[0] > 0
        assert np.linalg.eigvalsh(Q - a.T @ Q @ a - c.T @ c)[0] > 0
    # LMIs (14) and (15) of the source for some multiplier
    N = _qmi(data)
    I3, zeros = np.eye(3), np.zeros
    pick = np.vstack(
        [np.hstack([I3, zeros((3, 5))]), zeros((1, 8)), np.hstack([zeros((5, 3)), np.eye(5)])]
    )
    N_c = pick.T @ N @ pick
    J1 = np.block([[zeros((5, 4)), -np.eye(5)], [np.eye(4), zeros((4, 5))]])
    J2 = np.block([[zeros((4, 5)), -np.eye(4)], [np.eye(5), zeros((5, 4))]])
    dual = J1 @ np.linalg.inv(N) @ J2
    pick = np.vstack(
        [np.hstack([I3, zeros((3, 4))]), zeros((2, 7)), np.hstack([zeros((4, 3)), np.eye(4)])]
    )
    N_o = pick.T @ dual @ pick

    def feasible(G, extra, M):
        target = np.zeros((6 + extra, 6 + extra))
        target[:3, :3], target[3:6, 3:6] = G, -G
        target[6:, 6:] = -np.eye(extra)

        def low(logt):  # convex in the multiplier, so the golden section finds the best one
            return -np.linalg.eigvalsh(target - np.exp(logt) * M)[0]

        return -dbt._golden(low, np.log(1e-4), np.log(1e6), 80)[1]

    assert feasible(P, 2, N_c) > 0
    assert feasible(Q, 1, N_o) > 0


def test_values_bound_the_true_ones_and_approach_them():
    rng = np.random.default_rng(7)
    whole = [Box(np.full(k, -np.inf), np.full(k, np.inf)) for k in (3, 2)]
    system = LinearSystem(A=A, B=B, C=C, D=D, state_space=whole[0], input_space=whole[1])
    true = hankel_singular_values(system)
    gaps = []
    for eps in (0.02, 0.002, 0.0):
        d = consistent_linear_systems(*_record(rng, eps), noise_energy=T * eps**2)
        m = data_balanced_truncation(d, 1)
        assert np.all(m.hsv >= true * (1 - 1e-5))
        gaps.append(np.max(m.hsv - true))
    assert gaps[0] > gaps[1] > gaps[2]
    # exact data: the model-based truncation
    assert d.matrices.exact and gaps[2] < 1e-3
    bt = balanced_truncation(system, 1).reduced
    ref = _distance(TRUE, np.block([[bt.A, bt.B], [bt.C, bt.D]]))
    assert _distance(TRUE, m.reduced_set.center) == pytest.approx(ref, rel=1e-2)
    assert m.error_bound() == pytest.approx(_distance(TRUE, m.reduced_set.center), rel=1e-3)


def test_uninformative_data_are_refused():
    rng = np.random.default_rng(8)
    X, U, Xn, Y = _record(rng, 0.3)
    d = consistent_linear_systems(X, U, Xn, Y, noise_energy=T * 0.6**2)
    with pytest.raises(CertificateError, match="not informative"):
        common_gramians(d)
    with pytest.raises(ValueError, match="linearly independent"):
        consistent_linear_systems(X, 0 * U, Xn, Y, noise_energy=1.0)
    with pytest.raises(ValueError, match="too small"):
        consistent_linear_systems(X, U, Xn, Y, noise_energy=1e-6)
    with pytest.raises(ValueError, match="either"):
        consistent_linear_systems(X, U, Xn, Y)


def test_membership_with_rows_of_different_size():
    rng = np.random.default_rng(2)
    X, U = rng.normal(size=(50, 2)), rng.normal(size=(50, 1))
    A2, B2, C2 = np.diag([0.5, 0.3]), np.ones((2, 1)), np.eye(2)[1:]
    data = consistent_linear_systems(
        X, U, X @ A2.T + U @ B2.T, X @ C2.T, noise_energy=np.diag([1e6, 1e-2, 0.0])
    )
    S = np.block([[A2, B2], [C2, np.zeros((1, 1))]])
    assert data.contains(S, 1e-6)
    for row, step in ((1, 0.1), (2, 1e-3)):  # far outside the budgets 1e-2 and 0
        off = S.copy()
        off[row, 0] += step
        assert not data.contains(off, 1e-6)

    small = np.array([[1.0, 1.0], [1e-6, 0.0], [0.0, 0.0]])  # small and empty rows, exact data
    exact = consistent_linear_systems(X, U, X @ A2.T + U @ B2.T, X @ small.T, noise_energy=0)
    S = np.block([[A2, B2], [small, np.zeros((3, 1))]])
    assert exact.contains(S)
    for row in (3, 4):
        off = S.copy()
        off[row, 0] += 1e-6
        assert not exact.contains(off)


def test_units_of_inputs_and_outputs():
    rng = np.random.default_rng(4)
    X, U, Xn, Y = _record(rng)
    noise = T * EPS**2 * np.eye(4)
    ref = data_balanced_truncation(consistent_linear_systems(X, U, Xn, Y, noise_energy=noise), 1)
    s = np.diag([1.0, 1.0, 1.0, 1e-5])
    scaled = data_balanced_truncation(
        consistent_linear_systems(X, U * 1e5, Xn, Y * 1e-5, noise_energy=s @ noise @ s), 1
    )
    box = Box([-1.0] * 3, [1.0] * 3)
    peaks = [
        m.peak_error_bound(box, Box([-s] * 2, [s] * 2)).by_storage[0] * s
        for m, s in ((ref, 1.0), (scaled, 1e5))
    ]
    assert peaks[1] == pytest.approx(peaks[0], rel=0.02)
    np.testing.assert_allclose(scaled.hsv * 1e10, ref.hsv, rtol=1e-3)
    assert scaled.error_bound() * 1e10 == pytest.approx(ref.error_bound(), rel=1e-2)


def test_slow_systems_have_output_bounds():
    rng = np.random.default_rng(3)
    X, U = rng.normal(size=(200, 2)), rng.normal(size=(200, 1))
    A2, B2, C2 = np.array([[0.998, 0.001], [0.0, 0.9]]), np.array([[0.01], [0.1]]), np.eye(2)[:1]
    W = 1e-5 * rng.uniform(-1, 1, (200, 2))
    noise = np.diag([200 * 1e-10] * 2 + [0.0])
    data = consistent_linear_systems(
        X, U, X @ A2.T + U @ B2.T + W, X @ C2.T, noise_energy=2 * noise
    )
    model = data_balanced_truncation(data, 1)
    X0, box = Box([-1.0] * 2, [1.0] * 2), Box([-1.0], [1.0])
    lo, hi = model.output_error_range(X0, box, 30)
    peak = model.peak_error_bound(X0, box)
    assert np.all(hi < 1) and peak.by_parts[0] < 5 and np.isfinite(peak.by_storage[0])


def test_a_state_that_no_output_sees():
    rng = np.random.default_rng(1)
    X, U = rng.normal(size=(20, 2)), rng.normal(size=(20, 1))
    A2, B2 = np.array([[0.5, 0.2], [0.0, 0.3]]), np.array([[1.0], [0.5]])
    for C2 in ([[1.0, 1.0]], [[0.0, 1.0]]):
        data = consistent_linear_systems(
            X, U, X @ A2.T + U @ B2.T, X @ np.array(C2).T, noise_energy=0
        )
        model = data_balanced_truncation(data, 1)
        assert model.hsv[1] < 0.01 and model.error_bound() < 0.02


def test_given_gramians_are_checked(data):
    P, Q = common_gramians(data)
    assert data_balanced_truncation(data, 2, gramians=(P, Q)).order == 2
    with pytest.raises(CertificateError):
        data_balanced_truncation(data, 2, gramians=(0.9 * P, Q))
    with pytest.raises(ValueError, match="order"):
        data_balanced_truncation(data, 3)


# ---------------------------------------------------------------- H-infinity bounds


def test_error_bounds_cover_members(data, model):
    rng = np.random.default_rng(9)
    g0, g = model.error_bound(), model.uniform_error_bound()
    assert g0 < g
    small = model.reduced_set
    for S in [TRUE, *data.sample(rng, 60)]:
        a = data.split(S)[0]
        assert np.max(np.abs(np.linalg.eigvals(a))) < 1
        assert _distance(S, small.center) < g0
        own = dbt._with_identity(model.W, 1).T @ S @ dbt._with_identity(model.V, 2)
        assert _distance(S, own) <= model.pair_bound()
        for R in small.sample(rng, 3):
            assert _distance(S, R) < g
    assert _distance(TRUE, small.center) > 0.3 * g0  # not far off here
    r = model.reduced
    assert model.error_bound((r.A, r.B, r.C, r.D)) == pytest.approx(g0, rel=1e-9)


def test_programs_agree_with_the_printed_inequalities(data, model):
    """(21) and (16) of the source, built as printed, hold for ddma's storage matrices at a
    slightly larger bound (and fail at a clearly smaller one, whatever the multiplier)."""
    bal, n, r, p, m = model._balanced, 3, 1, 1, 2
    N, Nr = _qmi(bal), _qmi(model.reduced_set)
    a0, b0, c0, d0 = model.reduced_set.split(model.reduced_set.center)

    def diag(*blocks):
        size = [len(b) for b in blocks]
        out, at = np.zeros((sum(size), sum(size))), 0
        for b in blocks:
            out[at : at + len(b), at : at + len(b)] = b
            at += len(b)
        return out

    g0, K = dbt._GainProgram(bal, model.reduced_set.center).bound()

    def printed_21(gamma, K, delta):
        q = gamma**-2
        K11, K12, K22 = K[:n, :n], K[:n, n:], K[n:, n:]
        one = np.zeros((n + p + n + m, n + p + n + m))
        one[:n, :n] = K11
        y, x, u = slice(n, n + p), slice(n + p, 2 * n + p), slice(2 * n + p, 2 * n + p + m)
        one[y, y] = np.eye(p) - c0 @ K22 @ c0.T - q * d0 @ d0.T
        one[y, x], one[x, y] = c0 @ K12.T, (c0 @ K12.T).T
        one[y, u], one[u, y] = q * d0, q * d0.T
        one[x, x], one[u, u] = -K11, -q * np.eye(m)
        two = np.vstack([K12, c0 @ K22 @ a0.T + q * d0 @ b0.T, -K12 @ a0.T, -q * b0.T])
        three = K22 - a0 @ K22 @ a0.T - q * b0 @ b0.T
        big = np.block([[one - delta * N, two], [two.T, three]])
        return np.linalg.eigvalsh(big)[0]

    grid = np.geomspace(1e-4, 1e6, 3001)
    up = 1.02 * g0
    assert max(printed_21(up, 1.0001 * K / up**2, t) for t in grid) > 0
    assert max(printed_21(0.97 * g0, K / g0**2, t) for t in grid) < 0

    program = dbt._GainProgram(bal, model.reduced_set.center, model.reduced_set)
    K, mult = program.propose()
    g = program.gain(K, mult)
    up = 1.02 * g
    K = 1.0001 * K / up**2
    q = up**-2
    delta, eta = (1.0001 * t / up**2 for t in mult)
    K11, K12, K22 = K[:n, :n], K[:n, n:], K[n:, n:]

    def printed_16(mu):
        one = diag(K11, (0.5 - mu) * np.eye(p), -K11, -q * np.eye(m)) - delta * N
        three = diag(K22, (0.5 - mu) * np.eye(p), -K22, -q * np.eye(m)) - eta * Nr
        two = np.zeros((len(one), len(three)))
        two[:n, :r] = K12
        two[n : n + p, r : r + p] = -mu * np.eye(p)
        two[n + p : 2 * n + p, r + p : 2 * r + p] = -K12
        two[2 * n + p :, 2 * r + p :] = -q * np.eye(m)
        return np.linalg.eigvalsh(np.block([[one, two], [two.T, three]]))[0]

    assert max(printed_16(-t) for t in np.geomspace(1e-3, 1e8, 3001)) > 0


def test_only_if_of_theorem_3_and_proposition_3_is_false():
    """One uncertain entry: the programs give 11.4, the largest distance is below 0.95."""
    S = np.array([[-0.3, -0.3, 1.5], [1.1, 0.8, -0.8], [0.1, 0.1, 0.0]])
    H = np.diag([1.0, 1e3, 1e3])
    Z = (S @ H).T
    d = consistent_linear_systems(
        H[:2].T, H[2:].T, Z[:, :2], Z[:, 2:], noise_energy=np.diag([0.64, 1e-6, 1e-6])
    )
    m = data_balanced_truncation(d, 1)
    assert m.error_bound() == pytest.approx(11.367, abs=0.02)
    assert m.uniform_error_bound() == pytest.approx(11.455, abs=0.02)
    one, red = np.diag([1.0, 0, 0]), m.reduced_set
    width = np.sqrt(red.G[0, 0] * red.F[0, 0])
    rng = np.random.default_rng(0)
    members = [S + 0.8 * t * one for t in np.linspace(-1, 1, 21)] + list(d.sample(rng, 20))
    others = [red.center + width * t * one[:2, :2] for t in (-1, -0.5, 0, 0.5, 1)]
    assert max(_distance(M, red.center) for M in members) < 0.9
    assert max(_distance(M, R) for M in members for R in others) < 0.95
    # no other way of solving the programs helps: with three members only, a common storage matrix
    # already needs this bound
    import cvxpy as cp

    K, g = cp.Variable((3, 3), symmetric=True), cp.Variable()
    cons, zero = [], np.zeros((3, 1))
    for t in (-0.8, 0.0, 0.8):
        a, b, c, e = d.split(S + t * one)
        M = dbt._error_rows((a, b, c, e), red.split(red.center), 2, 1, 1, 1)
        left = cp.bmat([[K, zero], [zero.T, g * np.eye(1)]])
        mid = cp.bmat([[K, zero], [zero.T, np.eye(1)]])
        cons.append(cp.bmat([[left, M @ mid], [mid @ M.T, mid]]) >> 0)
    cp.Problem(cp.Minimize(g), cons).solve(solver="CLARABEL")
    assert np.sqrt(g.value) > 11.3


# ---------------------------------------------------------------- output errors at single times


@pytest.mark.parametrize("noise", [None, 0.01])
def test_output_error_ranges_cover_runs(data, model, noise):
    rng = np.random.default_rng(10)
    X0, U = Box([0.1, -0.3, 0.0], [0.5, 0.2, 0.0]), Box([-1.0, 0.2], [0.5, 1.0])
    steps = 25
    lo, hi = model.output_error_range(X0, U, steps, noise)
    peak = model.peak_error_bound(X0, U, noise)
    assert lo.shape == hi.shape == (steps + 1, 1)
    r = model.reduced
    worst = 0.0
    corners = np.array([U.lo, U.hi])
    for S in [TRUE, *data.sample(rng, 80)]:
        a, b, c, d = data.split(S)
        x = np.where(rng.random(3) < 0.5, X0.lo, X0.hi)
        z = model.W.T @ x
        # inputs that push the last error up
        pull = [
            c @ np.linalg.matrix_power(a, k) @ b - r.C @ np.linalg.matrix_power(r.A, k) @ r.B
            for k in range(steps)
        ][::-1]
        for k in range(steps + 1):
            gain = pull[k][0] if k < steps else (d - r.D)[0]
            u = np.where(gain > 0, corners[1], corners[0])
            e = c @ x + d @ u - r.C @ z - r.D @ u
            assert lo[k] <= e <= hi[k]
            worst = max(worst, abs(e[0]))
            w = np.zeros(3)
            if noise:
                w = rng.normal(size=3)
                w *= noise / np.linalg.norm(w)
            x, z = a @ x + b @ u + w, r.A @ z + r.B @ u
    assert worst <= peak.epsilon[0] == pytest.approx(min(peak.by_parts, peak.by_storage)[0])
    assert np.isfinite(peak.by_storage[0]) and worst > 0.2 * peak.epsilon[0]


def test_abstraction_record(data, model):
    X0, U = Box([-0.1] * 3, [0.1] * 3), Box([-1.0, -1.0], [1.0, 1.0])
    ab = model.as_abstraction(X0, U)
    eps = model.peak_error_bound(X0, U).epsilon
    np.testing.assert_allclose(ab.relation.precision.epsilon, eps)
    assert ab.relation.two_sided and ab.abstract.n_x == 1
    assert "R-0030" in ab.guarantees[0].results
    with pytest.raises(ValueError, match="unknown"):
        ab.concrete.output_map(np.zeros((1, 3)))
    whole = Box(np.full(3, -np.inf), np.full(3, np.inf))
    real = LinearSystem(A=A, B=B, C=C, D=D, state_space=whole, input_space=U)
    assert model.as_abstraction(X0, U, system=real).concrete.n_x == 3
    noisy = LinearSystem(
        A=A, B=B, C=C, D=D, E=np.eye(3), state_space=whole, input_space=U,
        disturbance=Box([-1.0] * 3, [1.0] * 3),
    )  # fmt: skip
    with pytest.raises(ValueError, match="constant term"):
        model.as_abstraction(X0, U, system=replace(real, c=np.ones(3)))
    with pytest.raises(ValueError, match="input space"):
        model.as_abstraction(X0, Box([-2.0] * 2, [1.0] * 2), system=real)
    with pytest.raises(ValueError, match="discrete time"):
        model.as_abstraction(X0, U, system=replace(real, time=ContinuousTime()))
    with pytest.raises(ValueError, match="all of R"):
        model.as_abstraction(X0, U, system=replace(real, state_space=Box([-1.0] * 3, [1.0] * 3)))
    with pytest.raises(NotImplementedError, match="output map"):
        model.as_abstraction(X0, U, system=replace(real, C=None, D=None, output_map=np.square))
    with pytest.raises(ValueError, match="does not explain"):
        model.as_abstraction(X0, U, system=replace(real, A=0.9 * A))
    with pytest.raises(ValueError, match="without a disturbance"):
        model.as_abstraction(X0, U, system=noisy)
    with pytest.raises(ValueError, match="bounded box"):
        model.peak_error_bound(whole, U)
    with pytest.raises((ValueError, TypeError)):
        model.peak_error_bound(FiniteSet([0, 1]), U)


# ---------------------------------------------------------------- plans


def test_plans_hold_for_every_member():
    rng = np.random.default_rng(11)
    data = consistent_linear_systems(*_record(rng, 0.002), noise_energy=T * 0.002**2)
    model = data_balanced_truncation(data, 2)
    safe, U = Box([1.0], [2.4]), Box([-1.0, -1.0], [1.0, 1.0])
    ctrl = ReducedPlanController(model, safe, U, 8, run_noise=0.01)
    starts = rng.uniform(-0.5, 2.5, (40, 3))
    ok = ctrl.certified(starts)
    assert 0 < ok.sum() < 40
    for x0 in starts[ok][:5]:
        for S in data.sample(rng, 15):
            a, b, c, d = data.split(S)
            x, memory = x0.copy(), ctrl.start(x0)
            for _ in range(9):  # the input of step 8 acts on the last output (D is not 0)
                last, _ = ctrl.choose(x, memory)
                assert np.all(U.contains(last[None]))
                y = c @ x + d @ last
                assert safe.lo[0] <= y[0] <= safe.hi[0]
                w = rng.normal(size=3)
                x = a @ x + b @ last + 0.01 * w / np.linalg.norm(w)
                memory = ctrl.update(memory)
    assert ctrl.start(starts[~ok][0]) is None and ctrl.choose(None, None) == (None, None)


def test_constant_term_as_a_fixed_input():
    """An unknown constant term is one more input that is always 1."""
    rng = np.random.default_rng(12)
    c0 = np.array([0.3, 0.0, -0.2])
    X, U = rng.uniform(-1, 1, (T, 3)), rng.uniform(-1, 1, (T, 2))
    Xn = X @ A.T + U @ B.T + c0
    data = consistent_linear_systems(
        X, np.column_stack([U, np.ones(T)]), Xn, X @ C.T, noise_energy=0
    )
    model = data_balanced_truncation(data, 2)
    box = Box([-1.0, -1.0, 1.0], [1.0, 1.0, 1.0])
    ctrl = ReducedPlanController(model, Box([0.5], [1.5]), box, 6, constant=1)
    x = np.array([1.0, 0.5, 0.0])
    memory = ctrl.start(x)
    assert memory is not None
    for _ in range(6):
        u, _ = ctrl.choose(x, memory)
        assert u.shape == (2,)
        x, memory = A @ x + B @ u + c0, ctrl.update(memory)
        assert 0.5 <= (C @ x)[0] <= 1.5


def test_the_paper_example():
    """Section V of the source, one recording with noise 0.002."""
    path = Path(__file__).resolve().parents[1] / "reproductions" / "tac2023_burohman.py"
    spec = importlib.util.spec_from_file_location("tac2023_burohman", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.misfit_of_figure_3(0.5) < 1e-3 and script.misfit_of_figure_3(1.0) > 0.5
    X, U, Xn, Y = script.record(0.002, 0)
    with pytest.raises(ValueError, match="too small"):  # the noise model as printed
        consistent_linear_systems(X, U, Xn, Y, noise_energy=1.35 * 0.002**2)
    data = consistent_linear_systems(X, U, Xn, Y, noise_energy=1.35 * 200 * 0.002**2)
    model = data_balanced_truncation(data, 3)
    err = script.distance(script.TRUE, model.reduced_set.center, 6)
    assert err == pytest.approx(0.04, abs=0.02)  # printed 0.04, 0.16, 0.32
    assert 0.1 < model.error_bound() < 0.7 and 0.15 < model.uniform_error_bound() < 1.0


def test_recipe(monkeypatch):
    from ddma.comparison import compare
    from ddma.methods import data_balanced_truncation_recipe as recipe

    names = [f"ddma.data_balanced_truncation.plan.k{k}" for k in (2, 4)]
    two, four = compare(benchmarks=["six_state_samari"], methods=names, preset="quick").runs
    assert two.status == four.status == "ok"
    assert two.metrics["certified_fraction"] == 0 and four.metrics["certified_fraction"] == 1
    assert four.metrics["largest_error"] == pytest.approx(0.138, rel=0.1)
    monkeypatch.setattr(recipe, "sdp_available", lambda: False)
    run = compare(benchmarks=["six_state_samari"], methods=names[:1], preset="quick").runs[0]
    assert run.status == "not_applicable" and "CVXPY" in run.message
