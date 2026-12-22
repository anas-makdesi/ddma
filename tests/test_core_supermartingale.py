"""Bounds on averages and on the largest value along a run (wave 6, core thread 6, R-0107)."""

import numpy as np
import pytest

from ddma import core

R1 = core.Box([-10.0], [10.0])
NO_U = core.Box(np.zeros(0), np.zeros(0))


def scalar(a, f=0.0, g=0.0, **kw):
    return core.LinearJumpDiffusion(
        A=[[a]], F=[[[f]]], G=[[g]], state_space=R1, input_space=NO_U, **kw
    )


# ---------------------------------------------------------------- the formulas


def test_mean_bound_is_exact_for_the_ornstein_uhlenbeck_process():
    # dx = -x dt + g dB, V = x^2: LV = -2 V + g^2, with equality
    s = scalar(-1.0, g=0.7)
    D = core.quadratic_condition(s, [[1.0]])
    assert D.kappa == pytest.approx(2.0) and D.c == pytest.approx(0.49) and D.gain == 1.0
    for t in (0.0, 0.3, 2.0):
        m, P = s.moments([2.0], t)
        assert D.mean(4.0, t) == pytest.approx(m[0] ** 2 + P[0, 0])
        assert D.output_moment(4.0, t) == pytest.approx(np.sqrt(m[0] ** 2 + P[0, 0]))
    assert D.mean(4.0) == 4.0 and D.mean(0.0) == pytest.approx(0.245)


def test_the_constants_of_zamani_2014_are_too_small():
    """R-0107, item 4. (1) dx = (-x + u) dt with inputs u and u' from one start: V = (x - x')^2
    obeys LV <= -V + (u - u')^2 and exceeds (u - u')^2 / e. (2) With noise s x dB the distance
    to the noise-free system does not vanish."""
    t = np.linspace(0, 8, 101)
    V = (1 - np.exp(-t)) ** 2  # u - u' = 1
    assert np.any(V > 1 / np.e)
    assert np.all(V <= core.mean_bound(0.0, 1.0, 1.0, t))
    s = 0.5
    system = core.LinearJumpDiffusion(
        A=[[-1.0]], B=[[1.0]], F=[[[s]]], state_space=R1, input_space=core.Box([-1.0], [1.0])
    )
    _, P = system.moments([0.0], 40.0, u=[1.0])
    assert P[0, 0] == pytest.approx(s**2 / (2 - s**2))


def test_exceedance_bound_formulas():
    b = core.exceedance_bound
    assert b(1.0, 4.0, 0.0, 0.0) == 0.25  # all times
    assert b(1.0, 4.0, 1.0, 0.5) == 1.0  # noise that does not die out, all times
    assert b(1.0, 4.0, 0.0, 0.5, 2.0) == pytest.approx(0.5)  # (v0 + c T) / level
    assert b(1.0, 4.0, 1.0, 0.5, 2.0) == pytest.approx(1 - 0.75 * np.exp(-0.25))
    low = (np.exp(-2.0) + (1 - np.exp(-2.0)) * 8.0) / 4.0
    assert b(1.0, 4.0, 1.0, 8.0, 2.0) == min(low, 1.0)
    assert b(0.1, 4.0, 1.0, 5.0, 0.2) == pytest.approx(
        (0.1 * np.exp(-0.2) + 5 * (1 - np.exp(-0.2))) / 4
    )
    # the two forms agree at level = c / kappa, and the limit kappa -> 0 is continuous
    assert b(1.0, 4.0, 0.5, 2.0, 0.3) == pytest.approx(b(1.0, 4.0, 0.5 - 1e-9, 2.0, 0.3))
    assert b(1.0, 4.0, 1e-9, 0.5, 2.0) == pytest.approx(0.5)
    # a start above the level
    assert b(5.0, 4.0, 1.0, 0.5, 2.0) == 1.0
    # monotone in every argument that makes things worse
    T = np.linspace(0, 5, 30)
    values = np.array([b(1.0, 4.0, 1.0, 0.5, x) for x in T])
    assert values[0] == 0.25 and np.all(np.diff(values) > 0)
    assert np.all(np.diff(b(1.0, np.linspace(0.1, 9, 50), 1.0, 0.5, 2.0)) <= 1e-15)


def test_exceedance_bound_is_attained():
    """The bound for all times is exact for dx = a x dt + f x dB with a = -f^2 / 2: then
    kappa = 0 for V = x^2, and Pr[sup x >= l] = (x0 / l)^(1 - 2a/f^2) = (x0 / l)^2 (the
    largest value of a Brownian motion with drift is exponential)."""
    f = 0.8
    D = core.quadratic_condition(scalar(-(f**2) / 2, f=f), [[1.0]])
    assert D.kappa == pytest.approx(0.0, abs=1e-10) and D.c == 0.0
    assert D.output_exceedance(1.0, 2.0) == pytest.approx((1 / 2) ** 2)


@pytest.mark.parametrize("v0, level, T", [(0.0, 1.5, 1.0), (0.25, 1.2, 2.0), (0.0, 0.5, 0.3)])
def test_simulated_runs_respect_the_bound(v0, level, T):
    s = scalar(-1.0, f=0.4, g=0.5)
    D = core.quadratic_condition(s, [[1.0]])
    _, X = s.simulate(np.random.default_rng(1), [np.sqrt(v0)], T, 300, runs=20000)
    seen = np.mean(np.max(np.abs(X[:, :, 0]), axis=0) >= level)
    bound = D.output_exceedance(v0, level, T)
    assert 0 < seen <= bound + 0.01
    assert bound < 1


def test_bad_numbers_are_refused():
    with pytest.raises(ValueError, match="kappa"):
        core.mean_bound(1.0, -1.0, 0.0)
    with pytest.raises(ValueError, match="v0"):
        core.exceedance_bound(-1.0, 1.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="level"):
        core.exceedance_bound(1.0, 0.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="gain"):
        core.DriftCondition(1.0, gain=-1.0)
    with pytest.raises(TypeError, match="gain"):
        core.DriftCondition(1.0).output_moment(1.0)
    with pytest.raises(TypeError, match="no function V"):
        core.DriftCondition(1.0).start([1.0])


# ---------------------------------------------------------------- linear systems


def random_system(rng, affine):
    n = 3
    A = rng.normal(size=(n, n))
    A -= (np.linalg.eigvalsh(A + A.T).max() / 2 + 1.0) * np.eye(n)
    F, R = 0.3 * rng.normal(size=(2, n, n)), 0.2 * rng.normal(size=(n, n))
    return core.LinearJumpDiffusion(
        A=A,
        B=np.ones((n, 1)),
        F=F,
        G=0.3 * rng.normal(size=(n, 2)) if affine else None,
        C=rng.normal(size=(2, n)),
        c=rng.normal(size=n) if affine else None,
        jumps=[core.LinearJump(0.4, R, rng.normal(size=n) if affine else None)],
        state_space=core.Box(-5 * np.ones(n), 5 * np.ones(n)),
        input_space=core.Box([-1.0], [1.0]),
    )


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("affine", [False, True])
def test_quadratic_condition_holds_and_is_tight(seed, affine):
    rng = np.random.default_rng(seed)
    s, u = random_system(rng, affine), [0.7 if affine else 0.0]
    M = np.eye(3) + 0.1 * np.ones((3, 3))
    D = core.quadratic_condition(s, M, u=u)
    check = core.check_drift(s, D, rng, 4000, inputs=u)
    assert not check.refuted and check.smallest_V >= 0 and check.output_excess <= 1e-9
    # a slightly smaller c or a larger kappa is false: the numbers are the best ones
    X = 20 * rng.normal(size=(200000, 3)) if not affine else None
    if affine:
        Q = np.array([[_second(s, D, i, j, u) for j in range(3)] for i in range(3)])
        q = np.array([_first(s, D, i, u) for i in range(3)])
        X = -0.5 * np.linalg.solve(Q, q)[None]  # the maximiser of LV + kappa V
        assert s.generator(D.V, X[0], u) + D.kappa * D.V(X)[0] == pytest.approx(D.c, rel=1e-6)
    else:
        assert D.c == 0
        rate = np.max(s.generator(D.V, X, u) / D.V(X))
        assert -D.kappa - 0.05 < rate <= -D.kappa + 1e-9


def test_quadratic_condition_covers_every_input_and_disturbance():
    s = core.LinearJumpDiffusion(
        A=[[-1.0, 0.2], [0.0, -2.0]],
        B=[[1.0], [0.0]],
        E=[[1.0, 0.0], [0.0, 1.0]],
        G=[[0.1], [0.0]],
        state_space=core.Box([-9, -9], [9, 9]),
        input_space=core.Box([-1.0], [1.0]),
        disturbance=core.Box([-5.0, 0.0], [5.0, 1.0]),
    )
    with pytest.raises(ValueError, match="input u"):
        core.quadratic_condition(s, np.eye(2))
    D = core.quadratic_condition(s, np.eye(2), u=s.input_space)
    rng = np.random.default_rng(0)
    assert not core.check_drift(s, D, rng, 20000).refuted
    values = [core.quadratic_condition(s, np.eye(2), u=[1.0], w=w).c
              for w in ([5.0, 1.0], [5.0, 0.0], [-5.0, 1.0])]  # fmt: skip
    assert D.c == pytest.approx(max(values))
    # the signal w = (5, 1), u = 1 for ever stays inside the bound
    m, P = s.moments([0.0, 0.0], 30.0, u=[1.0], w=[5.0, 1.0])
    assert m @ m + np.trace(P) <= D.mean(0.0)
    with pytest.raises(ValueError, match="bounded"):
        core.quadratic_condition(s, np.eye(2), u=core.Box([-np.inf], [0.0]))


def test_rounding_in_the_constant_part_does_not_cost_the_bound_for_all_times():
    s = core.LinearJumpDiffusion(
        A=[[-1.0]], B=[[1.0]], F=[[[0.5]]], c=[-0.3], state_space=R1, input_space=R1
    )
    D = core.quadratic_condition(s, [[1.0]], u=[0.1 * 3])
    assert D.c == 0.0 and D.kappa == pytest.approx(1.75)
    assert D.output_exceedance(1.0, 2.0) == pytest.approx(0.25)


def _h(s, D, x, u):
    return s.generator(D.V, x, u) + D.kappa * D.V(x[None])[0]


def _second(s, D, i, j, u):
    e = np.eye(3)
    f = [_h(s, D, x, u) for x in (e[i] + e[j], e[i], e[j], np.zeros(3))]
    return (f[0] - f[1] - f[2] + f[3]) / 2


def _first(s, D, i, u):
    e = np.eye(3)[i]
    return (_h(s, D, e, u) - _h(s, D, -e, u)) / 2


def test_quadratic_condition_refuses_what_it_cannot_bound():
    with pytest.raises(ValueError, match="does not decrease"):
        core.quadratic_condition(scalar(1.0, g=1.0), [[1.0]])
    with pytest.raises(ValueError, match="positive definite"):
        core.quadratic_condition(scalar(-1.0, g=1.0), [[0.0]])
    with pytest.raises(ValueError, match="kappa must lie"):
        core.quadratic_condition(scalar(-1.0, g=1.0), [[1.0]], kappa=2.5)
    with pytest.raises(ValueError, match="dimension"):
        core.quadratic_condition(scalar(-1.0, g=1.0), np.eye(2))
    own = scalar(-1.0, g=1.0, output_map=lambda x: 10 * x)
    D = core.quadratic_condition(own, [[1.0]])  # C x is not its output
    with pytest.raises(TypeError, match="gain"):
        D.average_output(0.0)
    with pytest.raises(TypeError, match="LinearJumpDiffusion"):
        core.quadratic_condition(object(), [[1.0]])


def test_output_gain_is_the_condition_of_julius_and_pappas():
    M, C = np.array([[2.0, 0.5], [0.5, 1.0]]), np.array([[1.0, 0.3]])
    g = core.output_gain(M, C)
    w = np.linalg.eigvalsh(g * M - C.T @ C)
    assert w[0] == pytest.approx(0.0, abs=1e-12) and w[1] > 0


# ---------------------------------------------------------------- the gap between two systems


def test_gap_between_a_system_and_its_reduction():
    """Two states, the second small and fast, against the first state alone."""
    full = core.LinearJumpDiffusion(
        A=[[-1.0, 0.1], [0.0, -5.0]],
        F=[[[0.3, 0.0], [0.0, 0.3]]],
        C=[[1.0, 0.1]],
        jumps=[core.LinearJump(0.5, -0.3 * np.eye(2))],
        state_space=core.Box([-2, -2], [2, 2]),
        input_space=NO_U,
    )
    small = core.LinearJumpDiffusion(
        A=[[-1.0]],
        F=[[[0.3]]],
        jumps=[core.LinearJump(0.5, [[-0.3]])],
        state_space=core.Box([-2], [2]),
        input_space=NO_U,
    )
    J = core.joint_system(full, small)
    H = np.array([[1.0, 0.1, -1.0]])
    M = H.T @ H + np.diag([0.0, 0.05, 0.0]) + 1e-4 * np.eye(3)
    D = core.quadratic_condition(J, M)
    x0 = [1.0, 1.0, 1.0]
    v0 = D.start(x0)
    g = D.largest_output(v0, 0.6)
    assert g.claim.kind == "largest_output" and g.claim.horizon is None
    assert g.time_scope.kind == "all_times" and g.status == "published"
    assert 0 < g.claim.probability < 0.5
    _, X = J.simulate(np.random.default_rng(2), x0, 4.0, 800, runs=5000)
    gap = np.abs(J.output_map(X.reshape(-1, 3))).reshape(801, 5000)
    assert np.mean(gap.max(axis=0) >= 0.6) <= g.claim.probability
    m = D.average_output(v0)
    assert m.claim.kind == "output_moment" and m.claim.time is None
    assert np.all(np.sqrt(np.mean(gap**2, axis=1)) <= m.claim.value)
    later = D.average_output(v0, 2.0)
    assert later.claim.value < m.claim.value
    assert np.sqrt(np.mean(gap[400] ** 2)) <= later.claim.value
    for one in (g, m):
        assert one.to_dict()["claim"]["kind"] == one.claim.kind
        assert {a.name for a in one.assumptions} == {"solution_exists", "system_matrices"}


# ---------------------------------------------------------------- looking for counterexamples


def test_check_drift_finds_a_false_condition():
    s = core.JumpDiffusionSystem(
        lambda x, u, w: -x + u,
        R1,
        core.Box([-1.0], [1.0]),
        diffusion=lambda x, u, w: 0.5 * np.cos(x)[:, :, None],
        n_brownian=1,
    )
    rng = np.random.default_rng(0)
    V = core.Quadratic([[1.0]])  # LV = -2x^2 + 2xu + cos^2(x)/4 <= -x^2 + 1.25
    good = core.DriftCondition(1.0, 1.25, V, gain=1.0)
    assert not core.check_drift(s, good, rng).refuted
    # the same with numerical derivatives
    assert not core.check_drift(s, core.DriftCondition(1.0, 1.25, lambda x: x[:, 0] ** 2), rng,
                                tolerance=1e-4).refuted  # fmt: skip
    bad = core.check_drift(s, core.DriftCondition(1.0, 1.0, V, gain=1.0), rng)
    assert bad.refuted and bad.worst > 0
    assert s.generator(V, bad.x, bad.u) + V(bad.x[None])[0] - 1.0 == pytest.approx(bad.worst)
    # a feedback helps: u = -x gives LV <= -4 V + 1/4
    fb = core.DriftCondition(4.0, 0.25, V)
    assert core.check_drift(s, fb, rng).refuted
    assert not core.check_drift(s, fb, rng, inputs=lambda X: -X).refuted
    # a gain that is too small
    assert core.check_drift(s, core.DriftCondition(1.0, 1.25, V, gain=0.5), rng).refuted
    with pytest.raises(TypeError, match="no function V"):
        core.check_drift(s, core.DriftCondition(1.0), rng)
