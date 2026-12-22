"""Random systems in continuous time (wave 6, core thread 6, R-0107): the records, exact
moments, the generator, sampling and two systems on shared noise."""

import dataclasses
import pickle

import numpy as np
import pytest

from ddma import core

R1 = core.Box([-10.0], [10.0])
R2 = core.Box([-10.0, -10.0], [10.0, 10.0])
NO_U = core.Box(np.zeros(0), np.zeros(0))


def scalar(a=-1.0, f=0.0, g=0.0, jumps=(), **kw):
    """dx = a x dt + (f x + g) dB + jumps."""
    kw = {"state_space": R1, "input_space": NO_U, **kw}
    return core.LinearJumpDiffusion(A=[[a]], F=[[[f]]], G=[[g]], jumps=jumps, **kw)


def two_state(**kw):
    return core.LinearJumpDiffusion(
        A=[[-1.0, 0.5], [-0.3, -0.8]],
        B=[[0.0], [1.0]],
        F=[[[0.2, 0.0], [0.1, 0.0]], [[0.0, 0.0], [0.0, 0.3]]],
        G=[[0.1, 0.0], [0.0, 0.2]],
        E=[[1.0], [0.0]],
        c=[0.05, -0.1],
        C=[[1.0, 0.5]],
        jumps=(core.LinearJump(0.5, [[-0.4, 0.0], [0.1, 0.0]], [0.2, 0.0]),),
        state_space=R2,
        input_space=core.Box([-1.0], [1.0]),
        disturbance=core.Box([-0.1], [0.1]),
        **kw,
    )


def as_functions(s):
    """The same system given by functions."""
    return core.JumpDiffusionSystem(
        lambda x, u, w: x @ s.A.T + u @ s.B.T + w @ s.E.T + s.c,
        s.state_space,
        s.input_space,
        diffusion=lambda x, u, w: np.stack(
            [x @ s.F[i].T + s.G[:, i] for i in range(s.n_brownian)], axis=2
        ),
        n_brownian=s.n_brownian,
        jumps=[core.Jump(j.rate, j.displacement) for j in s.jumps],
        disturbance=s.disturbance,
        output_map=lambda x: x @ s.C.T,
    )


# ---------------------------------------------------------------- known solutions


def test_moments_match_the_known_solutions():
    t = np.array([0.0, 0.3, 2.0])
    # Ornstein-Uhlenbeck: x(t) ~ N(e^{-t} x0, g^2 (1 - e^{-2t}) / 2)
    m, P = scalar(-1.0, g=0.7).moments([2.0], t)
    np.testing.assert_allclose(m[:, 0], 2 * np.exp(-t), rtol=1e-12)
    np.testing.assert_allclose(P[:, 0, 0], 0.49 * (1 - np.exp(-2 * t)) / 2, atol=1e-12)
    # noise and jumps proportional to the state: E x = x0 e^{(a + lam r) t},
    # E x^2 = x0^2 e^{(2a + f^2 + lam (2r + r^2)) t}
    a, f, lam, r = -0.4, 0.5, 0.8, -0.3
    m, P = scalar(a, f=f, jumps=[core.LinearJump(lam, [[r]])]).moments([1.5], t)
    np.testing.assert_allclose(m[:, 0], 1.5 * np.exp((a + lam * r) * t), rtol=1e-12)
    second = 2.25 * np.exp((2 * a + f**2 + lam * (2 * r + r**2)) * t)
    np.testing.assert_allclose(P[:, 0, 0] + m[:, 0] ** 2, second, rtol=1e-12)
    # a Poisson counter: mean and variance lam t
    count = core.LinearJumpDiffusion(
        A=[[0.0]], jumps=core.LinearJump(3.0, [[0.0]], [1.0]), state_space=R1, input_space=NO_U
    )
    m, P = count.moments([0.0], 2.0)
    np.testing.assert_allclose([m[0], P[0, 0]], [6.0, 6.0], rtol=1e-12)
    # a random start adds e^{2 a t} times its variance
    _, P = scalar(-1.0, g=0.7).moments([2.0], 0.3, cov0=[[0.5]])
    np.testing.assert_allclose(P, 0.49 * (1 - np.exp(-0.6)) / 2 + 0.5 * np.exp(-0.6), rtol=1e-12)


def test_simulated_averages_match_the_exact_moments():
    s, runs, u, w = two_state(), 40000, [0.5], [0.1]
    m, P = s.moments([1.0, -1.0], 1.0, u=u, w=w)
    for system in (s, as_functions(s)):
        rng = np.random.default_rng(3)
        _, X = system.simulate(rng, [1.0, -1.0], 1.0, 200, inputs=u, disturbances=w, runs=runs)
        err = 5 * np.sqrt(np.diag(P) / runs) + 5e-3  # sampling error, step error
        assert np.all(np.abs(X[-1].mean(axis=0) - m) < err)
        np.testing.assert_allclose(np.cov(X[-1].T), P, atol=0.02)


def test_moments_agree_with_the_generator():
    """The derivative of E V at t = 0 is LV(x0), for V = x'Mx."""
    s, V = two_state(), core.Quadratic([[2.0, 0.3], [0.3, 1.0]])
    x0, u, w, h = np.array([0.7, -0.4]), [0.5], [-0.1], 1e-5

    def mean_V(t):
        m, P = s.moments(x0, t, u=u, w=w)
        return float(V(m) + np.trace(V.M @ P))

    slope = (4 * mean_V(h) - mean_V(2 * h) - 3 * mean_V(0.0)) / (2 * h)
    assert s.generator(V, x0, u, w) == pytest.approx(slope, abs=1e-5)


# ---------------------------------------------------------------- generator


def test_generator_of_functions_and_of_matrices_agree():
    s = two_state()
    rng = np.random.default_rng(0)
    X, U, W = R2.sample(rng, 50), rng.uniform(-1, 1, (50, 1)), rng.uniform(-0.1, 0.1, (50, 1))
    V = core.Quadratic([[2.0, 0.3], [0.3, 1.0]])
    exact = s.generator(V, X, U, W)
    np.testing.assert_allclose(as_functions(s).generator(V, X, U, W), exact, rtol=1e-12)
    # without its own derivatives V is differentiated numerically
    np.testing.assert_allclose(s.generator(lambda x: V(x), X, U, W), exact, atol=1e-3)
    assert s.generator(V, X[0], U[0], W[0]) == pytest.approx(exact[0])


def test_generator_with_a_rate_that_depends_on_the_state():
    # L x^2 = 2 x (-x) + x^2 ((x - x/2)^2 - x^2) = -2 x^2 - 0.75 x^4
    s = core.JumpDiffusionSystem(
        lambda x, u, w: -x, R1, NO_U, jumps=[core.Jump(lambda x: x[:, 0] ** 2, lambda x: -x / 2)]
    )
    assert s.generator(core.Quadratic([[1.0]]), [2.0]) == pytest.approx(-8 - 12)
    assert s.n_brownian == 0 and s.diffusion_at([1.0]).shape == (1, 0)


# ---------------------------------------------------------------- sampling


def test_exact_sampling_is_a_discrete_time_random_system():
    s = core.LinearJumpDiffusion(
        A=[[-1.0, 0.5], [-0.3, -0.8]],
        B=[[0.0], [1.0]],
        G=[[0.1, 0.0], [0.05, 0.2]],
        C=[[1.0, 0.0]],
        state_space=R2,
        input_space=core.Box([-1.0], [1.0]),
        name="plant",
    )
    d = s.discretize(0.4)
    assert isinstance(d, core.StochasticSystem) and d.name == "plant"
    assert d.time.period == 0.4 and d.time.sampled_from.scheme == "exact"
    m, P = s.moments([1.0, -2.0], 0.4, u=[0.5])
    np.testing.assert_allclose(d.step([1.0, -2.0], [0.5], noise=[0.0, 0.0]), m, rtol=1e-12)
    np.testing.assert_allclose(d.law.cov, P, atol=1e-14)
    np.testing.assert_allclose(d.output_map(np.array([[3.0, 4.0]])), [[3.0]])
    assert d.output_space is None
    # two half periods are one period
    h = s.discretize(0.2)
    mid = h.step([1.0, -2.0], [0.5], noise=[0.0, 0.0])
    np.testing.assert_allclose(h.step(mid, [0.5], noise=[0.0, 0.0]), m, rtol=1e-12)


def test_sampled_scalar_system_gives_landing_probabilities():
    d = scalar(-1.0, g=0.7).discretize(0.5)
    assert core.has(d, core.LandingRanges)
    from scipy.stats import norm

    sd = np.sqrt(0.49 * (1 - np.exp(-1.0)) / 2)
    want = norm.cdf(1.0, np.exp(-0.5), sd) - norm.cdf(0.0, np.exp(-0.5), sd)
    assert d.landing_probability([1.0], None, core.Box([0.0], [1.0])) == pytest.approx(want)


def test_sampling_with_noise_that_depends_on_the_state_is_an_approximation():
    s = scalar(-1.0, f=0.5)
    d = s.discretize(0.2, substeps=20)
    assert d.time.sampled_from.scheme == "approximation" and d.n_noise == 20
    X = d.sample_step(np.random.default_rng(1), np.ones((40000, 1)), None)
    m, P = s.moments([1.0], 0.2)
    assert X.mean() == pytest.approx(m[0], abs=0.01) and X.var() == pytest.approx(P[0, 0], abs=0.01)
    with pytest.raises(TypeError, match="jumps"):
        scalar(jumps=[core.LinearJump(1.0, [[0.1]])]).discretize(0.2)


def test_simulate_shapes_feedback_and_errors():
    s = two_state()
    rng = np.random.default_rng(0)
    t, x = s.simulate(rng, [1.0, 0.0], 0.5, 5)
    assert t.shape == (6,) and x.shape == (6, 2)
    assert s.simulate(rng, [1.0, 0.0], 0.5, 5, runs=1)[1].shape == (6, 1, 2)
    seen = []

    def feedback(time, X):
        seen.append(time)
        return -X[:, :1]

    assert s.simulate(rng, np.zeros((3, 2)), 0.5, 5, inputs=feedback)[1].shape == (6, 3, 2)
    np.testing.assert_allclose(seen, t[:-1])
    with pytest.raises(ValueError, match="horizon"):
        s.simulate(rng, [1.0, 0.0], 0.0, 5)
    with pytest.raises(ValueError, match="one row per run"):
        s.simulate(rng, np.zeros((3, 2)), 0.5, 5, runs=4)


# ---------------------------------------------------------------- records


def test_methods_for_systems_without_noise_do_not_see_a_vector_field():
    for s in (two_state(), as_functions(two_state())):
        assert core.has(s, core.Generator)
        for cap in (core.VectorField, core.PointDynamics, core.StochasticDynamics):
            assert not core.has(s, cap)


def test_scope_and_relations_see_the_random_noise():
    s = scalar(g=5.0)
    assert "random noise" in core.Scope(time=("continuous",)).check(s)
    assert core.Scope(time=("continuous",), random_noise="any").check(s) is None


def test_moments_keep_a_small_covariance_beside_a_large_mean():
    s = scalar(-1.0, g=0.01)
    for x0, t in ((1e6, 0.1), (1e7, 1.0)):
        _, P = s.moments([x0], t)
        assert P[0, 0] == pytest.approx(1e-4 * (1 - np.exp(-2 * t)) / 2, rel=1e-9)


@pytest.mark.parametrize("fast", [-40.0, -60.0, -1000.0])
def test_exact_sampling_of_a_fast_system(fast):
    s = core.LinearJumpDiffusion(
        A=[[-1.0, 1.0], [0.5, fast]], G=np.eye(2), state_space=R2, input_space=NO_U
    )
    np.testing.assert_allclose(s.discretize(1.0).law.cov, s.moments([0.0, 0.0], 1.0)[1], rtol=1e-9)


def test_linear_record_copies_pickles_and_serialises():
    s = two_state(name="p")
    r = dataclasses.replace(s, C=[[0.0, 1.0]])
    np.testing.assert_allclose(r.output_map(np.array([[3.0, 4.0]])), [[4.0]])
    plain = core.LinearJumpDiffusion(A=-np.eye(2), G=np.eye(2), state_space=R2, input_space=NO_U)
    r = dataclasses.replace(plain, C=[[1.0, 0.0]])  # the default output follows C too
    np.testing.assert_allclose(r.output_map(np.array([[3.0, 4.0]])), [[3.0]])
    assert r.output_space is None
    p = pickle.loads(pickle.dumps(s))
    np.testing.assert_allclose(p.moments([1.0, 0.0], 1.0, u=[0.1], w=[0.0])[1],
                               s.moments([1.0, 0.0], 1.0, u=[0.1], w=[0.0])[1])  # fmt: skip
    d = s.to_dict()
    assert d["n_brownian"] == 2 and d["n_jumps"] == 1 and d["jumps"][0]["rate"] == 0.5


@pytest.mark.parametrize(
    "make, error",
    [
        (lambda: core.LinearJump(-1.0, [[0.0]]), "rate"),
        (lambda: core.LinearJump(1.0, [[0.0, 1.0]]), "square"),
        (lambda: core.LinearJumpDiffusion(A=[[1.0]], state_space=R1, input_space=NO_U), "noise"),
        (lambda: scalar(input_space=R1), "n_u"),
        (lambda: core.JumpDiffusionSystem(lambda x, u, w: x, R1, NO_U), "noise"),
        (lambda: core.JumpDiffusionSystem(lambda x, u, w: x, R1, NO_U, n_brownian=1), "together"),
        (
            lambda: core.LinearJumpDiffusion(
                A=[[1.0]], F=[[[1.0]]], G=[[1.0, 1.0]], state_space=R1, input_space=NO_U
            ),
            "columns",
        ),
        (lambda: scalar(g=1.0).moments([0.0], -1.0), "times"),
    ],
)
def test_wrong_input_is_refused(make, error):
    with pytest.raises(ValueError, match=error):
        make()


# ---------------------------------------------------------------- two systems, shared noise


def test_joint_system_shares_the_noise():
    a = scalar(-1.0, f=0.3, g=0.2, jumps=[core.LinearJump(0.5, [[-0.2]])], name="a")
    J = core.joint_system(a, a)
    assert isinstance(J, core.LinearJumpDiffusion)
    # the same system from the same start: no gap at all, on every run
    _, X = J.simulate(np.random.default_rng(0), [1.0, 1.0], 1.0, 50, runs=20)
    assert np.ptp(X[-1][:, 0]) > 0.1
    np.testing.assert_allclose(J.output_map(X[-1]), 0.0, atol=1e-14)
    # each half has its own law: means and variances as alone
    m, P = J.moments([1.0, 2.0], 0.7)
    for i, x0 in enumerate((1.0, 2.0)):
        mi, Pi = a.moments([x0], 0.7)
        assert m[i] == pytest.approx(mi[0]) and P[i, i] == pytest.approx(Pi[0, 0])


def test_joint_system_pads_missing_noise():
    a = scalar(-1.0, f=0.3, jumps=[core.LinearJump(0.5, [[-0.2]])])
    b = core.LinearJumpDiffusion(  # the same drift and Brownian noise, no jumps
        A=[[-1.0]], F=[[[0.3]]], state_space=R1, input_space=NO_U
    )
    for one, two in ((a, b), (b, a)):
        J = core.joint_system(one, two)
        m, _ = J.moments([1.0, 1.0], 1.0)
        want = {id(a): np.exp(-1.1), id(b): np.exp(-1.0)}
        np.testing.assert_allclose(m, [want[id(one)], want[id(two)]], rtol=1e-12)


def test_joint_system_of_functions_agrees_with_the_linear_one():
    a, b = two_state(), dataclasses.replace(two_state(), A=-np.eye(2), jumps=())
    rng = np.random.default_rng(5)
    X, W = rng.normal(size=(30, 4)), rng.uniform(-0.1, 0.1, (30, 2))
    V = core.Quadratic(np.eye(4) + 0.2)
    for inputs, n_u in (("separate", 2), ("same", 1)):
        U = rng.uniform(-1, 1, (30, n_u))
        L = core.joint_system(a, b, inputs=inputs)
        N = core.joint_system(as_functions(a), as_functions(b), inputs=inputs)
        assert isinstance(L, core.LinearJumpDiffusion)
        assert not isinstance(N, core.LinearJumpDiffusion)
        np.testing.assert_allclose(L.generator(V, X, U, W), N.generator(V, X, U, W), rtol=1e-10)
        np.testing.assert_allclose(L.output_map(X), N.output_map(X), atol=1e-12)
    # an interface from the first system's input to the second's
    K = core.joint_system(a, b, inputs=lambda x1, u1, x2: u1 + 0.5 * (x1 - x2)[:, :1])
    U = rng.uniform(-1, 1, (30, 1))
    U2 = np.hstack([U, U + 0.5 * (X[:, :1] - X[:, 2:3])])
    np.testing.assert_allclose(
        K.generator(V, X, U, W), core.joint_system(a, b).generator(V, X, U2, W), rtol=1e-10
    )


def test_joint_system_keeps_a_state_dependent_rate_of_one_system():
    s = core.JumpDiffusionSystem(
        lambda x, u, w: -x, R1, NO_U, jumps=[core.Jump(lambda x: x[:, 0] ** 2, lambda x: -x / 2)]
    )
    J = core.joint_system(scalar(g=0.1), s)
    V = core.Quadratic(np.diag([0.0, 1.0]))
    assert J.generator(V, [5.0, 2.0]) == pytest.approx(-20.0)
    with pytest.raises(ValueError, match="constant rates"):
        core.joint_system(s, s)
    jump = [core.LinearJump(1.0, [[0.1]])]
    with pytest.raises(ValueError, match="equal rates"):
        core.joint_system(scalar(jumps=jump), scalar(jumps=[core.LinearJump(2.0, [[0.1]])]))
    with pytest.raises(ValueError, match="equal input sets"):
        core.joint_system(two_state(), dataclasses.replace(two_state(), input_space=R1),
                          inputs="same")  # fmt: skip
    with pytest.raises(ValueError, match="outputs have dimensions"):
        core.joint_system(two_state(), as_functions(dataclasses.replace(two_state(), C=np.eye(2))))


def test_joint_system_uses_an_output_map_of_the_user():
    s = scalar(g=0.5, output_map=lambda x: 10 * x[:, 0])
    J = core.joint_system(s, s)
    assert not isinstance(J, core.LinearJumpDiffusion)
    np.testing.assert_allclose(J.output_map(np.array([[2.0, 1.0], [0.0, 3.0]])), [[10.0], [-30.0]])
