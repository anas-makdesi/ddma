"""Nadali, Trivedi and Zamani 2025: the printed conditions, and a bound for some steps."""

import dataclasses
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from ddma import core
from ddma.methods.network_training import random_network
from ddma.methods.neural_network import NeuralNetwork
from ddma.methods.neural_simulation import InterfaceNetwork
from ddma.methods.stochastic_neural_simulation import (
    ExponentialSum,
    GapModel,
    PrintedConditions,
    TransferCertificate,
    certify_transfer,
    check_model,
    fit_transfer,
    grid_slack,
    run_bound,
    samples_needed,
)

# App. B, as printed; e_input of the 3D-5D case is not printed (0 is the friendliest value)
CASES = {
    "1D-2D": PrintedConditions(
        0.001, 0.048, 0.01, 0.01, 0.5, 6.75e-5, (1.1, 0.1, 1), (1, 0.1, 1), (100, 100), 0.01, 0.01
    ),
    "3D-5D": PrintedConditions(
        0.03, 0.02, 0.002, 0.0, 4, 4.1, (1.1, 0.1, 1), (1.1, 0.1, 1), (200, 200), 0.1, 0.01
    ),
    "pendulum": PrintedConditions(
        0.01,
        0.01,
        0.001,
        0.1,
        1.2,
        5.9,
        (1.098, 0.39, 1),
        (1.098, 0.091, 1),
        (100, 100),
        0.005,
        0.01,
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_the_reported_numbers_break_the_conditions(name):
    s = CASES[name].slacks()
    assert s["grid minimum"] < 0 and s["12"] < 0 and s["11"] >= 0
    assert not CASES[name].possible()
    # (10), and (12) as the proof uses it, also fail in the first case
    assert (s["10"] < 0) == (s["12 (proof)"] < 0) == (name == "1D-2D")


def test_conditions_7_and_10_exclude_each_other():
    rng = np.random.default_rng(0)
    for _ in range(300):
        eta, delta, e, ei, lv, lk = 10 ** rng.uniform(-4, 1, 6)
        L = 10 ** rng.uniform(-2, 1, 6)
        p = PrintedConditions(eta, delta, e, ei, lv, lk, tuple(L[:3]), tuple(L[3:]), (9, 9), 1, 0.1)
        assert not p.possible()


def test_what_theorem_10_can_give():
    for name, gap, level, printed, best in [
        ("1D-2D", 0.01, 0.1, 0.9467, 0.535),
        ("3D-5D", 0.1, 1.0, 0.9287, 0.954),
        ("pendulum", 0.01, 0.1, 0.8567, 0.806),
    ]:
        # the printed numbers are 1 - (log10(1 + gap) + eta) / level ...
        assert CASES[name].printed_formula(gap, level) == pytest.approx(printed, abs=1.1e-4)
        # ... but (7) with V >= 0 keeps V above eta + delta, which allows less in two cases
        assert CASES[name].best_probability(level) == pytest.approx(best, abs=1e-9)
        assert (printed > best) == (name != "3D-5D")


def test_first_vehicle_case_leaves_the_band_without_noise():
    """Outputs equal at the start, target speed 0.3, source input -0.2: full braking is the best the
    target can do, and the gap reaches 0.25 > 0.1. All values lie in the printed sets."""
    s, v, source, gap = 2.0, 0.3, 2.0, 0.0
    for _ in range(10):
        s, v, source = s + 0.1 * v - 0.5 * 0.1**2 * 0.5, v - 0.05, source - 0.02
        gap = max(gap, s - source)
    assert gap == pytest.approx(0.25)


@pytest.mark.parametrize("kappa, c", [(0.9, 0.02), (0.9, 0.3), (1.0, 0.02), (1.0, 0.0)])
def test_run_bound_covers_simulated_runs(kappa, c):
    # V+ = (kappa V + c) times a positive variable with mean 1: the condition holds with equality
    rng = np.random.default_rng(1)
    v0, level, T, n = 0.2, 1.0, 30, 20000
    V, top = np.full(n, v0), np.full(n, v0)
    for _ in range(T):
        V = (kappa * V + c) * rng.exponential(size=n)
        top = np.maximum(top, V)
    share = np.mean(top >= level)
    assert share <= run_bound(v0, level, kappa, c, T) + 3 * np.sqrt(0.25 / n)


def test_run_bound_is_the_recursion_it_is_proved_by():
    # bound_T(v) >= bound_{T-1}(kappa v + c), and the larger formula is never smaller than v / level
    for kappa, c, level in [(0.9, 0.02, 1.0), (0.9, 0.3, 1.0), (1.0, 0.05, 2.0)]:
        v = np.linspace(0, level, 50, endpoint=False)
        for T in range(1, 20):
            after = np.minimum(kappa * v + c, level)
            assert np.all(
                run_bound(v, level, kappa, c, T) >= run_bound(after, level, kappa, c, T - 1) - 1e-12
            )
        assert np.all(run_bound(v, level, kappa, c, 0) >= v / level - 1e-12)


def test_run_bound_limits_and_errors():
    assert run_bound(0.1, 1.0, 1.0, 0.0) == pytest.approx(0.1)
    assert run_bound(0.1, 1.0, 0.5, 0.01) == 1.0
    assert run_bound(2.0, 1.0, 0.5, 0.0, 3) == 1.0
    for bad in [(-1, 1, 1, 0), (0, 0, 1, 0), (0, 1, 1.1, 0), (0, 1, 0, 0), (0, 1, 1, -1)]:
        with pytest.raises(ValueError):
            run_bound(*bad, 3)
    with pytest.raises(ValueError):
        run_bound(0, 1, 1, 0, 1.5)


def test_grid_slack_bounds_the_change_inside_a_cell():
    rng = np.random.default_rng(2)
    lv, lk, e, ei = 1.7, 2.0, 0.2, 0.5

    # V = lv * largest entry, f = 1.1 x + 0.4 K, K = lk * largest entry, source 0.8 x + 0.3 u
    def change(z, u):
        K = lk * np.abs(np.r_[z, u]).max()
        nxt = np.array([1.1 * z[0] + 0.4 * K, 0.8 * z[1] + 0.3 * u])
        return lv * np.abs(nxt).max() - 0.9 * lv * np.abs(z).max()

    slack = grid_slack(lv, (1.1, 0.4), (0.8, 0.3), lk, e, ei, kappa=0.9)
    for _ in range(500):
        z, u = rng.uniform(-1, 1, 2), rng.uniform(-1, 1)
        dz, du = rng.uniform(-e / 2, e / 2, 2), rng.uniform(-ei / 2, ei / 2)
        assert change(z + dz, u + du) - change(z, u) <= slack + 1e-12


def test_samples_needed():
    n = samples_needed(1.0, 0.1, 0.01, 1000)
    assert 1000 * np.exp(-2 * n * 0.1**2) <= 0.01 < 1000 * np.exp(-2 * (n - 1) * 0.1**2)
    with pytest.raises(ValueError):
        samples_needed(1.0, 0.0, 0.01, 10)


def vehicle(size=0.01, R=None):
    """1D-2D in (gap, target speed); the size of the noise is ddma's choice."""
    S = np.diag([2 * size**2, size**2])
    G = [[0.005], [0.1]]
    return GapModel([[1, 0.1], [0, 1]], G, [[-0.1], [0]], S, [0.5], [0.2], [0.3], R=R)


def test_gap_model_follows_both_systems():
    rng = np.random.default_rng(3)
    x, xh = rng.uniform(-1, 1, (5, 2)), rng.uniform(-1, 1, (5, 1))
    u, uh = rng.uniform(-0.5, 0.5, (5, 1)), rng.uniform(-0.2, 0.2, (5, 1))
    nxt = x @ np.array([[1, 0.1], [0, 1]]).T + u @ np.array([[0.005, 0.1]])
    q = np.c_[x[:, :1] - xh, x[:, 1:]]
    want = np.c_[nxt[:, :1] - (xh + 0.1 * uh), nxt[:, 1:]]
    np.testing.assert_allclose(vehicle().mean(q, u, uh), want)


def test_average_over_the_noise_is_the_formula():
    model = vehicle(0.05)
    V = ExponentialSum(np.array([[3.0, 1.0], [-2.0, 4.0]]), np.array([-1.0, 0.5]))
    m = np.array([[0.1, -0.2]])
    noise = np.random.default_rng(4).normal(size=(400000, 2)) * np.sqrt(np.diag(model.S))
    assert V.after(model)(m)[0] == pytest.approx(V(m + noise).mean(), rel=5e-3)
    worst = V.after(vehicle(0.05, R=[0.02, 0.01]))(m)[0]
    r = np.random.default_rng(5).uniform(-1, 1, (200, 2)) * [0.02, 0.01]
    assert np.all(V.after(model)(m + r) <= worst)


@pytest.fixture(scope="module")
def trained():
    rng = np.random.default_rng(1)
    V, K = fit_transfer(vehicle(), 0.4, rng=rng, rounds=5000, batch=512, hidden=(16, 16))
    return V, K, certify_transfer(V, K, vehicle(), 0.4, tolerance=1e-3)


def test_proved_numbers_cover_sampled_states(trained):
    V, K, cert = trained
    model, rng, n = vehicle(), np.random.default_rng(6), 40000
    q = np.clip(rng.uniform(-1.1, 1.1, (n, 2)), -1, 1) * [0.4, 0.3]
    uh = np.clip(rng.uniform(-1.5, 1.5, (n, 1)), -1, 1) * 0.2
    change = V.after(model)(model.mean(q, K(np.c_[q, uh]), uh))
    low = V(q) < cert.level
    for kappa, c in cert.rates:
        seen = (change - kappa * V(q))[low].max()
        assert seen <= c + 1e-12
        assert c <= max(seen, 0) + 0.02
    face = np.c_[np.full(2000, 0.4), rng.uniform(-0.3, 0.3, 2000)]
    assert cert.level <= V(face).min() and cert.level <= V(-face).min()


def test_failure_bound_covers_simulated_runs(trained):
    V, K, cert = trained
    model, rng, n, T = vehicle(), np.random.default_rng(7), 4000, 20
    q, hit, live = np.zeros((n, 2)), np.zeros(n, bool), np.ones(n, bool)
    for t in range(T):
        uh = np.full((n, 1), 0.2 if t % 10 < 5 else -0.2)
        q = model.mean(q, K(np.c_[q, uh]), uh) + rng.normal(size=(n, 2)) * np.sqrt(np.diag(model.S))
        hit |= live & (np.abs(q[:, 0]) >= 0.4)
        live &= ~hit & (np.abs(q[:, 1]) <= 0.3)
    assert hit.mean() <= cert.failure([[0, 0]], T)[0]
    assert cert.failure([[0, 0]], T)[0] < 1


def test_a_small_cell_budget_stays_valid(trained):
    V, K, cert = trained
    rough = certify_transfer(V, K, vehicle(), 0.4, tolerance=1e-3, max_cells=3000)
    assert rough.rates[0][1] >= cert.rates[0][1] - 1e-3


def test_certify_refuses_what_it_cannot_prove(trained):
    V, K, _ = trained
    flat = ExponentialSum(np.zeros((1, 2)), np.zeros(1))
    with pytest.raises(ValueError, match="nothing to prove"):
        certify_transfer(flat, K, vehicle(), 0.4)
    net = NeuralNetwork([np.zeros((1, 3))], [np.zeros(1)])
    with pytest.raises(ValueError, match="may leave"):
        certify_transfer(V, InterfaceNetwork(net, [-1.0], [1.0]), vehicle(), 0.4)
    with pytest.raises(ValueError, match="positive semidefinite"):
        GapModel(np.eye(1), [[1]], [[1]], [[-1.0]], [1], [1], [])


def vehicle_systems(size=0.01):
    noise = core.GaussianNoise
    A, B = np.array([[1, 0.1], [0, 1]]), np.array([[0.005], [0.1]])
    X = core.Box([0, -0.3], [4, 0.3])
    Y = core.Box([-np.inf], [np.inf])
    target = core.StochasticSystem(
        lambda x, u, w, s: x @ A.T + u @ B.T + s, X, core.Box([-0.5], [0.5]),
        noise=noise(std=[size, size]), output_space=Y, output_map=lambda x: x[..., :1],
    )  # fmt: skip
    source = core.StochasticSystem(
        lambda x, u, w, s: x + 0.1 * u + s, core.Box([0], [4]), core.Box([-0.2], [0.2]),
        noise=noise(std=[size]), output_space=Y, output_map=lambda x: x,
    )  # fmt: skip
    return target, source


JOINT = [[1, 0, -1], [0, 1, 0]]


def test_record_of_the_relation(trained):
    V, K, cert = trained
    target, source = vehicle_systems()
    ab = cert.as_abstraction(target, source, JOINT, 10, 0.05)
    r = ab.relation
    assert r.kind == "stochastic_simulation_function" and r.left == "abstract"
    assert 0 < r.precision.delta < 1 and r.precision.epsilon == 0.4
    assert r.witness.contains([2, 0], [2]) and not r.witness.contains([2, 0], [2.39])
    np.testing.assert_allclose(
        r.interface.concrete_inputs([2.1, 0.1], [2.0], [0.2]), K([[0.1, 0.1, 0.2]])[0]
    )
    gap = ab.guarantees[1]
    assert gap.claim.horizon == 10 and "inside_the_sets" in str(gap.assumptions)
    # the bound covers 10 steps: goals decided by then carry over, others do not
    goal = core.carry_over(core.Goal("G !b", horizon=10), ab)
    assert goal.error == r.precision.delta and any("inside_the_sets" in c for c in goal.conditions)
    assert "needs 11" in core.carry_over(core.Goal("G !b", horizon=11), ab).reasons[0]
    assert "up to the time 10 only" in core.carry_over("G !b", ab).reasons[0]
    with pytest.raises(ValueError, match="says nothing"):
        cert.as_abstraction(target, source, JOINT, 10**6, 0.05)


def test_model_is_compared_with_the_systems():
    target, source = vehicle_systems()
    check_model(vehicle(), target, source, JOINT, epsilon=0.4)
    with pytest.raises(ValueError, match="covariance"):
        check_model(vehicle(0.02), target, source, JOINT, epsilon=0.4)
    wrong = vehicle()
    object.__setattr__(wrong, "F", np.eye(2))
    with pytest.raises(ValueError, match="mean"):
        check_model(wrong, target, source, JOINT, epsilon=0.4)


def test_systems_that_do_not_fit_are_refused(trained):
    V, K, cert = trained
    target, source = vehicle_systems()

    def refused(match, target=target, source=source):
        with pytest.raises(ValueError, match=match):
            cert.as_abstraction(target, source, JOINT, 10, 0.05)

    change = dataclasses.replace
    refused("gap of the outputs", change(target, output_map=lambda x: x[..., 1:]))
    refused("gap of the outputs", change(target, output_map=lambda x: 10 * x[..., :1]))
    refused("beyond uh_max", source=change(source, input_space=core.Box([-5], [5])))
    refused("may leave the input set", change(target, input_space=core.Box([-0.01], [0.01])))
    f = target.dynamics
    bent = change(target, dynamics=lambda x, u, w, s: f(x, u, w, s + 50 * s * (s - 1)))
    refused("noise must be added", bent)
    A, B = np.array([[1, 0.1], [0, 1]]), np.array([[0.005], [0.1]])
    pushed = core.StochasticSystem(
        lambda x, u, w, s: x @ A.T + u @ B.T + w + s, target.state_space, target.input_space,
        disturbance=core.Box([-0.1, 0], [0.1, 0]), noise=target.law,
        output_space=target.output_space, output_map=target.output_map,
    )  # fmt: skip
    refused("disturbance", pushed)
    refused("same sampling period", change(target, time=core.DiscreteTime(0.1)))
    refused("beyond the limits", change(target, state_space=core.Box([0, -1], [4, 1])))
    refused("bounded", change(target, state_space=core.Box([0, -0.3], [np.inf, 0.3])))


def test_the_comparison_of_the_systems_has_the_scale_of_the_band():
    noise, X = core.GaussianNoise(std=[6e-7]), core.Box([0], [1])
    walk = core.StochasticSystem(
        lambda x, u, w, s: x + 0 * u + s, X, core.Box([-1], [1]), noise=noise,
        output_space=core.Box([-np.inf], [np.inf]), output_map=lambda x: x,
    )  # fmt: skip
    for S, fits in ((0.0, False), (2 * 6e-7**2, True)):
        model = GapModel([[1]], [[0]], [[0]], [[S]], [1], [1], [])
        if fits:  # also: a narrow band in a large set is no reason to refuse
            check_model(model, walk, walk, [[1, -1]], epsilon=3e-6)
        else:
            with pytest.raises(ValueError, match="covariance"):
                check_model(model, walk, walk, [[1, -1]], epsilon=3e-6)


def test_the_record_names_a_time_and_is_not_unconditional(trained):
    cert, tau = trained[2], core.DiscreteTime(0.1)
    systems = [dataclasses.replace(s, time=tau) for s in vehicle_systems()]
    ab = cert.as_abstraction(*systems, JOINT, 10, 0.05)
    gap = ab.guarantees[1]
    assert gap.claim.horizon == pytest.approx(1.0) and gap.status == "new_unproven"
    assert ab.guarantees[0].conditional() and gap.conditional()


def test_overflow_is_not_a_proof():
    """Exponents above 709: the cells were once dropped, which gave c = 0."""
    a = np.array([[20.0, 0], [-20, 0], [0, 4000], [0, -4000]])
    V = ExponentialSum(a, np.array([-3.0, -3, -60, -60]))
    model = GapModel([[1, 100], [0, 1]], [[0], [0]], [[0], [0]], 1e-8 * np.eye(2), [1], [1], [1])
    K = InterfaceNetwork(NeuralNetwork([np.zeros((1, 3))], [np.zeros(1)]), [-1.0], [1.0])
    with np.errstate(all="ignore"):
        try:
            cert = certify_transfer(V, K, model, 1.0, max_cells=20000)
        except (ValueError, RuntimeError):
            return
    assert cert.failure([[0, 0.013]], 1)[0] == 1  # the next gap is 1.3


@pytest.fixture(scope="module")
def paper():
    path = Path(__file__).resolve().parent.parent / "reproductions" / "neus2025_nadali.py"
    spec = importlib.util.spec_from_file_location("neus2025_nadali", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_pendulum_model_contains_both_pendulums(paper):
    rng, n, tau, g = np.random.default_rng(8), 100000, 0.01, 9.8
    a, w, b = rng.uniform(-0.5, 0.5, (3, n))
    gap = rng.uniform(-0.1, 0.1, (n, 2))
    ah, wh = a - gap[:, 0], w - gap[:, 1]
    inside = (np.abs(ah) <= 0.5) & (np.abs(wh) <= 0.5)
    u, uh = rng.uniform(-1, 1, (2, n))
    after = a + tau * w, w + tau * (g * np.sin(a) - np.sin(a - b) * w**2 + 30 * u)
    source = ah + tau * wh, wh + tau * (g * np.sin(ah) + 9.1 * uh)
    model = paper.pendulum(0.1)
    rest = np.stack(after, 1) - np.stack(source, 1) - model.mean(gap, u[:, None], uh[:, None])
    assert np.all(np.abs(rest)[inside] <= model.R + 1e-12)
    assert np.abs(rest)[inside][:, 1].max() > 0.5 * model.R[1]


def test_the_pendulum_model_is_accepted_for_the_two_systems(paper):
    tau, g, noise = 0.01, 9.8, core.GaussianNoise

    def two(x, u, w, s):
        a, v, b, z = x.T
        bend = np.sin(a - b)
        dv = g * np.sin(a) - bend * v**2 + 30 * u[:, 0]
        dz = g * np.sin(b) + bend * z**2 + 39 * u[:, 1]
        return x + s + tau * np.stack([v, dv, z, dz], axis=1)

    def one(x, u, w, s):
        return x + s + tau * np.stack([x[:, 1], g * np.sin(x[:, 0]) + 9.1 * u[:, 0]], axis=1)

    half, Y = np.full(4, 0.5), core.Box([-np.inf] * 2, [np.inf] * 2)
    target = core.StochasticSystem(
        two, core.Box(-half, half), core.Box([-1, -1], [1, 1]), noise=noise(std=[0.0005] * 4),
        output_space=Y, output_map=lambda x: x[..., :2],
    )  # fmt: skip
    source = core.StochasticSystem(
        one, core.Box(-half[:2], half[:2]), core.Box([-1], [1]), noise=noise(std=[0.0005] * 2),
        output_space=Y, output_map=lambda x: x,
    )  # fmt: skip
    model = paper.pendulum(0.1)
    model = dataclasses.replace(model, G=np.c_[model.G, [0, 0]], u_max=[1, 1])
    joint = np.c_[np.eye(2), np.zeros((2, 2)), -np.eye(2)]
    check_model(model, target, source, joint, epsilon=0.1)
    with pytest.raises(ValueError, match="mean"):  # R is for gaps up to 0.1 only
        check_model(model, target, source, joint, epsilon=1.0)


def test_the_guarantees_of_the_stored_networks(paper):
    for name, steps, least in (("vehicle", 200, 0.96), ("pendulum", 2000, 0.75)):
        model, eps = paper.CASES[name][:2]
        cert = certify_transfer(*paper.load(name), model, eps, kappas=(1.0,))
        assert 1 - cert.failure([[0.0, 0.0]], steps)[0] > least


def scalar_walk(f, std=0.0):
    return core.StochasticSystem(
        lambda x, u, w, s: f(x) + 0 * u + s, core.Box([0], [10]), core.Box([-1], [1]),
        noise=core.GaussianNoise(std=[std]),
        output_space=core.Box([-np.inf], [np.inf]), output_map=lambda x: x,
    )  # fmt: skip


@pytest.mark.parametrize("width", [0.1, 100])
def test_undefined_values_do_not_pass_the_comparison(width):
    # NaN at the first sampled pair (or everywhere) must not switch the test of the noise off
    first = []
    probe = scalar_walk(lambda x: first.append(x[0, 0]) or x, 0.3)
    model = GapModel([[1]], [[0]], [[0]], [[0.18]], [1], [1], [])
    source = scalar_walk(lambda x: x, 0.3)
    check_model(model, probe, source, [[1, -1]], epsilon=1.0)
    holed = scalar_walk(lambda x: np.where(np.abs(x - first[0]) < width, np.nan, x), 0.3)
    for S in (0.0, 0.18):
        model = GapModel([[1]], [[0]], [[0]], [[S]], [1], [1], [])
        with pytest.raises(ValueError, match="not finite"):
            check_model(model, holed, source, [[1, -1]], epsilon=1.0)


def test_a_small_drift_has_to_be_in_the_model():
    # 1e-7 per step moves the gap by 1 in 1e7 steps, so it may not pass as rounding
    still, drift = scalar_walk(lambda x: x), scalar_walk(lambda x: x + 0.95e-7)
    model = GapModel([[1]], [[0]], [[0]], [[0]], [1], [1], [])
    check_model(model, still, still, [[1, -1]], epsilon=1.0)
    with pytest.raises(ValueError, match="mean"):
        check_model(model, drift, still, [[1, -1]], epsilon=1.0)
    check_model(dataclasses.replace(model, R=[1e-7]), drift, still, [[1, -1]], epsilon=1.0)


def test_run_bound_keeps_a_very_small_growth():
    assert run_bound(0, 1, 0.99, 1e-17, 10**15) == pytest.approx(-np.expm1(-0.01), rel=1e-9)
    assert run_bound(0, 1, 1 - 1e-10, 1e-12, 100) >= 0.99999e-10
    assert run_bound(1.0, 1.0, 0.5, 0.1, 0) == 1.0


def test_covariance_is_judged_in_its_own_units():
    def model(S):
        return GapModel(np.eye(2), [[0], [0]], [[0], [0]], S, [1], [1], [1])

    model(np.array([[1, 0.5], [0.5, 1]]) * 1e-20)
    model([[0, 0], [0, 1e-20]])
    for S in (
        [[-1e-13, 0], [0, 1]],
        [[1e-10, 9e-9], [0, 1e-10]],
        [[1e-10, 2e-10], [2e-10, 1e-10]],
        [[0, 1e-14], [1e-14, 1]],
        [[np.nan, 0], [0, 1]],
    ):
        with pytest.raises(ValueError, match="S must be"):
            model(S)


def test_rounding_is_told_from_a_wrong_model():
    model = GapModel([[1]], [[0]], [[0]], [[2e-4]], [1], [1], [])
    walk = scalar_walk(lambda x: x, 0.01)
    kelvin = dataclasses.replace(walk, output_map=lambda x: x + 273.15)
    check_model(model, kelvin, kelvin, [[1, -1]], epsilon=1.0)
    off = dataclasses.replace(walk, output_map=lambda x: x + 1e-9)
    with pytest.raises(ValueError, match="gap of the outputs"):
        check_model(model, off, walk, [[1, -1]], epsilon=1.0)
    for S in (2e-4 * (1 + 1e-7), 2e-4 * (1 - 1e-7)):
        with pytest.raises(ValueError, match="covariance"):
            check_model(dataclasses.replace(model, S=[[S]]), walk, walk, [[1, -1]], epsilon=1.0)
    faint = scalar_walk(lambda x: x, 1e-12)
    with pytest.raises(ValueError, match="too small"):
        check_model(dataclasses.replace(model, S=[[0]]), faint, faint, [[1, -1]], epsilon=1.0)
    with pytest.raises(ValueError, match="must be finite"):
        dataclasses.replace(model, F=[[np.inf]])
    assert run_bound(0, 1, 1e-17, 1, 0) == 0


def test_a_model_with_singular_noise_is_accepted():
    # both noise values are multiples of one: the second coordinate gets none of it
    b, X = np.array([0.1, 0.3]), core.Box([-1, -1], [1, 1])
    joint = np.array([[1.0, 0, -1, 0], [3, -1, 0, 0], [0, 0, 3, -1], [0, 1, 0, 0]])
    s = core.StochasticSystem(
        lambda x, u, w, s: 0.5 * x + 0 * u + s, X, core.Box([-1], [1]),
        noise=core.GaussianNoise(cov=np.outer(b, b)),
        output_space=core.Box([-np.inf], [np.inf]), output_map=lambda x: x[..., :1],
    )  # fmt: skip
    J = joint @ np.r_[np.c_[b, 0 * b], np.c_[0 * b, b]]
    J[1:3] = 0
    model = GapModel(
        0.5 * np.eye(4), np.zeros((4, 1)), np.zeros((4, 1)), J @ J.T, [1], [1], [4] * 3
    )
    check_model(model, s, s, joint, epsilon=0.5)


def test_noise_that_cancels_in_a_coordinate_is_accepted():
    rng, X = np.random.default_rng(3), core.Box([-1, -1], [1, 1])
    joint = np.array([[1.0, 0, -1, 0], [3, -1, 0, 0], [0, 0, 3, -1], [0, 1, 0, 0]])
    for b1 in rng.uniform(0.05, 0.3, 30):
        b = np.array([b1, 3 * b1])
        s = core.StochasticSystem(
            lambda x, u, w, s, b=b: 0.5 * x + 0 * u + s * b, X, core.Box([-1], [1]),
            noise=core.GaussianNoise(std=[1.0]),
            output_space=core.Box([-np.inf], [np.inf]), output_map=lambda x: x[..., :1],
        )  # fmt: skip
        J = joint @ np.r_[np.c_[b, 0 * b], np.c_[0 * b, b]]
        J[1:3] = 0
        zero = np.zeros((4, 1))
        model = GapModel(0.5 * np.eye(4), zero, zero, J @ J.T, [1], [1], [4] * 3)
        check_model(model, s, s, joint, epsilon=0.5)


def test_far_from_the_origin_rounding_may_not_add_up():
    # a drift of 7.9e-8 is below what can be told apart at 1e6, but moves the gap by 0.01 in 126,583
    # steps
    walk = core.StochasticSystem(
        lambda x, u, w, s: x + 0 * u + s, core.Box([1e6], [1e6 + 1]), core.Box([-1], [1]),
        noise=core.GaussianNoise(std=[0.0]),
        output_space=core.Box([-np.inf], [np.inf]), output_map=lambda x: x,
    )  # fmt: skip
    drift = dataclasses.replace(walk, dynamics=lambda x, u, w, s: x + 0 * u + s + 7.9e-8)
    model = GapModel([[1]], [[0]], [[0]], [[0]], [1], [1], [])
    V = ExponentialSum(np.array([[500.0], [-500.0]]), np.array([-5.0, -5.0]))
    K = InterfaceNetwork(random_network([2, 2, 1], np.random.default_rng(0)), [-1], [1])
    cert = TransferCertificate(V, K, model, 0.01, 1.0, ((1.0, 0.0),), 1)
    with pytest.raises(ValueError, match="says nothing"):
        cert.as_abstraction(drift, walk, [[1, -1]], 126_583, 0.02)
    few = cert.as_abstraction(walk, walk, [[1, -1]], 10, 0.02).relation.precision.delta
    assert 0.02 < few < 0.021


def test_a_hidden_error_that_feeds_the_gap_is_in_the_probability():
    # gap+ = gap + 0.1 z + noise, z+ = 0.9999 z at 1e5: a drift of 8e-9 in z passes as rounding, but
    # carries the gap out of the band in 1e5 steps (seen in simulation: every run)
    sd, z0 = 1e-5, 1e5
    X, Xh = core.Box([-10, z0 - 1], [10, z0 + 1]), core.Box([-10], [10])
    Y, U = core.Box([-np.inf], [np.inf]), core.Box([-1], [1])

    def step(x, u, w, s, extra=0.0):
        gap, z = x[..., :1], x[..., 1:] - z0
        return np.concatenate([gap + 0.1 * z + 0 * u + s, z0 + 0.9999 * z + extra], axis=-1)

    noise = core.GaussianNoise(std=[sd])
    target = core.StochasticSystem(
        lambda x, u, w, s: step(x, u, w, s, 8e-9), X, U, noise=noise,
        output_space=Y, output_map=lambda x: x[..., :1],
    )  # fmt: skip
    source = core.StochasticSystem(
        lambda x, u, w, s: x + 0 * u + s, Xh, U, noise=noise,
        output_space=Y, output_map=lambda x: x,
    )  # fmt: skip
    a = np.array([[100.0, 1e5], [-100.0, -1e5]])
    V = ExponentialSum(a, np.array([-10.0, -10.0]))
    # z is counted from the origin, as the joint matrix is linear; the drift is far below its limit
    F = np.array([[1, 0.1], [0, 0.9999]])
    S = np.diag([2 * sd**2, 0])
    model = GapModel(F, np.zeros((2, 1)), np.zeros((2, 1)), S, [1], [1], [2e5], R=[1e4 + 1, 11])
    K = InterfaceNetwork(random_network([3, 2, 1], np.random.default_rng(0)), [-1], [1])
    cert = TransferCertificate(V, K, model, 0.1, 1.0, ((1.0, 1e-6),), 1)
    with pytest.raises(ValueError, match="says nothing"):
        cert.as_abstraction(target, source, [[1, 0, -1], [0, 1, 0]], 100_000, 1e-3)
    ab = cert.as_abstraction(target, source, [[1, 0, -1], [0, 1, 0]], 1, 1e-3)
    assert ab.relation.precision.delta < 0.01


def test_far_from_the_origin_a_stable_pair_keeps_its_guarantee():
    # x+ = 0.9 x + noise around 300: rounding does not pile up enough to matter in 1e6 steps
    c0, sd = 300.0, 1e-4
    s = core.StochasticSystem(
        lambda x, u, w, s: c0 + 0.9 * (x - c0) + 0 * u + s, core.Box([c0 - 1], [c0 + 1]),
        core.Box([-1], [1]), noise=core.GaussianNoise(std=[sd]),
        output_space=core.Box([-np.inf], [np.inf]), output_map=lambda x: x,
    )  # fmt: skip
    model = GapModel([[0.9]], [[0]], [[0]], [[2 * sd**2]], [1], [1], [])
    a = 3000.0
    V = ExponentialSum(np.array([[a], [-a]]), np.array([-a * 0.01] * 2))
    K = InterfaceNetwork(random_network([2, 2, 1], np.random.default_rng(0)), [-1], [1])
    # cosh is contracted: E V+ <= 0.9 V + c, with c found on a fine grid
    g = np.linspace(-0.01, 0.01, 20001)[:, None]
    c = float(np.max(V.after(model)(0.9 * g) - 0.9 * V(g)))
    cert = TransferCertificate(V, K, model, 0.01, 1.0, ((0.9, c),), 1)
    ab = cert.as_abstraction(s, s, [[1, -1]], 10**6, 1e-10)
    without = run_bound(1e-10, 1.0, 0.9, c, 10**6)
    assert without < ab.relation.precision.delta < 3 * without < 0.01


def test_an_output_gap_hidden_by_a_large_offset_is_in_the_probability():
    # outputs near 1e8: a difference of 4e-6 passes as rounding, but is 40 % of the band
    def walk(offset):
        return core.StochasticSystem(
            lambda x, u, w, s: 0.5 * x + 0 * u + s, core.Box([-1], [1]), core.Box([-1], [1]),
            noise=core.GaussianNoise(std=[1e-6]),
            output_space=core.Box([-np.inf], [np.inf]), output_map=lambda x: x + offset,
        )  # fmt: skip

    model = GapModel([[0.5]], [[0]], [[0]], [[2e-12]], [1], [1], [])
    a, eps = 3.4e6, 1e-5
    V = ExponentialSum(np.array([[a], [-a]]), np.array([-a * eps] * 2))
    K = InterfaceNetwork(random_network([2, 2, 1], np.random.default_rng(0)), [-1], [1])
    cert = TransferCertificate(V, K, model, eps, 1.0, ((1.0, 1e-10),), 1)
    v0 = float(V([[6.5e-6]])[0])  # the outputs are 1.05e-5 apart there
    assert v0 < 1e-4
    with pytest.raises(ValueError, match="says nothing"):
        cert.as_abstraction(walk(1e8 + 4e-6), walk(1e8), [[1, -1]], 0, v0)
    # an offset of 273.15 costs next to nothing
    delta = cert.as_abstraction(walk(273.15), walk(273.15), [[1, -1]], 0, v0).relation.precision
    assert v0 <= delta.delta < 1.001 * v0
