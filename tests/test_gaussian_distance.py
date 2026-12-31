"""The distance between linear systems with Gaussian noise (R-0312) and the step from the model to
the real system (R-0313): hand-calculated numbers, a published example, simulation."""

import numpy as np
import pytest
from scipy.special import ndtr

from ddma import core
from ddma.core.relation.gaussian_distance import CoupledRun
from ddma.methods.hierarchical_control import LinearInterface
from ddma.methods.linear_gaussian_reduction import LinearGaussianSystem

NONE = core.Box(np.zeros(0), np.zeros(0))


def everywhere(n):
    return core.Box(np.full(n, -np.inf), np.full(n, np.inf))


def linear(A, U=NONE, **kw):
    A = np.atleast_2d(np.asarray(A, float))
    return core.LinearSystem(A=A, state_space=everywhere(len(A)), input_space=U, **kw)


def noisy(A, F, U=NONE, **kw):
    F = np.atleast_2d(np.asarray(F, float))
    noise = core.GaussianNoise(std=np.ones(F.shape[1]))
    return core.StochasticSystem.from_nominal(linear(A, U, **kw), noise, noise_matrix=F)


def room(N=60, **kw):
    return core.GaussianPair(noisy(0.9, 0.25), noisy(0.9, 0.2), N, **kw)


# ------------------------------------------------------------------------------ by hand


def test_two_steps_by_hand():
    """Gap+ = 0.9 gap + 0.05 xi: standard deviations 0.05 and 0.05 sqrt(1.81)."""
    p = room(2)
    sd = np.array([0.05, 0.05 * np.sqrt(1.81)])
    assert p.chance(0.1, "steps") == pytest.approx(2 * ndtr(-0.1 / sd).sum(), rel=1e-12)
    assert p.average_sum() == pytest.approx(sd.sum() * np.sqrt(2 / np.pi), rel=1e-12)
    assert p.average_squares() == pytest.approx(0.0025 * (1 + 1.81), rel=1e-12)


def test_one_step_is_exact():
    exact = 2 * ndtr(-2.0)
    assert room(1).chance(0.1, "falling") == pytest.approx(exact, rel=1e-9)
    assert room(1).chance(0.1, "steps") == pytest.approx(exact, rel=1e-9)
    assert room(0).chance(0.1) == 0


def test_room_against_simulation():
    """The numbers of the design (4 million runs there): 0.757, 0.167, 0.0126, 0.0004."""
    p, simulated = room(), {0.2: 0.757, 0.3: 0.167, 0.4: 0.0126, 0.5: 0.0004}
    rng, gap, most = np.random.default_rng(1), np.zeros(200_000), np.zeros(200_000)
    for _ in range(60):
        gap = 0.9 * gap + 0.05 * rng.standard_normal(gap.size)
        most = np.maximum(most, np.abs(gap))
    for eps, true in simulated.items():
        ours = p.chance(eps, "falling")
        sd = np.sqrt(ours * (1 - ours) / most.size)
        assert np.mean(most > eps) - 4 * sd <= ours <= 1.05 * true + 5e-5
        assert ours <= p.chance(eps, "steps")
    assert most.mean() - 0.001 <= p.average_largest() <= 1.03 * most.mean()


def test_falling_bound_shrinks_to_the_exact_number():
    p = room()
    values = [p.chance(0.4, "falling", cells=c) for c in (50, 200, 800)]
    assert values[0] > values[1] > values[2]


# ------------------------------------------------------------------- published example


def paths(a, f, N):
    """The matrix L with (x_1, ..., x_N) = L (xi_1, ..., xi_N) for x+ = a x + f xi."""
    return np.array([[a ** (k - i) * f if i <= k else 0.0 for i in range(N)] for k in range(N)])


def test_gunasingam_wong_examples():
    """Example 6.2: AW = 2 and KR = 4; Example 6.3: tr A + tr B - 2 |diag(L'M)|_1 = 4."""
    x, y = noisy(2.0, 1.0), noisy(-2.0, 1.0)
    assert np.sqrt(core.GaussianPair(x, y, 2).average_squares()) == pytest.approx(2)
    same = core.GaussianPair(x, y, 2, draws="same")
    assert np.sqrt(same.average_squares()) == pytest.approx(4)
    third = core.GaussianPair(noisy(1.0, 1.0), noisy(-1.0, 1.0), 2)
    assert third.average_squares() == pytest.approx(4)


def test_adapted_formula_for_longer_runs():
    """Thm. 1.1 of Gunasingam and Wong against the recursion."""
    for a, b, f, g in ((0.9, 0.7, 1.0, 0.4), (1.1, -0.8, 0.3, 0.5), (-0.5, 0.6, 1.0, 1.0)):
        L, M = paths(a, f, 7), paths(b, g, 7)
        want = np.sum(L * L) + np.sum(M * M) - 2 * np.abs(np.diag(L.T @ M)).sum()
        assert core.GaussianPair(noisy(a, f), noisy(b, g), 7).average_squares() == pytest.approx(
            want
        )


def test_vector_formula():
    """Thm. 2.4 of Acciaio, Hou and Pammer: singular values of the diagonal blocks of M'L."""
    N, F, G = 5, np.array([[0.3, 0.1], [0.0, 0.2]]), np.array([[0.2, 0.0], [0.1, -0.2]])
    A = np.array([[0.8, 0.3], [-0.2, 0.7]])
    B = np.array([[-0.5, 0.1], [0.4, 0.9]])

    def factor(A, F):
        power = np.linalg.matrix_power
        return np.block([[power(A, k - i) @ F if i <= k else np.zeros((2, 2)) for i in range(N)]
                         for k in range(N)])  # fmt: skip

    L, M = factor(A, F), factor(B, G)
    blocks = [(M.T @ L)[2 * t : 2 * t + 2, 2 * t : 2 * t + 2] for t in range(N)]
    nuclear = sum(np.linalg.svd(b, compute_uv=False).sum() for b in blocks)
    ours = core.GaussianPair(noisy(A, F), noisy(B, G), N).average_squares()
    assert ours == pytest.approx(np.sum(L * L) + np.sum(M * M) - 2 * nuclear)


def vector_pair(draws="best", norm="inf", N=12):
    A = np.array([[0.8, 0.3], [-0.2, 0.7]])
    C = np.array([[1.0, 0.0], [1.0, 1.0]])
    c = noisy(A, [[0.3, 0.1], [0.0, 0.2]], C=C)
    a = noisy(A + 0.05, [[0.2, 0.0], [0.1, 0.2]], C=C)
    return core.GaussianPair(c, a, N, draws=draws, norm=norm)


def test_best_draws_beat_other_draws():
    best = vector_pair().average_squares()
    rng = np.random.default_rng(0)
    others = ["independent", *(np.linalg.qr(rng.standard_normal((2, 2)))[0] for _ in range(30))]
    assert all(best <= vector_pair(d).average_squares() + 1e-12 for d in others)


# ------------------------------------------------------------- several outputs, inputs, disturbance


@pytest.mark.parametrize("norm", ["inf", "2"])
@pytest.mark.parametrize("draws", ["best", "independent"])
def test_vector_outputs_against_simulation(draws, norm):
    p, n = vector_pair(draws, norm), 100_000
    rng, s = np.random.default_rng(3), np.zeros((100_000, 4))
    j, most, total = p._joint, np.zeros(n), np.zeros(n)
    for t in range(p.horizon):
        w, V = np.linalg.eigh(p._step_noise[t])
        s = s @ j["A"].T + rng.standard_normal((n, 4)) @ (V * np.sqrt(np.maximum(w, 0))).T
        size = np.linalg.norm(s @ j["gap"].T, ord=np.inf if norm == "inf" else 2, axis=1)
        most, total = np.maximum(most, size), total + size
    loose = 5 if norm == "inf" else 8  # the 2-norm uses the largest variance in all directions
    for q in (0.9, 0.99):
        eps = np.quantile(most, q)
        assert 1 - q - 0.003 <= p.chance(eps) <= loose * (1 - q)
    assert most.mean() <= p.average_largest() * 1.005 <= 1.6 * most.mean()
    assert total.mean() <= p.average_sum() * 1.005


def controlled(N=15, U=None):
    """A real system with two states, a disturbance and a model with one state."""
    A, B = np.array([[1.0, 0.2], [0.0, 0.6]]), np.array([[0.0], [1.0]])
    W = core.Box([-0.02], [0.02])
    real = noisy(A, [[0.05, 0.0], [0.0, 0.05]], U or everywhere(1), B=B, C=[[1.0, 0.0]],
                 E=[[1.0], [0.0]], disturbance=W)  # fmt: skip
    model = noisy(1.0, 0.04, core.Box([-0.3], [0.5]), B=[[0.2]])
    maps = LinearInterface(np.array([[0.4]]), np.zeros((1, 1)), np.array([[-1.0, -0.6]]),
                           np.array([[1.0], [0.0]]))  # fmt: skip
    return core.GaussianPair(real, model, N, interface=maps)


def test_controller_with_a_bad_model_input_and_a_bad_disturbance():
    """Runs of the real system under CoupledRun, never told more than it may know, stay within the
    bounds; the model's state it keeps has the model's own law."""
    p, runs = controlled(), 3000
    real, rng = p.concrete, np.random.default_rng(5)
    c = p._c
    most, sums, last = np.zeros(runs), np.zeros(runs), np.zeros(runs)
    for i in range(runs):
        # push the two systems apart: both look at the gap
        seen = {}

        def policy(t, a, seen=seen, nasty=i % 2):
            return [-0.3] if nasty and seen["x"][0] > a[0] else [0.5]

        run, x = p.controller(policy, rng), np.zeros(2)
        for _ in range(p.horizon):
            seen["x"] = x
            u = run.input(x)
            w = np.array([0.02 if x[0] >= run.model_state[0] else -0.02])
            x = real.sample_step(rng, x, u, w)
            run.observe(x, w)
            g = abs((c.C @ x)[0] - run.model_state[0])
            most[i], sums[i] = max(most[i], g), sums[i] + g
        last[i] = run.model_state[0]
    for eps in np.quantile(most, [0.5, 0.9, 0.98]):
        assert np.mean(most > eps) - 0.02 <= p.chance(eps)
    assert most.mean() <= p.average_largest() and sums.mean() <= p.average_sum()
    fixed = last[::2]  # these runs used the input 0.5 all the time
    assert fixed.mean() == pytest.approx(1.5, abs=0.02)
    assert fixed.std() == pytest.approx(0.04 * np.sqrt(15), rel=0.06)


def test_bounded_part_is_reached():
    """Without noise the bound is the exact largest gap: 0.1 per step of the model's input."""
    c = linear(1.0, core.Box([-1], [1]), B=[[1.0]])
    a = linear(1.0, core.Box([-1], [1]), B=[[0.9]])
    p = core.GaussianPair(c, a, 5)
    assert p.chance(0.49) == 1 and p.chance(0.51) == 0
    assert p.average_largest(400) == pytest.approx(0.5, rel=0.01)
    assert p.average_sum() == pytest.approx(0.1 * 15)


def test_inputs_that_leave_their_set():
    free = controlled()
    assert free.input_exit == 0 and free.until == ""
    tight = controlled(U=core.Box([-0.4], [0.4]))
    assert 0 < tight.input_exit < 1
    claim = tight.distance(core.GapAbove(0.6)).claim
    assert "input set" in claim.until and tight.chances([0.6]).claim.until == claim.until
    # one step, by hand: u = 0.4 v + K gap with gap = 0 at the start, so u lies in [-0.12, 0.2]
    assert controlled(1, core.Box([-0.12], [0.2])).input_exit == 0
    assert controlled(1, core.Box([-0.12], [0.19])).input_exit == 1


def test_unbounded_model_inputs():
    c, a = noisy(1.0, 0.1, everywhere(1), B=[[1.0]]), noisy(1.0, 0.1, everywhere(1), B=[[0.9]])
    p = core.GaussianPair(c, a, 3)
    assert p.chance(5.0) == 1
    with pytest.raises(ValueError, match="bounded set"):
        p.distance()
    same = core.GaussianPair(c, noisy(1.0, 0.05, everywhere(1), B=[[1.0]]), 3)
    assert same.chance(1.0) < 1e-6  # the same input cancels


def test_noise_matrix_and_mean_are_read():
    a = LinearGaussianSystem(linear(0.9), np.array([[-0.2]]))
    assert core.GaussianPair(noisy(0.9, 0.25), a, 5, draws="same").chance(0.5) > 0.1
    best = core.GaussianPair(noisy(0.9, 0.25), a, 5).average_squares()
    assert best == pytest.approx(room(5).average_squares())
    shifted = core.StochasticSystem.from_nominal(linear(0.9), core.GaussianNoise(0.1, std=0.2))
    p = core.GaussianPair(shifted, noisy(0.9, 0.2), 1)
    assert p.chance(0.099) == 1 and p.chance(0.101) == 0


def test_what_is_refused():
    with pytest.raises(ValueError, match="singular value"):
        room(draws=[[1.1]])
    with pytest.raises(ValueError, match="interface"):
        core.GaussianPair(noisy(np.eye(2), np.eye(2), C=[[1.0, 0.0]]), noisy(1.0, 1.0), 3)
    cut = core.GaussianNoise(std=1.0, support=core.Box([-1], [1]))
    with pytest.raises(TypeError, match="cut-off"):
        core.GaussianPair(core.StochasticSystem.from_nominal(linear(0.9), cut), linear(0.9), 3)
    with pytest.raises(ValueError, match="process of its own"):
        vector_pair().chance(1.0, "falling")
    run = CoupledRun(controlled(), lambda t, a: [0.0], np.random.default_rng(0))
    u = run.input([0, 0])
    with pytest.raises(ValueError, match="disturbance"):
        run.observe(np.zeros(2) + u)


# ------------------------------------------------------------------------------ certificates


def quiet_pair(A=0.9, state=None):
    s = linear(A) if state is None else core.LinearSystem(
        A=[[A]], state_space=state, input_space=NONE)  # fmt: skip
    return core.SystemPair(s, s)


GAP2 = core.Quadratic([[1.0, -1.0], [-1.0, 1.0]])


def test_certificate_of_the_quiet_systems():
    """By hand: 1 - (1 - 0.0025 / 0.25)^60 = 0.4528."""
    cert = core.check_certificate(quiet_pair(), GAP2, core.Decrease(0.81))
    zero = (np.zeros(1), np.zeros(1))
    g = core.certificate_chance(cert, room().noise_covariance(), 0.5, 60, zero)
    assert g.claim.value == pytest.approx(1 - 0.99**60, rel=1e-6)
    assert g.claim.value > room().chance(0.5)
    bounded = quiet_pair(state=core.Box([-1], [1]))
    cert = core.check_certificate(bounded, GAP2, core.Decrease(0.81))
    with pytest.raises(ValueError, match="every state"):
        core.certificate_chance(cert, room().noise_covariance(), 0.5, 60, zero)


# ------------------------------------------------------------------------------ carrying over


def test_goal_carries_over():
    """Room within 2 for 60 steps: the model stays within 1.6 with at least 98.7 %."""
    model = core.GaussianPair(noisy(0.9, 0.2), linear(0.9), 60)  # against a room at rest
    p = 1 - model.chance(1.6)
    d = room().distance(core.GapAbove(0.4))
    goal = core.Goal("safety", horizon=60)
    g = core.carry_probability(d, goal, p, harder_by=0.4)
    assert g.claim.probability == pytest.approx(p - d.claim.value)
    truth = 0.9874
    assert 0.973 < g.claim.probability < truth
    assert g.conditional()  # the model's probability was only stated
    with pytest.raises(ValueError, match="harder"):
        core.carry_probability(d, goal, p, harder_by=0.3)
    with pytest.raises(ValueError, match="60 steps"):
        core.carry_probability(d, core.Goal("safety", horizon=61), p, harder_by=0.4)
    with pytest.raises(ValueError, match="60 steps"):
        core.carry_probability(d, "safety", p, harder_by=0.4)
    with pytest.raises(ValueError, match="between"):
        core.carry_probability(d, core.Goal("safety", horizon=60, at_all_times=True), p,
                               harder_by=0.4)  # fmt: skip
    with pytest.raises(TypeError, match="average"):
        core.carry_probability(room().distance(), goal, p, harder_by=0.4)


def test_heater_example_of_the_first_part():
    """x+ = x + u w, heater works with 70 % (room) and 80 % (model): goal 20 from 18 in 2 steps,
    64 % in the model, at least 45 % in the room, 49 % in truth."""

    def heater(p):
        P = np.zeros((3, 1, 3))
        for q in range(3):
            P[q, 0, min(q + 1, 2)] += p
            P[q, 0, q] += 1 - p
        return core.MarkovTransitions.from_dense(P)

    gap = core.output_gaps([18, 19, 20], [18, 19, 20])
    d = core.random_distance(heater(0.7), heater(0.8), gap, 2, core.GapAbove(0), start=(0, 0))
    g = core.carry_probability(d.guarantee(0, 0), core.Goal("reach_avoid", horizon=2), 0.64)
    assert g.claim.probability == pytest.approx(0.45)


def test_runs_that_end_early():
    p = controlled(U=core.Box([-0.6], [0.6]))
    d = p.distance(core.GapAbove(0.7))
    goal = core.Goal("safety", horizon=15)
    with pytest.raises(ValueError, match="ends"):
        core.carry_probability(d, goal, 1.0, harder_by=0.7)
    g = core.carry_probability(d, goal, 1.0, harder_by=0.7, model_end_fails=True,
                               real_end=p.input_exit)  # fmt: skip
    assert g.claim.probability == pytest.approx(max(0, 1 - d.claim.value - p.input_exit))
    with pytest.raises(ValueError, match="largest"):
        core.carry_cost(p.distance(core.SumOfGaps()), "energy", 1.0, slope=1.0,
                        model_end_fails=True, real_end=0.0)  # fmt: skip


def test_cost_carries_over():
    """Cost sum |x_k|: the true averages are sums of folded normals."""
    p = room()
    free = linear(0.9)
    real = core.GaussianPair(noisy(0.9, 0.25), free, 60).average_sum()
    model = core.GaussianPair(noisy(0.9, 0.2), free, 60).average_sum()
    g = core.carry_cost(p.distance(core.SumOfGaps()), "sum of |x|", model, slope=1.0)
    assert g.claim.value == pytest.approx(real)  # no loss here: 0.25 = 0.2 + 0.05
    assert g.claim.to_dict()["kind"] == "average_cost_bound"
    d = p.distance(core.GapAbove(0.4))
    g = core.carry_cost(d, "leaves the zone", 0.1, largest=1.0)
    assert g.claim.value == pytest.approx(0.1 + d.claim.value)
    with pytest.raises(ValueError, match="slope"):
        core.carry_cost(p.distance(), "x", 1.0)


# ------------------------------------------------------------------ faults found by the reviews


def simulate(pair, F, rng, runs=4000):
    """The model's noise of the first step when the real noise is ``F xi``, drawn here."""
    A, out = pair._c.A, []
    for _ in range(runs):
        run = pair.controller(lambda t, a: np.zeros(0), rng)
        run.input(np.zeros(len(A)))
        out.append(run.observe(F @ rng.standard_normal(F.shape[1])))
    return np.cov(np.array(out).T)


@pytest.mark.parametrize("seed", range(4))
def test_noise_in_one_direction_only(seed):
    """The rounding of the root of a covariance of rank 1 is not a second noise that was seen."""
    rng = np.random.default_rng(seed)
    F, A = rng.standard_normal((2, 1)), np.array([[1.0, 0.1], [0.0, 0.9]])
    noise = core.GaussianNoise(0.0, F @ F.T)
    real = core.StochasticSystem.from_nominal(linear(A), noise)
    p = core.GaussianPair(real, noisy(A, np.diag([0.2, 0.3])), 3)
    assert np.linalg.matrix_rank(p._c.F) == 1
    assert simulate(p, F, rng) == pytest.approx(np.diag([0.04, 0.09]), abs=0.012)


def test_small_units_are_not_rounding():
    """A state in a large unit has a tiny noise, which must stay."""
    s = core.StochasticSystem.from_nominal(linear(np.eye(2)), core.GaussianNoise(std=[1.0, 1e-9]))
    p = core.GaussianPair(s, linear(np.eye(2)), 1)
    assert np.diag(p._c.F) == pytest.approx([1.0, 1e-9])


def test_identical_systems_have_no_gap():
    """Same systems, noises that depend on each other: the gap is exactly 0, so the answer that
    may use the whole input set never leaves it."""
    box = core.Box([-1.0], [1.0])
    A, B, F = [[1.0, 0.1], [0.0, 0.9]], [[0.3], [1.0]], [[0.3, 0.1], [0.05, 0.2]]
    maps = LinearInterface(np.eye(1), np.zeros((1, 2)), np.array([[-0.5, -0.5]]), np.eye(2))
    p = core.GaussianPair(noisy(A, F, box, B=B), noisy(A, F, box, B=B), 20, interface=maps)
    assert p.input_exit == 0 and p.chance(1e-9) == 0
    rng, x = np.random.default_rng(0), np.zeros(2)
    run = p.controller(lambda t, a: [1.0], rng)
    for _ in range(20):
        u = run.input(x)  # both arrays are changed in place below
        x[:] = np.array(A) @ x + np.array(B) @ u + np.array(F) @ rng.standard_normal(2)
        u[:] = 7.0
        run.observe(x[:, None])
        assert run.model_state == pytest.approx(x, abs=1e-9)
    assert not run.left_inputs


def test_controller_refuses_what_the_bounds_do_not_cover():
    p = controlled(U=core.Box([-0.1], [0.1]))
    with pytest.raises(ValueError, match="outside the input set of the model"):
        p.controller(lambda t, a: [50.0], np.random.default_rng(0)).input([0, 0])
    run = p.controller(lambda t, a: [0.5], np.random.default_rng(0))
    run.input([0, 0])  # u = 0.4 * 0.5 = 0.2
    assert run.left_inputs
    with pytest.raises(ValueError, match="outside its set"):
        run.observe([0, 0], [1.0])
    with pytest.raises(ValueError, match="finite"):
        core.GaussianPair(linear(0.9), linear(0.9), 5, start=([np.nan], [0.0]))


def test_long_runs_of_an_unstable_model():
    """x+ = 2 x + u and u = v - 1.5 gap: the gap stays small, the states overflow."""
    U = everywhere(1)
    maps = LinearInterface(np.eye(1), np.zeros((1, 1)), np.array([[-1.5]]), np.eye(1))
    c, a = noisy(2.0, 0.1, U, B=[[1.0]]), noisy(2.0, 0.05, U, B=[[1.0]])
    short, long = (core.GaussianPair(c, a, N, interface=maps) for N in (400, 3000))
    assert short.chance(0.25) < 0.01
    assert long.chance(0.25, "steps") == 1
    assert long.chance(0.25) == pytest.approx(3000 / 400 * short.chance(0.25), rel=0.05)
    assert long.average_sum() == np.inf


def test_far_tail_is_not_rounded_to_zero():
    exact = 2 * ndtr(-0.42 / 0.05)
    assert room(1).chance(0.42, "falling") == pytest.approx(exact, rel=1e-9)


def test_certificate_with_a_pair():
    """The largest covariance of all steps counts; a mean of the noise is refused; first states
    that are equal give V = 0 although the terms cancel only up to rounding."""
    zero = (np.zeros(1), np.zeros(1))
    cert = core.check_certificate(quiet_pair(), GAP2, core.Decrease(0.81))
    from_pair = core.certificate_chance(cert, room(), 0.5, 60)
    S = room().noise_covariance()
    assert from_pair.claim.value == core.certificate_chance(cert, S, 0.5, 60, zero).claim.value
    worst = [S] * 59 + [4 * S]
    assert core.certificate_chance(cert, worst, 0.5, 60, zero).claim.value == pytest.approx(
        1 - 0.96**60, rel=1e-6)  # fmt: skip
    shifted = core.StochasticSystem.from_nominal(linear(0.9), core.GaussianNoise(0.1, std=0.2))
    with pytest.raises(ValueError, match="mean of the noise"):
        core.certificate_chance(cert, core.GaussianPair(shifted, noisy(0.9, 0.2), 60), 0.5, 60)
    g = core.certificate_chance(cert, S, 0.5, 60, ([1 / 3], [1 / 3]))
    assert g.claim.value == from_pair.claim.value


def test_guarantee_of_the_model_has_to_fit():
    d, goal = room().distance(core.GapAbove(0.4)), core.Goal("reach_avoid", horizon=60)

    def model(horizon):
        return core.Guarantee(core.SatisfiedWithProbability("x", 1.0, horizon))

    with pytest.raises(ValueError, match="another number of steps"):
        core.carry_probability(d, goal, 1.0, harder_by=0.4, model=model(None))
    safe = core.Goal("safety", horizon=60)
    for given in (model(None), model(60), d):  # that it is about the harder goal is stated only
        assert core.carry_probability(d, safe, 1.0, harder_by=0.4, model=given).conditional()
