"""A finished controller checked on a known system (ddma.methods.given_controller; R-0352)."""

import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.core import Box, ContinuousTimeSystem, DiscreteTimeSystem, LinearSystem, UnionSet
from ddma.methods.given_controller import (
    ControlledLoop,
    FinishedController,
    _LoopImage,
    check_controller,
    controller_from_control,
    pid_controller,
)
from ddma.methods.interval_reachability import JacobianBounds, sensitivity_bounds_interval

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import finished_controllers as example  # noqa: E402

LINE = LinearSystem([[1.2]], [[1.0]], Box([-6.0], [6.0]), Box([-1.0], [1.0]))
MINUS_X = FinishedController([[-1.0]], limits=1.0)


def pendulum(tau=0.1, push=0.2):
    return example.pendulum(tau, push)


def test_the_example_by_hand():
    # x = 5 is the border: 1.2 * 5 - 1 = 5. The last cell [4.98, 5] touches the next one there
    found = check_controller(LINE, MINUS_X, LINE.state_space, [600])
    lo, hi = found.cells.cell_boxes(np.flatnonzero(found.starts))
    assert np.allclose([lo.min(), hi.max()], [-4.98, 4.98])
    assert found.contains([[0.5], [4.97], [-4.97]]).all()
    assert not found.contains([[5.5], [5.01], [7.0]]).any()
    fails = found.loop.leaves([[4.9], [5.0], [5.5], [-5.5], [6.5]], LINE.state_space)
    assert fails.tolist() == [False, False, True, True, True]


def test_the_best_grid_controller_is_not_a_limit():
    """x+ = 4x + u, |u| <= 3, |x| <= 1: u = -4x cut off at 3 keeps [-1, 1]. On two cells no held
    input can: it moves [0, 1] to an interval of length 4."""
    system = LinearSystem([[4.0]], [[1.0]], Box([-1.0], [1.0]), Box([-3.0], [3.0]))
    given = FinishedController([[-4.0]], limits=3.0)
    found = check_controller(system, given, system.state_space, [2])
    assert found.share == 1.0 and found.best_share == 0.0


def test_pendulum_numbers_of_the_design():
    """The first test of the design (2026-12-26): 83.9 % and 80.2 % against 60.9 %."""
    pd = pid_controller(20, 0, 6, tau=0.1, limits=6, rate=True)
    weak = pid_controller(40, 0, 5, tau=0.1, limits=6, rate=True)
    system, slopes = pendulum()
    found = check_controller(system, pd, example.SAFE, [400, 400], slopes=slopes, inputs=None)
    assert found.share == pytest.approx(0.839, abs=6e-4) and found.best_share is None
    with pytest.raises(ValueError, match="not computed"):
        found.best_contains([[0.0, 0.0]])
    system, slopes = pendulum(push=1.0)
    for controller, share in ((pd, 0.802), (weak, 0.609)):
        found = check_controller(system, controller, example.SAFE, [300, 300], slopes=slopes)
        assert found.share == pytest.approx(share, abs=6e-4)
        assert found.best_share == pytest.approx(0.802, abs=6e-4)


def controllers():
    rng = np.random.default_rng(4)
    yield pid_controller(20, 0, 6, tau=0.1, limits=6, rate=True), None
    yield pid_controller(20, 5, 6, tau=0.1, limits=6, rate=True, integral_limits=0.3), None
    yield pid_controller(20, 0, 6, tau=0.1, limits=6, filter_time=0.05), [[1.0, 0.0]]
    both = {"filter_time": 0.1, "tracking_time": 0.4, "integral_limits": 0.2, "target": 0.05}
    yield pid_controller(18, 6, 4, tau=0.1, limits=(-5, 4), **both), [[1.0, 0.0]]
    for _ in range(3):
        A = rng.uniform(-0.4, 0.4, (2, 2))
        parts = [rng.uniform(-3, 3, s) for s in ((1, 2), (2, 2), (1, 2), (2, 1))]
        D, B, C, L = parts
        yield (
            FinishedController(
                D, A, B, C, limits=2, memory_limits=1, L=0.1 * L, b=[0.1, 0], d=[0.2]
            ),
            None,
        )


@pytest.mark.parametrize("number", range(7))
def test_boxes_hold_all_successors(number):
    """Slopes and successor boxes of random cells, against finite differences and samples."""
    controller, reading = list(controllers())[number]
    system, slopes = pendulum(push=0.5)
    loop = ControlledLoop(system, controller, reading, slopes)
    rng = np.random.default_rng(number)
    n = 2 + controller.n_memory
    lo = rng.uniform(-0.6, 0.5, (300, n))
    hi = lo + rng.uniform(0.0, 0.3, (300, n))
    J = loop.slope_limits(lo, hi)
    oracle = _LoopImage(loop, (np.array([-0.5]), np.array([0.5])))
    y_lo, y_hi = oracle.box_image(lo, hi)
    for _ in range(40):
        z, w = rng.uniform(lo, hi), rng.uniform(-0.5, 0.5, (300, 1))
        out = loop.step(z, w)
        assert np.all((out >= y_lo) & (out <= y_hi))
        i = rng.integers(n)
        z2 = z.copy()
        z2[:, i] = rng.uniform(lo[:, i], hi[:, i])
        gap = z2[:, i] - z[:, i]
        ok = np.abs(gap) > 1e-4
        slope = ((loop.step(z2, w) - out) / np.where(ok, gap, 1.0)[:, None])[ok]
        assert np.all(slope >= J.x_lo[ok, :, i] - 1e-7)
        assert np.all(slope <= J.x_hi[ok, :, i] + 1e-7)


@pytest.mark.parametrize("number, cells, memory_cells", [(1, 60, 21), (2, 80, 121)])
def test_proven_starts_survive(number, cells, memory_cells):
    controller, reading = list(controllers())[number]
    system, slopes = pendulum(push=0.1)
    found = check_controller(
        system, controller, example.SAFE, [cells, cells], slopes=slopes, reading=reading,
        memory_cells=memory_cells, inputs=None,
    )  # fmt: skip
    assert found.share > 0.7
    x = example.SAFE.sample(np.random.default_rng(0), 2000)
    assert not np.any(found.contains(x) & found.loop.leaves(x, example.SAFE, steps=150))


def test_pid_with_filter_and_back_calculation():
    """Two states of the controller, and a first memory that depends on the first reading."""
    W = Box([-0.02], [0.02])
    plant = LinearSystem(
        [[1.05]], [[0.1]], Box([-1.0], [1.0]), Box([-0.6], [0.6]), E=[[1.0]], disturbance=W
    )
    pid = pid_controller(
        2.0, 0.5, 0.1, tau=0.1, limits=0.6, target=0.1, filter_time=0.1, integral_limits=0.3,
        tracking_time=0.5,
    )  # fmt: skip
    found = check_controller(plant, pid, plant.state_space, [100], memory_cells=[31, 60])
    x = np.linspace(-1, 1, 2001)[:, None]
    fails = found.loop.leaves(x, plant.state_space)
    proven = found.contains(x)
    assert not np.any(proven & fails)
    assert 0.5 < proven.mean() <= 1 - fails.mean() < 0.95
    assert found.best_share >= proven.mean() - 0.02


def test_pid_is_the_textbook_recursion():
    """Åström and Murray, Feedback Systems, 2nd ed., eqs. (11.16) to (11.18)."""
    kp, ki, kd, tau, T, Tt, r, u0 = 3.0, 2.0, 0.7, 0.1, 0.25, 0.5, 0.4, 0.3
    pid = pid_controller(
        kp, ki, kd, tau=tau, limits=(-1.0, 2.0), target=r, rest_input=u0, filter_time=T,
        integral_limits=0.4, tracking_time=Tt,
    )  # fmt: skip
    readings = np.random.default_rng(0).uniform(-2, 2, 50)
    memory, total = pid.first_memory(readings[:1, None]), 0.0
    cut, rate, last = 0, 0.0, r - readings[0]
    for y in readings:
        e = r - y
        rate, last = (T * rate + e - last) / (T + tau), e
        v = u0 + kp * e + ki * total + kd * rate
        u = min(max(v, -1.0), 2.0)
        cut += u != v
        got, memory = pid.answer(memory, [[y]])
        assert got[0, 0] == pytest.approx(u)
        total = min(max(total + tau * e + tau / Tt * (u - v) / ki, -0.4), 0.4)
        assert memory[0, 0] == pytest.approx(total)
    assert 5 < cut < 50
    pd = pid_controller(2, 0, 1, tau=tau, limits=9, rate=True, target=1.0)
    assert pd.answer(np.zeros((1, 0)), [[0.5, 0.2]])[0][0, 0] == pytest.approx(2 * 0.5 - 0.2)


def test_pid_asks_for_its_limits():
    for bad in (
        {"limits": None},
        {"ki": 1.0},
        {"kd": 1.0},
        {"kd": 1.0, "rate": True, "filter_time": 1.0},
        {"kd": 1.0, "filter_time": -0.05},
        {"filter_time": 1.0},
        {"integral_limits": 1.0},
        {"ki": 1.0, "tracking_time": 0.01},
        {"tau": 0.0},
    ):
        with pytest.raises(ValueError):
            pid_controller(**{"kp": 1.0, "tau": 0.1, "limits": 1.0, **bad})


def test_controllers_from_python_control():
    control = pytest.importorskip("control")
    slow = control.ss([[-2.0]], [[1.0]], [[3.0]], [[0.5]])
    held = controller_from_control(slow, tau=0.1, limits=10)
    exact = control.sample_system(slow, 0.1, method="zoh")
    assert np.allclose(held.A, exact.A) and np.allclose(held.B, exact.B)
    again = controller_from_control(exact, limits=10)
    assert np.allclose(again.A, held.A) and np.allclose(again.D, 0.5)
    on_error = controller_from_control(slow, tau=0.1, limits=10, target=1.0, rest_input=0.2)
    u, memory = on_error.answer([[0.0]], [[0.4]])
    assert u[0, 0] == pytest.approx(0.5 * 0.6 + 0.2)
    assert memory[0, 0] == pytest.approx(held.B[0, 0] * 0.6)
    gain = controller_from_control(control.tf([2.0], [1.0], 0.1), limits=1)
    assert gain.n_memory == 0 and gain.answer(np.zeros((1, 0)), [[0.2]])[0][0, 0] == 0.4
    with pytest.raises(ValueError, match="period"):
        controller_from_control(slow, limits=1)
    with pytest.raises(ValueError, match="acts every"):
        controller_from_control(exact, tau=0.2, limits=1)
    with pytest.raises(TypeError):
        controller_from_control(3.0, limits=1)


def test_memory_box():
    c = FinishedController([[0.0]], [[0.5]], [[1.0]], [[1.0]], limits=1)
    box = c.memory_box([-1.0], [3.0])  # the sum of 0.5^k y
    assert np.allclose([box.lo, box.hi], [[-2.0], [6.0]], atol=1e-6)
    rng = np.random.default_rng(0)
    c = FinishedController(
        np.zeros((1, 2)), [[0.6, 0.5], [-0.5, 0.6]], np.eye(2), np.ones((1, 2)), limits=1,
        b=[0.1, 0.0], start=[2.0, 0.0], start_gain=[[0.0, 1.0], [0.0, 0.0]],
    )  # fmt: skip
    box = c.memory_box([-1.0, 0.0], [1.0, 2.0])
    y = rng.choice([0.0, 1.0], (2000, 60, 2)) * [2.0, 2.0] + [-1.0, 0.0]
    m = c.first_memory(y[:, 0])
    top = m.max(axis=0)
    for k in range(60):
        assert box.contains(m).all()
        m = c.answer(m, y[:, k])[1]
        top = np.maximum(top, m.max(axis=0))
    assert np.all(box.hi < 1.6 * top)  # and it is not far too large
    integrator = FinishedController([[0.0]], [[1.0]], [[1.0]], [[1.0]], limits=1)
    with pytest.raises(ValueError, match="without end"):
        integrator.memory_box([-1.0], [1.0])
    tracking = FinishedController([[0.0]], [[0.5]], [[1.0]], [[1.0]], limits=1, L=[[1.0]])
    with pytest.raises(ValueError, match="no limits"):
        tracking.memory_box([-1.0], [1.0])
    limited = pid_controller(1, 1, tau=1, limits=1, integral_limits=2)
    assert limited.memory_box([-1.0], [1.0]).hi == [2.0]


def test_memory_that_starts_on_a_grid_line():
    """With an even number of memory cells the empty memory lies on a grid line; one of the two
    cells beside it is enough."""
    system, slopes = pendulum()
    pid = pid_controller(20, 5, 6, tau=0.1, limits=6, rate=True, integral_limits=0.3)
    shares = [
        check_controller(
            system, pid, example.SAFE, [60, 60], slopes=slopes, memory_cells=k, inputs=None
        ).share
        for k in (20, 21)
    ]
    assert shares[1] == pytest.approx(0.805, abs=6e-4)
    assert abs(shares[0] - shares[1]) < 0.01


def test_a_start_outside_the_memory_grid_is_not_proven():
    c = FinishedController([[-1.0]], [[0.5]], [[0.0]], [[0.0]], limits=1, start=[3.0])
    found = check_controller(LINE, c, LINE.state_space, [60], memory=Box([-1.0], [1.0]))
    assert found.share == 0.0 and found.best_share > 0.8


def test_sampled_system_in_continuous_time():
    """The solution over one period with slopes from interval analysis (the integration error is
    not counted): dx/dt = x + u, u = -2 x held for 0.1."""
    tau = 0.1
    plant = ContinuousTimeSystem(
        lambda x, u, w: x + u, state_space=Box([-1.0], [1.0]), input_space=Box([-2.0], [2.0])
    ).discretize(tau)
    S = sensitivity_bounds_interval(JacobianBounds([[1.0]], [[1.0]], [[1.0]], [[1.0]]), tau)
    slopes = (np.hstack([S.x_lo, S.w_lo]), np.hstack([S.x_hi, S.w_hi]))
    assert np.allclose(slopes[0], [[np.exp(tau), np.exp(tau) - 1]])
    u = FinishedController([[-2.0]], limits=2)
    assert check_controller(plant, u, plant.state_space, [21], slopes=slopes).share == 1.0


def test_safe_set_that_is_not_a_box():
    X = LINE.state_space
    safe = UnionSet([Box([-3.0], [-1.0]), Box([-2.0], [2.0])])
    found = check_controller(LINE, MINUS_X, safe, [120], X=X)
    assert found.share == pytest.approx(5.0 / 12.0, abs=0.02)
    assert not found.contains([[2.1], [-3.1]]).any()
    with pytest.raises(ValueError, match="needs a box"):
        check_controller(LINE, MINUS_X, safe, [120])


def test_wrong_questions_are_refused():
    system, slopes = pendulum()
    pd = pid_controller(20, 0, 6, tau=0.1, limits=6, rate=True)
    with pytest.raises(ValueError, match="give slopes"):
        check_controller(system, pd, example.SAFE, [5, 5])
    strong = pid_controller(20, 0, 6, tau=0.1, limits=7, rate=True)
    with pytest.raises(ValueError, match="its limits"):
        check_controller(system, strong, example.SAFE, [5, 5], slopes=slopes)
    with pytest.raises(ValueError, match="readings"):
        check_controller(system, MINUS_X, example.SAFE, [5, 5], slopes=slopes)
    with pytest.raises(ValueError, match="commands"):
        two = FinishedController(np.eye(2), limits=1)
        check_controller(system, two, example.SAFE, [5, 5], slopes=slopes)
    moving = ContinuousTimeSystem(
        lambda x, u, w: x + u, state_space=Box([-1.0], [1.0]), input_space=Box([-1.0], [1.0])
    )
    with pytest.raises(TypeError, match="discrete time"):
        check_controller(moving, MINUS_X, moving.state_space, [5], slopes=([[1, 1]], [[1, 1]]))
    boundless = DiscreteTimeSystem(
        lambda x, u, w: x + u + w, Box([-1.0], [1.0]), Box([-1.0], [1.0]), n_w=1
    )
    with pytest.raises(ValueError, match="bounded set"):
        one = np.ones((1, 3))
        check_controller(boundless, MINUS_X, boundless.state_space, [5], slopes=(one, one))


def test_guarantee():
    found = check_controller(LINE, MINUS_X, LINE.state_space, [60])
    g = found.guarantee
    assert g.claim.specification == "safety" and "R-0352" in g.results
    assert "instants" in g.note
    guess = lambda lo, hi: (np.array([[1.2, 1.0]]), np.array([[1.2, 1.0]]))  # noqa: E731
    guess.certified = False
    unsure = check_controller(LINE, MINUS_X, LINE.state_space, [60], slopes=guess)
    assert unsure.guarantee.status == "conditional" or any(
        not a.certified for d in unsure.guarantee.depends_on for a in d.assumptions
    )


def test_noisy_readings_are_refused():
    """x+ = 2x + u read with an error up to 1: the loop leaves the safe set, so no proof."""
    noisy = LinearSystem(
        [[2.0]], [[1.0]], Box([-0.5], [0.5]), Box([-1.0], [1.0]),
        measurement_noise=Box([-1.0], [1.0]),
    )  # fmt: skip
    with pytest.raises(ValueError, match="exact"):
        check_controller(noisy, FinishedController([[-2.0]], limits=1.0), noisy.state_space, [10])


def test_input_points_must_be_allowed():
    line = LinearSystem([[1.2]], [[1.0]], Box([-6.0], [6.0]), Box([-1.0], [1.0]))
    gain = FinishedController([[-1.0]], limits=1.0)
    with pytest.raises(ValueError, match="input points"):
        check_controller(line, gain, line.state_space, [10], inputs=[[-3], [0], [3]])
    found = check_controller(line, gain, line.state_space, [600], inputs=[[-1], [0], [1]])
    assert found.best_share < 0.84


def test_commands_may_reach_the_ends_of_the_inputs():
    half = LinearSystem([[0.5]], [[1.0]], Box([-1.0], [1.0]), Box([-1.0], [1.0]))
    assert check_controller(half, FinishedController([[-1.0]]), half.state_space, [10]).share == 1.0


def test_memory_range_is_refused_when_it_is_not_known():
    slow = FinishedController([[0.0]], [[0.99999]], [[1.0]], [[1e-7]])
    with pytest.raises(ValueError, match="too slowly"):
        slow.memory_box([-1.0], [1.0])
    one_side = FinishedController([[0.0]], [[0.5]], [[1.0]], [[1.0]], memory_limits=(0.0, np.inf))
    with pytest.raises(ValueError, match="one side"):
        one_side.memory_box([-1.0], [1.0])
    pinned = FinishedController([[0.0]], [[0.5]], [[1.0]], [[1.0]], memory_limits=0.0)
    half = LinearSystem([[0.5]], [[1.0]], Box([-1.0], [1.0]), Box([-1.0], [1.0]))
    with pytest.raises(ValueError, match="one value"):
        check_controller(half, pinned, half.state_space, [10])


def test_periods_and_plain_gains_from_control():
    control = pytest.importorskip("control")
    gain = controller_from_control(control.tf([2.0], [1.0]), tau=0.1, limits=1)
    assert gain.n_memory == 0 and gain.D.tolist() == [[2.0]]
    for tau in (0, -0.1):
        with pytest.raises(ValueError, match="positive"):
            controller_from_control(control.ss([[-5]], [[1]], [[-1]], [[-3]]), tau=tau, limits=1)


def test_large_gains_count_the_rounding():
    """x+ = u with u = K (x - 1/3), K = 1e8: exact successors stay in the boxes."""
    from fractions import Fraction

    from ddma.methods.given_controller import ControlledLoop, _LoopImage, _pushes

    line = LinearSystem([[0.0]], [[1.0]], Box([-1.0], [1.0]), Box([-1e9], [1e9]))
    K, d = 1e8, -1e8 / 3
    loop = ControlledLoop(line, FinishedController([[K]], d=[d], limits=1e9))
    x = 1 / 3 + np.random.default_rng(0).uniform(-1e-9, 1e-9, (200, 1))
    lo, hi = _LoopImage(loop, _pushes(line)).box_image(x, x, np.zeros((200, 1)))
    for p, a, b in zip(x[:, 0], lo[:, 0], hi[:, 0]):
        assert Fraction(a) <= Fraction(K) * Fraction(p) + Fraction(d) <= Fraction(b)


def test_a_given_controller_can_be_exported():
    import json

    from ddma.comparison._core import _plain

    given = FinishedController([[-1.0, -1.0]])
    assert json.loads(json.dumps(_plain(given)))["limits"] == [["-inf"], ["inf"]]
