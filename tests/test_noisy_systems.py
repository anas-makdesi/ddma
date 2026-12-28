"""Real systems seen through noisy readings (R-0233): bounds of the reading probabilities over a
cell, the example calculated by hand on the theory page, and plans compared with simulated runs."""

from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np
import pytest

from ddma import RectangularPartition
from ddma.core import (
    AdaptiveBoxPartition,
    Box,
    DiscreteTimeSystem,
    FinitePointPartition,
    FiniteSet,
    GaussianNoise,
    LinearSystem,
    NoisySensor,
    Plan,
    SampledNoise,
    StochasticSystem,
    UniformNoise,
    interval_abstraction,
    reading_ranges,
    sensed_abstraction,
)
from ddma.synthesis.noisy_systems import plan_bounds, start_probability

GRID = RectangularPartition.uniform
PUSH = FinitePointPartition([[-0.5], [0.5]])
SAFE = Box([0.0], [2.0])
# push right; then right again after the reading 0 (y < 1), left after 1
CART_PLAN = Plan([1, 0, 1, -1], [[2, 1], [3, 3], [3, 3], [0, 0]], 0)


def linear(A, B, noise, inputs, D=None):
    """x+ = A x + B u + w + noise, with w in the box D."""
    A, B = np.atleast_2d(A).astype(float), np.atleast_2d(B).astype(float)
    n = len(A)

    def box(lo, hi, u_lo, u_hi):
        def side(M, a, b):
            return a @ np.maximum(M, 0).T + b @ np.minimum(M, 0).T

        down = side(A, lo, hi) + side(B, u_lo, u_hi)
        up = side(A, hi, lo) + side(B, u_hi, u_lo)
        return (down, up) if D is None else (down + D.lo, up + D.hi)

    nominal = DiscreteTimeSystem(
        lambda x, u, w=None: x @ A.T + u @ B.T + (0 if D is None else w),
        state_space=Box([-np.inf] * n, [np.inf] * n),
        input_space=FiniteSet(inputs),
        disturbance=D,
        n_w=0 if D is None else n,
    )
    return StochasticSystem.from_nominal(nominal, noise, nominal_box=box)


def cart(n, boxes=(0.0, 1.0, 2.0), **options):
    noise = UniformNoise(Box([-0.5], [0.5]))
    model = interval_abstraction(linear(1, 1, noise, PUSH.points), GRID([0.0], [2.0], [n]), PUSH)
    return sensed_abstraction(model, NoisySensor(noise), RectangularPartition([boxes]), **options)


# ------------------------------------------------------------------------- by hand
@pytest.mark.parametrize("n, proven", [(2, 0.5), (4, 0.75), (8, 0.875), (16, 0.921875)])
def test_cart_by_hand(n, proven):
    s = cart(n)
    left = np.arange(n + 1) < n // 2
    start = left / left.sum()
    r = plan_bounds(s, 2, safe=SAFE, plan=CART_PLAN, start=start)
    assert r.lower[left].min() == pytest.approx(proven, abs=1e-9)
    assert r.lower[-1] == 0.0
    # the true number at x = 1/2 is 23/24
    assert np.all(r.lower[left] <= 23 / 24) and np.all(r.upper[left] >= 23 / 24)
    found = plan_bounds(s, 2, safe=SAFE, start=start)
    assert found.best and found.average >= r.average - 1e-12
    np.testing.assert_allclose(found.ceiling[:-1], 1.0)


def test_cart_simulated():
    r = plan_bounds(cart(16), 2, safe=SAFE, plan=CART_PLAN)
    x, lines = r.controller.simulate(np.full((200_000, 1), 0.5), np.random.default_rng(0))
    assert np.all((x >= 0) & (x < 2), axis=(1, 2)).mean() == pytest.approx(23 / 24, abs=0.002)
    assert x.shape == (200_000, 3, 1) and np.all(lines[:, 0] == 0) and np.all(lines[:, 2] == 3)
    # one run by hand with the same controller
    c = r.controller
    line = c.start()
    assert c.choose(line) == 0.5
    assert c.choose(c.update(line, [0.99])) == 0.5
    assert c.choose(c.update(line, [1.0])) == -0.5  # the boxes are half-open
    assert c.choose(c.update(c.update(line, [7.0]), [-3.0])) is None


def test_more_reading_boxes_can_prove_less():
    """R-0233, item 4: a plan that fails after a reading in [0, 2) from the cell [0, 2]."""
    sensor = NoisySensor(GaussianNoise(0.0, std=[1.0]))
    X = GRID([0.0], [2.0], [1])
    one = reading_ranges(sensor, X, RectangularPartition([[-1.0, 0.0, 2.0, 3.0]]))
    two = reading_ranges(sensor, X, RectangularPartition([[-1.0, 0.0, 1.0, 2.0, 3.0]]))
    fails = one.mean(np.tile([0.0, 1.0, 0.0], (2, 1)), 0, highest=True)
    assert fails[0] == pytest.approx(0.6827, abs=1e-4)
    fails = two.mean(np.tile([0.0, 1.0, 1.0, 0.0], (2, 1)), 0, highest=True)
    assert fails[0] == pytest.approx(0.7658, abs=1e-4)
    # a box that is split may only lose
    coarse, fine = cart(8), cart(8, (0.0, 0.5, 1.0, 1.5, 2.0))
    same = Plan([1, 0, 1, -1], [[2, 2, 1, 1], [3] * 4, [3] * 4, [0] * 4], 0)
    a = plan_bounds(coarse, 2, safe=SAFE, plan=CART_PLAN).lower
    assert np.all(plan_bounds(fine, 2, safe=SAFE, plan=same).lower <= a + 1e-12)


# --------------------------------------------------------------- ranges of the readings
def test_ranges_hold_at_every_state():
    """Probabilities at random states, inputs and offsets lie in the ranges, and for the identity
    the ranges are reached."""
    rng = np.random.default_rng(1)
    X = GRID([-1.0, 0.0], [1.0, 2.0], [3, 2])
    E = Box([-0.2], [0.1])
    sensors = {
        "whole state": NoisySensor(GaussianNoise([0.0, 0.0], std=[0.3, 0.6])),
        "difference": NoisySensor.linear([[1.0, -0.5]], GaussianNoise(0.0, std=[0.4]), offset=E),
        "noise grows": NoisySensor(
            GaussianNoise(0.0, std=[1.0]),
            lambda X, U: X[:, :1] * U,
            lambda a, b, c, d: (
                np.minimum(a[:, :1] * c, a[:, :1] * d),
                np.maximum(b[:, :1] * c, b[:, :1] * d),
            ),
            scale=lambda X, U: 0.2 + X[:, 1:],
            scale_box=lambda a, b, c, d: (0.2 + a[:, 1:], 0.2 + b[:, 1:]),
            uses_input=True,
        ),
    }
    U = np.array([[1.0], [2.0]]), np.array([[1.5], [2.0]])
    for name, sensor in sensors.items():
        if sensor.n_y == 2:
            Y = GRID([-1.0, 0.0], [1.0, 2.0], [3, 4])
        else:
            Y = GRID([-1.5], [1.5], [6])
        seen = reading_ranges(sensor, X, Y, U if sensor.uses_input else None)
        assert seen.n_states == X.n_cells + 1 and seen.n_readings == Y.n_cells
        lo, hi = Y.cell_boxes(np.arange(Y.n_cells))
        lo[lo <= Y.lo], hi[hi >= Y.hi] = -np.inf, np.inf
        low, high = np.full((2, X.n_cells, Y.n_cells), np.nan)
        for q in range(X.n_cells):
            a, b = X.cell_boxes([q])
            corners = np.array([[a[0, 0], b[0, 1]], [b[0, 0], a[0, 1]]])
            x = np.vstack([a, b, corners, a + rng.random((400, 2)) * (b - a)])
            for p in range(2 if sensor.uses_input else 1):
                u = U[0][p] + rng.random((len(x), 1)) * (U[1][p] - U[0][p])
                e = None if sensor.offset is None else rng.uniform(E.lo, E.hi, (len(x), 1))
                P = sensor.box_probability(x, lo, hi, u if sensor.uses_input else None, e)
                np.testing.assert_allclose(P.sum(axis=1), 1.0, atol=1e-9)
                least, most = seen.bounds(p)
                assert np.all(P >= least[q] - 1e-12) and np.all(P <= most[q] + 1e-12), name
                low[q], high[q] = P.min(axis=0), P.max(axis=0)
        if name == "whole state":
            np.testing.assert_allclose(least[:-1], low, atol=1e-12)
            np.testing.assert_allclose(most[:-1], high, atol=0.01)
        # nothing is known outside the grid
        assert np.all(least[-1] == 0) and np.all(most[-1] == 1)


def test_sensor_samples_follow_the_probabilities():
    rng = np.random.default_rng(2)
    E = Box([0.0], [0.4])
    s = NoisySensor.linear([[2.0, -1.0]], GaussianNoise(0.0, std=[1.0]), offset=E, scale=0.5)
    x = np.array([0.5, 0.25])
    y = s.read(np.tile(x, (100_000, 1)), rng, error=[0.4])
    assert y.mean() == pytest.approx(1.15, abs=0.01) and y.std() == pytest.approx(0.5, abs=0.01)
    p = s.box_probability(x, [[1.0]], [[1.5]], offset=[0.4])[0, 0]
    assert np.mean((y >= 1.0) & (y <= 1.5)) == pytest.approx(p, abs=0.01)
    assert s.read(x, rng).shape == (1, 1)
    with pytest.raises(ValueError, match="offset"):
        s.read(x, rng, error=[0.5])


# ----------------------------------------------------------- plans on the real system
def success(x, wanted, bad=None):
    """Runs that enter ``wanted`` before ``bad``."""
    hit = np.array([wanted.contains(row) for row in x])
    lost = np.zeros_like(hit) if bad is None else np.array([bad.contains(row) for row in x])
    first = np.where(hit.any(axis=1), hit.argmax(axis=1), x.shape[1])
    return first < np.where(lost.any(axis=1), lost.argmax(axis=1), x.shape[1])


@pytest.mark.parametrize("must_know", [False, True])
def test_reach_avoid_with_partly_covered_cells(must_know):
    """Sets that cut through cells, a worst-case disturbance and an offset of the sensor: the
    simulated frequency lies between the two numbers of the cell for several adversaries."""
    D, E = Box([-0.05], [0.05]), Box([-0.1], [0.1])
    system = linear(1, 1, GaussianNoise(0.0, std=[0.15]), PUSH.points, D)
    model = interval_abstraction(system, GRID([-1.0], [3.0], [80]), PUSH)
    sensor = NoisySensor(GaussianNoise(0.0, std=[0.2]), offset=E)
    s = sensed_abstraction(model, sensor, GRID([-1.0], [3.0], [16]), first_reading=True)
    target, avoid = Box([1.51], [2.52]), Box([-9.0], [-0.49])
    start = UniformNoise(Box([0.0], [1.0]))
    r = plan_bounds(
        s, 4, target=target, avoid=avoid, start=start, must_know=must_know, search="beliefs",
        limit=60,
    )  # fmt: skip
    assert not r.best and 0.3 < r.average < r.average_ceiling <= 1
    assert r.average == pytest.approx(r.average_for(start))
    rng = np.random.default_rng(3)
    for x0 in (0.02, 0.61):
        lower, upper, _ = r.at([x0])
        for side in (-1, 0, 1):
            x, lines = r.controller.simulate(
                np.full((20_000, 1), x0),
                rng,
                disturbance=lambda t, X, U, side=side: np.full_like(X, 0.05 * side),
                offset=lambda t, X, side=side: np.full_like(X, -0.1 * side),
            )
            if must_know:
                plan = r.controller.plan
                ended = plan.inputs[lines] < 0
                assert ended[:, -1].all()
                at = ended.argmax(axis=1)
                here = x[np.arange(len(x)), at]
                ok = target.contains(here)
                bad = np.array([np.any(row[: k + 1] <= -0.49) for row, k in zip(x, at)])
                ok &= ~bad
            else:
                ok = success(x, target, avoid)
            assert lower - 0.012 <= ok.mean() <= upper + 0.012


@pytest.mark.parametrize("must_know", [False, True])
def test_heated_room_without_a_limit(must_know):
    """Reach 20.5 to 21.5 degrees, never outside 15 to 25, a thermometer with errors of size 1."""
    nominal = LinearSystem(
        [[0.9833]], [[0.8]], Box([-np.inf], [np.inf]), FiniteSet([[0.0], [1.0]]), c=[0.1]
    )
    system = StochasticSystem.from_nominal(nominal, GaussianNoise(0.0, std=[0.5]))
    model = interval_abstraction(
        system, GRID([15.0], [25.0], [20]), FinitePointPartition([[0.0], [1.0]])
    )
    s = sensed_abstraction(
        model, NoisySensor(GaussianNoise(0.0, std=[1.0])), GRID([15.0], [25.0], [12])
    )
    target, safe, start = Box([20.5], [21.5]), Box([15.0], [25.0]), GaussianNoise(17.0, std=[0.7])
    goal = dict(target=target, safe=safe, start=start, must_know=must_know, search="beliefs")
    r = plan_bounds(s, None, **goal)
    assert r.horizon is None and "R-0282" in r.guarantee.results
    assert r.average > plan_bounds(s, 5, limit=60, **goal).average
    assert r.average > (0.15 if must_know else 0.95)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="steps"):
        r.controller.simulate(np.full((2, 1), 17.0), rng)
    x, lines = r.controller.simulate(start.sample(rng, 5000), rng, steps=200)
    inside = (x[..., 0] >= 20.5) & (x[..., 0] <= 21.5)
    if must_know:  # what counts is where the system is when the plan ends
        inside &= r.controller.plan.inputs[lines] < 0
    out = (x[..., 0] < 15) | (x[..., 0] > 25)
    before = np.arange(x.shape[1]) < np.where(out.any(1), out.argmax(1), x.shape[1])[:, None]
    assert r.average <= (inside & before).any(axis=1).mean() + 0.02


def test_speed_is_not_measured():
    """Two states, position and speed, with a reading of the position only. A plan that remembers
    does better than any single input repeated, and its number holds in simulation."""
    noise = GaussianNoise([0.0, 0.0], std=[0.05, 0.1])
    push = FinitePointPartition([[-0.5], [0.0], [0.5]])
    system = linear([[1, 1], [0, 1]], [[0.5], [1.0]], noise, push.points)
    safe = Box([-1.5, -1.0], [1.5, 1.0])
    model = interval_abstraction(system, GRID([-1.5, -1.0], [1.5, 1.0], [30, 20]), push)
    sensor = NoisySensor.linear([[1.0, 0.0]], GaussianNoise(0.0, std=[0.1]))
    s = sensed_abstraction(model, sensor, GRID([-1.5], [1.5], [10]))
    start = GaussianNoise([0.0, 0.0], std=[0.3, 0.3])
    r = plan_bounds(s, 3, safe=safe, start=start, search="beliefs", limit=40)
    blind = max(
        plan_bounds(
            s, 3, safe=safe, start=start,
            plan=Plan([p, p, p, -1], [[1] * 10, [2] * 10, [3] * 10, [0] * 10]),
        ).average
        for p in range(3)
    )  # fmt: skip
    rng = np.random.default_rng(4)
    x, _ = r.controller.simulate(start.sample(rng, 40_000), rng)
    runs = np.all((x >= safe.lo) & (x <= safe.hi), axis=(1, 2)).mean()
    assert blind + 0.05 < r.average <= runs + 0.005
    assert runs <= float(r.start @ r.upper) + 0.005 <= r.average_ceiling + 0.01


def test_input_dependent_sensor():
    """Looking (no motion, sharp reading) against moving (blurred reading)."""
    noise = UniformNoise(Box([-0.5], [0.5]))
    inputs = FinitePointPartition([[-0.5], [0.0], [0.5]])
    model = interval_abstraction(
        linear(1, 1, noise, inputs.points), GRID([0.0], [2.0], [8]), inputs
    )
    sensor = NoisySensor(
        noise,
        scale=lambda X, U: 0.1 + 2 * np.abs(U),
        scale_box=lambda a, b, c, d: (0.1 + 2 * np.abs(c), 0.1 + 2 * np.abs(c)),
        uses_input=True,
    )
    s = sensed_abstraction(model, sensor, RectangularPartition([[0.0, 1.0, 2.0]]))
    assert s.model.readings.n_inputs == 3
    look, move = (s.model.readings.bounds(p)[0] for p in (1, 2))
    assert look[0, 0] == pytest.approx(1.0) and move[2, 0] < look[2, 0]
    with pytest.raises(ValueError, match="before the first input"):
        sensed_abstraction(model, sensor, s.readings, first_reading=True)
    r = plan_bounds(s, 2, safe=SAFE, choose="worst", places=Box([0.6], [0.7]), search="beliefs")
    assert np.flatnonzero(r.places).tolist() == [2] and r.worst == r.lower[2]


def test_split_cells():
    """Cells of different sizes, and the plan of the even grid on them."""
    X = AdaptiveBoxPartition(GRID([0.0], [2.0], [4])).split([1, 2])
    noise = UniformNoise(Box([-0.5], [0.5]))
    model = interval_abstraction(linear(1, 1, noise, PUSH.points), X, PUSH)
    s = sensed_abstraction(model, NoisySensor(noise), RectangularPartition([[0.0, 1.0, 2.0]]))
    r = plan_bounds(s, 2, safe=SAFE, plan=CART_PLAN)
    lower = r.at(np.array([[0.1], [0.6], [0.9]]))[0]
    assert np.all(lower > 0.75) and np.all(lower <= 23 / 24)


# ------------------------------------------------------------------------- refusals
def test_start_probability():
    s = cart(4)
    b = start_probability(s, GaussianNoise(1.0, std=[1.0]))
    assert b.sum() == pytest.approx(1) and b[-1] == pytest.approx(0.3173, abs=1e-4)
    with pytest.raises(ValueError, match="5 probabilities"):
        start_probability(s, [0.5, 0.5])
    with pytest.raises(TypeError, match="law"):
        start_probability(s, Box([0.0], [1.0]))


def test_start_on_the_edge_of_two_cells():
    """Speed exactly 0 at the start, on the edge of two cells: counted once."""
    model = interval_abstraction(
        linear(np.eye(2), np.eye(2), GaussianNoise([0.0, 0.0], std=[0.1, 0.1]), [[0.0, 0.0]]),
        GRID([1.0, -1.0], [3.0, 1.0], [8, 4]),
        FinitePointPartition([[0.0, 0.0]]),
    )
    noise = GaussianNoise([0.0, 0.0], std=[0.1, 0.1])
    s = sensed_abstraction(model, NoisySensor(noise), GRID([1.0, -1.0], [3.0, 1.0], [2, 2]))
    b = start_probability(s, GaussianNoise([0.5, 0.0], std=[1.0, 0.0]))
    assert b[-1] == pytest.approx(1 - 0.30232, abs=1e-4)
    assert start_probability(s, GaussianNoise([2.0, 1.0], std=[0.1, 0.0]))[-1] < 1e-9


def test_worst_counts_every_possible_place():
    s = cart(4)
    # the last cell is only partly safe: possible, but nothing can be proven there
    r = plan_bounds(s, 2, safe=Box([0.0], [1.9]), start=[0.5, 0, 0, 0.5, 0], choose="worst")
    assert np.flatnonzero(r.places).tolist() == [0, 3] and r.worst == 0.0
    assert r.lower[0] > 0 and r.ceiling[3] == 1.0  # the plan is still chosen for the first cell
    # a set that ends on an edge does not count the neighbour that it only touches
    r = plan_bounds(s, 2, safe=SAFE, places=Box([0.5], [0.9]), start=[0.25] * 4 + [0])
    assert np.flatnonzero(r.places).tolist() == [1]
    with pytest.raises(ValueError, match="lies in places"):
        plan_bounds(s, 2, safe=SAFE, places=np.zeros(5, bool))


def test_refusals():
    noise = GaussianNoise(0.0, std=[1.0])
    s = cart(4)
    model, Y = s.abstraction, s.readings
    enabled = np.ones((4, 2), bool)
    enabled[0, 0] = False
    some = interval_abstraction(model.concrete, s.cells, PUSH, enabled=enabled)
    with pytest.raises(ValueError, match="every input must be enabled"):
        sensed_abstraction(some, NoisySensor(noise), Y)
    with pytest.raises(TypeError, match="known only from samples"):
        sensed_abstraction(model, NoisySensor(SampledNoise(np.zeros((5, 1)))), Y)
    with pytest.raises(ValueError, match="coordinates"):
        sensed_abstraction(model, NoisySensor(noise), GRID([0, 0], [1, 1], [2, 2]))
    with pytest.raises(ValueError, match="together with map_box"):
        NoisySensor(noise, lambda X, U: X)
    with pytest.raises(ValueError, match="scale_box"):
        NoisySensor(noise, scale=lambda X, U: X)
    with pytest.raises(ValueError, match="offset must be a Box"):
        NoisySensor(noise, offset=Box([0, 0], [1, 1]))
    with pytest.raises(ValueError, match="uses_input"):
        NoisySensor(noise, uses_input=True)
    with pytest.raises(ValueError, match="NaN"):
        s.reading([np.nan])
    with pytest.raises(ValueError, match="give safe"):
        plan_bounds(s, 2)
    with pytest.raises(ValueError, match="must_know"):
        plan_bounds(s, 2, safe=SAFE, must_know=True)


def test_heated_room_of_lesser_and_oishi(capsys):
    """Reproduction: Fig. 1(a) within 0.015 and the switching point of Fig. 2, on the grid of the
    paper; the proven numbers of the guide."""
    path = Path(__file__).parent.parent / "reproductions" / "tac2017_lesser.py"
    room = runpy.run_path(str(path))
    X = GRID([17.5], [22.0], [45])
    sensor = NoisySensor(GaussianNoise(0.0, std=[1.0]))
    Y = room["readings_grid"](0.5)
    grid, proven = room["one_state_per_cell"](X, sensor, Y), room["proven_model"](X, sensor, Y)
    safe = np.arange(91) < 90
    for mu, figure, first in [(17.5, 0.247, 1), (18.5, 0.546, 1), (19.0, 0.691, 0), (22, 0.488, 0)]:
        b = room["start_law"](X, mu)
        r = room["safety_plan"](grid, safe, 5, b, search="beliefs", limit=60)
        assert r.average == pytest.approx(figure, abs=0.015)
        assert r.plan.inputs[r.plan.start] == first
        low = room["safety_plan"](proven, safe, 5, b, plan=r.plan)
        assert low.average < r.average
    X = GRID([17.5], [22.0], [18])
    model = interval_abstraction(room["room"](0.5), X, room["HEATER"])
    s = sensed_abstraction(model, sensor, GRID([13.5], [26.0], [25]))
    start = GaussianNoise(20.0, std=[1.0])
    r = plan_bounds(s, 5, safe=Box([17.5], [22.0]), start=start, search="beliefs", limit=60)
    assert r.average == pytest.approx(0.845, abs=0.001)
    assert r.guarantee.claim.horizon == 5 and "R-0233" in r.guarantee.results
