"""The check of finished controllers on a system known from measurements (R-0260)."""

import numpy as np
import pytest

from ddma import BoundedDerivativeModel, PartitionedSimulatingMap, RectangularPartition
from ddma.core import Box, ChangeLimit, ContinuousTime, DataDrivenSystem, LinearSystem, Uncertainty
from ddma.methods.given_controller import FinishedController, check_controller, pid_controller
from ddma.methods.measured_controller import MeasuredImage, MeasuredLoop, _pieces, is_model

METHODS = ("two_matrix", "all_matrix", "lin_mono", "growth", "lin_growth")
CUT = FinishedController([[-1.0]], limits=1.0)


def line(n=400, method="growth", cells=(60, 10), slack=0.0, **more):
    """x+ = 1.2 x + u from n transitions."""
    rng = np.random.default_rng(0)
    X, U = rng.uniform(-6, 6, (n, 1)), rng.uniform(-1, 1, (n, 1))
    P = RectangularPartition([np.linspace(-6, 6, cells[0] + 1), np.linspace(-1, 1, cells[1] + 1)])
    A, B = (np.array([[v * (1 - slack)], [v * (1 + slack)]]) for v in (1.2, 1.0))
    return BoundedDerivativeModel.from_data(
        X, U, 1.2 * X + U, P, A[0], A[1], B[0], B[1], 0.0, 0.0, method=method, **more
    )


def loop_boxes(rng, lo, hi, k, size):
    a = rng.uniform(lo, hi, (k, len(lo)))
    return a, np.minimum(a + rng.uniform(0, size, a.shape) * (np.array(hi) - lo), hi)


def plant(x, u):
    """An unknown part f and a known part g."""
    f = np.stack([0.9 * x[:, 0] + 0.2 * np.sin(x[:, 1]), 0.8 * x[:, 1] + 0.3 * u[:, 0]], 1)
    return f, np.stack([0.1 * u[:, 0], -0.2 * x[:, 0]], 1)


def g(x, u):
    return plant(x, u)[1]


def g_bounds(x_lo, x_hi, u_lo, u_hi):
    return (
        np.stack([0.1 * u_lo[:, 0], -0.2 * x_hi[:, 0]], 1),
        np.stack([0.1 * u_hi[:, 0], -0.2 * x_lo[:, 0]], 1),
    )


F_SLOPES = ([[0.85, 0.1], [0, 0.75]], [[0.95, 0.2], [0, 0.85]], [[0], [0.25]], [[0], [0.35]])
W = np.array([0.0, 0.02])


def two_states(method="growth", known=True, n=3000):
    rng = np.random.default_rng(1)
    X, U = rng.uniform(-1, 1, (n, 2)), rng.uniform(-2, 2, (n, 1))
    f, gx = plant(X, U)
    P = RectangularPartition([np.linspace(-1, 1, 9), np.linspace(-1, 1, 7), np.linspace(-2, 2, 8)])
    part = {"g": g, "g_bounds": g_bounds} if known else {}
    Y = f + (gx if known else 0) + rng.uniform(-W, W, X.shape)
    return BoundedDerivativeModel.from_data(X, U, Y, P, *F_SLOPES, -W, W, method=method, **part)


# the slopes of f + g in (x, u)
ALL_SLOPES = (
    np.array([[0.85, 0.1, 0.1], [-0.2, 0.75, 0.25]]),
    np.array([[0.95, 0.2, 0.1], [-0.2, 0.85, 0.35]]),
)
PID = FinishedController(
    [[-1.5, -0.7]], [[0.9]], [[0.2, 0.0]], [[0.8]], limits=1.2, memory_limits=0.5, L=[[0.3]]
)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("known, slopes", [(True, None), (True, ALL_SLOPES), (False, None)])
def test_boxes_hold_the_true_next_states(method, known, slopes):
    rng = np.random.default_rng(2)
    loop = MeasuredLoop(two_states(method, known), PID, slopes=slopes)
    lo, hi = loop_boxes(rng, [-1, -1, -0.5], [1, 1, 0.5], 300, 0.4)
    a, b = MeasuredImage(loop).box_image(lo, hi)
    held = rng.uniform(-2, 2, (300, 1))
    c, d = MeasuredImage(loop, free=True).box_image(lo[:, :2], hi[:, :2], held)
    corners = [np.where(np.array(s), hi, lo) for s in np.ndindex(2, 2, 2)]
    for z in corners + [rng.uniform(lo, hi) for _ in range(40)]:
        u, memory = PID.answer(z[:, 2:], z[:, :2])
        for v, low, high in ((u, a, b), (held, c, d)):
            f, gx = plant(z[:, :2], v)
            x = f + known * gx
            assert np.all(x - W >= low[:, :2] - 1e-12) and np.all(x + W <= high[:, :2] + 1e-12)
        assert np.all(memory >= a[:, 2:]) and np.all(memory <= b[:, 2:])


def test_corner_rule_is_tighter_than_joined_cells():
    rng = np.random.default_rng(3)
    loop = MeasuredLoop(two_states(), PID)
    lo, hi = loop_boxes(rng, [-1, -1, -0.5], [1, 1, 0.5], 200, 0.15)
    both = loop.image(lo, hi)
    object.__setattr__(loop, "uses_slopes", False)
    joined = loop.image(lo, hi)
    assert np.all(both[0] >= joined[0] - 1e-12) and np.all(both[1] <= joined[1] + 1e-12)
    assert np.mean(both[1] - both[0]) < 0.8 * np.mean(joined[1] - joined[0])


def test_pieces_cover_each_box_once():
    edges = [np.array([0.0, 1.0, 2.0, 4.0]), np.array([0.0, 0.5, 1.0])]
    lo = np.array([[0.5, 0.5], [1.0, 0.0], [2.0, 1.0]])
    hi = np.array([[3.0, 1.0], [2.0, 0.7], [2.0, 1.0]])
    area = np.zeros(3)
    seen = np.zeros(3, int)
    for rows, cell, a, b in _pieces(edges, lo, hi):
        assert np.all(a <= b)
        for j, e in enumerate(edges):
            assert np.all(e[cell[:, j]] <= a[:, j]) and np.all(b[:, j] <= e[cell[:, j] + 1])
        np.add.at(area, rows, np.prod(b - a, axis=1))
        np.add.at(seen, rows, 1)
    assert np.allclose(area, np.prod(hi - lo, axis=1))
    assert seen.tolist() == [3, 2, 1]


def test_line_by_hand_from_measurements():
    # safe from [-5, 5], as with the equation (docs/methods/given-controller.md)
    known = check_controller(
        LinearSystem([[1.2]], [[1.0]], Box([-6.0], [6.0]), Box([-1.0], [1.0])),
        CUT, Box([-6.0], [6.0]), [600],
    )  # fmt: skip
    found = check_controller(line(), CUT, Box([-6.0], [6.0]), [600])
    assert found.share == pytest.approx(known.share, abs=1e-12)
    assert not found.contains([[5.05]])[0] and found.contains([[4.97]])[0]
    # less exact slopes cost something, and never prove a start that fails
    loose = check_controller(line(slack=0.1), CUT, Box([-6.0], [6.0]), [600])
    assert 0.5 < loose.share < found.share


def test_cells_of_the_model_are_the_default():
    found = check_controller(line(), CUT, Box([-6.0], [6.0]))
    assert found.cells.shape == (60,)
    part = check_controller(line(), CUT, Box([-5.1], [5.5]), inputs=None)
    assert part.cells.lo[0] == -5.1 and part.cells.hi[0] == 5.5 and part.best is None


def test_simulating_map_and_general_model():
    rng = np.random.default_rng(0)
    X, U = rng.uniform(-6, 6, (4000, 1)), rng.uniform(-1, 1, (4000, 1))
    P = RectangularPartition([np.linspace(-6, 6, 121), np.linspace(-1, 1, 21)])
    m = PartitionedSimulatingMap.from_data(np.hstack([X, U]), 1.2 * X + U, P, 0.0, 0.0)
    joined = check_controller(m, CUT, Box([-6.0], [6.0]))
    slopes = [[1.2, 1.0]], [[1.2, 1.0]]
    corner = check_controller(m, CUT, Box([-6.0], [6.0]), slopes=slopes)
    assert joined.guarantee.results.count("R-0352") == 0
    assert 0 < joined.share < corner.share < 10 / 12

    class Bounds:
        def successor_box(self, x_lo, x_hi, u_lo, u_hi):
            return 1.2 * x_lo + u_lo, 1.2 * x_hi + u_hi

    found = check_controller(Bounds(), CUT, Box([-6.0], [6.0]), [600])
    exact = check_controller(Bounds(), CUT, Box([-6.0], [6.0]), [600], slopes=slopes)
    assert 0 < found.share <= exact.share < 10 / 12
    assert not found.guarantee.depends_on[0].assumptions[0].certified  # nobody vouches for it
    with pytest.raises(ValueError, match="no grid"):
        check_controller(Bounds(), CUT, Box([-6.0], [6.0]))


def test_guarantee_names_the_model():
    found = check_controller(line(), CUT, Box([-6.0], [6.0]))
    g = found.guarantee
    assert {"R-0260", "R-0352"} <= set(g.results)
    relation = g.depends_on[0]
    model = relation.depends_on[0]
    assert model.claim.kind == "model_containment" and model.data is not None
    # the limits of the slopes that were given, not widened to contain 0
    assert model.assumptions[0].parameters["A_lo"] == pytest.approx(np.array([[1.2]]))
    assert relation.assumptions[0].certified


def test_guarantee_keeps_the_dates_of_the_model():
    m = line(change=ChangeLimit(rate=0.001), times=np.zeros(400), valid_dates=(0.0, 5.0))
    found = check_controller(m, CUT, Box([-6.0], [6.0]))
    dates = found.guarantee.valid_dates()
    assert (dates.first, dates.last) == (0.0, 5.0)
    assert 0 < found.share < 10 / 12


def test_wrong_input_is_refused():
    X = Box([-6.0], [6.0])
    m = line()
    assert is_model(m) and not is_model(LinearSystem([[1.0]], [[1.0]], X, X))
    with pytest.raises(ValueError, match="limits"):
        check_controller(m, FinishedController([[-1.0]], limits=2.0), X)
    with pytest.raises(ValueError, match="readings"):
        check_controller(m, pid_controller(1, 0, 1, tau=0.1, limits=1, rate=True), X)
    with pytest.raises(ValueError, match="inside the states"):
        check_controller(m, CUT, Box([-7.0], [6.0]), [10])
    with pytest.raises(TypeError, match="measurements only"):
        check_controller(m, CUT, X).loop.step([[0.0]])
    wrong = line(slack=0.0)
    wrong.components[0][1].v_upper[...] = -100.0
    with pytest.raises(ValueError, match="contradict"):
        check_controller(wrong, CUT, X)


def test_point_bounds():
    rng = np.random.default_rng(5)
    x, u = rng.uniform(-1, 1, (200, 2)), rng.uniform(-2, 2, (200, 1))
    f, gx = plant(x, u)
    for method in METHODS:
        m = two_states(method)
        lo, hi = m.point_bounds(x, u)
        assert np.all(lo <= f + gx - W) and np.all(f + gx + W <= hi)
        a, b = m.point_bounds(x, u, known=False, output=1)
        assert np.allclose(a + gx[:, 1], lo[:, 1]) and np.allclose(b + gx[:, 1], hi[:, 1])
    cell = m.bounds(x, u)
    assert np.mean(hi - lo) < 0.7 * np.mean(cell[1] - cell[0])


@pytest.mark.parametrize("shift", [1e4, 1e6])
def test_rounding_far_from_the_origin(shift):
    """x1+ = a (x1 - x2) + b u: small differences of large numbers."""
    from fractions import Fraction as Q

    rng = np.random.default_rng(4)
    missed = 0
    for _ in range(10):
        a, b = rng.uniform(0.1, 2), rng.uniform(0.1, 2)
        A, B = np.array([[a, -a], [0.0, 1.0]]), np.array([[b], [0.0]])
        X, U = shift + rng.uniform(-1, 1, (500, 2)), rng.uniform(-1, 1, (500, 1))
        exact = [Q(a) * (Q(x) - Q(y)) + Q(b) * Q(u) for (x, y), u in zip(X, U[:, 0])]
        P = RectangularPartition.uniform([shift - 1] * 2 + [-1], [shift + 1] * 2 + [1], [4] * 3)
        Y = np.column_stack([np.array([float(v) for v in exact]), X[:, 1]])
        m = BoundedDerivativeModel.from_data(X, U, Y, P, A, A, B, B, 0.0, 0.0, method="growth")
        loop = MeasuredLoop(m, FinishedController([[0.0, 0.0]], limits=1.0))
        x, u = shift + rng.uniform(-1, 1, (300, 2)), rng.uniform(-1, 1, (300, 1))
        lo, hi = MeasuredImage(loop, free=True).box_image(x, x, u)
        for k in range(300):
            true = Q(a) * (Q(x[k, 0]) - Q(x[k, 1])) + Q(b) * Q(u[k, 0])
            missed += not Q(lo[k, 0]) <= true <= Q(hi[k, 0])
        # whole cells: the extremes are at the corners
        a_lo, a_hi = P.project([0, 1]).cell_boxes(np.arange(16))
        lo, hi = MeasuredImage(loop, free=True).box_image(a_lo, a_hi, np.ones((16, 1)))
        for k in range(16):
            low = Q(a) * (Q(a_lo[k, 0]) - Q(a_hi[k, 1])) + Q(b)
            high = Q(a) * (Q(a_hi[k, 0]) - Q(a_lo[k, 1])) + Q(b)
            missed += not (Q(lo[k, 0]) <= low and high <= Q(hi[k, 0]))
    assert missed == 0


class Line:
    """Bounds of x+ = 1.2 x + u without a grid."""

    def successor_box(self, x_lo, x_hi, u_lo, u_hi):
        return 1.2 * x_lo + u_lo, 1.2 * x_hi + u_hi


def test_a_record_says_which_states_inputs_and_readings_it_has():
    X = Box([-6.0], [6.0])
    fits = DataDrivenSystem(X, Box([-1.0], [1.0]), model=Line())
    assert check_controller(fits, CUT, X, [60]).share > 0
    with pytest.raises(ValueError, match="limits"):
        check_controller(DataDrivenSystem(X, Box([-0.2], [0.2]), model=Line()), CUT, X, [60])
    with pytest.raises(ValueError, match="inside the states"):
        small = DataDrivenSystem(Box([-1.0], [1.0]), Box([-1.0], [1.0]), model=Line())
        check_controller(small, CUT, X, [60])
    noise = Uncertainty(support=Box([-0.5], [0.5]))
    with pytest.raises(ValueError, match="readings"):
        noisy = DataDrivenSystem(X, X, model=Line(), measurement_noise=noise)
        check_controller(noisy, CUT, X, [60])
    with pytest.raises(TypeError, match="discrete time"):
        check_controller(DataDrivenSystem(X, X, model=Line(), time=ContinuousTime()), CUT, X, [60])


def test_a_controller_without_limits_and_a_model_without_a_grid():
    class Two:
        def successor_box(self, x_lo, x_hi, u_lo, u_hi):
            row = lambda x, u: np.stack([0.5 * x[:, 0] + 0.1 * x[:, 1], 0.2 * x[:, 1] + u[:, 0]], 1)  # noqa: E731
            return row(x_lo, u_lo), row(x_hi, u_hi)

    J = [[0.5, 0.1, 0.0], [0.0, 0.2, 1.0]]
    soft, X = FinishedController([[0.0, -0.1]]), Box([-1.0, -1.0], [1.0, 1.0])
    found = check_controller(Two(), soft, X, [10, 10], slopes=(J, J), inputs=None)
    assert found.share == 1.0


@pytest.mark.parametrize("method", METHODS)
def test_no_point_bounds_outside_the_grid(method):
    with pytest.raises(ValueError, match="outside"):
        line(method=method).point_bounds([[8.0]], [[0.0]])


@pytest.mark.parametrize("a, half", [(1.1, 10.0), (1.6, 0.5), (1.3, 1.0), (2.0, 0.3)])
def test_a_run_on_the_exact_edge_of_the_safe_set(a, half):
    """x+ = a x + u with a limit that just holds x = half, up to rounding: only a run that stays
    in exact arithmetic may be called safe from there."""
    from fractions import Fraction as Q

    z = [[0.0]]
    limit = round((a - 1) * half, 6)
    P = RectangularPartition.uniform([-half, -limit], [half, limit], [20, 4])
    m = BoundedDerivativeModel.from_data(
        z, z, z, P, [[a]], [[a]], [[1.0]], [[1.0]], 0.0, 0.0, method="growth"
    )
    pull = FinishedController([[-a]], limits=limit)
    found = check_controller(m, pull, Box([-half], [half]), inputs=None)
    assert found.share > 0.8
    x, stays = Q(half), True
    for _ in range(300):
        x = Q(a) * x + max(Q(-limit), min(Q(limit), -Q(a) * x))
        stays &= abs(x) <= Q(half)
    assert stays or not found.contains([[half]])[0]


def test_slopes_without_a_limit_do_no_harm():
    X = Box([-6.0], [6.0])
    plain = check_controller(Line(), CUT, X, [120], inputs=None)
    half = check_controller(
        Line(), CUT, X, [120], inputs=None, slopes=([[0.0, 1.0]], [[np.inf, 1.0]])
    )
    assert plain.share == half.share > 0.7
    with pytest.raises(ValueError, match="inputs need finite"):
        check_controller(Line(), CUT, X, [120], slopes=([[0.0, 1.0]], [[2.0, np.inf]]))


def test_a_record_passes_on_the_guarantee_of_its_model():
    class Known(Line):
        guarantee = line(change=ChangeLimit(rate=0.001), times=np.zeros(400), valid_dates=(0, 5))
        guarantee = guarantee.guarantee
        time = None

    X = Box([-6.0], [6.0])
    record = DataDrivenSystem(X, Box([-1.0], [1.0]), model=Known())
    for model in (Known(), record):
        dates = check_controller(model, CUT, X, [60], inputs=None).guarantee.valid_dates()
        assert (dates.first, dates.last) == (0.0, 5.0)
    with pytest.raises(TypeError, match="itself"):
        check_controller(DataDrivenSystem(X, X, model=line()), CUT, X, [60])
