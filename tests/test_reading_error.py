"""Data read by a sensor with an error (roadmap M4.1, theory register R-0206)."""

import itertools

import numpy as np
import pytest

import ddma
from ddma import BoundedDerivativeModel, MinimalSimulatingMap, PartitionedSimulatingMap
from ddma import RectangularPartition as Grid
from ddma.core import (
    Box,
    BoxMeasurement,
    DiscreteTimeSystem,
    MeasuredController,
    Sampling,
    TransitionData,
    Uncertainty,
    build_measured_abstraction,
    cells_inside,
    update_safety,
)
from ddma.methods.bounded_derivatives import METHODS
from ddma.methods.matrix_zonotope_measurement_noise import measured_columns
from ddma.methods.matrix_zonotope_reachability import data_columns
from ddma.numerics._reading_error import error_bounds, sign_shift, slope_shift


# ------------------------------------------------------------------ the correction itself
def test_thermometer():
    """A thermometer wrong by up to 0.1 shows 20.0, then 20.4: "from 20.1 or warmer, at least
    20.3" and "from 19.9 or colder, at most 20.5"."""
    m = MinimalSimulatingMap([[20.0]], [[20.4]], z_error=0.1, r_error=0.1)
    lo, hi = m.bounds([[19.89], [19.91], [20.09], [20.11]])
    np.testing.assert_allclose(lo[:, 0], [-np.inf, -np.inf, -np.inf, 20.3])
    np.testing.assert_allclose(hi[:, 0], [20.5, np.inf, np.inf, np.inf])
    # without the correction ddma would claim "from 20.0, at least 20.4", false for this room
    true_f = 20.32  # the true pair may be (20.05, 20.32) -> read as (20.0, 20.4)
    naive = MinimalSimulatingMap([[20.0]], [[20.4]])
    assert naive.bounds([[20.05]])[0][0, 0] > true_f


def test_shift_is_the_worst_case_over_the_true_point():
    """One shifted point gives max over the true point of the growth cone, the bound of
    jin2022datadriven, Thm. 1 with eq. (3) (four end-point products per coordinate)."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        J = np.sort(rng.uniform(-3, 3, 2))
        h = rng.uniform(0, 1)
        t = np.linspace(-3, 3, 61)
        J_lo, J_hi = min(J[0], 0.0), max(J[1], 0.0)
        worst = np.max([j * (t + e) for j in (J_lo, J_hi) for e in (-h, h)], axis=0)
        s, d = slope_shift(J[0], J[1], h)
        cone = d + np.maximum(J_hi * (t - s), J_lo * (t - s))
        np.testing.assert_allclose(cone, worst, atol=1e-12)
        lowest = np.min([j * (t + e) for j in (J_lo, J_hi) for e in (-h, h)], axis=0)
        np.testing.assert_allclose(
            -d + np.minimum(J_hi * (t + s), J_lo * (t + s)), lowest, atol=1e-12
        )


def test_shift_special_cases():
    np.testing.assert_allclose(slope_shift([-2.0], [2.0], [0.5]), [[0.0], [1.0]])  # L h
    np.testing.assert_allclose(slope_shift([0.0], [7.0], [0.5]), [[-0.5], [0.0]])
    np.testing.assert_allclose(slope_shift([-7.0], [0.0], [0.5]), [[0.5], [0.0]])
    np.testing.assert_allclose(slope_shift([0.0], [0.0], [0.5]), [[0.0], [0.0]])
    h, L = np.random.default_rng(0).uniform(0, 5, (2, 500))
    np.testing.assert_array_equal(slope_shift(0 * L, L, h)[0], -h)  # one-sided: no rounding
    np.testing.assert_array_equal(slope_shift(-L, 0 * L, h)[0], h)
    np.testing.assert_allclose(sign_shift([1, -1, 0], [0.5] * 3)[0], [-0.5, 0.5, 0.0])


def test_error_bounds():
    assert error_bounds(None, 2) is None and error_bounds(0.0, 2) is None
    lo, hi = error_bounds([0.1, 0.0], 2)
    np.testing.assert_array_equal([lo, hi], [[-0.1, 0.0], [0.1, 0.0]])
    lo, hi = error_bounds((0.1, 0.3), 1)  # a biased sensor
    assert lo[0] == 0.1 and hi[0] == 0.3
    np.testing.assert_array_equal(error_bounds(Box([-1.0], [2.0]), 1), [[-1.0], [2.0]])
    for bad in (-0.1, (0.2, 0.1), (0.0, np.inf), [0.1, 0.1, 0.1]):
        with pytest.raises(ValueError):
            error_bounds(bad, 2)
    for two_radii in ((0.05, 0.1), (0.1, 0.1)):  # as BoxMeasurement would read them
        with pytest.raises(ValueError, match="one radius per coordinate"):
            error_bounds(two_radii, 2)
    assert error_bounds((-0.0, 0.0), 2) is None
    np.testing.assert_array_equal(error_bounds((-0.1, 0.2), 2), [[-0.1] * 2, [0.2] * 2])


# ------------------------------------------------------------------ monotone maps
SIGNS = np.array([[1, 1, 1], [1, -1, 0]])
V = (np.array([-0.05, -0.2]), np.array([0.15, 0.1]))  # not symmetric


def _mono(Z):
    x, y, u = Z.T
    return np.column_stack([np.floor(2 * x) + y**3 + u, np.exp(x / 2) - 2 * y])


def _readings(f, rng, K, w, corners=True):
    """True points, and readings with errors at the ends of V (the hardest case) and inside."""
    Z = np.column_stack([rng.uniform(-1, 1, (K, 2)), rng.uniform(0, 1, K)])
    r = f(Z) + rng.uniform(-w, w, (K, 2))
    e = rng.uniform(V[0], V[1], (2, K, 2))
    pick = rng.random((2, K, 2)) < 0.6
    ends = np.where(rng.random((2, K, 2)) < 0.5, V[0], V[1])
    e = np.where(pick, ends, e)
    Zr = Z.copy()
    Zr[:, :2] += e[0]
    return Zr, r + e[1]


Z_ERR = (np.append(V[0], 0.0), np.append(V[1], 0.0))
GRID = Grid.uniform([-1, -1, 0], [1, 1, 1], [9, 8, 3])


def _contained(bounds, truth, w):
    lo, hi = bounds
    return np.all(lo <= truth - w + 1e-9) and np.all(truth + w <= hi + 1e-9)


def test_monotone_maps_contain_the_truth_and_agree():
    rng = np.random.default_rng(1)
    Q = np.column_stack([rng.uniform(-1, 1, (3000, 2)), rng.uniform(0, 1, 3000)])
    w = 0.02
    naive_fails = 0
    for _ in range(5):
        Zr, Rr = _readings(_mono, rng, 400, w)
        kw = dict(signs=SIGNS, z_error=Z_ERR, r_error=V)
        exact = MinimalSimulatingMap(Zr, Rr, -w, w, **kw)
        grid = PartitionedSimulatingMap.from_data(Zr, Rr, GRID, -w, w, **kw)
        assert _contained(exact.bounds(Q), _mono(Q), w)
        assert _contained(grid.bounds(Q), _mono(Q), w)
        assert exact.is_consistent()
        cells = GRID.cell_bounds(GRID.locate(Q))
        for a, b in zip(exact.box_bounds(*cells), grid.bounds(Q)):
            np.testing.assert_array_equal(a, b)
        naive = PartitionedSimulatingMap.from_data(Zr, Rr, GRID, -w, w, signs=SIGNS)
        naive_fails += not _contained(naive.bounds(Q), _mono(Q), w)
        np_map = PartitionedSimulatingMap.from_data(Zr, Rr, GRID, -w, w, backend="numpy", **kw)
        np.testing.assert_array_equal(np_map.lower, grid.lower)
        np.testing.assert_array_equal(np_map.upper, grid.upper)
        small = PartitionedSimulatingMap.from_data(Zr, Rr, GRID, -w, w, compact=True, **kw)
        assert small.lower.dtype == np.float32
        assert np.all(small.lower <= grid.lower) and np.all(small.upper >= grid.upper)
    assert naive_fails == 5  # the correction is needed


def test_monotone_map_updates_and_records():
    rng = np.random.default_rng(2)
    Zr, Rr = _readings(_mono, rng, 200, 0.0)
    kw = dict(signs=SIGNS, z_error=Z_ERR, r_error=V)
    whole = PartitionedSimulatingMap.from_data(Zr, Rr, GRID, **kw)
    part = PartitionedSimulatingMap.from_data(Zr[:90], Rr[:90], GRID, **kw).update(Zr[90:], Rr[90:])
    np.testing.assert_array_equal(part.lower, whole.lower)
    np.testing.assert_array_equal(part.upper, whole.upper)
    assert part.data_basis is not None and part.z_error is not None
    plain = PartitionedSimulatingMap.from_data(Zr, Rr, GRID, signs=SIGNS)
    with pytest.raises(ValueError, match="reading errors"):
        whole.intersect(plain)
    a = MinimalSimulatingMap(Zr[:90], Rr[:90], **kw)
    both = a.merge(MinimalSimulatingMap(Zr[90:], Rr[90:], **kw))
    np.testing.assert_array_equal(
        both.bounds(Zr)[0], MinimalSimulatingMap(Zr, Rr, **kw).bounds(Zr)[0]
    )
    with pytest.raises(ValueError, match="reading errors"):
        a.merge(MinimalSimulatingMap(Zr, Rr, signs=SIGNS))
    g = whole.guarantee
    assert "R-0206" in g.results and "R-0024" in g.results
    assert "reading_error" in [x.name for x in g.assumptions]
    assert "jin2022datadriven" not in [c.key for c in g.sources]  # it needs slope bounds
    assert "reading_error" not in [x.name for x in plain.guarantee.assumptions]


def test_zero_error_changes_nothing():
    rng = np.random.default_rng(3)
    Zr, Rr = _readings(_mono, rng, 100, 0.0)
    a = PartitionedSimulatingMap.from_data(Zr, Rr, GRID, signs=SIGNS)
    b = PartitionedSimulatingMap.from_data(Zr, Rr, GRID, signs=SIGNS, z_error=0.0, r_error=0.0)
    np.testing.assert_array_equal(a.lower, b.lower)
    assert b.z_error is None and b.guarantee.results == a.guarantee.results


def test_inconsistent_readings_are_noticed():
    # true points at most 0.1 off: 0.5 apart, yet the value falls by 1
    bad = MinimalSimulatingMap([[0.0], [0.5]], [[1.0], [0.0]], z_error=0.1, r_error=0.1)
    assert not bad.is_consistent()
    ok = MinimalSimulatingMap([[0.0], [0.15]], [[1.0], [0.0]], z_error=0.1, r_error=0.1)
    assert ok.is_consistent()  # the order of the true points is unknown
    large = [[1000000.42], [1000000.20]]  # exactly at the limit, up to rounding
    assert MinimalSimulatingMap([[0.0], [0.0]], large, -0.01, 0.01, r_error=0.1).is_consistent()
    wrong = MinimalSimulatingMap([[0.0], [1.0]], [[1005.0], [1000.0]], z_error=0.1, r_error=0.1)
    assert not wrong.is_consistent(tol=0.01)  # tol stays absolute


def test_monitor_refuses_models_of_readings():
    for kw in ({"z_error": 0.1}, {"r_error": 0.1}):
        with pytest.raises(ValueError, match="false alarms"):
            ddma.AssumptionMonitor.for_model(MinimalSimulatingMap([[0.0]], [[1.0]], **kw))


# ------------------------------------------------------------------ bounded slopes
A = np.array([[1.0, 0.5], [0.0, 0.3]])  # known part g


def _g(X, U):
    return X @ A.T


def _smooth(Z):
    x, y, u = Z.T
    return np.column_stack([np.sin(2 * x) * np.cos(y) + 0.5 * u, 0.4 * x * y - u])


J_LO = np.array([[-2.0, -1.0, 0.5], [-0.4, -0.4, -1.0]])
J_HI = np.array([[2.0, 1.0, 0.5], [0.4, 0.4, -1.0]])


@pytest.mark.parametrize("known_part", [False, True])
@pytest.mark.parametrize("method", METHODS)
def test_all_five_methods_contain_the_truth(method, known_part):
    rng = np.random.default_rng(4)
    w = 0.01
    Q = np.column_stack([rng.uniform(-1, 1, (2000, 2)), rng.uniform(0, 1, 2000)])
    truth = _smooth(Q) + (_g(Q[:, :2], None) if known_part else 0.0)
    kw = dict(
        A_lo=J_LO[:, :2], A_hi=J_HI[:, :2], B_lo=J_LO[:, 2:], B_hi=J_HI[:, 2:],
        w_lo=-w, w_hi=w, method=method,
    )  # fmt: skip
    if known_part:
        kw.update(g=_g, g_bounds=ddma.affine_bounds(A, np.zeros((2, 1))))
    f = (lambda Z: _smooth(Z) + _g(Z[:, :2], None)) if known_part else _smooth
    Zr, Rr = _readings(f, rng, 300, w)
    data = Zr[:, :2], Zr[:, 2:], Rr
    m = BoundedDerivativeModel.from_data(*data, GRID, v_error=V, **kw)
    lo, hi = m.bounds(Q[:, :2], Q[:, 2:])
    assert np.all(lo <= truth - w + 1e-9) and np.all(truth + w <= hi + 1e-9)
    assert np.isfinite(lo).mean() > 0.5
    naive = BoundedDerivativeModel.from_data(*data, GRID, **kw)
    nlo, nhi = naive.bounds(Q[:, :2], Q[:, 2:])
    assert np.any(nlo > truth - w + 1e-9) or np.any(truth + w > nhi + 1e-9)
    # batches, also through the per-point path of small batches, give the same model
    parts = BoundedDerivativeModel.from_data(*(a[:280] for a in data), GRID, v_error=V, **kw)
    parts.update(*(a[280:] for a in data))
    for a, b in zip(parts.bounds(Q[:, :2], Q[:, 2:]), (lo, hi)):
        np.testing.assert_allclose(a, b, atol=1e-9)
    assert "R-0206" in m.guarantee.results


def test_growth_values_are_the_published_bound():
    """At the grid vertices the growth method gives exactly jin2022datadriven, Thm. 1: the
    smallest, over the data, of the reading plus its error plus the interval product."""
    rng = np.random.default_rng(5)
    Zr, Rr = _readings(_smooth, rng, 60, 0.0)
    m = BoundedDerivativeModel.from_data(
        Zr[:, :2], Zr[:, 2:], Rr, GRID, J_LO[:, :2], J_HI[:, :2], J_LO[:, 2:], J_HI[:, 2:],
        method="growth", v_error=V,
    )  # fmt: skip
    vertices = np.array(list(itertools.product(*GRID.edges)))
    d_hi = vertices[:, None] - Zr[None] + Z_ERR[1]
    d_lo = vertices[:, None] - Zr[None] + Z_ERR[0]
    for i, (_, comp) in enumerate(m.components):
        prod = np.stack([j[i] * d for j in (J_LO, J_HI) for d in (d_lo, d_hi)])
        up = (Rr[:, i] - V[0][i] + prod.max(axis=0).sum(axis=-1)).min(axis=1)
        lo = (Rr[:, i] - V[1][i] + prod.min(axis=0).sum(axis=-1)).max(axis=1)
        np.testing.assert_allclose(comp.v_upper.ravel(), up, atol=1e-12)
        np.testing.assert_allclose(comp.v_lower.ravel(), lo, atol=1e-12)


@pytest.mark.parametrize("method", ["two_matrix", "growth"])
def test_features_and_local_variants(method):
    rng = np.random.default_rng(6)
    f = lambda Z: np.column_stack([np.sin(2 * Z[:, 0]), 0.5 * Z[:, 1] + Z[:, 2]])  # noqa: E731
    Zr, Rr = _readings(f, rng, 300, 0.0)
    J_lo, J_hi = np.array([[-2.0, 0, 0], [0, 0, 0]]), np.array([[2.0, 0, 0], [0, 1.0, 1.0]])
    Q = np.column_stack([rng.uniform(-1, 1, (1000, 2)), rng.uniform(0, 1, 1000)])
    for local in (None, "cell", "slab") if method == "growth" else (None,):
        m = BoundedDerivativeModel.from_data(
            Zr[:, :2], Zr[:, 2:], Rr, GRID, J_lo[:, :2], J_hi[:, :2], J_lo[:, 2:], J_hi[:, 2:],
            features=[[0], [1, 2]], method=method, local=local, v_error=V,
        )  # fmt: skip
        assert _contained(m.bounds(Q[:, :2], Q[:, 2:]), f(Q), 0.0)
    if method == "growth":
        with pytest.raises(NotImplementedError, match="windowed"):
            m.update_local(Zr[:1, :2], Zr[:1, 2:], Rr[:1], 1)


# ------------------------------------------------------------------ drawing the data
def _room(noise, output_map=None):
    f = lambda x, u, w: 0.9 * x + 0.1 * u + w  # noqa: E731
    return DiscreteTimeSystem(
        f, Box([0.0, 0.0], [1.0, 1.0]), Box([0.0] * 2, [1.0] * 2),
        disturbance=Box([-0.01] * 2, [0.01] * 2), measurement_noise=noise, output_map=output_map,
    )  # fmt: skip


def test_drawing_readings():
    noise = Box([-0.1, 0.0], [0.1, 0.05])
    d = _room(noise).sample_transitions(np.random.default_rng(0), 500)
    t = _room(None).sample_transitions(np.random.default_rng(0), 500)  # the same true draw
    X, U, Xn = d.readings()
    np.testing.assert_array_equal(U, t.inputs)
    for read, true in ((X, t.states), (Xn, t.successors)):
        e = read - true
        assert np.all(e >= noise.lo - 1e-12) and np.all(e <= noise.hi + 1e-12)
        assert np.ptp(e[:, 0]) > 0.15
    np.testing.assert_array_equal(d.reading_error, [noise.lo, noise.hi])
    np.testing.assert_array_equal(t.reading_error, np.zeros((2, 2)))
    assert d.sampling.independent and not d.sampling.exact_states
    assert "read with an error" in repr(d)
    # every use that needs exact states refuses them
    for use in (d.arrays, d.regression, lambda: ddma.transitions_to_data(d)):
        with pytest.raises(ValueError, match="exact states"):
            use()
    with pytest.raises(ValueError, match="read with an error"):
        data_columns(d)
    np.testing.assert_array_equal(measured_columns(d)[0], X.T)


def test_noise_law_is_used():
    class Corner:
        dim = 2

        def sample(self, rng, n):
            return np.full((n, 2), 0.1)

    noise = Uncertainty(Box([-0.1] * 2, [0.1] * 2), Corner())
    d = _room(noise).sample_transitions(np.random.default_rng(0), 5)
    t = _room(None).sample_transitions(np.random.default_rng(0), 5)
    np.testing.assert_allclose(d.states - t.states, 0.1)
    with pytest.raises(ValueError, match="dim 1"):
        _room(Box([0.0], [1.0])).sample_transitions(np.random.default_rng(0), 5)


def test_partial_outputs_give_output_only_data():
    total = lambda x: x[:, :1] + x[:, 1:]  # noqa: E731
    sys_ = _room(Box([-0.1], [0.1]), output_map=total)
    d = sys_.sample_transitions(np.random.default_rng(0), 20)
    assert not d.has_states and d.n_y == 1
    r = sys_.sample_trajectories(np.random.default_rng(0), runs=2, length=5)
    assert not r.has_states and r.is_trajectory_data and len(r) == 10
    np.testing.assert_array_equal(r.successor_outputs[0], r.outputs[1])


def test_trajectories_read_each_state_once():
    d = _room(Box([-0.1] * 2, [0.1] * 2)).sample_trajectories(np.random.default_rng(0), 3, 6)
    assert d.is_trajectory_data and not d.sampling.exact_states  # rows chain, or it would raise


def test_records_keep_the_error():
    small, large = Box([-0.1] * 2, [0.1] * 2), Box([0.0] * 2, [0.2] * 2)
    small_noise = Uncertainty(small)
    a = _room(small).sample_transitions(np.random.default_rng(0), 5)
    b = _room(large).sample_transitions(np.random.default_rng(1), 5)
    t = _room(None).sample_transitions(np.random.default_rng(2), 5)
    for whole in (a.extend(b), TransitionData.concatenate(a, b)):
        np.testing.assert_array_equal(whole.reading_error, [[-0.1] * 2, [0.2] * 2])
    mixed = b.extend(t)  # exact rows: the box must contain 0
    np.testing.assert_array_equal(mixed.reading_error, [[0.0] * 2, [0.2] * 2])
    assert not mixed.select([0, 1]).sampling.exact_states
    for drop in (
        lambda: a.with_sampling(Sampling("iid")),
        lambda: a.extend(b, sampling=Sampling("iid")),
        lambda: a.with_sampling(a.sampling.replace(measured=("states",))),
    ):
        with pytest.raises(ValueError, match="read with an error"):
            drop()
    back = TransitionData.from_dict(a.to_dict())  # the plain record holds no box
    with pytest.raises(ValueError, match="no box"):
        back.reading_error  # noqa: B018
    whole = back.extend(a)  # still combinable, and still without a box
    assert not whole.sampling.exact_states and whole.sampling.error_box is None
    assert back.extend(a, sampling=a.sampling).sampling is a.sampling
    biased = Sampling(
        measured=("states", "successors"), measurement_noise=Uncertainty(Box([0.05] * 2, [0.1] * 2))
    )
    with pytest.raises(ValueError, match="0 for exact states"):
        t.extend(t, sampling=biased)
    static = TransitionData(
        np.zeros((3, 0)), np.zeros((3, 1)), np.zeros((3, 2)),
        sampling=Sampling(measured=("successors",), measurement_noise=small_noise),
    )  # fmt: skip
    assert static.with_sampling(static.sampling.replace(note="x")).reading_error[1].shape == (2,)
    for shrink in (lambda: a.extend(b, sampling=a.sampling), lambda: b.with_sampling(a.sampling)):
        with pytest.raises(ValueError, match="smaller reading error"):
            shrink()
    one_side = Sampling(measured=("successors",), measurement_noise=Uncertainty(Box([0.1], [0.3])))
    d = TransitionData([[0.0]], [[0.0]], [[1.0]], sampling=one_side)
    np.testing.assert_array_equal(d.reading_error, [[0.0], [0.3]])


def test_model_checks_the_error_of_a_record():
    noisy = _room(Box([-0.1] * 2, [0.1] * 2)).sample_transitions(np.random.default_rng(0), 50)
    exact = _room(None).sample_transitions(np.random.default_rng(1), 50)
    P = Grid.uniform([0] * 4, [1] * 4, 3)

    def model(v):
        X, U, Xn = exact.arrays()
        return BoundedDerivativeModel.from_data(
            X, U, Xn, P, 0 * A, 0 * A + 1, 0 * A, 0 * A + 1, -0.01, 0.01, v_error=v
        )

    model(0.1).update(noisy).update(exact)
    with pytest.raises(ValueError, match="outside the model's error box"):
        model(0.05).update(noisy)
    with pytest.raises(ValueError, match="outside the model's error box"):
        model(Box([0.05] * 2, [0.1] * 2)).update(exact)  # a biased sensor: exact data do not fit
    with pytest.raises(ValueError, match="exact states"):
        model(None).update(noisy)


def test_update_step_refuses_readings_the_model_does_not_cover():
    P = Grid.uniform([0, 0], [1, 1], 4)
    one = Box([-0.1], [0.1])
    X, U = Box([0.0], [1.0]), Box([0.0], [1.0])
    sys_ = DiscreteTimeSystem(lambda x, u, w: 0.5 * x + 0.2 * u, X, U, measurement_noise=one)
    data = sys_.sample_transitions(np.random.default_rng(0), 300)
    new = sys_.sample_transitions(np.random.default_rng(1), 20)

    def step(v):
        m = BoundedDerivativeModel.from_data(
            *data.readings(), P, [[0.5]], [[0.5]], [[0.2]], [[0.2]], v_error=v
        )
        abst = ddma.SymbolicAbstraction(Grid.uniform([0], [1], 4), Grid.uniform([0], [1], 4), m)
        ctrl = ddma.safety(abst, np.ones(abst.n_states, bool))
        return update_safety(abst, ctrl, np.ones(abst.n_states, bool), data, new, window=None)

    assert len(step(0.1).data) == 320
    for v in (None, 0.05):
        with pytest.raises(ValueError, match="outside the model's error box"):
            step(v)
    new = TransitionData(*new.readings())  # exact data do not fit a biased sensor
    with pytest.raises(ValueError, match="outside the model's error box"):
        step(Box([0.05], [0.1]))


# ------------------------------------------------------------------ from data to controller
def test_learn_and_control_with_the_same_sensor():
    """A heated room, learned from readings and controlled through the same thermometer: the
    true temperature stays in the band."""
    v, w = 0.1, 0.02

    def room(x, u, w_):
        return x + 0.2 * (15 - x) + 2.0 * u + w_

    X, U = Box([18.0], [22.0]), Box([0.0], [1.0])
    sys_ = DiscreteTimeSystem(
        room, Box([17.0], [23.0]), U, disturbance=Box([-w], [w]), measurement_noise=Box([-v], [v])
    )
    data = sys_.sample_transitions(np.random.default_rng(0), 4000)
    Xr, Ur, Xn = data.readings()
    m = MinimalSimulatingMap(
        np.hstack([Xr, Ur]), Xn, -w, w, z_error=[v, 0.0], r_error=data.reading_error
    )

    class Learned:
        name, sources = "learned map", ()

        def box_image(self, lo, hi, u):
            return m.box_bounds(np.hstack([lo, u]), np.hstack([hi, u]))

        def assumption(self):
            return m.guarantee.assumptions[0]

    inputs = np.linspace(0, 1, 6)[:, None]
    abst = build_measured_abstraction(Learned(), BoxMeasurement(1, v), X, inputs, [42])
    ctrl = ddma.safety(abst, cells_inside(abst, X))
    mc = MeasuredController(ctrl)
    rng = np.random.default_rng(1)
    x = np.array([[20.0]])
    for _ in range(300):
        reading = x + rng.choice([-v, v])
        u = np.atleast_2d(mc(reading[0]))
        x = room(x, u, rng.choice([-w, w]))
        assert 18.0 <= x[0, 0] <= 22.0
