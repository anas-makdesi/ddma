"""Target sets, uncertain matrices and boxes around noise samples (Badings et al. 2023, R-0126)."""

from __future__ import annotations

import importlib.util
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import ddma
from ddma import core
from ddma.core.system.noise import GaussianNoise, SampledNoise
from ddma.methods import target_set_abstraction as tsa
from ddma.methods.target_point_abstraction import target_point_abstraction
from ddma.methods.target_set_abstraction import (
    _Landings,
    merge_samples,
    target_set_abstraction,
    transition_interval,
    uncertain_linear_system,
)

pytest.importorskip("scipy")

A = np.array([[[0.9, 0.1], [0.0, 0.7]], [[0.9, 0.2], [0.1, 0.8]], [[0.8, 0.1], [0.0, 0.8]]])
B = np.array([[[1.0, 0.0], [0.0, 0.5]], [[0.9, 0.1], [0.0, 0.5]], [[1.0, 0.0], [0.1, 0.6]]])
B1 = np.array([[[0.5], [1.0]], [[0.4], [1.1]], [[0.5], [0.9]]])
C = np.array([0.05, -0.02])
W = core.Box([-0.02, 0.0], [0.01, 0.03])
S = core.Box([-1, -1], [1, 1])
GRID = ddma.RectangularPartition.uniform([-1, -1], [1, 1], [6, 5])
LAW = GaussianNoise(std=[0.1, 0.1])
WIDE = 0.35  # target sets wide enough for one input


def _system(noise=LAW, B=B, U=None, w=W):
    U = core.Box([-0.6] * B.shape[2], [0.6] * B.shape[2]) if U is None else U
    return uncertain_linear_system(A, B, S, U, noise, c=C, disturbance=w)


def _sampled(n, seed=0, **kwargs):
    return _system(SampledNoise(LAW.sample(np.random.default_rng(seed), n)), **kwargs)


def _model(abstraction):
    return abstraction.abstract.stochastic_transitions()


def _successors(rng, a, q, p, k, B=B, w=W):
    """``k`` noise-free successors of random states of cell ``q`` under input ``p``."""
    T, out = a.relation.interface.target(q, p), []
    for x in GRID.cell(q).sample(rng, k):
        u = a.relation.interface.concrete_inputs(x, q, p).points[0]
        lam = rng.dirichlet(np.full(3, 0.3))
        shift = np.zeros(2) if w is None else w.lo + rng.random(2) * (w.hi - w.lo)
        nominal = A.mean(0) @ x + B.mean(0) @ u + C
        assert np.all(nominal >= T.lo - 1e-9) and np.all(nominal <= T.hi + 1e-9)
        assert a.concrete.input_space.contains(u)
        real = np.tensordot(lam, A, 1) @ x + np.tensordot(lam, B, 1) @ u + C + shift
        if w is not None:
            step = a.concrete.noise_form.nominal(x, u, np.concatenate([shift, lam]))
            np.testing.assert_allclose(np.ravel(step), real, atol=1e-12)
        out.append(real)
    return np.array(out)


# ------------------------------------------------------------------ intervals and samples
def test_source_interval_solves_the_equations_of_lemmas_1_and_2():
    from scipy.stats import binom

    n, beta = 80, 0.01
    k = np.arange(n + 1)
    lo, hi = transition_interval(k, k, n, beta, "source")
    np.testing.assert_allclose(binom.cdf(n - k[1:], n, 1 - lo[1:]), beta / n, rtol=1e-6)
    np.testing.assert_allclose(hi, np.minimum(1, k / n + np.sqrt(np.log(1 / beta) / (2 * n))))
    assert lo[0] == 0
    a, b = transition_interval(k, k, n, beta)
    np.testing.assert_allclose(1 - binom.cdf(k[1:] - 1, n, a[1:]), beta, rtol=1e-6)
    np.testing.assert_allclose(binom.cdf(k[:-1], n, b[:-1]), beta, rtol=1e-6)
    assert np.all(lo <= a) and np.all(b <= hi)
    with pytest.raises(ValueError):
        transition_interval(1, 1, 10, 0.5)
    with pytest.raises(ValueError):
        transition_interval(1, 1, 10, 0.1, "wald")


def test_merged_samples_lie_in_their_boxes():
    s = np.random.default_rng(0).normal(size=(300, 2))
    lo, hi, count = merge_samples(s, 0.5)
    assert count.sum() == 300 and len(count) < 200 and np.all(hi - lo <= 0.5)
    inside = np.all((s[:, None] >= lo) & (s[:, None] <= hi), axis=2)
    assert np.all(inside.any(axis=1)) and np.all(inside.sum(axis=0) >= count)
    lo, hi, count = merge_samples([[0.1], [0.2], [0.1]], 0)
    np.testing.assert_array_equal(np.column_stack([lo, hi, count]), [[0.1, 0.1, 2], [0.2, 0.2, 1]])
    with pytest.raises(ValueError):
        merge_samples(s, -1)


def test_counts_agree_with_brute_force():
    rng = np.random.default_rng(1)
    lo = rng.uniform(-1.2, 1, (7, 2))
    hi = lo + rng.uniform(0, 0.8, (7, 2))
    merged = merge_samples(rng.normal(0, 0.2, (60, 2)), 0.05)
    found = _Landings(GRID, lo, hi, merged)
    c_lo, c_hi = GRID.cell_boxes(np.arange(GRID.n_cells))
    a = (lo[:, None] + merged[0])[:, :, None]  # (rows, samples, 1, 2)
    b = (hi[:, None] + merged[1])[:, :, None]
    inside = np.all((a >= c_lo) & (b <= c_hi), axis=3)
    meets = np.all((b >= c_lo) & (a <= c_hi), axis=3)
    count = merged[2]
    np.testing.assert_array_equal(found.sure()[:, :-1], np.einsum("rsc,s->rc", inside, count))
    np.testing.assert_array_equal(found.possible()[:, :-1], np.einsum("rsc,s->rc", meets, count))
    out = np.all((a[:, :, 0] >= -1) & (b[:, :, 0] <= 1), axis=2)
    np.testing.assert_array_equal(found.possible()[:, -1], ~out @ count)
    np.testing.assert_array_equal(found.sure()[:, -1], ~meets.any(axis=2) @ count)
    listed = rng.random((7, GRID.n_cells)) < 0.8
    other = (meets & ~listed[:, None]).any(axis=2)
    np.testing.assert_array_equal(found.meeting_other(listed), other @ count)


# ------------------------------------------------------------------ the abstraction
@pytest.mark.parametrize("error", ["answering", "input_set"])
@pytest.mark.parametrize("B, size", [(B, None), (B1, WIDE)])
def test_boxes_hold_every_successor(B, size, error):
    """With the noise 0 the support of a row holds the cells of all successors, and a cell with
    lower bound 1 holds all of them."""
    s = uncertain_linear_system(
        A, B, S, core.Box([-0.6] * B.shape[2], [0.6] * B.shape[2]),
        SampledNoise(np.zeros((40, 2))), c=C, disturbance=W,
    )  # fmt: skip
    a = target_set_abstraction(s, GRID, size=size, beta=0.01, unseen="zero", error=error)
    m, rng = _model(a), np.random.default_rng(2)
    pairs = np.argwhere(m.enabled_mask[:-1])
    assert len(pairs) > 20
    top = transition_interval(40, 40, 40, 0.01)[0]
    for q, p in pairs[:: max(1, len(pairs) // 40)]:
        y = _successors(rng, a, q, p, 12, B=B)
        lower, upper = m.row_bounds(_row(m, q, p))
        cells = a.relation.witness.abstract_state(y)
        assert np.all(upper[cells] > 0)
        if np.any(lower >= top):
            assert np.all(cells == np.argmax(lower))


def _row(m, q, p):
    return int(m.rows_of(np.ravel_multi_index((q, p), m.enabled_mask.shape)))


@pytest.mark.parametrize("B, size", [(B, None), (B1, WIDE)])
def test_enabled_sets_are_those_that_every_corner_reaches(B, size):
    from scipy.optimize import linprog

    a = target_set_abstraction(_system(B=B), GRID, size=size)
    f, An, Bn = a.relation.interface, A.mean(0), B.mean(0)
    for q in range(0, GRID.n_cells, 7):
        lo, hi = (v[0] for v in GRID.cell_boxes([q]))
        corners = np.array(np.meshgrid(*zip(lo, hi))).reshape(2, -1).T
        want = []
        for t, (d, h) in enumerate(zip(f.targets, f.half)):
            gaps = d - C - corners @ An.T
            found = [
                linprog(np.zeros(Bn.shape[1]), np.vstack([Bn, -Bn]), np.append(g + h, h - g),
                        bounds=(-0.6, 0.6)).status == 0
                for g in gaps
            ]  # fmt: skip
            want += [t] if all(found) else []
        assert f.target_of[f.first[q] : f.first[q + 1]].tolist() == want


def test_known_law_passes_the_relation_check():
    a = target_set_abstraction(_system(), GRID)
    assert a.guarantees[0].confidence == 1.0
    report = core.check_relation(a, n=40, rng=np.random.default_rng(0))
    assert report.n_moves > 0 and not report.refuted
    json.dumps(a.to_dict())


@pytest.mark.parametrize("rows", ["pair", "target"])
@pytest.mark.parametrize("pilot", [0, 80])
def test_true_laws_lie_in_the_model_at_the_stated_confidence(rows, pilot):
    rng = np.random.default_rng(3)
    options = dict(rows=rows, merge=0.02, alpha=0.2, pilot=pilot)
    c_lo, c_hi = GRID.cell_boxes(np.arange(GRID.n_cells))
    laws, wrong = [], 0
    for seed in range(40):
        a = target_set_abstraction(_sampled(320, seed), GRID, **options)
        m = _model(a)
        if not laws:  # the inputs do not depend on the samples
            q, p = np.nonzero(m.enabled_mask[:-1])
            for i in rng.choice(q.size, 60):
                y = _successors(rng, a, q[i], p[i], 1)
                inside = LAW.box_probability(c_lo, c_hi, y, None)[0]
                laws.append((_pair(m, q[i], p[i]), np.append(inside, 1 - inside.sum())))
        wrong += not all(m.contains(pair, law) for pair, law in laws)
    assert a.guarantees[0].confidence == pytest.approx(0.8)
    assert wrong <= 14  # at most 0.2 * 40 = 8 expected; 15 or more has probability below 1 %


def _pair(m, q, p):
    return int(np.ravel_multi_index((q, p), m.enabled_mask.shape))


def test_smaller_boxes_and_common_rows_only_change_the_width():
    s = _sampled(400)
    base = dict(beta=1e-4, pilot=0)
    small = _model(target_set_abstraction(s, GRID, **base))
    for other in (dict(error="input_set"), dict(rows="target"), dict(merge=0.1),
                  dict(interval="source")):  # fmt: skip
        wide = _model(target_set_abstraction(s, GRID, **base, **other))
        np.testing.assert_array_equal(wide.enabled_mask, small.enabled_mask)
        grown = 0.0
        for pair in np.flatnonzero(small.enabled_mask):
            q, p = np.unravel_index(pair, small.enabled_mask.shape)
            if q == GRID.n_cells:
                continue
            a, b = (m.row_bounds(int(m.rows_of(pair))) for m in (small, wide))
            if other != dict(interval="source"):
                assert np.all(b[0] <= a[0]) and np.all(a[1] <= b[1])
            else:  # the outside has another bound there, which is valid but not comparable
                assert np.all(b[0] <= a[0]) and np.all(a[1][:-1] <= b[1][:-1])
            grown += np.sum(b[1] - b[0] - a[1] + a[0])
        assert grown > 0


def test_one_vertex_and_target_points_give_the_model_of_the_noise_only_method():
    noise = SampledNoise(LAW.sample(np.random.default_rng(4), 200))
    U = core.Box([-0.6, -0.6], [0.6, 0.6])
    s = uncertain_linear_system(A[:1], B[:1], S, U, noise, c=C)
    a = target_set_abstraction(s, GRID, size=0.0, beta=0.005, pilot=50, rows="target")
    plain = core.LinearSystem(A[0], B[0], S, U, c=C)
    plain = core.StochasticSystem.from_nominal(plain, noise)
    b = target_point_abstraction(
        plain, GRID, targets=np.vstack([a.relation.interface.targets, [0.05, 0.03]]),
        beta=0.01, pilot=50,
    )  # fmt: skip
    m, k = _model(a), _model(b)
    pairs = np.argwhere(m.enabled_mask[:-1])
    assert len(pairs) > 20
    for q, p in pairs:
        box = a.relation.interface.target(q, p)
        np.testing.assert_allclose([box.lo, box.hi], [b.relation.interface.target(q, p)] * 2)
        for x, y in zip(m.row_bounds(_row(m, q, p)), k.row_bounds(_row(k, q, p))):
            np.testing.assert_allclose(x, y, atol=1e-12)


def test_number_of_intervals_and_confidence():
    s, K = _sampled(200), GRID.n_cells
    a = target_set_abstraction(s, GRID, beta=1e-8, pilot=0)
    M = _model(a).enabled_mask[:-1].sum() * (K + 1)
    assert a.method.parameters["intervals"] == M
    assert a.guarantees[0].confidence == pytest.approx(1 - 2e-8 * M)
    b = target_set_abstraction(s, GRID, beta=1e-8, pilot=0, rows="target")
    assert b.method.parameters["intervals"] == (_model(b).n_rows - 1) * (K + 1) < M
    c = target_set_abstraction(s, GRID, alpha=0.1)
    assert c.method.parameters["samples"] == 150 and c.method.parameters["pilot"] == 50
    assert c.method.parameters["intervals"] < M
    zero = target_set_abstraction(s, GRID, beta=1e-8, unseen="zero")
    assert zero.guarantees[0].confidence == 0.0 and "do not justify" in zero.guarantees[0].note
    assert target_set_abstraction(s, GRID, beta=0.1).guarantees[0].confidence == 0.0


def test_no_reachable_target_leaves_an_empty_model():
    s = _sampled(50, U=core.Box([-0.01, -0.01], [0.01, 0.01]))
    a = target_set_abstraction(s, GRID, size=0.001, alpha=0.1)
    assert not _model(a).enabled_mask[:-1].any() and a.guarantees[0].confidence == 1.0
    stay = np.append(np.ones(GRID.n_cells, bool), False)
    assert np.all(core.probability_bounds(a, 3, safe=stay).lower == 0)


@pytest.mark.parametrize("B, size", [(B, None), (B1, WIDE)])
def test_bounds_hold_in_simulation_for_every_vertex(B, size):
    rng = np.random.default_rng(5)
    law = GaussianNoise(std=[0.03, 0.03])
    s = _system(SampledNoise(law.sample(rng, 3000)), B=B)
    a = target_set_abstraction(s, GRID, size=size, alpha=0.05, merge=0.01)
    b = core.probability_bounds(a, 4, safe=S)
    x0 = np.array([0.8, 0.4])
    low = b.at(x0)[0]
    assert low > 0.5
    form = a.concrete.noise_form.nominal
    for lam in np.eye(3):
        stayed = 0
        for _ in range(100):
            x = x0
            for t in range(4):
                u = b.controller.choose(x, t)
                w = np.concatenate([rng.choice([W.lo, W.hi]), lam])
                x = np.ravel(form(x, u, w)) + law.sample(rng, 1)[0]
                if np.any(np.abs(x) > 1):
                    break
            else:
                stayed += 1
        assert stayed / 100 >= low - 0.13


def test_input_in_a_polytope():
    U = core.Polytope([[1, 1], [-1, 0], [0, -1.0]], [0.6, 0.6, 0.6])
    a = target_set_abstraction(_system(U=U), GRID)
    m, rng, steered = _model(a), np.random.default_rng(6), 0
    for q in range(0, GRID.n_cells, 5):
        for p in np.flatnonzero(m.enabled_mask[q]):
            _successors(rng, a, q, p, 3)
            steered += 1
    assert steered > 5
    f = a.relation.interface
    with pytest.raises(ValueError, match="not enabled"):
        f.target(0, 10**6)
    with pytest.raises(ValueError, match="no input"):
        f.steer(np.zeros(2), core.Box([5, 5], [6, 6]))


def test_input_in_a_polytope_with_an_equality_row():
    U = core.Polytope([[1, 0], [-1, 0], [0, 1], [0, -1.0]], [0.6] * 4, [[1, -1.0]], [0.0])
    a = target_set_abstraction(_system(U=U), GRID, size=0.4)
    m, rng = _model(a), np.random.default_rng(7)
    pairs = np.argwhere(m.enabled_mask[:-1])
    assert len(pairs) > 20
    for q, p in pairs[::15]:
        _successors(rng, a, q, p, 3)


def test_target_points_are_reached_by_two_inputs():
    a = target_set_abstraction(_system(), GRID, size=0.0)
    pairs = np.argwhere(_model(a).enabled_mask[:-1])
    assert len(pairs) > 20
    rng = np.random.default_rng(8)
    for q, p in pairs[::15]:
        _successors(rng, a, q, p, 3)


def test_thin_target_with_two_inputs_is_reached():
    """A target of size 0 in one coordinate, when the best input without limits is not allowed."""
    X = ddma.RectangularPartition.uniform([-0.1, -0.1], [0.1, 0.1], [1, 1])
    s = uncertain_linear_system(
        [0.1 * np.eye(2)],
        [[[1.0, 1], [0, 1]]],
        core.Box(X.lo, X.hi),
        core.Box([-1, -1], [1, 1]),
        LAW,
    )
    f = target_set_abstraction(s, X, targets=[[-0.5, 1.0]], size=[0, 0.7]).relation.interface
    for x in np.random.default_rng(0).uniform(X.lo, X.hi, (50, 2)):
        u = f.steer(x, f.target(0, 0))
        y = 0.1 * x + [u[0] + u[1], u[1]]
        assert np.all(np.abs(u) <= 1) and np.all(np.abs(y - [-0.5, 1]) <= f.slack + [0, 0.7])


@pytest.mark.parametrize("unit", [1e9, 1e-12])
def test_inputs_in_very_different_units_keep_their_vertices(unit):
    """The bounds do not change with the unit of the second input."""
    X = ddma.RectangularPartition([[-2, 0.2, 0.8, 2], [-1, 1]])
    rows = []
    for one in (1.0, unit):
        B = [np.diag([0.5, 1 / one]), np.diag([1.5, 1 / one])]
        for U in (core.Box([0, 0], [1, one]), core.as_polytope(core.Box([0, 0], [1, one]))):
            s = uncertain_linear_system([np.zeros((2, 2))] * 2, B, core.Box(X.lo, X.hi), U, LAW)
            a = target_set_abstraction(s, X, targets=[[0.9, 0.5]], size=[0.5, 0.1])
            rows.append(_row(_model(a), 0, 0))
    for row in rows[1:]:
        np.testing.assert_allclose(row, rows[0], atol=1e-6)


def test_boxes_do_not_depend_on_the_samples():
    """One sample far away must not change the boxes that are counted (independence)."""
    s = LAW.sample(np.random.default_rng(0), 200)
    far = s.copy()
    far[-1] = 1e12
    slack = [
        target_set_abstraction(_system(SampledNoise(v)), GRID, alpha=0.05).relation.interface.slack
        for v in (s, far)
    ]
    np.testing.assert_array_equal(*slack)


def test_empty_input_set_is_refused():
    U = core.Polytope([[1.0, 0], [-1, 0], [0, 1], [0, -1]], [-1.0, -1, 1, 1])
    with pytest.raises(ValueError, match="empty"):
        _system(U=U)


def test_tolerance_of_the_target_counts_in_the_box_through_the_inverse():
    """A target missed by less than the tolerance, and a coordinate that the nominal input does not
    move but the true one does: the box must hold the successor."""
    offset = 1e3
    t = offset + 1.5 + 0.9e-10 * (2 * offset + 2)
    X = ddma.RectangularPartition([[-1, 0.4, 1], [offset - 3, offset + 3]])
    s = uncertain_linear_system(
        [np.zeros((2, 2))],
        [[[0.5], [1.0]]],
        core.Box(X.lo, X.hi),
        core.Box([-1], [1]),
        LAW,
        c=[0, offset],
    )
    nominal = (np.zeros((2, 2)), np.array([[0.0], [1.0]]))
    a = target_set_abstraction(s, X, targets=[[0, t]], size=[0.1, 0.5], nominal=nominal)
    f = a.relation.interface
    y = tsa._dynamics(s)(
        np.zeros((1, 2)), f.steer(np.zeros(2), f.target(0, 0))[None], np.ones((1, 1))
    )
    q = np.zeros(1, int)
    lo, hi = tsa._successor_boxes(
        X, tsa._dynamics(s), nominal, f.targets, f.half, q, q, "answering", f.slack
    )
    assert np.all((y >= lo - 2 * f.slack) & (y <= hi + 2 * f.slack))


@pytest.mark.parametrize("scale", [1.0, 1e6, 1e9])
def test_coordinates_of_very_different_size(scale):
    """The target set lies just out of reach in the small coordinate, whatever the other's size."""
    X = ddma.RectangularPartition([[-scale, scale], [0, 1, 1.0008, 4]])
    U = core.Box([-1], [1])
    s = uncertain_linear_system(
        [np.diag([0.5, 1.0])], [[[0.0], [1.0]]], core.Box(X.lo, X.hi), U,
        GaussianNoise(std=[1e-3 * scale, 1e-6]),
    )  # fmt: skip
    size = [[scale, 0.449]]
    a = target_set_abstraction(s, X, targets=[[0.0, 1.45]], size=size)
    # reachable from x_2 = 1, not from x_2 = 0 (it needs the input 1.001)
    assert _model(a).enabled_mask[:, 0].tolist() == [False, True, False, True]
    a = target_set_abstraction(s, X, targets=[[0.0, 1.449]], size=size)
    assert _model(a).enabled_mask[0, 0]  # touches: the input 1 reaches x_2 = 1
    f = a.relation.interface
    assert f.concrete_inputs(np.zeros(2), 0, 0).points[0] == pytest.approx([1.0])
    with pytest.raises(ValueError, match="no input"):
        f.steer(np.array([0.0, -1e-3]), f.target(0, 0))


def test_simulation_needs_the_weights():
    s = _system()
    x, u, noise = np.zeros(2), np.zeros(2), np.zeros(2)
    np.testing.assert_allclose(s.step(x, u, [0, 0, 1, 0, 0], noise=noise), C)
    with pytest.raises(ValueError, match="sum to 1"):
        s.step(x, u, noise=noise)


def test_refusals():
    s = _sampled(50)
    for kwargs, message in (
        ({}, "exactly one"),
        ({"alpha": 0.1, "beta": 0.1}, "exactly one"),
        ({"alpha": 1.5}, "strictly between"),
        ({"beta": 0.1, "unseen": "maybe"}, "unseen"),
        ({"beta": 0.1, "rows": "cell"}, "rows"),
        ({"beta": 0.1, "error": "none"}, "error"),
        ({"beta": 0.1, "interval": "wald"}, "interval"),
        ({"beta": 0.1, "pilot": 50}, "pilot"),
        ({"beta": 0.1, "pilot": 5, "unseen": "zero"}, "pilot"),
        ({"beta": 0.1, "targets": [0, 0]}, "targets"),
        ({"beta": 0.1, "size": -1}, "size"),
        ({"beta": 0.1, "nominal": [1, 1, 1]}, "weights"),
        ({"beta": 0.1, "nominal": (A, B)}, "wrong shape"),
    ):
        with pytest.raises(ValueError, match=message):
            target_set_abstraction(s, GRID, **kwargs)
    with pytest.raises(ValueError, match="from samples"):
        target_set_abstraction(_system(), GRID, alpha=0.1)
    with pytest.raises(ValueError, match="too thin"):
        target_set_abstraction(_system(B=B1), GRID, size=0.0)
    with pytest.raises(ValueError, match="coordinates"):
        target_set_abstraction(s, ddma.RectangularPartition.uniform([0], [1], [2]), beta=0.1)
    with pytest.raises(TypeError, match="RectangularPartition"):
        target_set_abstraction(s, core.FinitePointPartition([[0, 0]]), beta=0.1)
    with pytest.raises(TypeError, match="uncertain_linear_system"):
        target_set_abstraction(s.noise_form.nominal.__self__, GRID, beta=0.1)
    with pytest.raises(TypeError, match="box probabilities"):
        target_set_abstraction(_system(GaussianNoise(0.0, [[1, 0.5], [0.5, 1]])), GRID)
    for args, error in (
        ((A[0], B[0], S, W, LAW), "shapes"),
        ((A, B1, S, W, LAW), "do not fit"),
        ((A * np.nan, B, S, W, LAW), "finite"),
    ):
        with pytest.raises(ValueError, match=error):
            uncertain_linear_system(*args)
    with pytest.raises(ValueError, match="entries"):
        uncertain_linear_system(A, B, S, W, LAW, c=[1.0])
    with pytest.raises(TypeError, match="Box"):
        uncertain_linear_system(A, B, S, W, LAW, disturbance=core.Box([0], [1]))


# ------------------------------------------------------------------ the paper's drone example
def test_drone_example_with_and_without_the_rule_for_unseen_cells():
    path = Path(__file__).parent.parent / "reproductions" / "aaai2023_badings.py"
    spec = importlib.util.spec_from_file_location("aaai2023_badings", path)
    paper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paper)
    noise = SampledNoise(np.random.default_rng(0).normal(0, paper.NOISE**0.5, (paper.N, 2)))
    corners, nominal, edge, *_ = paper.DRONE["mass 0.75 to 1.25"]
    outside_goal = ~paper.GOAL[:-1]
    low = {}
    for name in ("CODE", "TEXT", "DDMA"):
        a, b = paper.drone_bounds(corners, nominal, noise, **getattr(paper, name))
        low[name] = b.lower[:-1]
    assert np.all(low["TEXT"][outside_goal] == 0)  # R-0126, item 2
    assert low["CODE"].mean() == pytest.approx(0.790, abs=0.02)
    assert low["DDMA"].mean() == pytest.approx(0.850, abs=0.02)
    # safe at the edge of the box (Fig. 5); further out the controller for one mass fails first
    assert np.mean(paper.success(a, b, *paper.drone(*edge), 100, 1) >= low["DDMA"]) >= 0.995
    true = paper.drone(1 - 1.4 * 0.25, 0)
    assert np.mean(paper.success(a, b, *true, 100, 1) >= low["DDMA"]) >= 0.98
    a, b = paper.drone_bounds([nominal], nominal, noise, **paper.CODE)
    assert np.mean(paper.success(a, b, *true, 100, 1) >= b.lower[:-1]) < 0.96


def test_a_coordinate_of_much_smaller_numbers():
    # the second row of B is a billion times larger, so the computed inverse is off by 1e-7 or so in
    # the first input, which is no longer small against the numbers of the first coordinate
    rng = np.random.default_rng(1)
    X, slack = (
        core.finite_model.rectangular.RectangularPartition([np.arange(4.0)] * 2),
        np.array([5e-9, 5.0]),
    )
    cell, half = np.array([0]), np.zeros((1, 2))
    exact = np.vectorize(Fraction)
    for _ in range(100):
        entries = rng.normal(size=3)
        B = np.array([[entries[0], 0], [entries[1], 1e9 * entries[2]]])
        other = B * [[rng.uniform(0.5, 1.5), 1], [1, 1]]
        dynamics = tsa.UncertainLinearDynamics(
            np.zeros((2, 2, 2)), np.array([B, other]), np.zeros(2),
            np.array([[-2.0, -2], [-2, 2], [2, -2], [2, 2]]),
        )  # fmt: skip
        u = rng.uniform(-1, 1, 2)
        lo, hi = tsa._successor_boxes(
            X, dynamics, (np.zeros((2, 2)), B), (B @ u)[None], half, cell, np.array([0]),
            "answering", slack=slack,
        )  # fmt: skip
        true = exact(other) @ exact(u)
        assert np.all(exact(lo[0] - slack) <= true) and np.all(true <= exact(hi[0] + slack))
