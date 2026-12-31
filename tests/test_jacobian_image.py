"""ddma.jacobian_image: model-based box images and abstractions from Jacobian bounds
(thesis Sec. 3.1.2 with exact values at the vertices)."""

import numpy as np
import pytest

from ddma import BoundedDerivativeModel, RectangularPartition, safety
from ddma.core import Box
from ddma.methods.jacobian_image import (
    JacobianBoundImage,
    build_jacobian_bound_abstraction,
    safety_controller,
)
from ddma.methods.mixed_monotone import sign_stable_decomposition, signs_from_jacobian_bounds

pytest.importorskip("scipy")


def pend(x, u):
    """A pendulum-like map whose Jacobian changes sign on X: dx1/dx = (1, 0.1),
    dx2/dx = (-0.5 cos x1, 1), dx2/du = 0.1."""
    return np.stack([x[:, 0] + 0.1 * x[:, 1], x[:, 1] - 0.5 * np.sin(x[:, 0]) + 0.1 * u[:, 0]], 1)


PA_LO = np.array([[1.0, 0.1], [-0.5, 1.0]])
PA_HI = np.array([[1.0, 0.1], [0.5, 1.0]])
PB = np.array([[0.0], [0.1]])


def _boxes(rng, k, lo, hi, scale):
    a = rng.uniform(lo, hi, (k, len(lo)))
    return a, a + rng.uniform(0, scale, a.shape)


@pytest.mark.parametrize("final", ["vertices", "lp"])
def test_contains_samples(final):
    """Soundness on random boxes, for input points and input boxes, with a disturbance."""
    rng = np.random.default_rng(0)
    im = JacobianBoundImage(pend, PA_LO, PA_HI, PB, PB, [-0.01, 0.0], [0.01, 0.02], final=final)
    lo, hi = _boxes(rng, 50, [-3, -2], [3, 2], 0.8)
    u = rng.uniform(-1, 1, (50, 1))
    u_hi = u + 0.3
    for args in ((u,), (u, u_hi)):
        ylo, yhi = im.box_image(lo, hi, *args)
        for _ in range(40):
            x = rng.uniform(lo, hi)
            uu = u if len(args) == 1 else rng.uniform(u, u_hi)
            w = rng.uniform([-0.01, 0.0], [0.01, 0.02], x.shape)
            y = pend(x, uu) + w
            assert np.all(ylo <= y) and np.all(y <= yhi)


def test_lp_never_looser_and_sometimes_tighter():
    rng = np.random.default_rng(1)
    lo, hi = _boxes(rng, 200, [-3, -2], [3, 2], 1.0)
    u = rng.uniform(-1, 1, (200, 1))
    v = JacobianBoundImage(pend, PA_LO, PA_HI).box_image(lo, hi, u)
    p = JacobianBoundImage(pend, PA_LO, PA_HI, final="lp").box_image(lo, hi, u)
    tol = 1e-9
    assert np.all(p[0] >= v[0] - tol) and np.all(p[1] <= v[1] + tol)
    assert np.any(p[1] < v[1] - 1e-6) or np.any(p[0] > v[0] + 1e-6)


def test_linear_map_is_exact():
    """With A_lo = A_hi = A the image of a box under x -> A x + c is reached exactly."""
    A = np.array([[0.9, -0.3], [0.2, 0.7]])

    def f(x, u):
        return x @ A.T + u

    lo, hi = np.array([[0.0, -1.0]]), np.array([[1.0, 0.5]])
    ylo, yhi = JacobianBoundImage(f, A, A).box_image(lo, hi, [[0.1, 0.2]])
    corners = np.array([[a, b] for a in (0.0, 1.0) for b in (-1.0, 0.5)])
    y = f(corners, np.array([[0.1, 0.2]]))
    np.testing.assert_allclose(ylo[0], y.min(0), atol=1e-11)
    np.testing.assert_allclose(yhi[0], y.max(0), atol=1e-11)


def test_equals_mixed_monotone_on_sign_stable_jacobian():
    """Sign-stable Jacobian: the vertex bound equals the two-point bound of Coogan and
    Arcak 2015 (Thm. 1 with Prop. 1), which is tight (their Prop. 2)."""

    def F(x, u):
        y1 = 0.8 * x[:, 0] - 0.2 * x[:, 1] ** 2 + u[:, 0]
        return np.stack([y1, 0.5 * x[:, 0] + 0.4 * np.tanh(x[:, 1])], 1)

    A_lo = np.array([[0.8, -0.8], [0.5, 0.0]])
    A_hi = np.array([[0.8, 0.0], [0.5, 0.4]])
    D = sign_stable_decomposition(
        lambda x, u, w: F(x, u) + w, signs_from_jacobian_bounds(A_lo, A_hi), np.eye(2),
        W=[([-0.05, 0.0], [0.05, 0.01])],
    )  # fmt: skip
    im = JacobianBoundImage(F, A_lo, A_hi, w_lo=[-0.05, 0.0], w_hi=[0.05, 0.01])
    rng = np.random.default_rng(2)
    lo, hi = _boxes(rng, 100, [0, 0], [1.5, 1.5], 0.5)
    u = rng.uniform(-0.2, 0.2, (100, 1))
    for final in ("vertices", "lp"):
        im.final = final
        a, b = im.box_image(lo, hi, u)
        c, d = D.box_image(lo, hi, u)
        np.testing.assert_allclose(a, c, atol=1e-10)
        np.testing.assert_allclose(b, d, atol=1e-10)


def thesis_map(x, u):
    """Thesis Sec. 3.4: f(z) = cos z1 + 0.5 cos z2, here with x = z1 and u = z2."""
    return np.cos(x) + 0.5 * np.cos(u)


def test_two_corner_bound_is_never_tighter():
    """TAC 2024 Prop. 8 / thesis Prop. 9 with exact values uses only the two corners
    lo and hi; the vertex bound is never looser, and strictly tighter on some boxes."""
    rng = np.random.default_rng(3)
    lo, hi = _boxes(rng, 200, [-np.pi, -np.pi], [np.pi, np.pi], 1.0)
    J_lo, J_hi = np.array([[-1.0, -0.5]]), np.array([[1.0, 0.5]])
    im = JacobianBoundImage(thesis_map, J_lo[:, :1], J_hi[:, :1], J_lo[:, 1:], J_hi[:, 1:])
    ylo, yhi = im.box_image(lo[:, :1], hi[:, :1], lo[:, 1:], hi[:, 1:])
    Am, Ap = np.minimum(J_lo, 0), np.maximum(J_hi, 0)
    w = hi - lo
    f_lo, f_hi = thesis_map(lo[:, :1], lo[:, 1:]), thesis_map(hi[:, :1], hi[:, 1:])
    up = np.minimum(f_hi - w @ Am.T, f_lo + w @ Ap.T)
    dn = np.maximum(f_lo + w @ Am.T, f_hi - w @ Ap.T)
    assert np.all(yhi <= up + 1e-9) and np.all(ylo >= dn - 1e-9)
    assert np.any(yhi < up - 1e-6) or np.any(ylo > dn + 1e-6)


def test_data_driven_growth_with_dense_data_is_not_tighter():
    """The parent bounds the child: the data-driven growth model (thesis approach 4) fitted
    on many exact samples of the same map is never tighter than the model-based bound."""
    rng = np.random.default_rng(4)
    P = RectangularPartition.uniform([-3.0, -2.0, -1.0], [3.0, 2.0, 1.0], [6, 5, 1])
    Z = rng.uniform([-3, -2, -1], [3, 2, 1], (20000, 3))
    Y = pend(Z[:, :2], Z[:, 2:])
    M = BoundedDerivativeModel.from_data(
        Z[:, :2], Z[:, 2:], Y, P, PA_LO, PA_HI, PB, PB, 0.0, 0.0, method="growth"
    )
    idx = P.all_indices()
    lo, hi = P.cell_bounds(idx)
    dlo, dhi = M.successor_bounds(idx, lo[:, :2], hi[:, :2], lo[:, 2:], hi[:, 2:])
    mlo, mhi = JacobianBoundImage(pend, PA_LO, PA_HI, PB, PB).box_image(
        lo[:, :2], hi[:, :2], lo[:, 2:], hi[:, 2:]
    )
    assert np.all(dhi - dlo >= mhi - mlo - 1e-9)


def test_abstraction_and_safety():
    """Grid abstraction: guarantee, soundness of the transitions, a safety controller."""
    im = JacobianBoundImage(pend, PA_LO, PA_HI, w_lo=-0.005, w_hi=0.005)
    X = Box([-1.0, -1.0], [1.0, 1.0])
    inputs = np.linspace(-1, 1, 5)[:, None]
    ab = build_jacobian_bound_abstraction(im, X, inputs, [20, 20])
    assert ab.guarantee.claim.relation.kind == "feedback_refinement"
    assert ab.enabled.any()
    rng = np.random.default_rng(5)
    x = rng.uniform(-1, 1, (3000, 2))
    q = ab.X.locate(x)
    q = np.ravel_multi_index(tuple(q.T), ab.X.shape)
    for p in range(len(inputs)):
        y = pend(x, inputs[p][None]) + rng.uniform(-0.005, 0.005, x.shape)
        ok = ab.enabled[q, p]
        k = ab.X.locate(y[ok])
        assert np.all(k >= ab.first[q[ok], p]) and np.all(k <= ab.last[q[ok], p])
    ctrl = safety_controller(ab, X.lo, X.hi)
    assert ctrl.domain.sum() == safety(ab, np.ones(ab.n_states, bool)).domain.sum()
    assert ctrl.guarantee is not None
    rec = ab.as_abstraction()  # the core record: sampled system -> grid abstraction
    assert rec.method.name == "ddma.jacobian_image" and rec.relation is ab.relation


def test_errors():
    with pytest.raises(ValueError):
        JacobianBoundImage(pend, PA_HI, PA_LO)  # lo > hi
    with pytest.raises(ValueError):
        JacobianBoundImage(pend, PA_LO, PA_HI, final="exact")
    im = JacobianBoundImage(pend, PA_LO, PA_HI)
    with pytest.raises(ValueError):
        im.box_image([[0, 0]], [[1, 1]], [[0.0]], [[1.0]])  # input box without B bounds
    with pytest.raises(ValueError):
        im.box_image([[1, 0]], [[0, 1]], [[0.0]])  # lo > hi


def test_thesis_section_3_4_model_values():
    """reproductions/thesis_ch3_model.py: the model values lie below the data-driven
    reference run at 10^7 points (thesis_ch3: growth 2.305, lin_growth 1.966) and are sound."""
    import importlib
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reproductions"))
    try:
        r = importlib.import_module("thesis_ch3_model")
    finally:
        sys.path.pop(0)
    rng = np.random.default_rng(0)
    for variant, value in (("vertices", 2.267), ("lp", 1.933), ("3 points", 1.933)):
        P, lo, hi = r.model_bounds(50, variant)
        assert r.mu(P, lo, hi) == pytest.approx(value, abs=5e-4)
        assert r.sound(P, lo, hi, rng, 20000)


def test_points_per_axis():
    """More evaluation points never loosen the bound; with the centre the bound of a
    symmetric Jacobian entry halves (cone from the centre); 1 point is sound too."""
    rng = np.random.default_rng(6)
    lo, hi = _boxes(rng, 100, [-3, -2], [3, 2], 0.8)
    u = rng.uniform(-1, 1, (100, 1))
    out = {}
    for r in (1, 2, 3, 5):
        out[r] = JacobianBoundImage(pend, PA_LO, PA_HI, points_per_axis=r).box_image(lo, hi, u)
        for _ in range(20):
            x = rng.uniform(lo, hi)
            y = pend(x, u)
            assert np.all(out[r][0] <= y) and np.all(y <= out[r][1])
    for a, b in ((2, 3), (3, 5)):
        assert np.all(out[b][0] >= out[a][0] - 1e-12) and np.all(out[b][1] <= out[a][1] + 1e-12)
    # output 2 depends on x1 with derivative bounds [-0.5, 0.5]: from the vertices the box
    # adds 0.5 w1 on each side of f(v), from the centre 0.25 w1
    assert np.all(out[3][1] - out[3][0] < out[2][1] - out[2][0] + 1e-12)
    assert np.any((out[3][1] - out[3][0])[:, 1] < (out[2][1] - out[2][0])[:, 1] - 1e-3)


def test_interior_point_cone_is_attained_at_a_vertex():
    """Eq. (3.10) for one interior point: the largest value of its upper cone over the box
    is the vertex value the code adds (brute force over the vertices)."""
    A_lo, A_hi = np.array([[-0.3, 0.8]]), np.array([[0.5, 1.2]])

    def f(x, u):
        return np.zeros((x.shape[0], 1))

    im = JacobianBoundImage(f, A_lo[:, :1], A_hi[:, :1], A_lo[:, 1:], A_hi[:, 1:],
                            points_per_axis=1)  # fmt: skip
    lo, hi = np.array([[0.0]]), np.array([[1.0]])
    ulo, uhi = np.array([[0.0]]), np.array([[2.0]])
    ylo, yhi = im.box_image(lo, hi, ulo, uhi)
    # cone from the centre p = (0.5, 1): rise max(0.5 * 0.5, 0.3 * 0.5) + max(1.2, -0.8) * 1
    assert yhi[0, 0] == pytest.approx(0.25 + 1.2, abs=1e-10)
    # fall: max(0.3 * 0.5, 0.5 * 0.5) + max(-0.8 * 1, 1.2 * 1) (the u slope is >= 0.8)
    assert ylo[0, 0] == pytest.approx(-(0.25 + 1.2), abs=1e-10)


def test_harness_matches_mixed_monotone_on_sign_stable_entries():
    """On the entries with a sign-stable state Jacobian the abstraction is the one of
    Coogan and Arcak (same transitions, same safe set); elsewhere it still runs."""
    from ddma import comparison as cmp

    res = cmp.compare(
        ["acc2d_l4dc", "lotka_volterra_2d_euler", "lorenz_tac"],
        ["ddma.jacobian_image.safety", "ddma.mixed_monotone.sign_stable"],
    )
    by = {(r.method, r.benchmark): r for r in res.ok()}
    for b in ("acc2d_l4dc", "lotka_volterra_2d_euler"):
        a = by[("ddma.jacobian_image.safety", b)].metrics
        c = by[("ddma.mixed_monotone.sign_stable", b)].metrics
        assert a["n_transitions"] == c["n_transitions"]
        assert a["safe_set_fraction"] == c["safe_set_fraction"]
    r = by[("ddma.jacobian_image.safety", "lorenz_tac")]
    assert r.access == "model" and r.metrics["invariance_violation_rate"] == 0


def test_cells_may_leave_X():
    """A centred grid sticks out of X: accepted with cells_may_leave_X, pairs leaving X
    disabled; refused without it."""
    from ddma.core.geometry.sets import boxes_inside
    from ddma.methods.symbolic import build_box_abstraction, grid_partition

    X = Box([0.0, 0.0], [1.0, 1.0])
    P = grid_partition(X, [4, 4], centred=True)
    assert np.any(P.lo < X.lo)
    im = JacobianBoundImage(pend, PA_LO, PA_HI)
    with pytest.raises(ValueError):
        build_box_abstraction(im.box_image, X, [[0.0]], P)
    ab = build_jacobian_bound_abstraction(im, X, [[0.0]], P, cells_may_leave_X=True)
    lo, hi = P.cell_boxes(np.arange(P.n_cells))
    ylo, yhi = im.box_image(lo, hi, [[0.0]])
    inside = boxes_inside(ylo, yhi, X.lo, X.hi, im.margin)
    np.testing.assert_array_equal(ab.enabled[:, 0], inside)
    # the assumption covers the whole partition box, not only X
    assert "partition box" in ab.guarantee.assumptions[0].statement
    with pytest.raises(ValueError):
        build_jacobian_bound_abstraction(
            im, X, [[0.0]], P, cells_may_leave_X=True, assume_invariant=True
        )


def test_matlab_reference_is_current():
    """matlab/tests/reference_jacobian_image.json matches what the Python code computes now
    (run_jacobian_image_tests.m compares MATLAB with it)."""
    import json
    from importlib import util
    from pathlib import Path

    ref = Path(__file__).resolve().parent.parent / "matlab" / "tests"
    spec = util.spec_from_file_location(
        "make_reference_jacobian_image", ref / "make_reference_jacobian_image.py"
    )
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    new = json.loads(json.dumps(mod.reference()))
    saved = json.loads((ref / "reference_jacobian_image.json").read_text())
    assert new.keys() == saved.keys()
    assert new["edges"] == saved["edges"]
    for key in set(new) - {"edges"}:
        np.testing.assert_allclose(
            np.asarray(new[key], float), np.asarray(saved[key], float), rtol=1e-12, atol=0
        )


def test_point_boxes():
    """A box of zero width on every axis: one evaluation, the value plus W."""
    im = JacobianBoundImage(pend, PA_LO, PA_HI, w_lo=-0.01, w_hi=0.02)
    x = np.array([[0.3, -0.2]])
    ylo, yhi = im.box_image(x, x, [[0.5]])
    y = pend(x, np.array([[0.5]]))
    np.testing.assert_allclose(ylo, y - 0.01, atol=1e-10)
    np.testing.assert_allclose(yhi, y + 0.02, atol=1e-10)


class _Unshared(JacobianBoundImage):
    """Reference: f evaluated at every point of every box, shared points again each time
    (the behaviour before the shared evaluation)."""

    def _eval_shared(self, cand, choice, u_fixed):
        T, d = choice.shape
        k = cand[0].shape[0]
        out = []
        for c in range(T):
            z = np.stack([cand[j][:, choice[c, j]] for j in range(d)], axis=1)
            out.append(self._eval(z, u_fixed))
        return np.vstack(out), np.arange(T * k).reshape(T, k)


@pytest.mark.parametrize("final", ["vertices", "lp"])
@pytest.mark.parametrize("r", [1, 2, 3, 4])
def test_shared_points_give_the_same_bounds(final, r):
    """Points shared by neighbouring cells are evaluated once and the values spread to every
    cell (as thesis Sec. 2.2.1, Props. 5-6, does with data); every cell sees the same values
    as without sharing, so the bounds are equal bit for bit, for input points, input boxes,
    a non-uniform grid and degenerate boxes. With the point bound, also equal to each box
    evaluated on its own."""
    rng = np.random.default_rng(11)
    P = RectangularPartition(
        [np.linspace(-3, 3, 9), np.r_[-2.0, np.sort(rng.uniform(-2, 2, 5)), 2.0]]
    )
    lo, hi = P.cell_bounds(P.all_indices())
    lo, hi = np.vstack([lo, lo[:3]]), np.vstack([hi, lo[:3]])  # and three point boxes
    k = lo.shape[0]
    u = np.full((k, 1), 0.3)
    u_lo, u_hi = np.full((k, 1), -0.5), np.full((k, 1), 0.5)
    for args in ((u,), (u_lo, u_hi), (rng.uniform(-1, 1, (k, 1)),)):
        kw = dict(final=final, points_per_axis=r)
        im = JacobianBoundImage(pend, PA_LO, PA_HI, PB, PB, [-0.01, 0.0], [0.01, 0.02], **kw)
        ref = _Unshared(pend, PA_LO, PA_HI, PB, PB, [-0.01, 0.0], [0.01, 0.02], **kw)
        ylo, yhi = im.box_image(lo, hi, *args)
        rlo, rhi = ref.box_image(lo, hi, *args)
        assert np.array_equal(ylo, rlo) and np.array_equal(yhi, rhi)
        im.CHUNK_POINTS = 7 * r**2  # boxes in chunks of 7: same bounds
        clo, chi = im.box_image(lo, hi, *args)
        assert np.array_equal(ylo, clo) and np.array_equal(yhi, chi)
        if final == "vertices":
            alone = [im.box_image(lo[i : i + 1], hi[i : i + 1], *(a[i : i + 1] for a in args))
                     for i in range(k)]  # fmt: skip
            assert np.array_equal(ylo, np.vstack([a[0] for a in alone]))
            assert np.array_equal(yhi, np.vstack([a[1] for a in alone]))


@pytest.mark.parametrize("r", [1, 2, 3])
def test_each_grid_point_is_evaluated_once(r):
    """On a grid of K1 x K2 cells with r points per axis, f is called on the
    ((r - 1) K_j + 1) points per axis of the shared grid (r >= 2; K_j for r = 1), not on
    r^2 points per cell; the LP final step with r = 1 adds the cell vertices."""
    calls = []

    def f(x, u):
        calls.append(x.shape[0])
        return pend(x, u)

    edges = [np.array([-3.0, -1.0, 0.5, 2.0, 3.0]), np.linspace(-2, 2, 4)]  # 4 x 3 cells
    P = RectangularPartition(edges)
    lo, hi = P.cell_bounds(P.all_indices())
    im = JacobianBoundImage(f, PA_LO, PA_HI, points_per_axis=r)
    im.box_image(lo, hi, [[0.2]])
    per_axis = [4 if r == 1 else (r - 1) * 4 + 1, 3 if r == 1 else (r - 1) * 3 + 1]
    assert sum(calls) == im.n_evaluations == per_axis[0] * per_axis[1]
    if r == 1:
        calls.clear()
        im = JacobianBoundImage(f, PA_LO, PA_HI, points_per_axis=1, final="lp")
        im.box_image(lo, hi, [[0.2]])
        assert sum(calls) == 4 * 3 + 5 * 4  # centres, then the grid vertices


def test_no_boxes():
    """An empty list of boxes gives empty images and calls f on nothing."""
    im = JacobianBoundImage(pend, PA_LO, PA_HI, PB, PB)
    ylo, yhi = im.box_image(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 1)))
    assert ylo.shape == yhi.shape == (0, 2) and im.n_evaluations == 0
    ylo, yhi = im.box_image(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 1)), np.zeros((0, 1)))
    assert ylo.shape == (0, 2)
