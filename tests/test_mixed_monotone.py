"""ddma.mixed_monotone: decomposition functions and finite abstractions of mixed-monotone
systems (Coogan and Arcak, HSCC 2015)."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma import RectangularPartition, safety
from ddma.core import Box
from ddma.methods.mixed_monotone import (
    DecompositionFunction,
    build_mixed_monotone_abstraction,
    is_stuttering,
    sign_stable_decomposition,
    signs_from_jacobian_bounds,
    stuttering_cells,
)
from ddma.methods.symbolic import build_box_abstraction

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def repro():
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        yield importlib.import_module("hscc2015_coogan")
    finally:
        sys.path.remove(str(ROOT / "reproductions"))


def ex3_F(x, u, w):
    x1, x2, d1, d2 = x[:, 0], x[:, 1], w[:, 0], w[:, 1]
    return np.stack([5 * x1 - x2**3 + 5 * d1**2, x1**2 + 3 * x2 * x1 - 6 * d1 * d2], axis=1)


EX3_SIGNS = ([[1, -1], [1, 1]], [[1, 0], [-1, -1]])


def test_example_4_box(repro):
    """Eq. (29): [(2, 0.36), (5.423, 4)], from (18) and from Prop. 1."""
    (glo, ghi), (slo, shi) = repro.example4()
    for lo, hi in ((glo, ghi), (slo, shi)):
        np.testing.assert_allclose(lo[0], [2.0, 0.36], rtol=1e-11)
        np.testing.assert_allclose(hi[0], [5.423, 4.0], rtol=1e-11)
        assert np.all(lo[0] <= [2.0, 0.36]) and np.all(hi[0] >= [5.423, 4.0])  # outward


def test_box_image_contains_samples_and_is_tight():
    """Thm. 1 on random boxes of Example 3; Prop. 2: each bound is attained."""
    rng = np.random.default_rng(1)
    D = sign_stable_decomposition(ex3_F, *EX3_SIGNS, W=[([0, 0], [0.3, 0.3])])
    for _ in range(20):
        a = rng.uniform(0, 2, 2)
        b = a + rng.uniform(0, 1, 2)
        ylo, yhi = D.box_image(a[None], b[None])
        x = rng.uniform(a, b, (2000, 2))
        w = rng.uniform(0, 0.3, (2000, 2))
        y = ex3_F(x, None, w)
        assert np.all(y >= ylo) and np.all(y <= yhi)
        # corners attain the bounds (Prop. 2)
        corners = np.array([[x1, x2] for x1 in (a[0], b[0]) for x2 in (a[1], b[1])])
        wc = np.array([[0, 0], [0, 0.3], [0.3, 0], [0.3, 0.3]], float)
        Y = np.array([ex3_F(c[None], None, v[None])[0] for c in corners for v in wc])
        np.testing.assert_allclose(Y.min(0), ylo[0], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(Y.max(0), yhi[0], rtol=1e-9, atol=1e-9)


def test_monotone_system_is_its_own_decomposition():
    """Corollary 1: for a monotone F, d(x, w, x_hat, w_hat) = F(x, w) and the box image is
    [F(lo, w_lo), F(hi, w_hi)]."""

    def F(x, u, w):
        return np.stack([0.5 * x[:, 0] + np.tanh(x[:, 1]) + w[:, 0], x[:, 0] ** 3 + x[:, 1]], 1)

    D = sign_stable_decomposition(F, [[1, 1], [1, 1]], [[1], [0]], W=Box([-0.1], [0.2]))
    lo, hi = np.array([[0.0, -1.0]]), np.array([[1.0, 2.0]])
    ylo, yhi = D.box_image(lo, hi)
    np.testing.assert_allclose(ylo, F(lo, None, np.array([[-0.1]])), rtol=1e-11)
    np.testing.assert_allclose(yhi, F(hi, None, np.array([[0.2]])), rtol=1e-11)


def test_not_a_decomposition_is_refused():
    D = DecompositionFunction(lambda x, w, xh, wh, u: xh - x)  # decreasing in x
    with pytest.raises(ValueError, match="not a decomposition"):
        D.box_image([[0.0]], [[1.0]])


def test_signs_from_jacobian_bounds():
    s = signs_from_jacobian_bounds([[0, -2], [0, 1]], [[1, -1], [0, 3]])
    np.testing.assert_array_equal(s, [[1, -1], [0, 1]])
    with pytest.raises(ValueError, match="both signs"):
        signs_from_jacobian_bounds([[-1.0]], [[1.0]])


def test_abstraction_is_sound_and_synthesis_runs():
    """Every sampled successor lies in a successor cell; ddma.safety accepts the result."""
    rng = np.random.default_rng(3)

    def F(x, u, w):
        return np.stack(
            [0.8 * x[:, 0] - 0.2 * x[:, 1] ** 2 + u[:, 0] + w[:, 0], 0.5 * x[:, 0] + 0.4 * x[:, 1]],
            1,
        )

    W = Box([-0.05], [0.05])
    D = sign_stable_decomposition(F, [[1, -1], [1, 1]], [[1], [0]], W=W)
    X = Box([0.0, 0.0], [2.0, 2.0])
    inputs = np.array([[-0.2], [0.0], [0.2]])
    abst = build_mixed_monotone_abstraction(D, X, inputs, [20, 20])
    assert abst.n_states == 400 and abst.n_inputs == 3
    assert abst.enabled.any() and not abst.enabled.all()
    for _ in range(3000):
        q = rng.integers(abst.n_states)
        p = rng.integers(3)
        if not abst.enabled[q, p]:
            continue
        lo, hi = abst.X.cell_boxes(np.array([q]))
        x = rng.uniform(lo, hi)
        y = F(x, inputs[p][None], rng.uniform(-0.05, 0.05, (1, 1)))
        cell = np.ravel_multi_index(tuple(abst.X.locate(y)[0]), abst.X.shape)
        assert cell in abst.successor_cells(q, p)
    ctrl = safety(abst, np.ones(abst.n_states, bool))
    assert ctrl.domain.any()
    g = abst.guarantee
    keys = {c.key for c in g.sources}
    assert "coogan2015efficient" in keys and "reissig2017feedback" in keys
    assert g.claim.relation.kind == "feedback_refinement"
    rec = abst.as_abstraction()  # the core record: sampled system -> grid abstraction
    assert rec.method.name == "ddma.mixed_monotone" and rec.relation is abst.relation


def test_union_of_disturbance_boxes():
    """Eq. (32): successors are the union of the parts; first/last hold their hull."""

    def F(x, u, w):
        return x + w

    W = [([0.0, 0.0], [0.0, 0.0]), ([2.0, 2.0], [2.0, 2.0])]
    D = sign_stable_decomposition(F, np.eye(2), np.eye(2), W=W)
    X = Box([0.0, 0.0], [8.0, 8.0])
    a = build_mixed_monotone_abstraction(D, X, None, [8, 8])
    q = 9  # cell [1, 2]^2: images [1, 2]^2 and [3, 4]^2, each meeting 3 x 3 closed cells
    cells = a.successor_cells(q, 0)
    assert cells.size == 9 + 9 - 1  # the two parts share cell (2, 2)
    np.testing.assert_array_equal(a.first[q, 0], [0, 0])
    np.testing.assert_array_equal(a.last[q, 0], [4, 4])
    assert a.enabled[0, 0]  # image [0, 1]^2 touches X's faces: kept (rounding margin)
    assert a.parts_first.shape == (64, 1, 2, 2)
    assert not a.enabled[63, 0]  # [7, 8]^2 + 2 leaves X
    on = np.flatnonzero(a.enabled[:, 0])
    assert a.n_transitions() == sum(a.successor_cells(i, 0).size for i in on)


def test_synthesis_reads_the_union_unless_the_hull_is_chosen():
    """Decision F-60: safety, reach-avoid, Büchi, the transition-system view and the
    product game read a union of successor boxes exactly by default; ``successor_sets=
    "hull"`` reads the hull box everywhere (a superset: winning sets can only shrink)."""
    from ddma import generalized_buchi, reach_avoid
    from ddma.synthesis.controllers import _finite

    def F(x, u, w):
        return x + u + w

    W = [([-0.4, -0.4], [-0.4, -0.4]), ([0.4, 0.4], [0.4, 0.4])]
    D = sign_stable_decomposition(F, np.eye(2), np.eye(2), W=W)
    X = Box([0.0, 0.0], [4.0, 4.0])
    inputs = np.array([[a, b] for a in (-0.5, 0.0, 0.5) for b in (-0.5, 0.0, 0.5)])
    union = build_mixed_monotone_abstraction(D, X, inputs, [16, 16])
    hull = build_mixed_monotone_abstraction(D, X, inputs, [16, 16], successor_sets="hull")
    assert union.successor_sets == "union" and hull.successor_sets == "hull"
    assert _finite(union).parts_first is not None and _finite(hull).parts_first is None
    for q, p in [(136, 0), (120, 3), (150, 4)]:
        np.testing.assert_array_equal(
            union.finite_system().successors(q, p), union.successor_cells(q, p)
        )
        assert set(union.successor_cells(q, p)) < set(hull.finite_system().successors(q, p))
    # a hole between the two parts: the exact union can jump over it, the hull cannot
    hole = union.cells_inside([1.75, 1.75], [2.25, 2.25])
    safe = union.cells_inside([0.5, 0.5], [3.5, 3.5]) & ~hole
    su, sh = safety(union, safe), safety(hull, safe)
    assert np.all(sh.domain <= su.domain) and su.domain.sum() > sh.domain.sum()
    for q in np.flatnonzero(su.domain):  # the union controller keeps the exact successors
        for p in np.flatnonzero(su.allowed[q]):
            assert su.domain[union.successor_cells(q, p)].all()
    target = union.cells_inside([2.5, 2.5], [3.5, 3.5])
    ru, rh = reach_avoid(union, target, ~safe), reach_avoid(hull, target, ~safe)
    assert np.all(rh.domain <= ru.domain) and np.all(ru.value <= rh.value)
    bu = generalized_buchi(union, [target], safe)
    bh = generalized_buchi(hull, [target], safe)
    assert np.all(bh.domain <= bu.domain)
    from ddma.synthesis.omega import _successors  # the product game's rows

    pu, iu = _successors(union, "numpy")
    ph, ih = _successors(hull, "numpy")
    assert pu[-1] == union.n_transitions() and ph[-1] > pu[-1]
    with pytest.raises(ValueError):
        build_mixed_monotone_abstraction(D, X, inputs, [4, 4], successor_sets="exact")


def test_rectangular_partition_matches_uniform_grid():
    def F(x, u, w):
        return np.stack([0.9 * x[:, 0] + 0.1 * x[:, 1], 0.7 * x[:, 1] - 0.1 * x[:, 0] + 0.3], 1)

    D = sign_stable_decomposition(F, [[1, 1], [-1, 1]])
    X = Box([0.0, 0.0], [1.0, 1.0])
    a = build_mixed_monotone_abstraction(D, X, None, [8, 5])
    P = RectangularPartition([np.linspace(0, 1, 9), np.linspace(0, 1, 6)])
    b = build_mixed_monotone_abstraction(D, X, None, P)
    np.testing.assert_array_equal(a.enabled, b.enabled)
    np.testing.assert_array_equal(a.first[a.enabled], b.first[b.enabled])
    np.testing.assert_array_equal(a.last[a.enabled], b.last[b.enabled])
    with pytest.raises(ValueError, match="box must be X"):
        build_mixed_monotone_abstraction(D, Box([0.0, 0.0], [2.0, 1.0]), None, P)


def test_assume_invariant_checks_images():
    D = sign_stable_decomposition(lambda x, u, w: x + 5.0, np.eye(1))
    with pytest.raises(ValueError, match="does not map"):
        build_mixed_monotone_abstraction(D, Box([0.0], [1.0]), None, [4], assume_invariant=True)
    a = build_mixed_monotone_abstraction(D, Box([0.0], [1.0]), None, [4])
    assert not a.enabled.any()


def test_box_abstraction_shape_errors():
    X = Box([0.0], [1.0])
    with pytest.raises(ValueError, match="shape"):
        build_box_abstraction(lambda lo, hi, u: (lo[:1], hi[:1]), X, [[0.0]], [3])
    with pytest.raises(ValueError, match="empty"):
        build_box_abstraction(lambda lo, hi, u: (hi, lo), X, [[0.0]], [3])


def test_stuttering():
    """Algorithm 4 on x+ = 0.5 x + 1 (fixed point 2): the cell [3, 4] is left for ever
    after one step; the cell holding the fixed point is not stuttering."""
    D = sign_stable_decomposition(lambda x, u, w: 0.5 * x + 1.0, np.eye(1))
    assert is_stuttering(D, [3.0], [4.0], np.zeros((1, 1)))
    assert not is_stuttering(D, [1.5], [2.5], np.zeros((1, 1)))
    a = build_mixed_monotone_abstraction(D, Box([0.0], [4.0]), None, [8], assume_invariant=True)
    mask = stuttering_cells(a, D)
    lo, hi = a.X.cell_boxes(np.arange(8))
    holds_fixed_point = (lo[:, 0] <= 2) & (hi[:, 0] >= 2)
    assert not mask[holds_fixed_point].any()
    # a cell with a self-loop away from the fixed point: [2.5, 3] -> [2.25, 2.5]
    assert mask[5] and 5 in a.successor_cells(5, 0)


def test_insect_reproduction(repro):
    """Sec. 5.1: 2,376 cells and 14 stuttering self-loops as reported; (40) not verified on
    the abstraction, and the stable-manifold state violates it."""
    abst, st = repro.insect_abstraction()
    assert abst.n_states == repro.INSECT_REPORTED["cells"]
    assert int(st.sum()) == repro.INSECT_REPORTED["stuttering"]
    bad, n_p = repro.check_formula_40(abst, st)
    assert (bad, n_p) == (352, 396)
    x0, xe, top, dist = repro.insect_counterexample()
    assert x0[0] <= 10 and x0[2] >= 40 and top < 150 and dist < 1e-6
    assert repro.fig4_first_week() == 26
    mx, mn = repro.invariance_samples(20_000)
    assert mx <= 1 and mn >= 0


def test_traffic_reproduction(repro):
    """Sec. 5.2: the sign pattern holds on samples; 3,600 cells, 4 modes, 3 boxes."""
    assert repro.traffic_jacobian_check(2000) >= -1e-6
    (a_dis, _), (a_inv, _) = repro.traffic_abstractions()
    assert a_inv.n_states == repro.TRAFFIC_REPORTED["cells"] and a_inv.n_inputs == 4
    assert a_inv.parts_first.shape[2] == 3
    assert not a_dis.enabled.any()  # X is not invariant: a full link-5 queue overflows
    assert not a_inv.assumption.certified
    rng = np.random.default_rng(0)
    for _ in range(300):  # soundness of the parts on samples (successors inside X)
        q, p = rng.integers(3600), rng.integers(4)
        lo, hi = a_inv.X.cell_boxes(np.array([q]))
        x = rng.uniform(lo, hi)
        box = repro.traffic_disturbance()[rng.integers(3)]
        w = rng.uniform(box[0], box[1])[None]
        y = repro.traffic_F(x, repro.TRAFFIC_MODES[p][None], w)
        if a_inv.X.contains(y)[0]:
            cell = np.ravel_multi_index(tuple(a_inv.X.locate(y)[0]), a_inv.X.shape)
            assert cell in a_inv.successor_cells(q, p)


def test_matlab_reference_is_current():
    """matlab/tests/reference_mixed_monotone.json matches what the Python code computes now
    (run_mixed_monotone_tests.m compares MATLAB with it)."""
    import json
    from importlib import util

    ref = ROOT / "matlab" / "tests"
    spec = util.spec_from_file_location(
        "make_reference_mixed_monotone", ref / "make_reference_mixed_monotone.py"
    )
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    new = json.loads(json.dumps(mod.reference()))
    saved = json.loads((ref / "reference_mixed_monotone.json").read_text())
    assert new.keys() == saved.keys()
    assert new["edges"] == saved["edges"]
    for key in set(new) - {"edges"}:
        np.testing.assert_allclose(
            np.asarray(new[key], float), np.asarray(saved[key], float), rtol=1e-12, atol=0
        )


def test_centred_grids_are_refused():
    """The cells of a centred grid stick out of X, where d need not be a decomposition
    function (math review 2026-12-08, findings 1-2)."""
    D = sign_stable_decomposition(lambda x, u, w: 0.5 * x, np.eye(1))
    with pytest.raises(TypeError):
        build_mixed_monotone_abstraction(D, Box([0.0], [1.0]), None, [3], centred=True)


def test_images_touching_the_faces_of_x_stay_enabled():
    """code review 2026-12-08: x+ = x on [0, 1] keeps every pair and X is invariant."""
    D = sign_stable_decomposition(lambda x, u, w: x, np.eye(1))
    from ddma.methods.mixed_monotone import safety_controller

    a = build_mixed_monotone_abstraction(D, Box([0.0], [1.0]), None, [4])
    assert a.enabled.all()
    assert safety_controller(a, [0.0], [1.0]).domain.all()


def test_hull_choice_reaches_every_view():
    """A hull choice made on the abstraction holds for its transition-system view too, and
    reach-avoid on parts matches the round-by-round iteration on listed transitions."""
    from ddma import reach_avoid
    from ddma.core.finite_model.finite import ExplicitTransitions, as_finite

    def F(x, u, w):
        return x + u + w

    W = [([-0.4, -0.4], [-0.4, -0.4]), ([0.4, 0.4], [0.4, 0.4])]
    D = sign_stable_decomposition(F, np.eye(2), np.eye(2), W=W)
    X = Box([0.0, 0.0], [4.0, 4.0])
    inputs = np.array([[a, b] for a in (-0.5, 0.0, 0.5) for b in (-0.5, 0.0, 0.5)])
    for ss in ("union", "hull"):
        a = build_mixed_monotone_abstraction(D, X, inputs, [12, 12], successor_sets=ss)
        S = a.finite_system()
        assert as_finite(S).n_transitions() == as_finite(a).n_transitions()
        safe = a.cells_inside([0.5, 0.5], [3.5, 3.5])
        np.testing.assert_array_equal(as_finite(S).safety(safe).winning, safety(a, safe).domain)
        target = a.cells_inside([1.5, 1.5], [2.5, 2.5])
        r = reach_avoid(a, target, ~safe)
        T = as_finite(a)
        ptr, idx = T.rows()
        ref = ExplicitTransitions(T.enabled_mask, ptr, idx).reach_avoid(target, ~safe)
        np.testing.assert_array_equal(r.domain, ref.winning)
        np.testing.assert_array_equal(r.value, ref.value)
        np.testing.assert_array_equal(r.allowed, ref.allowed)
