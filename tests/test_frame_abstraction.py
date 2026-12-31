"""Makdesi's data-driven monotone abstraction in a linear frame (FP-9, R-0056)."""

import numpy as np
import pytest

import ddma
from ddma.core import Box
from ddma.core.geometry.frames import Frame
from ddma.methods.frame_abstraction import FrameSymbolicAbstraction

A = np.array([[0.5, 0.3], [0.3, -0.1]])  # R-0056 Sec. 2.4: monotone for no orthant
WB = 0.05
NARROW = np.array([[0.771, 1.077], [0.752, 0.013]])  # generators as columns
WIDE = np.array([[0.541, 1.307], [1.307, -0.541]])
X = Box(np.array([-2.0, -2.0]), np.array([1.0, 1.0]))


def _data(n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(X.lo, X.hi, (n, 2))
    return x, None, x @ A.T + rng.uniform(-WB, WB, (n, 2))


@pytest.fixture(scope="module", params=[("narrow", NARROW, 60), ("wide", WIDE, 40)])
def solved(request):
    name, G, cells = request.param
    fr = Frame.linear(np.linalg.inv(G), name=name)
    ab = FrameSymbolicAbstraction.from_data(fr, X, cells, _data(), -WB, WB)
    ctl = ddma.safety(ab, ab.safe_cells(X))
    return ab, ctl


def test_frame_matrix_is_nonnegative():
    # both cones make the transported matrix M A M^-1 entrywise non-negative (R-0056 2.4)
    for G in (NARROW, WIDE):
        Ap = np.linalg.inv(G) @ A @ G
        assert np.all(Ap >= -1e-9)
        np.testing.assert_allclose(Ap, [[0.2, 0.424], [0.424, 0.2]], atol=2e-3)


def test_certifies_a_large_safe_set(solved):
    ab, ctl = solved
    assert ctl.domain.sum() > 0.6 * ab.in_domain.sum()
    # winning cells are cells that meet X, and enabled pairs stay in X
    assert not np.any(ctl.domain & ~ab.in_domain)
    assert not np.any(ab.enabled[~ab.in_domain])


def test_closed_loop_stays_safe(solved):
    """Soundness check: true trajectories from certified states never leave the certified set."""
    ab, ctl = solved
    rng = np.random.default_rng(1)
    x = rng.uniform(X.lo, X.hi, (20_000, 2))
    q = ab.cell_of(x)
    x = x[(q >= 0) & ctl.domain[np.maximum(q, 0)]]
    assert len(x) > 1000
    for _ in range(40):
        x = x @ A.T + rng.uniform(-WB, WB, x.shape)
        q = ab.cell_of(x)
        assert np.all(q >= 0)
        assert np.all(ctl.domain[q])


def test_controller_maps_states_through_the_frame(solved):
    ab, ctl = solved
    q = ab.cell_of(np.zeros((1, 2)))[0]
    assert ctl.domain[q]
    assert ctl.input_cells(np.zeros(2)).size == 1
    assert ctl.input_cells(np.array([5.0, 5.0])).size == 0  # outside X


def test_record_is_new_and_names_frame_and_order(solved):
    ab, _ = solved
    rec = ab.as_abstraction()
    g = rec.guarantees[0]
    assert g.status == "new_unproven"
    assert "R-0056" in g.results
    mono = [a for a in g.assumptions if a.name == "monotone"][0]
    assert mono.frame is ab.frame and mono.order is ab.order
    assert rec.relation.kind == "alternating_simulation"


def test_controller_guarantee_uses_the_frame_record(solved):
    ab, ctl = solved
    g = ctl.guarantee
    assert g.status == "new_unproven"
    assert any("R-0056" in d.results for d in g.depends_on)


def test_identity_frame_matches_symbolic_abstraction():
    """With the identity frame and X a grid box, nothing is cut: same as the plain method."""
    data = _data(5_000)
    ab = FrameSymbolicAbstraction.from_data(Frame.identity(2), X, 30, data, -WB, WB)
    grid = ddma.RectangularPartition.uniform(X.lo, X.hi, [30, 30])
    U = ddma.RectangularPartition.uniform([0.0], [1.0], [1])
    sm = ddma.PartitionedSimulatingMap.from_data(data[0], data[2], grid, w_lo=-WB, w_hi=WB)
    ref = ddma.SymbolicAbstraction(grid, U, sm, features=[0, 1])
    assert ab.in_domain.all()
    np.testing.assert_array_equal(ab.enabled, ref.enabled)
    np.testing.assert_array_equal(ab.first[ab.enabled], ref.first[ref.enabled])
    np.testing.assert_array_equal(ab.last[ab.enabled], ref.last[ref.enabled])


def test_inputs_grid():
    """A controlled example: x+ = A x + B u + w, monotone in u (B >= 0 in the frame)."""
    B = WIDE @ np.array([[0.05], [0.05]])  # M B = (0.05, 0.05) >= 0
    rng = np.random.default_rng(2)
    x = rng.uniform(X.lo, X.hi, (40_000, 2))
    # inputs drawn past the input range: the top input cell needs data above it
    u = rng.uniform(-1.2, 1.2, (40_000, 1))
    xn = x @ A.T + u @ B.T + rng.uniform(-WB, WB, x.shape)
    fr = Frame.linear(np.linalg.inv(WIDE))
    U = ddma.RectangularPartition.uniform([-1.0], [1.0], [2])
    ab = FrameSymbolicAbstraction.from_data(fr, X, 40, (x, u, xn), -WB, WB, inputs=U)
    assert ab.enabled.shape == (40 * 40, 2)
    ctl = ddma.safety(ab, ab.safe_cells(X))
    assert ctl.domain.sum() > 0
    assert ab.as_abstraction().relation.interface is not None


def test_rejects_singular_or_mismatched_frame():
    with pytest.raises(ValueError):
        FrameSymbolicAbstraction.from_data(
            Frame.linear(np.array([[1.0, 1.0], [1.0, 1.0]])), X, 10, _data(100), -WB, WB
        )
    with pytest.raises(ValueError):
        FrameSymbolicAbstraction.from_data(Frame.identity(3), X, 10, _data(100), -WB, WB)


def test_safe_cells_of_a_smaller_set(solved):
    ab, _ = solved
    S = Box(np.array([-1.0, -1.0]), np.array([0.5, 0.5]))
    mask = ab.safe_cells(S)
    assert mask.sum() > 0
    # every point of a marked cell (inside X) lies in S
    rng = np.random.default_rng(3)
    for q in np.flatnonzero(mask)[:50]:
        pts = ab.cells.cell(int(q)).sample(rng, 30)
        pts = pts[np.all((pts >= X.lo) & (pts <= X.hi), axis=1)]
        assert np.all((pts >= S.lo - 1e-9) & (pts <= S.hi + 1e-9))


def test_review_fixes(solved):
    ab, ctl = solved
    S = Box(np.array([-1.0, -1.0]), np.array([0.5, 0.5]))
    np.testing.assert_array_equal(ab.cells_inside(S.lo, S.hi), ab.safe_cells(S))
    np.testing.assert_array_equal(ab.safe_cells((S.lo, S.hi)), ab.safe_cells(S))
    rec = ab.as_abstraction()
    assert rec.concrete.disturbance is not None
    np.testing.assert_allclose(rec.concrete.disturbance.support.hi, [WB, WB])
    np.testing.assert_array_equal(ctl(np.zeros(2)), [0.0])  # no input: the point 0
    # every vertex of X has a cell (no rounding off the grid)
    V = np.array([[X.lo[0], X.lo[1]], [X.lo[0], X.hi[1]], [X.hi[0], X.lo[1]], [X.hi[0], X.hi[1]]])
    assert np.all(ab.cell_of(V) >= 0)


def test_one_dimensional_input_array():
    rng = np.random.default_rng(4)
    x = rng.uniform(X.lo, X.hi, (5_000, 2))
    u = rng.uniform(-1.2, 1.2, 5_000)  # shape (N,)
    xn = x @ A.T + rng.uniform(-WB, WB, x.shape)
    U = ddma.RectangularPartition.uniform([-1.0], [1.0], [2])
    fr = Frame.linear(np.linalg.inv(WIDE))
    ab = FrameSymbolicAbstraction.from_data(fr, X, 10, (x, u, xn), -WB, WB, inputs=U)
    assert ab.enabled.shape == (100, 2)


def test_decreasing_input_equals_mirrored_problem():
    """input_signs = -1 is the change of variables u -> -u (R-0019): same abstraction as the
    mirrored data and input grid, with the input cells numbered back."""
    B = WIDE @ np.array([[-0.05], [-0.05]])  # f decreasing in u in the frame order
    rng = np.random.default_rng(5)
    x = rng.uniform(X.lo, X.hi, (20_000, 2))
    u = rng.uniform(-1.2, 1.2, (20_000, 1))
    xn = x @ A.T + u @ B.T + rng.uniform(-WB, WB, x.shape)
    fr = Frame.linear(np.linalg.inv(WIDE))
    U = ddma.RectangularPartition([[-1.0, -0.2, 1.0]])  # not symmetric: the mirror matters
    ab = FrameSymbolicAbstraction.from_data(fr, X, 20, (x, u, xn), -WB, WB, inputs=U,
                                            input_signs=[-1])  # fmt: skip
    Um = ddma.RectangularPartition([[-1.0, 0.2, 1.0]])
    ref = FrameSymbolicAbstraction.from_data(fr, X, 20, (x, -u, xn), -WB, WB, inputs=Um)
    assert ab.U is U
    np.testing.assert_array_equal(ab.enabled, ref.enabled[:, ::-1])
    on = ab.enabled
    np.testing.assert_array_equal(ab.first[on], ref.first[:, ::-1][on])
    np.testing.assert_array_equal(ab.last[on], ref.last[:, ::-1][on])
    assert ab.enabled.any()
    g = ab.guarantee
    assert "R-0019" in g.results
    assert "[-1]" in [a for a in g.assumptions if a.name == "monotone"][0].statement
    assert ab.method_parameters()["input_signs"] == [-1]
    with pytest.raises(ValueError):
        FrameSymbolicAbstraction.from_data(fr, X, 5, (x, u, xn), -WB, WB, inputs=U,
                                           input_signs=[0])  # fmt: skip


def test_thermal_cone_is_checked():
    """The order declared for the two-zone thermal cell passes the cone test (R-0051 Lemma 2)
    for the states and the inputs; the entry is monotone for no orthant."""
    from ddma import benchmarks
    from ddma.catalogue._knowledge import flips, knowledge
    from ddma.core.geometry.cones import maps_cone

    b = benchmarks.get("thermal_two_zone")
    k = knowledge(b)
    A_, B_ = np.asarray(b.system.A), np.asarray(b.system.B)
    assert maps_cone(A_, A_, k.state_order, k.state_order)
    assert maps_cone(B_, B_, k.input_order, k.state_order)
    assert flips(k.signs, 2) is None
    assert "OrderCone(simplicial, facets=" in repr(k)


def test_knowledge_repr_unchanged_without_orders():
    """Entries that declare no order keep their stored-run keys (repr as before)."""
    from ddma.catalogue._knowledge import Knowledge

    r = repr(Knowledge(origin="x"))
    assert "state_order" not in r and r.startswith("Knowledge(signs=None,")
    assert r.endswith("network=None)")


def test_comparison_entry_on_thermal():
    from ddma import comparison as cmp

    res = cmp.compare(["thermal_two_zone"], methods=["ddma.frame.monotone"])
    run = [r for r in res.runs if r.method == "ddma.frame.monotone"][0]
    assert run.status == "ok"
    assert run.metrics["safe_set_fraction"] > 0.7
    assert run.metrics["invariance_violation_rate"] == 0
    assert "new_unproven" in str(run.guarantee) or "unproven" in str(run.guarantee)


def test_comparison_entry_needs_a_declared_cone():
    from ddma import benchmarks
    from ddma.catalogue import get_method

    m = get_method("ddma.frame.monotone")
    why = m.applies(benchmarks.get("lotka_volterra_2d_euler"))
    assert why and "order cone" in why


def test_review_fixes_knowledge_and_applies():
    """A general cone has a repr; orders of the wrong size make the entry not applicable."""
    from dataclasses import replace

    from ddma import benchmarks
    from ddma.catalogue import get_method
    from ddma.catalogue._knowledge import (
        Knowledge,
        knowledge,
        register_knowledge,
        unregister_knowledge,
    )
    from ddma.core.geometry.cones import OrderCone

    g = OrderCone.general(lambda v: np.all(v >= 0, axis=-1), 2, name="mine")
    assert "name='mine'" in repr(Knowledge(state_order=g))
    b = benchmarks.get("thermal_two_zone")
    k = knowledge(b)
    m = get_method("ddma.frame.monotone")
    from ddma.catalogue._knowledge import _KNOWN

    built_in = _KNOWN[b.id]
    try:
        register_knowledge(b.id, lambda _: replace(k, input_order=OrderCone.orthant([-1.0])))
        assert "dimension 1" in m.applies(b)
        register_knowledge(b.id, lambda _: replace(k, state_order=OrderCone.standard(3)))
        assert "dimension 3" in m.applies(b)
    finally:
        unregister_knowledge(b.id)
        register_knowledge(b.id, built_in)
    assert knowledge(b).state_order is not None  # back to the built-in record
