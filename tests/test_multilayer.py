"""Multi-layered abstraction-based controller synthesis (ddma.methods.multilayer)."""

import dataclasses

import numpy as np
import pytest

from ddma.core import Box, PartitionHierarchy
from ddma.methods.multilayer import (
    MultiLayerAbstraction,
    MultiLayerController,
    multilayer_reach_avoid,
    multilayer_safety,
)
from ddma.methods.symbolic import LipschitzGrowthBound

TAU = 0.25


def _integrator():
    """x+ = x + tau u (2-D single integrator), inputs {-1, 0, 1}^2, W = [-0.05, 0.05]^2."""

    def step(x, u, w):
        return x + TAU * (u + w)

    inputs = np.array([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)], float)
    gb = LipschitzGrowthBound(np.zeros((2, 2)), TAU, w_bar=[0.05, 0.05])
    return step, inputs, gb


def _reach_problem(L, avoid_check=False):
    step, inputs, gb = _integrator()
    h = PartitionHierarchy.dyadic([0, 0], [4, 4], 0.125, L)
    P = h.layers[0]
    lo, hi = P.cell_boxes(np.arange(P.n_cells))
    avoid = (lo[:, 0] < 2.25) & (hi[:, 0] > 1.75) & (lo[:, 1] < 3.0)
    target = (lo[:, 0] >= 3.25) & (hi[:, 1] <= 0.75)
    A = MultiLayerAbstraction(h, step, inputs, gb, avoid=avoid if avoid_check else None)
    return A, target, avoid


def test_layer_maps_match_the_hierarchy():
    step, inputs, gb = _integrator()
    h = PartitionHierarchy.dyadic([0, 0], [4, 2], 0.25, 3)
    A = MultiLayerAbstraction(h, step, inputs, gb)
    rng = np.random.default_rng(0)
    mask0 = rng.random(h.layers[0].n_cells) < 0.7
    for k in range(3):
        assert np.array_equal(np.flatnonzero(A.up(k, mask0)), h.under(k, 0, mask0))
        assert np.array_equal(np.flatnonzero(A.up(k, mask0, under=False)), h.over(k, 0, mask0))
        mk = rng.random(h.layers[k].n_cells) < 0.5
        assert np.array_equal(np.flatnonzero(A.down(k, mk)), h.under(0, k, mk))


def test_composed_growth_bound_equals_the_direct_one():
    """Thm. VIII.5 composed twice = Thm. VIII.5 at 2 tau (linear bound) [elementary]."""
    Lm = np.array([[-0.3, 0.2], [0.5, -0.1]])
    w = np.array([0.01, 0.02])
    b1 = LipschitzGrowthBound(Lm, 0.1, w_bar=w)
    b2 = LipschitzGrowthBound(Lm, 0.2, w_bar=w)
    r = np.array([0.3, 0.1])
    assert np.allclose(b1(b1(r)), b2(r), rtol=1e-8)


def test_safety_eager_lazy_agree_and_contain_single_layer():
    step, inputs, gb = _integrator()

    def run(L, lazy):
        h = PartitionHierarchy.dyadic([0, 0], [2, 2], 0.0625, L)
        A = MultiLayerAbstraction(h, step, inputs, gb)
        P = h.layers[0]
        c = P.cell_boxes(np.arange(P.n_cells))[0]
        safe = ~((c[:, 0] >= 0.75) & (c[:, 0] < 1.25) & (c[:, 1] < 1.0))  # a notch
        return multilayer_safety(A, safe, lazy=lazy), safe

    single, safe = run(1, False)
    assert single.domain.any() and single.verify()
    for lazy in (False, True):
        ml, _ = run(3, lazy)
        assert ml.verify()
        assert np.all(ml.domain <= safe)
        assert np.all(single.domain <= ml.domain)  # complete w.r.t. layer 0 (Thm. 3.1/3.3)
    e, _ = run(3, False)
    z, _ = run(3, True)
    assert np.array_equal(e.domain, z.domain)
    assert sum(z.stats["pairs_computed"]) < sum(e.stats["pairs_computed"])
    assert z.layer_shares()[2] > 0.5  # the coarse layer takes most of the set


@pytest.mark.parametrize("avoid_check", [False, True])
def test_reach_eager_lazy_agree_and_contain_single_layer(avoid_check):
    A1, target, avoid = _reach_problem(1, avoid_check)
    single = multilayer_reach_avoid(A1, target, ~avoid, lazy=False)
    assert single.verify() and single.domain.sum() > target.sum()
    doms = []
    for lazy in (False, True):
        A, _, _ = _reach_problem(3, avoid_check)
        ml = multilayer_reach_avoid(A, target, ~avoid, m=2, lazy=lazy)
        assert ml.verify()
        coarse = MultiLayerController(
            A, ml.domains, ml.inputs, ml.ranks, "reach_avoid", target=ml.target, select="coarsest"
        )
        assert np.array_equal(coarse.domain, ml.domain)
        assert np.all(single.domain <= ml.domain)
        assert not np.any(ml.domain & avoid)
        doms.append(ml.domain)
        if lazy:
            assert A.pairs_computed[0] < A.layers[0].n_cells * A.n_inputs
    assert np.array_equal(*doms)


def test_reach_closed_loop_with_hold():
    """Sample-and-hold runs of the base system reach the target without entering the avoid
    set at any base step (intermediate boxes checked)."""
    A, target, avoid = _reach_problem(3, avoid_check=True)
    ml = multilayer_reach_avoid(A, target, ~avoid, m=2, lazy=True)
    P = A.layers[0]
    rng = np.random.default_rng(1)
    q = rng.choice(np.flatnonzero(ml.domain & ~target), 40)
    lo, hi = P.cell_boxes(q)
    x = lo + rng.random(lo.shape) * (hi - lo)
    for xi in x:
        for _ in range(400):
            c = np.ravel_multi_index(tuple(P.locate(xi[None]).T), P.shape)[0]
            if target[c]:
                break
            assert not avoid[c]
            u, n = ml.hold(xi)
            assert u is not None
            for _ in range(n):
                xi = A.step(xi[None], u[None], rng.uniform(-0.05, 0.05, (1, 2)))[0]
                c = np.ravel_multi_index(tuple(P.locate(xi[None]).T), P.shape)[0]
                assert P.contains(xi[None])[0] and not avoid[c]
        else:
            raise AssertionError("target not reached")


def test_guarantee_and_errors():
    A, target, avoid = _reach_problem(2)
    ml = multilayer_reach_avoid(A, target, ~avoid)
    g = ml.guarantee
    assert g.claim.specification == "reach_avoid"
    with pytest.raises(ValueError):
        MultiLayerController(A, ml.domains, ml.inputs, ml.ranks, "reach_avoid", select="x")
    with pytest.raises(ValueError):
        multilayer_reach_avoid(A, target, ~avoid, m=0)
    step, inputs, gb = _integrator()
    h = PartitionHierarchy([PartitionHierarchy.dyadic([0, 0], [1, 1], 0.25, 1).layers[0]])
    with pytest.raises(ValueError):
        MultiLayerAbstraction(h, step, inputs, gb)


def test_harness_three_layers_on_the_course():
    from ddma import comparison as cmp
    from ddma.comparison._core import default_budget

    b = default_budget("vehicle_reach_course", "quick")
    b = dataclasses.replace(b, options={**b.options, "cells_per_axis": [16, 16, 12]})
    r = cmp.run_method("ddma.multilayer.lazy_reach", "vehicle_reach_course", b, raise_errors=True)
    assert r.status == "ok"
    assert r.metrics["reach_violation_rate"] == 0.0
    assert "3 layers" in r.message
    # the matching assumption is uncertified, so the run is conditional (Anas, FP-6)
    assert r.guarantee.conditional and "matching_inputs" in r.guarantee.assumptions


def test_domain_box_restricts_pairs():
    step, inputs, gb = _integrator()
    h = PartitionHierarchy.dyadic([0, 0], [2, 2], 0.25, 2)
    A = MultiLayerAbstraction(h, step, inputs, gb, domain=Box([0.5, 0.5], [1.5, 1.5]))
    A.compute_all()
    assert not A.enabled[0][0].any()  # corner cell: every box leaves the domain


def test_coarsest_choice_can_cycle():
    """1-D, two-layer instance of Alg. 2 (from the independent review, literature erratum
    89): the coarsest-layer choice gives a cycle, the rank choice does not."""
    h = PartitionHierarchy.dyadic([0.0], [8.0], 1.0, 2)
    A = MultiLayerAbstraction(h, lambda x, u, w: x, np.array([[0.0]]), lambda r, u: np.asarray(r))
    for k in range(2):
        A.computed[k][:] = True
        A.enabled[k][:] = False

    def edge(k, cell, f, g):
        A.enabled[k][cell, 0] = True
        A.first[k][cell, 0], A.last[k][cell, 0] = f, g

    for c, s in ((1, 0), (4, 0), (2, 4), (3, 1)):  # layer 0: a2->a1, a5->a1, a3->a5, a4->a2
        edge(0, c, s, s)
    for c, f, g in ((0, 0, 0), (1, 0, 2), (2, 0, 1)):  # layer 1: A1->A1, A2->A1..A3, A3->A1..A2
        edge(1, c, f, g)
    target = np.zeros(8, bool)
    target[0] = True
    ml = multilayer_reach_avoid(A, target, np.ones(8, bool), m=1, lazy=False)
    co = MultiLayerController(
        A, ml.domains, ml.inputs, ml.ranks, "reach_avoid", target=ml.target, select="coarsest"
    )
    assert ml.verify() and not co.verify()
    assert co.guarantee.status == "new_unproven"
    assert np.array_equal(ml.domain, co.domain)


def test_domain_outside_the_box_is_refused():
    step, inputs, gb = _integrator()
    h = PartitionHierarchy.dyadic([0, 0], [2, 2], 0.25, 2)
    with pytest.raises(ValueError):
        MultiLayerAbstraction(h, step, inputs, gb, domain=Box([-1, 0], [2, 2]))


def test_record_is_one_feedback_refinement_per_layer():
    """The record: a family of feedback refinements, layer k from the system with its input
    held for 2^k steps; sampled successors of the held system lie in the layer's successor
    cells, and cells not computed (lazy) have no enabled input."""
    from ddma.core import DiscreteTimeSystem, Uncertainty, summarize_record
    from ddma.methods.multilayer import held_input_system

    A, target, avoid = _reach_problem(3)
    multilayer_reach_avoid(A, target, ~avoid, m=2, lazy=True)
    step, inputs, _ = _integrator()
    base = DiscreteTimeSystem(
        step, Box([0, 0], [4, 4]), Box([-1, -1], [1, 1]),
        disturbance=Uncertainty(Box([-0.05, -0.05], [0.05, 0.05])),
    )  # fmt: skip
    rec = A.as_abstraction(base)
    s = summarize_record(rec)
    assert s.full and s.relations == ("feedback_refinement",) * 3
    assert [r.guarantees[0].status for r in rec] == ["published"] * 3
    # what the record assumes about its inputs and does not check is named (review m7)
    from ddma.methods.multilayer import MATCHING_INPUTS

    for r in rec:
        a, match = r.guarantees[0].assumptions
        assert a is A.assumption
        assert match.statement == MATCHING_INPUTS and not match.certified
        assert r.guarantees[0].conditional()
    rng = np.random.default_rng(0)
    for k, r in enumerate(rec):
        d = 2**k
        assert r.concrete.n_w == 2 * d
        T = r.abstract.finite_transitions()
        P = A.layers[k]
        assert not T.enabled_mask[~A.computed[k]].any()
        q_en, p_en = np.nonzero(T.enabled_mask)
        for i in rng.choice(q_en.size, size=min(200, q_en.size), replace=False):
            q, p = int(q_en[i]), int(p_en[i])
            lo, hi = P.cell_boxes([q])
            x = lo[0] + rng.random(2) * (hi[0] - lo[0])
            w = rng.uniform(-0.05, 0.05, size=2 * d)
            y = r.concrete.step(x, inputs[p], w)
            assert int(P.index_of(y[None, :])[0]) in set(T.successors(q, p).tolist())
    with pytest.raises(ValueError, match="enabling box"):
        A.as_abstraction(dataclasses.replace(base, state_space=Box([0, 0], [3, 3])))
    assert held_input_system(base, 1) is base


def test_controller_scope_without_avoid_mask_states_no_base_period():
    """Without the avoid mask the specification is checked only where a chosen layer's held
    input ends, so the controller's scope names no single period; with the mask every base
    instant is checked (final pass FP-1, math check)."""
    from ddma.core import DiscreteTime, SampledFrom

    A, target, avoid = _reach_problem(3)
    ctrl = multilayer_reach_avoid(A, target, ~avoid, m=2, lazy=True)
    ctrl.time = DiscreteTime(0.25, SampledFrom("exact"))
    s = ctrl.guarantee.time_scope
    assert s.kind == "sampling_instants" and s.period is None and "held input" in s.note
    ctrl.time = DiscreteTime(0.25)
    assert ctrl.guarantee.time_scope is None
