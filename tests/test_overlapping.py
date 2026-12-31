"""Overlapping subsystems (Meyer, Girard and Witrant 2018): definitions by enumeration, the
theorems of the source on random systems, the reproduction, and the comparison entry."""

import dataclasses
import importlib
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

import ddma
from ddma import RectangularPartition
from ddma.benchmarks import circular_rooms
from ddma.core import Box
from ddma.core.finite_model.finite import IndexBoxTransitions
from ddma.methods import overlapping as ov
from ddma.methods.overlapping import (
    Decomposition,
    MixedMonotoneImage,
    Subsystem,
    decompose_by_influence,
    overlapping_abstraction,
)

ROOT = Path(__file__).resolve().parents[1]

#: cases with a controller on a part of the state set (16: on all of it, 10: nowhere)
PARTIAL = (3, 7, 10, 16, 21, 23, 30)


def random_case(seed, overlap=True, cells=8):
    """A random linear system with three states and two inputs, off-grid numbers, and a random
    decomposition: mostly two subsystems whose input acts mainly on the states they control."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(3)
    parts = [order[:2], order[2:]] if rng.random() < 0.8 else [order]
    A = np.diag(rng.uniform(0.3, 1.7, 3)) + rng.uniform(-0.1, 0.1, (3, 3))
    B = rng.uniform(-0.05, 0.05, (3, 2))
    for k, ctl in enumerate(parts):
        B[ctl, k] += rng.uniform(0.4, 0.8, len(ctl))
    c = rng.uniform(-0.05, 0.05, 3)
    M = np.hstack([A, B])
    w = rng.uniform(0, 0.02, 3)
    image = MixedMonotoneImage(lambda x, u: x @ A.T + u @ B.T + c, M, M, -w, w)
    X = RectangularPartition.uniform([-1, -1, -1], [1, 1, 1], [cells, cells - 1, cells])
    U = Box([-0.6, -0.6], [0.6, 0.6])
    inputs = [np.linspace(-0.6, 0.6, 3)] * 2
    subs = []
    for k, ctl in enumerate(parts):
        extra = [i for i in range(3) if i not in ctl and overlap and rng.random() < 0.6]
        subs.append((ctl, [*ctl, *extra], [k] if len(parts) == 2 else [0, 1]))
    return image, X, U, inputs, Decomposition(3, 2, tuple(subs))


def by_definition(image, X, U, inputs, s):
    """``(leaves, successors)`` of a subsystem from (3) to (5), one cell at a time."""
    ix, jx = list(s.modelled), list(s.inputs)
    edges = X.edges
    X_lo, X_hi = np.array([e[0] for e in edges]), np.array([e[-1] for e in edges])
    cells = list(itertools.product(*(range(len(edges[i]) - 1) for i in ix)))
    points = list(itertools.product(*(inputs[j] for j in jx)))
    leaves, succ = {}, {}
    for a, q in enumerate(cells):
        lo, hi = X_lo.copy(), X_hi.copy()
        for k, i in enumerate(ix):
            lo[i], hi[i] = edges[i][q[k]], edges[i][q[k] + 1]
        for b, p in enumerate(points):
            u_lo, u_hi = U.lo.copy(), U.hi.copy()
            u_lo[jx], u_hi[jx] = p, p
            (y0,), (y1,) = image.box_image(lo[None], hi[None], u_lo[None], u_hi[None])
            met = [
                all(
                    y0[i] <= edges[i][r[k] + 1] and y1[i] >= edges[i][r[k]]
                    for k, i in enumerate(ix)
                )
                for r in cells
            ]
            succ[a, b] = set(np.flatnonzero(met).tolist())
            leaves[a, b] = not any(met) or any(
                y0[i] < X_lo[i] - 1e-9 or y1[i] > X_hi[i] + 1e-9 for i in s.controlled
            )
    return leaves, succ


@pytest.mark.parametrize("seed", range(6))
def test_subsystems_match_the_definitions(seed):
    image, X, U, inputs, d = random_case(seed, cells=4)
    A = overlapping_abstraction(image, X, U, inputs, d)
    for part in A.parts:
        leaves, succ = by_definition(image, X, U, inputs, part.index)
        for (a, b), out in leaves.items():
            assert part.leaves[a, b] == out
            if not part.misses[a, b]:
                box = [range(f, g + 1) for f, g in zip(part.first[a, b], part.last[a, b])]
                got = {int(np.ravel_multi_index(r, part.shape)) for r in itertools.product(*box)}
                assert got == succ[a, b]


@pytest.mark.parametrize("seed", range(6))
def test_composition_matches_its_definition(seed):
    # (6), (7): the successors are the cells whose projections are successors of every subsystem;
    # Lemma 4: a pair leaves when a controlled state of some subsystem may leave; Prop. 2
    image, X, U, inputs, d = random_case(seed, cells=4)
    A = overlapping_abstraction(image, X, U, inputs, d)
    C = A.compose()
    grid = np.array(list(itertools.product(*(range(k) for k in X.shape))))
    points = list(itertools.product(*(range(v.size) for v in A.inputs)))
    for a, q in enumerate(grid):
        for b, p in enumerate(points):
            met, leaves, controlled = np.ones(len(grid), bool), False, False
            for part in A.parts:
                ix, jx = list(part.index.modelled), list(part.index.inputs)
                qs = np.ravel_multi_index(tuple(q[ix]), part.shape)
                ps = np.ravel_multi_index([p[j] for j in jx], [3] * len(jx)) if jx else 0
                leaves |= bool(part.leaves[qs, ps])
                controlled |= bool(part.controlled_leaves[qs, ps])
                f, g = part.first[qs, ps], part.last[qs, ps]
                met &= np.all((grid[:, ix] >= f) & (grid[:, ix] <= g), axis=1)
            assert C.enabled[a, b] == (not leaves)
            assert leaves == controlled  # Lemma 4
            if not leaves:
                inside = np.all((grid >= C.first[a, b]) & (grid <= C.last[a, b]), axis=1)
                assert np.array_equal(met, inside) and met.any()


@pytest.mark.parametrize("overlap", [True, False])
def test_theorems_3_5_and_proposition_6(overlap):
    won = 0
    for seed in PARTIAL:
        image, X, U, inputs, d = random_case(seed, overlap)
        A = overlapping_abstraction(image, X, U, inputs, d)
        C, joined = A.compose(), A.safety()
        largest = ddma.safety(C, np.ones(C.n_states, bool))
        allowed = joined_choices(A, joined)
        domain = joined.domain().ravel()
        assert np.array_equal(domain, allowed.any(axis=1))
        assert joined.n_winning() == domain.sum()
        # Thm. 5: enabled, and every successor stays in the domain
        assert not np.any(allowed & ~C.enabled)
        T = IndexBoxTransitions(X.shape, C.enabled, C.first, C.last)
        assert not np.any(allowed & ~T.all_in(domain))
        assert np.all(largest.domain[domain])
        if not d.overlaps:  # Prop. 6
            assert np.array_equal(domain, largest.domain)
            assert np.array_equal(allowed[domain], largest.allowed[domain])
        won += int(domain.sum())
        # Thm. 3: real steps go to successors, for any disturbance in the box
        rng = np.random.default_rng(seed)
        x = rng.uniform(-1, 1, (300, 3))
        q = np.ravel_multi_index(tuple(X.locate(x).T), X.shape)
        p = rng.integers(0, 9, 300)
        u = np.stack(np.unravel_index(p, (3, 3)), axis=1) * 0.6 - 0.6
        y = image.f(x, u) + rng.uniform(image.w_lo, image.w_hi, (300, 3))
        on = C.enabled[q, p]
        assert np.all(X.contains(y[on]))
        r = X.locate(y[on])
        assert np.all(r >= C.first[q, p][on]) and np.all(r <= C.last[q, p][on])
    assert won > 0


def joined_choices(A, joined):
    """(cells, input points): the choices of (10), by enumeration."""
    shape, n_v = A.cells.shape, [v.size for v in A.inputs]
    q = np.stack(np.unravel_index(np.arange(np.prod(shape)), shape), axis=1)
    v = np.stack(np.unravel_index(np.arange(np.prod(n_v)), n_v), axis=1)
    out = np.ones((len(q), len(v)), bool)
    for part, r in zip(A.parts, joined.results):
        ix, jx = list(part.index.modelled), list(part.index.inputs)
        a = np.ravel_multi_index(tuple(q[:, ix].T), part.shape)
        b = (
            np.ravel_multi_index(tuple(v[:, jx].T), [n_v[j] for j in jx])
            if jx
            else np.zeros(len(v), int)
        )
        out &= r.allowed[np.ix_(a, b)] & r.winning[a][:, None]
    return out


def test_theorem_7_and_corollary_8():
    checked = 0
    for seed in PARTIAL:
        image, X, U, inputs, d = random_case(seed)
        whole = Decomposition.centralized(3, 2)
        A = {k: overlapping_abstraction(image, X, U, inputs, e)
             for k, e in (("whole", whole), ("d", d), ("apart", d.without_overlap()))}  # fmt: skip
        assert d.coarsening(whole) == (0,) * len(d.subsystems)
        assert d.without_overlap().coarsening(d) == tuple(range(len(d.subsystems)))
        for fine, coarse in (("whole", "d"), ("d", "apart")):  # Thm. 7
            F, C = A[fine].compose(), A[coarse].compose()
            e = C.enabled
            assert np.all(F.enabled[e])
            assert np.all(F.first[e] >= C.first[e]) and np.all(F.last[e] <= C.last[e])
        # Cor. 8: the finer decomposition has no overlap here
        small, large = A["d"].safety().domain(), A["whole"].safety().domain()
        assert np.all(large[small])
        checked += int(small.sum())
    assert checked > 0


def test_decompositions_are_checked():
    d = Decomposition(3, 2, (((0,), (0, 1), (0,)), Subsystem((2, 1), (1, 2), (1,))))
    assert d.overlaps and d.subsystems[1].controlled == (1, 2)
    assert not d.without_overlap().overlaps
    assert Decomposition.centralized(3, 2).coarsening(d) is None
    assert d.coarsening(Decomposition.centralized(2, 2)) is None
    for bad in (
        (((0,), (0,), (0,)),),  # states 1, 2 belong to nobody
        (((0, 1, 2), (0, 1, 2), (0,)),),  # input 1 belongs to nobody
        (((0, 1), (0, 1), (0,)), ((1, 2), (1, 2), (1,))),  # state 1 twice
        (((0, 1), (0,), (0,)), ((2,), (2,), (1,))),  # controlled, not modelled
        (((0, 1, 2), (0, 1, 2, 3), (0, 1)),),  # no state 3
    ):
        with pytest.raises(ValueError):
            Decomposition(3, 2, bad)


def test_decomposition_by_influence():
    X = Box(np.full(5, 19.0), np.full(5, 21.0))
    J = circular_rooms.jacobian_bounds(X)
    U = Box(np.zeros(5), np.full(5, 0.6))
    d = decompose_by_influence(*J, X, U)
    assert d.subsystems[0] == Subsystem((0,), (0, 1, 4), (0,))
    assert all(len(s.modelled) == 3 and s.controlled == s.inputs for s in d.subsystems)
    assert all(len(s.modelled) == 2 for s in decompose_by_influence(*J, X, U, 2).subsystems)
    # state 1 has no input and hangs on state 0; input 1 acts on nothing; state 2 on its own
    M = np.array([[0.5, 0, 0, 1, 0], [0.7, 0.5, 0.1, 0, 0], [0, 0, 0.5, 0, 0]])
    d = decompose_by_influence(M, M, Box(-np.ones(3), np.ones(3)), Box(-np.ones(2), np.ones(2)))
    assert sorted(i for s in d.subsystems for i in s.inputs) == [0, 1]
    assert {0, 1} <= set(d.subsystems[0].controlled)


def test_box_image_is_the_range_of_a_monotone_map_and_contains_any():
    X = Box([17, 19, 20, 20], [22, 22, 23, 22])
    system = circular_rooms.rooms(4, safe=X)
    f = lambda x, u: system.step(x, u, np.zeros((1, 0)))  # noqa: E731
    image = MixedMonotoneImage(f, *circular_rooms.jacobian_bounds(X))
    lo, hi, u0, u1 = X.lo[None], X.hi[None], np.zeros((1, 4)), np.full((1, 4), 0.6)
    y0, y1 = image.box_image(lo, hi, u0, u1)
    assert np.allclose(y0, f(lo, u0), atol=1e-9) and np.allclose(y1, f(hi, u1), atol=1e-9)

    def g(x, u):  # derivatives of both signs
        return np.stack([np.sin(3 * x[:, 0]) + u[:, 0] * x[:, 1], x[:, 0] - x[:, 1] ** 2], axis=1)

    image = MixedMonotoneImage(
        g, [[-3, -1, -1], [1, -2, 0]], [[3, 1, 1], [1, 2, 0]], [-0.1, 0], [0.1, 0]
    )
    rng = np.random.default_rng(1)
    a, b = np.sort(rng.uniform(-1, 1, (2, 50, 3)), axis=0)
    y0, y1 = image.box_image(a[:, :2], b[:, :2], a[:, 2:], b[:, 2:])
    for _ in range(200):
        z = rng.uniform(a, b)
        y = g(z[:, :2], z[:, 2:]) + rng.uniform([-0.1, 0], [0.1, 0], (50, 2))
        assert np.all((y >= y0) & (y <= y1))
    # Assumption 3: a smaller argument gives a smaller box
    m, r = (a + b) / 2, (b - a) / 4
    s0, s1 = image.box_image((m - r)[:, :2], (m + r)[:, :2], (m - r)[:, 2:], (m + r)[:, 2:])
    assert np.all(s0 >= y0 - 1e-9) and np.all(s1 <= y1 + 1e-9)
    one = image.box_image(a[:, :2], b[:, :2], a[:, 2:], b[:, 2:], outputs=[1])
    assert np.array_equal(one[0][:, 0], y0[:, 1])
    with pytest.raises(ValueError, match="w_lo"):
        MixedMonotoneImage(g, np.zeros((2, 3)), np.zeros((2, 3)), 1.0, 0.0)
    wrong = MixedMonotoneImage(lambda x, u: -x, np.eye(1, 2), np.eye(1, 2))
    with pytest.raises(ValueError, match="derivative bounds"):
        wrong.box_image(np.zeros((1, 1)), np.ones((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)))


def test_other_box_images_can_be_used():
    from ddma.methods.jacobian_image import JacobianBoundImage

    image, X, U, inputs, d = random_case(3)
    other = JacobianBoundImage(
        image.f, image.J_lo[:, :3], image.J_hi[:, :3], image.J_lo[:, 3:], image.J_hi[:, 3:],
        image.w_lo, image.w_hi, final="vertices", points_per_axis=2,
    )  # fmt: skip
    a = overlapping_abstraction(image, X, U, inputs, d)
    b = overlapping_abstraction(other, X, U, inputs, d)
    # exact vertices of a linear map: the same boxes up to rounding
    assert a.safety().n_winning() == b.safety().n_winning()
    assert b.compose().as_abstraction() is not None


def test_a_subsystem_without_inputs():
    # x2 only follows x1, with a factor that keeps it inside whatever x1 does
    M = np.array([[1.2, 0.0, 1.0], [0.3, 0.5, 0.0]])
    image = MixedMonotoneImage(lambda x, u: np.hstack([x, u]) @ M.T, M, M)
    X = RectangularPartition.uniform([-1, -1], [1, 1], [8, 8])
    d = Decomposition(2, 1, (((0,), (0,), (0,)), ((1,), (1,), ())))
    A = overlapping_abstraction(image, X, Box([-0.5], [0.5]), [np.linspace(-0.5, 0.5, 5)], d)
    c = A.safety()
    assert A.parts[1].points.shape == (1, 0) and c.n_winning() == 64
    x = np.random.default_rng(0).uniform(-1, 1, (50, 2))
    for _ in range(100):
        u, has = c.safe_inputs(x)
        assert has.all()
        x = image.f(x, u)
    assert np.array_equal(joined_choices(A, c).any(axis=1), c.domain().ravel())


def test_counting_cells():
    rng = np.random.default_rng(0)
    shape = (3, 4, 2, 5, 3)
    for _ in range(20):
        factors, full = [], np.ones(shape, bool)
        for _ in range(rng.integers(1, 5)):
            axes = tuple(sorted(rng.choice(5, rng.integers(1, 4), replace=False).tolist()))
            t = rng.random([shape[a] for a in axes]) < 0.7
            factors.append((axes, t))
            full &= t.reshape([shape[i] if i in axes else 1 for i in range(5)])
        assert ov._count(shape, factors) == full.sum()
    # more than 64 bits: a ring of 30 axes with 10 cells, neighbours never both 0
    pair = np.ones((10, 10), bool)
    pair[0, 0] = False
    n = 30
    factors = [(tuple(sorted((i, (i + 1) % n))), pair) for i in range(n)]
    M = [[int(v) for v in row] for row in pair]
    P = [[int(i == j) for j in range(10)] for i in range(10)]
    for _ in range(n):
        P = [[sum(P[i][k] * M[k][j] for k in range(10)) for j in range(10)] for i in range(10)]
    assert ov._count((10,) * n, factors) == sum(P[i][i] for i in range(10))


def test_controller_and_refusals():
    image, X, U, inputs, d = random_case(21)
    A = overlapping_abstraction(image, X, U, inputs, d)
    c = A.safety()
    x = np.vstack([np.random.default_rng(0).uniform(-1, 1, (200, 3)), [[2.0, 0, 0]]])
    has = c.contains(x)
    assert not has[-1] and c.safe_input(x[-1]) is None and c.allowed_values(x[-1]) is None
    q = X.locate(x[:-1])
    assert np.array_equal(has[:-1], c.domain()[tuple(q.T)])
    assert has.any()
    k = int(np.flatnonzero(has)[0])
    assert all(len(v) for v in c.allowed_values(x[k]))
    assert np.array_equal(c(x[k]), c.safe_inputs(x)[0][k])
    assert c.winning_fraction() == c.n_winning() / np.prod(X.shape)
    assert A.n_pairs == sum(p.leaves.size for p in A.parts)
    assert c.guarantee.status == "published" and c.guarantee.depends_on
    for kwargs, match in (
        ({"max_pairs": 10}, "pairs"),
        ({"inputs": [[0.0], []]}, "non-empty"),
        ({"inputs": [[0.0], [5.0]]}, "must lie in U"),
        ({"U": Box([-1], [1])}, "dimensions"),
    ):
        args = {"image": image, "cells": X, "U": U, "inputs": inputs, "decomposition": d, **kwargs}
        with pytest.raises(ValueError, match=match):
            overlapping_abstraction(**args)
    with pytest.raises(ValueError, match="pairs"):
        A.compose(max_pairs=10)
    # refused before the 5^40 input points are listed
    many = Decomposition(1, 40, (((0,), (0,), range(40)),))
    cells, box = RectangularPartition.uniform([0], [1], [2]), Box(-np.ones(40), np.ones(40))
    with pytest.raises(ValueError, match="pairs"):
        overlapping_abstraction(None, cells, box, [np.linspace(-1, 1, 5)] * 40, many)
    with pytest.raises(ValueError, match="n_winning"):
        c.domain(max_cells=10)


def test_reproduction():
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        m = importlib.import_module("tac2018_meyer")
    finally:
        sys.path.remove(str(ROOT / "reproductions"))
    out = m.main()
    for (cells, values), printed in m.PRINTED.items():
        for which, p in zip(("S1", "S2", "S3"), printed):
            if (cells, which) != (20, "S1"):
                assert out["table_1"][cells, values, which] == p
    assert all(out["theorem_7"][k] for k in (("S1", "S2"), ("S2", "S3"), ("S1", "S3"), "Cor. 8"))
    assert out["case_2"]["S2"] == 10**20 and out["case_2"]["S3"] == 0
    assert out["case_2"]["worst"] <= 1.0
    assert (out["exact"][5][0], out["exact"][10][0]) == (525, 8900)


def test_comparison_entry():
    from ddma import comparison as cmp

    rooms = circular_rooms.benchmark_meyer()
    names = ["ddma.overlapping.safety", "ddma.mixed_monotone.sign_stable"]
    runs = {r.method: r for r in cmp.compare([rooms], names).runs}
    mine, whole = (runs[n] for n in names)
    assert mine.status == whole.status == "ok"
    assert mine.record.full and mine.record.relations
    assert mine.metrics["n_abstract_states"] == 4000 and whole.metrics["n_abstract_states"] == 10000
    a, b = mine.metrics["safe_set_fraction"], whole.metrics["safe_set_fraction"]
    assert 0.85 < a <= b < 0.91 and mine.metrics["invariance_violation_rate"] == 0
    # a state set larger than the safe set: the record is about the system on the safe set
    S = rooms.sets["X"]
    larger = circular_rooms.rooms(4, safe=Box(S.lo - 1, S.hi + 1))
    wide = dataclasses.replace(
        rooms, system=larger, sets={"X": larger.state_space, "U": larger.input_space}
    )
    (run,) = cmp.compare([wide], names[:1]).runs
    assert run.record.full
    # ten states and ten inputs: no method on the whole grid can run
    chain = cmp.compare(["nonlinear_chain_10d"], names).runs
    assert [r.status for r in chain] == ["ok", "not_applicable"]
    assert chain[0].record.kind == "composed_system_not_built"
    assert chain[0].metrics["safe_set_fraction"] == 1.0
