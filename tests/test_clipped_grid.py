"""Centred grids cut to the state set (final pass FP-5, finding F-63): ddma.ClippedGrid, the
grid builders on it, and the harness option ``grid``."""

import numpy as np
import pytest

from ddma import ClippedGrid, RectangularPartition
from ddma.core import Box
from ddma.core.bound.oracles import build_oracle_abstraction
from ddma.methods.symbolic import (
    build_abstraction,
    build_box_abstraction,
    grid_partition,
)

X = Box([0.0, -1.0], [3.0, 1.0])
A = np.array([[0.9, 0.2], [-0.1, 0.8]])
INPUTS = np.array([[-0.2, 0.0], [0.0, 0.0], [0.2, 0.1]])


def _step(x, u, w=None):
    return x @ A.T + u


def _linear_image(lo, hi, u):
    """Exact box image of a cell under x -> A x + u (interval arithmetic is exact here)."""
    c, r = (lo + hi) / 2, (hi - lo) / 2
    m = c @ A.T + u
    rad = r @ np.abs(A).T
    return m - rad, m + rad


# ------------------------------------------------------------------ the partition


def test_clipped_grid_cuts_only_the_face_cells():
    P = grid_partition(X, [4, 3], centred=True, clip=True)
    U = grid_partition(X, [4, 3], centred=True)
    assert isinstance(P, ClippedGrid) and P.shape == U.shape == (4, 3)
    assert np.allclose(P.lo, X.lo) and np.allclose(P.hi, X.hi)
    for e, f in zip(P.edges, U.edges):
        assert np.array_equal(e[1:-1], f[1:-1])  # inner edges are the lattice's
    assert np.allclose(P.edges[0], [0, 0.5, 1.5, 2.5, 3])
    assert np.allclose(P.edges[1], [-1, -0.5, 0.5, 1])
    origin, spacing = P.lattice()
    assert np.allclose(origin, U.lo) and np.allclose(spacing, [1.0, 1.0])
    # cell centres on the faces lie inside X, half a lattice cell wide
    lo, hi = P.cell_boxes([0])
    assert np.allclose(lo, [0, -1]) and np.allclose(hi, [0.5, -0.5])


def test_clipped_grid_same_cells_as_the_lattice_inside_X():
    P = grid_partition(X, [7, 5], centred=True, clip=True)
    U = grid_partition(X, [7, 5], centred=True)
    pts = np.random.default_rng(0).uniform(X.lo, X.hi, (2_000, 2))
    assert np.array_equal(P.index_of(pts), U.index_of(pts))


def test_clipped_grid_checks():
    lat = RectangularPartition.uniform([-0.5], [3.5], [4]).edges
    with pytest.raises(ValueError, match="first and last"):
        ClippedGrid(lat, [0.6], [3.0])  # cuts the second cell
    with pytest.raises(ValueError, match="entries"):
        ClippedGrid(lat, [0.0, 0.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="2 on a centred axis"):
        ClippedGrid.centred(X, [1, 3])
    with pytest.raises(ValueError, match="not uniform"):
        RectangularPartition([[0.0, 1.0, 3.0]]).lattice()
    # fine linspace grids still have a lattice (looser test than _uniform)
    o, w = RectangularPartition.uniform([100.0], [101.0], [1000]).lattice()
    assert o[0] == 100.0 and w[0] == pytest.approx(1e-3)
    # projection keeps the lattice
    P = ClippedGrid.centred(X, [4, 3])
    assert np.allclose(P.project([1]).lattice()[0], [-1.5])
    # aligned grids: clip changes nothing
    assert type(grid_partition(X, [4, 3], clip=True)) is RectangularPartition


def test_mixed_axes_clip_only_the_centred_axis():
    P = ClippedGrid.centred(X, [4, 3], centred=[True, False])
    assert np.allclose(P.edges[1], np.linspace(-1, 1, 4))
    assert np.allclose(P.edges[0], [0, 0.5, 1.5, 2.5, 3])


# ------------------------------------------------------------------ growth-bound builder


def _check_sound(abst, step, n=4_000, seed=1):
    """Every successor of a random state of X under an enabled pair lies in a successor
    cell of the pair, and the pair's box lies in X."""
    rng = np.random.default_rng(seed)
    xs = rng.uniform(X.lo, X.hi, (n, 2))
    q = abst.X.index_of(xs)
    for p, u in enumerate(abst.U.points):
        ok = abst.enabled[q, p]
        y = step(xs[ok], np.broadcast_to(u, (ok.sum(), 2)))
        assert np.all(y >= np.asarray(X.lo) - 1e-12) and np.all(y <= np.asarray(X.hi) + 1e-12)
        idx = abst.X.locate(np.clip(y, X.lo, X.hi))
        f, g = abst.first[q[ok], p], abst.last[q[ok], p]
        assert np.all((idx >= f) & (idx <= g))


def test_build_abstraction_on_a_clipped_grid():
    # a growth bound of the map x -> A x + u on any set: beta(r) = |A| r
    beta = lambda r, u: np.abs(A) @ r * (1 + 1e-9)  # noqa: E731
    cut = build_abstraction(_step, X, INPUTS, [7, 5], beta, centred=True, clip=True)
    full = build_abstraction(_step, X, INPUTS, [7, 5], beta, centred=True)
    assert isinstance(cut.X, ClippedGrid)
    _check_sound(cut, _step)
    # the record's state set is X, and so is the enabling box
    assert np.allclose(cut.domain.lo, X.lo) and np.allclose(cut.domain.hi, X.hi)
    # inner cells: the same centres, radii and successors as the unclipped grid
    idx = cut.X.all_indices()
    inner = np.flatnonzero((idx[:, 0] % 6 != 0) & (idx[:, 1] % 4 != 0))
    assert inner.size == 5 * 3
    assert np.allclose(cut.centre_successors[inner], full.centre_successors[inner])
    assert np.array_equal(cut.first[inner], full.first[inner])
    assert np.array_equal(cut.last[inner], full.last[inner])
    # per-cell radii: row 0 is a whole lattice cell; the corner cell's radius is smaller
    assert cut.radius_patterns is not None and full.radius_patterns is None
    assert np.allclose(cut.radius_patterns[0], cut.radius)
    assert np.all(cut.radius_patterns[cut.radius_pattern[0]] < cut.radius)
    from ddma.methods.cell_shape import unclipped_successor_counts

    assert np.all(unclipped_successor_counts(cut)[inner] == unclipped_successor_counts(full)[inner])
    # a face cell steps from its own centre, inside X
    lo, hi = cut.X.cell_boxes([0])
    assert np.allclose(cut.centre_successors[0, 1], ((lo + hi) / 2) @ A.T)
    # face cells are smaller: never more successors, and at least as many enabled pairs
    n_cut = (cut.last - cut.first + 1).prod(axis=-1)
    n_full = (full.last - full.first + 1).prod(axis=-1)
    both = cut.enabled & full.enabled
    assert np.all(n_cut[both] <= n_full[both])
    assert cut.enabled.sum() >= full.enabled.sum()
    assert np.allclose(cut.radius, full.radius)  # the radius of a whole lattice cell


def test_a_centred_periodic_axis_is_refused_also_when_clipped():
    Xp = Box([0.0, 0.0], [3.0, 2 * np.pi])
    with pytest.raises(ValueError, match="periodic axis 1"):
        build_abstraction(
            lambda x, u, w=None: x, Xp, INPUTS, [5, 9], lambda r, u: r, centred=True,
            clip=True, periodic=[1],
        )  # fmt: skip


def test_build_abstraction_clip_with_a_periodic_axis():
    Xp = Box([0.0, 0.0], [3.0, 2 * np.pi])
    beta = lambda r, u: r * 1.0001  # noqa: E731

    def step(x, u, w=None):
        return x + 0.1 * u

    a = build_abstraction(
        step, Xp, INPUTS, [5, 6], beta, centred=[True, False], clip=True, periodic=[1]
    )
    assert isinstance(a.X, ClippedGrid) and a.periodic == (1,)
    assert np.allclose(a.X.lo, Xp.lo) and np.allclose(a.X.hi, Xp.hi)


# ------------------------------------------------------------------ box-image builders


def test_box_abstraction_on_a_clipped_grid_matches_its_edges():
    P = grid_partition(X, [7, 5], centred=True, clip=True)
    a = build_box_abstraction(_linear_image, X, INPUTS, P)
    plain = RectangularPartition(P.edges)  # the same cells, read by their edges
    b = build_box_abstraction(_linear_image, X, INPUTS, plain)
    assert np.array_equal(a.enabled, b.enabled)
    assert np.array_equal(a.first[a.enabled], b.first[b.enabled])
    assert np.array_equal(a.last[a.enabled], b.last[b.enabled])
    _check_sound(a, lambda x, u: x @ A.T + u)


def test_oracle_on_a_clipped_grid_needs_no_cells_outside_X():
    P = grid_partition(X, [7, 5], centred=True, clip=True)
    seen = []

    class Oracle:
        name = "exact linear image"
        sources = ()

        def assumption(self):
            from ddma.core import Assumption

            return Assumption("exact", "exact image of a linear map")

        def box_image(self, lo, hi, u):
            seen.append((lo.min(axis=0), hi.max(axis=0)))
            return _linear_image(lo, hi, u)

    abst = build_oracle_abstraction(Oracle(), X, INPUTS, P)
    lo = np.min([s[0] for s in seen], axis=0)
    hi = np.max([s[1] for s in seen], axis=0)
    assert np.all(lo >= X.lo) and np.all(hi <= X.hi)  # the oracle was asked about X only
    _check_sound(abst, lambda x, u: x @ A.T + u)


# ------------------------------------------------------------------ data-driven builders


def _course():
    from ddma import benchmarks
    from ddma.benchmarks import vehicle_maze as vm

    Xc = benchmarks.get("vehicle_reach_course").sets["X"]

    def sim(x, u, w=None):
        return vm.flow(x, u, 0.3, None if w is None else w)

    return Xc, sim


def test_ajeleye_on_a_clipped_grid_draws_inside_X_and_uses_each_cells_widths():
    from ddma.methods.growth_bound import LipschitzBounds, build_growth_bound_abstraction

    Xc, sim = _course()
    Xp = grid_partition(Xc, [3, 3, 3], centred=True, clip=True)
    inputs = np.array([[0.9, 0.0], [0.45, 0.45]])
    w_bar = np.array([0.15, 0.15, 0.015])
    a = build_growth_bound_abstraction(
        sim, Xp, inputs, w_bar, 0.3, LipschitzBounds(1.4, 0.4), 2, keep_draws=True,
        rng=np.random.default_rng(0),
    )  # fmt: skip
    xs = a.draws.states
    assert np.all(xs >= np.asarray(Xc.lo) - 1e-12) and np.all(xs <= np.asarray(Xc.hi) + 1e-12)
    # the centre cell is a whole lattice cell, a corner cell a quarter (per axis, half)
    idx = Xp.all_indices()
    mid = int(np.flatnonzero(np.all(idx == 1, axis=1))[0])
    lo, hi = Xp.cell_boxes([0, mid])
    assert np.allclose(hi[0] - lo[0], (hi[1] - lo[1]) / 2)
    # whole-cell abstraction on the unclipped lattice: same fit and reach for the centre cell
    b = build_growth_bound_abstraction(
        sim, grid_partition(Xc, [3, 3, 3], centred=True), inputs, w_bar, 0.3,
        LipschitzBounds(1.4, 0.4), 2, rng=np.random.default_rng(0), domain=(Xc.lo, Xc.hi),
    )  # fmt: skip
    assert np.allclose(a.center_succ[mid], b.center_succ[mid])
    assert np.all(a.enabled.sum() >= b.enabled.sum())


def test_kazemi_on_a_clipped_grid_uses_each_cells_margin():
    from ddma.methods.scenario_growth import (
        FlowLipschitz,
        build_scenario_abstraction,
        scenario_margin,
    )

    Xc, sim = _course()
    Xp = grid_partition(Xc, [3, 3, 3], centred=True, clip=True)
    inputs = np.array([[0.9, 0.0]])
    w_bar = np.array([0.15, 0.15, 0.015])
    s = build_scenario_abstraction(
        sim, Xp, inputs, w_bar, 0.3, FlowLipschitz(1.8), 0.05, 0.05,
        rng=np.random.default_rng(0),
    )  # fmt: skip
    lo, hi = Xp.cell_boxes(np.arange(Xp.n_cells))
    # gamma is the whole lattice cell's margin, the largest one
    whole = Xp.lattice()[1] / 2
    assert s.gamma == pytest.approx(scenario_margin(1.8, 0.05, whole, w_bar, "corrected", 0.0))
    corner = scenario_margin(1.8, 0.05, (hi[0] - lo[0]) / 2, w_bar, "corrected", 0.0)
    assert corner < s.gamma
    inside = np.all(s.nominal_succ - s.reach >= Xc.lo, axis=-1) & np.all(
        s.nominal_succ + s.reach <= Xc.hi, axis=-1
    )
    assert np.array_equal(s.enabled, inside)


def test_forward_complete_model_clipped_to_X():
    from ddma.methods.forward_complete import build_symbolic_model

    D = Box([0.0, -1.0], [3.0, 1.0])

    def step(x, u):
        return x @ A.T + u

    beta = lambda r, t, u: np.abs(A) @ np.broadcast_to(r, (2,))  # noqa: E731
    kw = dict(eta=[0.5, 0.5], tau=1.0, lattice_origin=[0.0, -1.0])
    full = build_symbolic_model(step, D, INPUTS, beta, **kw)
    cut = build_symbolic_model(step, D, INPUTS, beta, clip_to=D, **kw)
    assert isinstance(cut.X, ClippedGrid) and full.X.shape == cut.X.shape
    assert np.allclose(full.domain.lo, [-0.25, -1.25])  # the lattice cells stick out
    assert np.allclose(cut.domain.lo, D.lo) and np.allclose(cut.domain.hi, D.hi)
    assert np.all(cut.enabled <= full.enabled)  # extra condition: successors stay in D
    lo = cut.centre_successors - cut.post_radius[None]
    hi = cut.centre_successors + cut.post_radius[None]
    ok = np.all(lo >= D.lo, axis=-1) & np.all(hi <= D.hi, axis=-1)
    assert np.array_equal(cut.enabled, full.enabled & ok)
    with pytest.raises(ValueError, match="contain the domain"):
        build_symbolic_model(step, D, INPUTS, beta, clip_to=Box([0.5, -1.0], [3.0, 1.0]), **kw)


# ------------------------------------------------------------------ harness option


def test_harness_grid_option():
    from ddma import comparison as cmp
    from ddma.catalogue._reach import GRID_OPTIONS, is_clipped

    assert GRID_OPTIONS == ("aligned", "centred", "centred_unclipped")
    base = {"cells_per_axis": [5, 5, 4], "input_cells": 3, "max_pairs": None}
    runs = {}
    for g in GRID_OPTIONS:
        b = cmp.Budget(n_data=500, cells=5, n_test=500, options={**base, "grid": g})
        runs[g] = cmp.run_method("ddma.symbolic.flow_bound", "vehicle_reach_course", b)
        assert runs[g].status == "ok", runs[g].message
    bad = cmp.Budget(n_data=500, cells=5, n_test=500, options={**base, "grid": "centered"})
    r = cmp.run_method("ddma.symbolic.flow_bound", "vehicle_reach_course", bad)
    assert r.status == "error" and "grid must be one of" in r.message
    assert is_clipped(grid_partition(X_COURSE(), [5, 5, 4], True, True))


def X_COURSE():  # noqa: N802
    from ddma import benchmarks

    return benchmarks.get("vehicle_reach_course").sets["X"]
