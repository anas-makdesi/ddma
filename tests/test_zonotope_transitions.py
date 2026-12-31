"""Zonotopes in the core and grid transitions from a tool's sets (roadmap M3.1, plan step 1).

A linear map sends a box to a zonotope exactly, so a stand-in oracle with exact zonotopes
checks the whole chain without CORA or JuliaReach: the zonotope-box test against linear
programming, the exact successor rows, and safety / reach-avoid on them against a plain
fixed point.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from ddma.core import Box, MeetsBoxes, Zonotope, has
from ddma.core.bound.oracles import SetOracle, build_oracle_abstraction, refine_with_sets
from ddma.synthesis.controllers import reach_avoid, safety, safety_horizon

scipy = pytest.importorskip("scipy")
from scipy.optimize import linprog  # noqa: E402


def lp_meets(Z, lo, hi):
    """Exact test by linear programming: a in [-1, 1]^p with lo <= c + G a <= hi."""
    G, c = Z.generators, Z.center
    if G.shape[1] == 0:
        return bool(np.all(c >= lo) and np.all(c <= hi))
    A = np.vstack([G, -G])
    b = np.concatenate([hi - c, c - lo])
    r = linprog(np.zeros(G.shape[1]), A_ub=A, b_ub=b, bounds=[(-1, 1)] * G.shape[1])
    return r.status == 0


# ------------------------------------------------------------------ the set


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_meets_boxes_matches_linear_programming(n):
    rng = np.random.default_rng(n)
    for _ in range(60):
        Z = Zonotope(rng.normal(size=n), rng.normal(size=(n, int(rng.integers(0, 6)))))
        lo = 2 * rng.normal(size=(15, n))
        hi = lo + rng.uniform(0, 1, size=(15, n))
        got = Z.meets_boxes(lo, hi)
        exact = np.array([lp_meets(Z, a, b) for a, b in zip(lo, hi)])
        assert not np.any(exact & ~got)  # sound
        np.testing.assert_array_equal(got, exact)  # and exact for these sizes


def test_zonotope_basics():
    Z = Zonotope([1.0, 0.0], [[1.0, 1.0], [0.0, 1.0]])
    assert (Z.dim, Z.n_generators, Z.order) == (2, 2, 1.0)
    assert Z.box_hull() == Box([-1.0, -1.0], [3.0, 1.0])
    assert has(Z, MeetsBoxes)
    assert Z.contains([1.0, 0.0]) and not Z.contains([-1.0, 1.0])  # corner of the hull
    np.testing.assert_array_equal(Z.contains([[3.0, 1.0], [3.0, -1.0]]), [True, False])
    pts = Z.sample(np.random.default_rng(0), 200)
    assert Z.contains(pts).all()
    assert Zonotope.from_dict(json.loads(json.dumps(Z.to_dict()))) == Z
    flat = Zonotope.from_dict({"c": [0, 0], "G": [1, 2, 3, 4]})  # generator after generator
    np.testing.assert_array_equal(flat.generators, [[1, 3], [2, 4]])
    tiny = Zonotope([0.0, 0.0], [[1e-7, 0.0], [0.0, 1e-7]])  # small scales still separate
    assert not tiny.meets_boxes([[3e-7, 0.0]], [[4e-7, 1e-7]])[0]
    assert Zonotope([2.0]).contains(2.0) and not Zonotope([2.0]).contains(2.1)
    assert Z.meets_boxes([[-np.inf, 5.0]], [[np.inf, 6.0]])[0]  # infinite box: no claim
    np.testing.assert_allclose(Z.support([[1.0, 0.0]]), [3.0])
    with pytest.raises(ValueError):
        Zonotope([0.0, 0.0], [[1.0, 2.0]])
    with pytest.raises(ValueError):
        Zonotope([np.nan])


def test_many_generators_use_a_subset_and_stay_sound():
    rng = np.random.default_rng(3)
    Z = Zonotope(np.zeros(4), rng.normal(size=(4, 40)))  # C(44, 3) > MAX_DIRECTIONS
    lo = 3 * rng.normal(size=(40, 4))
    hi = lo + 1.0
    got = Z.meets_boxes(lo, hi)
    exact = np.array([lp_meets(Z, a, b) for a, b in zip(lo, hi)])
    assert not np.any(exact & ~got)


# ------------------------------------------------------------------ stand-in oracle


class LinearSetOracle:
    """x+ = A x + B u: the image of a box is the zonotope (A c + B u, A diag(r)) exactly;
    its box is the box hull."""

    name = "linear stand-in"
    sources = ()

    def __init__(self, A, B):
        self.A, self.B = np.asarray(A, float), np.asarray(B, float)
        self.calls = 0

    def set_image(self, lo, hi, u):
        self.calls += 1
        c = 0.5 * (lo + hi) @ self.A.T + np.asarray(u) @ self.B.T
        r = 0.5 * (hi - lo)
        sets = [[Zonotope(ci, self.A * ri)] for ci, ri in zip(c, r)]
        rad = r @ np.abs(self.A).T
        return c - rad, c + rad, sets

    def box_image(self, lo, hi, u):
        return self.set_image(lo, hi, u)[:2]

    def assumption(self):
        from ddma.core import Assumption

        return Assumption("exact", statement="exact linear images", certified=True)

    def step(self, x, u):
        return x @ self.A.T + u @ self.B.T


def rotation(theta, s=0.95):
    return s * np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


X = Box([-1.0, -1.0], [1.0, 1.0])
INPUTS = np.array([[0.0, 0.0], [0.1, 0.0], [-0.1, 0.0], [0.0, 0.1], [0.0, -0.1]])


def pair_abstractions(theta=np.pi / 4, cells=(16, 16)):
    o = LinearSetOracle(rotation(theta), np.eye(2))
    box = build_oracle_abstraction(o, X, INPUTS, cells)
    zon = build_oracle_abstraction(o, X, INPUTS, cells, use_sets=True)
    return o, box, zon


def test_set_oracle_protocol_and_exact_rows():
    o, box, zon = pair_abstractions()
    assert isinstance(o, SetOracle)
    assert zon.has_exact_successors and not box.has_exact_successors
    np.testing.assert_array_equal(zon.enabled, box.enabled)
    assert zon.box_transitions == box.n_transitions() and zon.set_fallbacks == 0
    assert zon.n_transitions() < 0.9 * box.n_transitions()  # a rotated box is not a box
    for q, p in zip(*np.nonzero(zon.enabled)):
        assert set(zon.successor_cells(q, p)) <= set(box.successor_cells(q, p))
    assert "meet the oracle's sets" in zon.how
    rec = zon.as_abstraction()
    q, p = np.argwhere(zon.enabled)[0]
    np.testing.assert_array_equal(rec.abstract.successors(q, p), zon.successor_cells(q, p))


def test_exact_rows_contain_every_successor():
    o, _, zon = pair_abstractions(theta=0.6)
    rng = np.random.default_rng(0)
    Xp = zon.X
    for q, p in zip(*np.nonzero(zon.enabled)):
        lo, hi = Xp.cell_boxes([q])
        x = rng.uniform(lo[0], hi[0], size=(30, 2))
        y = o.step(x, np.broadcast_to(INPUTS[p], (30, 2)))
        # the closed cells of each successor (points on a face lie in several cells)
        shape = np.asarray(Xp.shape)
        idx = np.clip(np.floor((y - Xp.lo) / (Xp.hi - Xp.lo) * shape), 0, shape - 1)
        flat = np.ravel_multi_index(tuple(idx.astype(int).T), Xp.shape)
        assert set(flat) <= set(zon.successor_cells(q, p))


def test_box_shaped_sets_change_nothing():
    o = LinearSetOracle(np.diag([0.9, 0.8]), np.eye(2))  # images are boxes
    box = build_oracle_abstraction(o, X, INPUTS, (10, 10))
    zon = build_oracle_abstraction(o, X, INPUTS, (10, 10), use_sets=True)
    assert zon.n_transitions() == box.n_transitions()
    safe = np.ones(box.n_states, bool)
    a, b = safety(box, safe), safety(zon, safe)
    np.testing.assert_array_equal(a.domain, b.domain)
    np.testing.assert_array_equal(a.allowed, b.allowed)
    target = box.cells_inside([-0.2, -0.2], [0.2, 0.2])
    a, b = reach_avoid(box, target), reach_avoid(zon, target)
    np.testing.assert_array_equal(a.domain, b.domain)
    np.testing.assert_array_equal(a.value, b.value)


def plain_safety(abst, safe):
    W = safe.copy()
    while True:
        new = W.copy()
        for q in np.flatnonzero(W):
            new[q] = any(
                abst.enabled[q, p] and W[abst.successor_cells(q, p)].all()
                for p in range(abst.n_inputs)
            )
        if np.array_equal(new, W):
            return W
        W = new


def plain_reach(abst, target):
    R = target.copy()
    value = np.where(R, 0.0, np.inf)
    k = 0
    while True:
        k += 1
        won = np.array(
            [
                not R[q]
                and any(
                    abst.enabled[q, p] and R[abst.successor_cells(q, p)].all()
                    for p in range(abst.n_inputs)
                )
                for q in range(abst.n_states)
            ]
        )
        if not won.any():
            return R, value
        value[won] = k
        R |= won


def test_synthesis_on_exact_rows_matches_plain_fixed_points():
    _, box, zon = pair_abstractions(theta=0.7, cells=(14, 14))
    safe = ~zon.cells_inside([0.3, -0.2], [0.7, 0.2])
    s = safety(zon, safe)
    np.testing.assert_array_equal(s.domain, plain_safety(zon, safe))
    assert s.domain.sum() >= safety(box, safe).domain.sum()
    for q in np.flatnonzero(s.domain):  # allowed inputs keep every successor inside
        for p in np.flatnonzero(s.allowed[q]):
            assert s.domain[zon.successor_cells(q, p)].all()
    target = zon.cells_inside([-0.25, -0.25], [0.25, 0.25])
    r = reach_avoid(zon, target)
    R, value = plain_reach(zon, target)
    np.testing.assert_array_equal(r.domain, R)
    np.testing.assert_array_equal(r.value, value)
    assert r.domain.sum() >= reach_avoid(box, target).domain.sum()
    h = safety_horizon(zon, np.vstack([safe] * 4))
    q = int(np.flatnonzero(h.domains[0])[0])
    for p in h.allowed_inputs(q, 0):
        assert h.domains[1][zon.successor_cells(q, p)].all()
    kw = safety(zon, safe, known_winning=s.domain)
    np.testing.assert_array_equal(kw.domain, s.domain)


def test_refine_keeps_box_for_empty_set_lists():
    o, box, _ = pair_abstractions()
    k = box.n_states
    refine_with_sets(box, [[[] for _ in range(k)] for _ in range(len(INPUTS))])
    assert box.n_transitions() == box.box_transitions


def test_refine_checks_the_shape_of_the_sets():
    _, box, _ = pair_abstractions()
    with pytest.raises(ValueError):
        refine_with_sets(box, [[[]]] * len(INPUTS))


def test_set_order_must_be_positive():
    from ddma.tools.reach import CORAOracle

    with pytest.raises(ValueError):
        CORAOracle(_lin_field(), 0.5, session=FakeCORASets(), set_order=0)


def test_use_sets_needs_a_set_oracle():
    class BoxOnly:
        name, sources = "b", ()

        def box_image(self, lo, hi, u):
            return lo, hi

        def assumption(self):
            from ddma.core import Assumption

            return Assumption("b", statement="", certified=False)

    with pytest.raises(TypeError):
        build_oracle_abstraction(BoxOnly(), X, INPUTS, (4, 4), use_sets=True)


# ------------------------------------------------------------------ tool oracles


def _lin_field():
    from ddma.tools.reach import VectorFieldExpression

    return VectorFieldExpression(("-x1 + u1", "-x2"), n_u=1)


class FakeCORASets:
    """Answers like the MATLAB bridge with ddma_set_order: the box and one zonotope (the
    exact linear image of x' = -x + (u, 0)), sets in the plain JSON form."""

    def __init__(self):
        self.options = []

    def box_images(self, name, fun, n, m, lo, hi, ulo, uhi, tau, options):
        self.options.append(dict(options))
        a = np.exp(-tau)
        c = a * 0.5 * (lo + hi)
        c[:, 0] += (1 - a) * ulo[:, 0]
        r = a * 0.5 * (hi - lo)
        ok = np.ones(len(lo), bool)
        ok[-1] = False  # the last row fails
        out = (c - r, c + r, ok, "")
        if "ddma_set_order" not in options:
            return out
        sets = json.dumps([[{"c": ci.tolist(), "G": np.diag(ri).tolist()}] for ci, ri in zip(c, r)])
        from ddma.tools.reach.cora import _json_sets

        return out + (_json_sets(sets, len(lo)),)


def test_cora_set_image():
    from ddma.tools.reach import CORAOracle

    s = FakeCORASets()
    o = CORAOracle(_lin_field(), 0.5, session=s, set_order=4)
    lo = np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]])
    ylo, yhi, sets = o.set_image(lo, lo + 0.1, np.zeros((3, 1)))
    assert s.options[-1]["ddma_set_order"] == 4
    assert [len(z) for z in sets] == [1, 1, 0]  # failed row: no set
    assert np.isinf(ylo[2]).all()
    np.testing.assert_allclose(sets[0][0].box_hull().lo, ylo[0])
    ylo2, _ = o.box_image(lo, lo + 0.1, np.zeros((3, 1)))
    assert "ddma_set_order" not in s.options[-1]
    np.testing.assert_allclose(ylo2[:2], ylo[:2])
    assert "zonotopes" in o.assumption().statement


@pytest.mark.parametrize(
    "raw, G",
    [
        ('[[{"c": [1, 2], "G": [[1, 0], [0, 1]]}]]', [[1, 0], [0, 1]]),
        ('[{"c": [1, 2], "G": [3, 4]}]', [[3], [4]]),  # one generator, one row as a dict
        ('[[{"c": 1, "G": [5, 6]}]]', [[5, 6]]),  # n = 1 (scalar centre)
        ('[[{"c": [1, 2], "G": []}]]', np.zeros((2, 0))),
    ],
)
def test_cora_json_sets_normalised(raw, G):
    from ddma.tools.reach.cora import _json_sets

    out = _json_sets(raw, 1)
    np.testing.assert_allclose(np.asarray(out[0][0]["G"], float).reshape(np.shape(G)), G)


class FakeJuliaSets:
    def __init__(self):
        self.requests = []

    def ask(self, req):
        self.requests.append(req)
        if req["cmd"] == "define":
            return {"ok": True}
        z_lo, z_hi = np.asarray(req["lo"]), np.asarray(req["hi"])
        n, a = req["n"], np.exp(-req["tau"])
        c = a * 0.5 * (z_lo[:, :n] + z_hi[:, :n])
        r = a * 0.5 * (z_hi[:, :n] - z_lo[:, :n])
        ans = {"lo": (c - r).tolist(), "hi": (c + r).tolist(), "ok": [True] * len(c)}
        if req.get("set_order"):
            ans["sets"] = [[{"c": ci.tolist(), "G": np.diag(ri).tolist()}] for ci, ri in zip(c, r)]
        return ans


def test_juliareach_set_image():
    from ddma.tools.reach import JuliaReachOracle, VectorFieldExpression

    s = FakeJuliaSets()
    o = JuliaReachOracle(VectorFieldExpression(("-x1", "-x2")), 1.0, session=s, set_order=3)
    lo = np.array([[0.0, 0.0], [1.0, 1.0]])
    _, _, sets = o.set_image(lo, lo + 0.2, np.zeros((2, 0)))
    assert s.requests[-1]["set_order"] == 3
    assert sets[1][0].dim == 2 and sets[1][0].n_generators == 2
    o.box_image(lo, lo + 0.2, np.zeros((2, 0)))
    assert "set_order" not in s.requests[-1]
