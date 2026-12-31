"""Symmetries in the core (CR-10, ddma.core.system.symmetry, R-0071)."""

import itertools

import numpy as np
import pytest

from ddma.benchmarks.vehicle_maze import flow, vector_field
from ddma.core import (
    Assumption,
    Box,
    LinearSymmetry,
    PlanarRigidSymmetry,
    SymmetricOracle,
    TranslationSymmetry,
)
from ddma.core.bound.oracles import SuccessorOracle, build_oracle_abstraction

TAU = 0.3


class MazeGrowthBound:
    """Successor boxes of the maze car: exact centre solution plus the growth bound of
    Reissig et al. 2017, Thm. VIII.5 (beta = r + r3 L13(u) (tau, tau, 0))."""

    name = "maze growth bound"
    sources = ()

    def __init__(self):
        self.calls = 0

    def box_image(self, lo, hi, u):
        self.calls += lo.shape[0]
        c, r = (lo + hi) / 2, (hi - lo) / 2
        y = flow(c, u, TAU)
        L13 = np.abs(u[:, 0]) * np.sqrt(np.tan(u[:, 1]) ** 2 / 4 + 1)
        b = r.copy()
        b[:, 0] += r[:, 2] * L13 * TAU
        b[:, 1] += r[:, 2] * L13 * TAU
        return y - b, y + b

    def assumption(self):
        return Assumption("growth_bound", "Reissig et al. 2017, Thm. VIII.5", certified=True)


X = Box([-0.1, -0.1, -np.pi], [2.1, 2.1, np.pi])
CELLS = (11, 11, 7)
WIDTH = (X.hi - X.lo) / np.array(CELLS)
VALS = (0.0, 0.3, -0.6, 0.9)
U = np.array(list(itertools.product(VALS, VALS)))


def _random_cells(rng, k):
    idx = rng.integers(0, CELLS, (k, 3))
    lo = X.lo + idx * WIDTH
    return lo, lo + WIDTH


def test_translation_aligned_gives_the_direct_abstraction():
    base = MazeGrowthBound()
    direct = build_oracle_abstraction(base, X, U, CELLS)
    sym = TranslationSymmetry(3, (0, 1), step=WIDTH[:2], anchor=X.lo[:2])
    assert sym.aligned
    o = SymmetricOracle(MazeGrowthBound(), sym)
    assert isinstance(o, SuccessorOracle)
    assert not o.enlarged
    a = build_oracle_abstraction(o, X, U, CELLS)
    assert np.array_equal(a.enabled, direct.enabled)
    assert np.array_equal(a.first, direct.first)
    assert np.array_equal(a.last, direct.last)
    # one computation per heading cell and input
    assert o.n_computed == CELLS[2] * len(U) == o.n_cached
    assert o.n_queries == np.prod(CELLS) * len(U)
    assert o.base.calls == o.n_computed


@pytest.mark.parametrize(
    "sym",
    [
        TranslationSymmetry(3, (0, 1)),
        PlanarRigidSymmetry(3, heading_step=WIDTH[2], heading_anchor=X.lo[2]),
        PlanarRigidSymmetry(3),
        PlanarRigidSymmetry(3, anchor=(0.3, -0.2), heading_anchor=0.5),
    ],
)
def test_transported_boxes_contain_sampled_successors(sym):
    rng = np.random.default_rng(3)
    o = SymmetricOracle(MazeGrowthBound(), sym)
    assert o.enlarged
    lo, hi = _random_cells(rng, 600)
    u = U[rng.integers(0, len(U), 600)]
    ylo, yhi = o.box_image(lo, hi, u)
    for _ in range(30):
        x = lo + (hi - lo) * rng.random(lo.shape)
        y = flow(x, u, TAU)
        assert np.all(y >= ylo - 1e-9) and np.all(y <= yhi + 1e-9)
    assert o.n_computed < 600


@pytest.mark.parametrize(
    "sym",
    [
        TranslationSymmetry(3, (0, 1), step=WIDTH[:2], anchor=X.lo[:2]),
        TranslationSymmetry(3, (0, 1)),
        PlanarRigidSymmetry(3, heading_step=WIDTH[2], heading_anchor=X.lo[2]),
        PlanarRigidSymmetry(3),
    ],
)
def test_representatives_cover_their_cells(sym):
    rng = np.random.default_rng(4)
    lo, hi = _random_cells(rng, 200)
    rlo, rhi, alo, ahi = sym.representative(lo, hi)
    # every point of the cell is the image of a representative point under a parameter of
    # the box: the transported representative box contains the cell
    tlo, thi = sym.image_box(alo, ahi, rlo, rhi)
    assert np.all(tlo <= lo + 1e-9) and np.all(thi >= hi - 1e-9)


def test_rigid_image_box_is_the_exact_hull_for_one_angle():
    g = PlanarRigidSymmetry(3)
    lo, hi = np.array([[1.0, -0.5, 0.0]]), np.array([[2.0, 0.5, 0.1]])
    a = np.array([[0.3, -0.2, 0.7]])
    blo, bhi = g.image_box(a, a, lo, hi)
    corners = np.array(list(itertools.product(*zip(lo[0], hi[0]))))
    img = g.act_state(np.repeat(a, len(corners), 0), corners)
    np.testing.assert_allclose(blo[0], img.min(0), atol=1e-12)
    np.testing.assert_allclose(bhi[0], img.max(0), atol=1e-12)


def test_rigid_interval_turn_covers_intermediate_angles():
    # the case where the frames at the two end angles miss the middle (source App. C)
    g = PlanarRigidSymmetry(3)
    lo, hi = np.array([[1.0, -0.05, 0.0]]), np.array([[1.2, 0.05, 0.0]])
    ilo, ihi = g.image_box([[0, 0, -0.1]], [[0, 0, 0.1]], lo, hi)
    ends = max(g.image_box([[0, 0, a]], [[0, 0, a]], lo, hi)[1][0, 0] for a in (-0.1, 0.1))
    assert ends < 1.2 <= ihi[0, 0]
    for a in np.linspace(-0.1, 0.1, 41):
        for p in itertools.product((1.0, 1.2), (-0.05, 0.05)):
            q = g.act_state([[0, 0, a]], [[p[0], p[1], 0.0]])
            assert np.all(q >= ilo - 1e-12) and np.all(q <= ihi + 1e-12)


def test_sample_check_accepts_symmetries_and_rejects_a_non_symmetry():
    def F(x, u, w):
        return vector_field(x, u)

    box = ((0, 0, -np.pi), (10, 10, np.pi))
    ubox = ((-1, -1), (1, 1))
    t = TranslationSymmetry(3, (0, 1))
    assert t.check_on_samples(F, box, ubox, continuous=True, rng=0) < 1e-12
    r = PlanarRigidSymmetry(3)
    assert r.check_on_samples(F, box, ubox, continuous=True, rng=0) < 1e-12
    assert r.sample_check[1] == 1000
    # the sampled flow commutes too (discrete-time check)
    assert r.check_on_samples(lambda x, u, w: flow(x, u, TAU), box, ubox, rng=1) < 1e-9

    def G(x, u, w):  # the speed depends on x1: not shift-invariant
        out = vector_field(x, u)
        out[:, 0] *= 1 + 0.1 * x[:, 0]
        return out

    assert t.check_on_samples(G, box, ubox, continuous=True, rng=0) > 1e-3
    # a passed sample test is recorded but does not certify
    a = r.assumption()
    assert not a.certified and a.parameters["sample_check_n"] == 1000
    assert a.results == ("R-0071",)


def test_rigid_symmetry_with_turned_disturbance():
    def F(x, u, w):
        return vector_field(x, u) + w

    box = ((0, 0, -np.pi), (10, 10, np.pi))
    ubox = ((-1, -1), (1, 1))
    wbox = ((-0.1, -0.1, -0.1), (0.1, 0.1, 0.1))
    g = PlanarRigidSymmetry(3, rotate_disturbance=True)
    assert g.check_on_samples(F, box, ubox, wbox, continuous=True, rng=2) < 1e-12
    plain = PlanarRigidSymmetry(3)
    assert plain.check_on_samples(F, box, ubox, wbox, continuous=True, rng=2) > 1e-3
    clo, chi = g.disturbance_cover([0, 0, -np.pi], [0, 0, np.pi], wbox[0], wbox[1])
    np.testing.assert_allclose(chi[:2], 0.1 * np.sqrt(2))
    with pytest.raises(ValueError, match="disturbance"):
        SymmetricOracle(MazeGrowthBound(), g)
    o = SymmetricOracle(MazeGrowthBound(), g, disturbance=wbox, base_disturbance=wbox)
    lo, hi = _random_cells(np.random.default_rng(0), 5)
    with pytest.raises(ValueError, match="turned disturbance"):
        o.box_image(lo, hi, U[:5])
    big = ((-0.15, -0.15, -0.1), (0.15, 0.15, 0.1))
    o = SymmetricOracle(MazeGrowthBound(), g, disturbance=wbox, base_disturbance=big)
    o.box_image(lo, hi, U[:5])


def test_linear_symmetry_exact_check():
    # two identical rooms exchanging heat, one heater each: swapping them is a symmetry
    A = np.array([[-2.0, 1.0], [1.0, -2.0]])
    B = np.eye(2)
    swap = np.array([[0.0, 1.0], [1.0, 0.0]])
    s = LinearSymmetry(swap, N=swap, P=swap)
    assert s.check_linear(A, B, B)
    assert s.assumption().certified
    A2 = np.array([[-2.0, 1.0], [1.0, -3.0]])  # rooms differ
    assert not s.check_linear(A2, B, B)
    assert not s.assumption().certified
    blo, bhi = s.image_box(None, None, [[0.0, 1.0]], [[1.0, 3.0]])
    np.testing.assert_allclose(blo, [[1.0, 0.0]])
    np.testing.assert_allclose(bhi, [[3.0, 1.0]])
    with pytest.raises(TypeError):
        SymmetricOracle(MazeGrowthBound(), s)
    with pytest.raises(ValueError):
        LinearSymmetry(np.zeros((2, 2)))


def test_assumption_combines_base_and_symmetry():
    o = SymmetricOracle(MazeGrowthBound(), TranslationSymmetry(3, (0, 1)))
    a = o.assumption()
    assert not a.certified  # the symmetry is only declared
    assert "R-0071" in a.results and a.parameters["transport"] == "enlarged"
    assert "symmetry" in a.statement


def test_union_of_boxes_is_transported_part_by_part():
    class Two(MazeGrowthBound):
        def box_image(self, lo, hi, u):
            ylo, yhi = super().box_image(lo, hi, u)
            return np.stack([ylo, ylo + 0.01]), np.stack([yhi - 0.01, yhi])

    sym = TranslationSymmetry(3, (0, 1), step=WIDTH[:2], anchor=X.lo[:2])
    o = SymmetricOracle(Two(), sym)
    lo, hi = _random_cells(np.random.default_rng(5), 50)
    u = U[:1].repeat(50, 0)
    ylo, yhi = o.box_image(lo, hi, u)
    dlo, dhi = Two().box_image(lo, hi, u)
    assert ylo.shape == (2, 50, 3)
    np.testing.assert_allclose(ylo, dlo, atol=1e-9)
    np.testing.assert_allclose(yhi, dhi, atol=1e-9)
    # second call reuses the cache
    n = o.n_computed
    o.box_image(lo, hi, u)
    assert o.n_computed == n


def test_to_dict_and_repr():
    for s in (
        TranslationSymmetry(3, (0, 1), step=0.2),
        PlanarRigidSymmetry(4, (0, 1), 2),
        LinearSymmetry(np.eye(2)),
    ):
        d = s.to_dict()
        assert d["kind"] == s.kind and d["n_x"] == s.n_x
        assert type(s).__name__ in repr(s)
    with pytest.raises(ValueError):
        TranslationSymmetry(3, (0,), step=-1.0)
    with pytest.raises(ValueError):
        PlanarRigidSymmetry(3, (0, 1), 1)


def test_linear_check_is_strict_and_needs_declared_matrices():
    # relative tolerance would accept this (|MB - B| = 5e-6 against entries of 1e4)
    M = np.diag([1.0, 1.0 + 5e-6])
    s = LinearSymmetry(M)
    assert not s.check_linear(np.zeros((2, 2)), np.array([[1e4], [1.0]]))
    # heater in room 1 only: swapping the rooms is not a symmetry with the input
    swap = np.array([[0.0, 1.0], [1.0, 0.0]])
    t = LinearSymmetry(swap, N=np.eye(1))
    A = np.array([[-2.0, 1.0], [1.0, -2.0]])
    with pytest.raises(ValueError, match="pass B"):
        t.check_linear(A)
    assert not t.check_linear(A, np.array([[1.0], [0.0]]))
    with pytest.raises(ValueError, match="pass G"):
        LinearSymmetry(swap, P=swap).check_linear(A)
    ok = LinearSymmetry(swap, N=swap)
    assert ok.check_linear(A, np.eye(2))
    assert ok.assumption().parameters["checked_system"]["A"] == A.tolist()
    # well-conditioned but small determinant is accepted
    LinearSymmetry(1e-3 * np.eye(5))


def test_oracle_guards():
    sym = TranslationSymmetry(3, (0, 1))
    with pytest.raises(ValueError, match="decimals"):
        SymmetricOracle(MazeGrowthBound(), sym, decimals=3)
    o = SymmetricOracle(
        MazeGrowthBound(), sym, disturbance=((-0.2,) * 3, (0.2,) * 3),
        base_disturbance=((-0.1,) * 3, (0.1,) * 3),
    )  # fmt: skip
    lo, hi = _random_cells(np.random.default_rng(0), 3)
    with pytest.raises(ValueError, match="system's"):
        o.box_image(lo, hi, U[:3])
    a = SymmetricOracle(MazeGrowthBound(), sym).assumption()
    assert "symmetry_assumption" in a.parameters
    assert "sibai2024symmetry" in a.parameters["symmetry_source"]


def test_default_anchor_off_grid_still_one_representative_per_heading():
    # grid edges at -pi + k step, anchor 0 is not an edge: still one representative each
    g = PlanarRigidSymmetry(3, heading_step=WIDTH[2])
    o = SymmetricOracle(MazeGrowthBound(), g)
    lo = X.lo + np.array([[0, 0, k] for k in range(CELLS[2])]) * WIDTH
    o.box_image(lo, lo + WIDTH, np.repeat(U[:1], CELLS[2], 0))
    assert o.n_computed == 1
