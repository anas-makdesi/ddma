"""Grid methods on lower-closed specifications: projection box and lower closure (R-0025)."""

import numpy as np
import pytest

import ddma
from ddma import comparison as cmp
from ddma.comparison import _builtin as bi


def _shifted(c=-0.3):
    """x+ = 0.5 x + 0.2 u + w + c on X = (-inf, 1]^2, safe (-inf, 0.8]^2, u in [0, 1],
    |w| <= 0.01, data box [-0.1, 1]^2. With c = -0.3 successors leave the data box through
    its open (lower) side: from x = -0.1 they reach -0.36."""
    from ddma.benchmarks import Benchmark, Box, Source, Specification
    from ddma.core import DiscreteTimeSystem

    def f(x, u, w):
        return 0.5 * x + 0.2 * u + w + c

    inf = np.inf
    X, U = Box([-inf, -inf], [1, 1]), Box([0], [1])
    return Benchmark(
        id="test_shifted_lc",
        catalogue_id="T",
        title="test",
        system=DiscreteTimeSystem(f, X, U, disturbance=Box([-0.01] * 2, [0.01] * 2)),
        sets={"X": X, "U": U, "X_data": Box([-0.1, -0.1], [1, 1])},
        spec=Specification("safety", {"safe": Box([-inf, -inf], [0.8, 0.8])}),
        tags={"monotone"},
        source=Source("makdesi2026synthesis", "test system"),
        setup={"data_law": "uniform"},
    )


J = np.array([[0.5, 0.0, 0.2], [0.0, 0.5, 0.2]])


@pytest.fixture
def shifted():
    b = _shifted()
    cmp.register_knowledge(
        b.id,
        lambda b: cmp.Knowledge(
            signs=np.ones((2, 3), int), J_lo=J, J_hi=J,
            w_lo=-0.01 * np.ones(2), w_hi=0.01 * np.ones(2),
        ),
    )  # fmt: skip
    yield b
    cmp.unregister_knowledge(b.id)


def test_order_domain_and_projection(shifted):
    b = shifted
    assert list(bi.lower_closed_order(b)) == [1, 1, 1]
    G = bi.grid_domain(b)
    assert np.allclose(G.lo, -0.1) and np.allclose(G.hi, 1)
    lo, hi = bi.projection_box(b)
    assert np.allclose(lo, -0.1) and np.all(np.isposinf(hi))  # z <= p(z): raised to -0.1


def test_order_takes_the_reversed_orientation():
    # vehicle following: signs give s = (1, -1, -1); the specification is lower closed for
    # the reversed signs (-1, 1, 1), the order <=_2 of the source (more distance, less speed)
    b = cmp.Context(ddma.benchmarks.get("vehicle_ct_saoud"), cmp.Budget()).benchmark
    assert list(bi.lower_closed_order(b)) == [-1, 1, 1]
    lo, hi = bi.projection_box(b)
    assert np.isneginf(lo[0]) and lo[1] == 0.0 and hi[0] == 70.0 and np.isposinf(hi[1])


def test_bounded_entries_keep_their_grid(shifted):
    b = cmp.Context(ddma.benchmarks.get("acc2d_l4dc"), cmp.Budget()).benchmark
    assert bi.grid_domain(b) is b.sets["X"] and bi.projection_box(b) is None


def test_grid_methods_certify_a_sound_lower_closure(shifted):
    res = cmp.compare(
        [shifted],
        ["ddma.symbolic.monotone", "ddma.symbolic.bounded_derivatives", "ddma.monotone_envelope"],
        cmp.Budget(n_data=2000, cells=12, n_test=5000, options={"n_check": 500}),
        raise_errors=True,
    )
    by = {r.method: r for r in res.runs}
    for name in ("ddma.symbolic.monotone", "ddma.symbolic.bounded_derivatives"):
        r = by[name]
        assert r.status == "ok", r.message
        assert r.metrics["safe_set_fraction"] > 0.5, name
        assert r.metrics["invariance_violation_rate_vertices"] == 0.0, name
        assert r.metrics["invariance_violation_rate_boundary_vertices"] == 0.0, name
        assert r.metrics["disturbance_margin"] > 1.0, name
        assert r.refuted is None
        assert "R-0025" in r.guarantee.results and r.guarantee.status == "new_unproven"
        assert not r.guarantee.conditional  # the projection is not an environment assumption
        assert any("lower closure" in m for m in r.message.split("; ")) or "R-0025" in r.message
    assert by["ddma.monotone_envelope"].status == "ok"


def test_without_lower_closure_successors_below_the_grid_are_violations(shifted):
    # the winning cells alone are not invariant for f: successors leave the grid below
    ctx = cmp.Context(shifted, cmp.Budget(n_data=2000, cells=12, n_test=5000))
    m = cmp.get_method("ddma.symbolic.monotone")
    out = m.run(cmp.MethodView(ctx.benchmark, m.access), cmp.MethodContext(ctx))
    lc = out.result
    assert isinstance(lc, bi.LowerClosure)
    cells = lc.inner
    x = np.array([[-0.1, 0.0]])
    u = lc.safe_input(x[0])
    nxt = shifted.system.step(x, np.atleast_2d(u), np.zeros((1, 2)))
    assert nxt[0, 0] < -0.1
    assert not cells.contains(nxt)[0] and lc.contains(nxt)[0]
    # far below the grid: in the closure, with the input of the witness cell
    far = np.array([[-50.0, -3.0]])
    assert lc.contains(far)[0] and lc.safe_input(far[0]) is not None
    # above the safe set: never in the closure
    assert not lc.contains(np.array([[0.9, 0.0]]))[0]


def test_lower_closure_witness_and_order():
    class Box2:
        """C = [0, 1)^2 with input 7, standing in for a cell set."""

        guarantee = None

        def contains(self, x):
            x = np.atleast_2d(x)
            return np.all((x >= 0) & (x < 1), axis=1)

        def safe_input(self, x):
            return np.array([7.0])

    lc = bi.LowerClosure(Box2(), (np.zeros((1, 2)), np.ones((1, 2))), [1, -1])
    # order: x <= y iff x1 <= y1 and x2 >= y2; closure = {x1 < 1, x2 >= 0}
    pts = np.array([[-5.0, 3.0], [0.5, 0.5], [0.99, 100.0], [1.0, 0.5], [0.5, -0.01]])
    assert list(lc.contains(pts)) == [True, True, True, False, False]
    assert lc.safe_input(pts[0])[0] == 7.0 and lc.safe_input(pts[3]) is None
    lc_empty = bi.LowerClosure(Box2(), (np.zeros((0, 2)), np.zeros((0, 2))), [1, 1])
    assert not lc_empty.contains(pts).any()


def test_projection_box_of_the_symbolic_abstraction():
    from ddma import PartitionedSimulatingMap, RectangularPartition, SymbolicAbstraction

    rng = np.random.default_rng(0)
    Xp = RectangularPartition.uniform([0.0], [1.0], [10])
    Up = RectangularPartition.uniform([0.0], [1.0], [2])
    Z = rng.uniform(0, 1, (500, 2))
    Xn = Z[:, :1] - 0.3 + 0.1 * Z[:, 1:]  # leaves [0, 1] below
    joint = RectangularPartition.product(Xp, Up)
    psm = PartitionedSimulatingMap.from_data(Z, Xn, joint, np.zeros(1), np.zeros(1))
    plain = SymbolicAbstraction(Xp, Up, psm)
    proj = SymbolicAbstraction(Xp, Up, psm, projection=([0.0], [np.inf]))
    env = SymbolicAbstraction(Xp, Up, psm, assumption=([0.0], [np.inf]))
    assert proj.enabled.sum() > plain.enabled.sum()
    np.testing.assert_array_equal(proj.enabled, env.enabled)  # same clipping
    np.testing.assert_array_equal(proj.first, env.first)
    np.testing.assert_array_equal(proj.last, env.last)
    g_proj = proj.as_abstraction().guarantees[0]
    g_env = env.as_abstraction().guarantees[0]
    assert g_env.conditional() and not g_proj.conditional()
    assert "R-0017" not in {r for g in g_proj.chain() for r in g.results}
    assert any("projected" in g.note for g in g_proj.chain())
    assert proj.as_abstraction().concrete.name == "T_sys projected"
    with pytest.raises(ValueError, match="not both"):
        SymbolicAbstraction(Xp, Up, psm, projection=([0.0], [1.0]), assumption=([0.0], [1.0]))
