"""Comparison harness (roadmap M0.6): registry, runner, shared metrics, built-in methods."""

import json

import numpy as np
import pytest

from ddma import benchmarks
from ddma import comparison as cmp


@pytest.fixture(scope="module")
def quick():
    """The quick comparison of all built-in methods on all entries (CI size)."""
    return cmp.compare()


def test_builtin_methods_registered():
    names = {m.name for m in cmp.methods()}
    for expected in (
        "ddma.minimal_simulating_map",
        "ddma.partitioned_simulating_map",
        "ddma.growth_map",
        "ddma.symbolic.monotone",
        "ddma.symbolic.bounded_derivatives",
        "ddma.monotone_envelope",
        "ddma.embedding_envelope",
    ):
        assert expected in names
    assert {
        f"ddma.bounded_derivatives.{m}"
        for m in ("two_matrix", "all_matrix", "lin_mono", "growth", "lin_growth")
    } <= names
    for m in cmp.methods():
        assert m.task in cmp.tasks()
        assert m.sources, f"{m.name} cites no source"
        for c in m.sources:
            assert c.key and c.location


def test_every_builtin_cites_keys_of_the_bibliography():
    from pathlib import Path

    bib = (Path(__file__).resolve().parents[1] / "docs" / "references.bib").read_text()
    for m in cmp.methods():
        for c in m.sources:
            assert "{" + c.key + "," in bib, c.key


def test_quick_comparison_runs_without_errors(quick):
    errors = [r for r in quick.runs if r.status == "error"]
    assert not errors, errors[0].message
    # every method that applies somewhere ran, and the expected pairs are covered
    ok = {(r.method, r.benchmark) for r in quick.ok()}
    assert ("ddma.partitioned_simulating_map", "scalar_map_tac") in ok
    assert ("ddma.bounded_derivatives.lin_growth", "scalar_map_thesis") in ok
    assert ("ddma.symbolic.monotone", "acc2d_l4dc") in ok
    assert ("ddma.symbolic.bounded_derivatives", "lorenz_tac") in ok
    assert ("ddma.embedding_envelope", "lorenz_tac") in ok
    for r in quick.runs:
        if r.status == "not_applicable":
            assert r.message


def test_models_are_sound_and_metrics_consistent(quick):
    runs = quick.ok("model")
    assert runs
    for r in runs:
        m = r.metrics
        assert m["soundness_rate"] == 1.0, r.method
        if r.guarantee.kind == "deterministic":
            assert m.get("soundness_rate_vertices", 1.0) == 1.0, r.method
        assert 0 <= m["bounded_fraction"] <= 1
        # the value set of a sound model contains f(z) + W, so its volume is >= vol(W)
        assert m["mu"] >= 1.0 - 1e-12, r.method
        assert m["runtime_s"] >= 0 and m["n_samples"] > 0
        assert r.guarantee.claim == "model_containment" and r.guarantee.kind == "deterministic"


def test_lp_final_step_is_never_looser(quick):
    # thesis Sec. 3.1: approaches 3 and 5 tighten approaches 2 and 4 with a linear program
    for b in ("scalar_map_tac", "scalar_map_thesis"):
        mu = {
            r.method.split(".")[-1]: r.metrics["mu"]
            for r in quick.ok("model")
            if r.benchmark == b and r.method.startswith("ddma.bounded_derivatives.")
        }
        assert mu["lin_growth"] <= mu["growth"] + 1e-12
        assert mu["lin_mono"] <= mu["all_matrix"] + 1e-12


def test_invariant_sets_pass_the_one_step_check(quick):
    runs = quick.ok("invariant_set")
    assert runs
    for r in runs:
        m = r.metrics
        assert 0 <= m["safe_set_fraction"] <= 1
        if m["safe_set_fraction"] > 0:
            assert m["invariance_violation_rate"] == 0.0, r.method
            if r.guarantee.kind == "deterministic":
                assert m.get("invariance_violation_rate_vertices", 0.0) == 0.0, r.method
    sym = [r for r in runs if r.method == "ddma.symbolic.bounded_derivatives"]
    assert all(r.metrics["safe_set_fraction"] > 0.1 for r in sym)
    for r in sym:
        assert r.metrics["n_abstract_states"] > 0 and r.metrics["n_transitions"] > 0
        assert r.guarantee.relation == "alternating_simulation"
    est = [r for r in runs if r.method == "ddma.symbolic.bounded_derivatives.estimated"]
    assert all(r.guarantee.kind == "conditional" for r in est)
    try:
        import scipy  # noqa: F401

        assert est
    except ImportError:
        pass


def test_same_data_for_every_method():
    b = benchmarks.get("acc2d_l4dc")
    ctx = cmp.Context(b, cmp.Budget(n_data=50, seed=3))
    a = ctx.data()
    again = cmp.Context(b, cmp.Budget(n_data=50, seed=3)).data()
    for x, y in zip(a, again):
        np.testing.assert_array_equal(x, y)
        assert not x.flags.writeable
    for x, y in zip(ctx.data(10), a):  # a smaller request is part of the shared draw
        np.testing.assert_array_equal(x, y[:10])
    assert len(ctx.data(80)[0]) == 80


def test_flips():
    assert list(cmp.flips(np.ones((2, 3)), 2)) == [1, 1, 1]
    # x1+ = x1 - a x2 + u, x2+ = x2 - a x1 - u: monotone with flips (1, -1, 1)
    assert list(cmp.flips([[1, -1, 1], [-1, 1, -1]], 2)) == [1, -1, 1]
    assert cmp.flips([[1, -1], [1, 1]], 2) is None  # x1 up in x2, x2 up in x1 needs s1 s2 = -1
    assert list(cmp.flips([[1, 0, 0], [0, 1, -1]], 2)) == [1, 1, -1]


def _contractive(signs_x2=1.0):
    """x+ = 0.5 x + 0.2 u + w on [0, 1]^2, u in [0, 1], |w| <= 0.01; safe: x <= 0.8."""
    from ddma.benchmarks import Benchmark, Box, Source, Specification
    from ddma.core import DiscreteTimeSystem

    def f(x, u, w):
        return 0.5 * x + 0.2 * u + w

    X, U = Box([0, 0], [1, 1]), Box([0], [1])
    inf = np.inf
    return Benchmark(
        id="test_contractive",
        catalogue_id="T",
        title="test",
        system=DiscreteTimeSystem(f, X, U, disturbance=Box([-0.01] * 2, [0.01] * 2)),
        sets={"X": X, "U": U},
        spec=Specification("safety", {"safe": Box([-inf, -inf], [0.8, 0.8])}),
        tags={"monotone"},
        source=Source("makdesi2026synthesis", "test system"),
        setup={"data_law": "uniform"},
    )


def test_envelopes_certify_non_empty_sound_sets():
    b = _contractive()
    J_lo = np.array([[0.5, 0.0, 0.2], [0.0, 0.5, 0.2]])
    cmp.register_knowledge(
        b.id,
        lambda b: cmp.Knowledge(
            signs=np.ones((2, 3), int), J_lo=J_lo, J_hi=J_lo,
            w_lo=-0.01 * np.ones(2), w_hi=0.01 * np.ones(2),
        ),
    )  # fmt: skip
    try:
        res = cmp.compare(
            [b],
            ["ddma.monotone_envelope", "ddma.embedding_envelope", "ddma.symbolic.monotone"],
            cmp.Budget(n_data=400, cells=10, n_test=5000),
            raise_errors=True,
        )
        assert all(r.status == "ok" for r in res.runs), [r.message for r in res.runs]
        for r in res.runs:
            assert r.metrics["safe_set_fraction"] > 0.05, r.method
            assert r.metrics["invariance_violation_rate"] == 0.0, r.method
        emb = res.filter(method="ddma.embedding_envelope").runs[0]
        assert emb.guarantee.status == "new_unproven"  # robust version: ddma's own extension
        mono = res.filter(method="ddma.monotone_envelope").runs[0]
        assert mono.guarantee.status == "published"
    finally:
        cmp.unregister_knowledge(b.id)
    assert cmp.knowledge(b).signs is None


class _Ball:
    """A non-box set (a disc) with a constant input: exercises the capability interface."""

    def __init__(self, c, r, u):
        self.c, self.r, self.u = np.asarray(c, float), float(r), np.asarray(u, float)

    def contains(self, x):
        x = np.atleast_2d(x)
        return np.sum(((x - self.c) / [10.0, 1.0]) ** 2, axis=1) <= self.r**2

    def safe_input(self, x):
        return self.u


def test_register_a_method_with_a_non_box_set_and_a_probabilistic_guarantee():
    name = "test.disc"
    try:

        @cmp.register(
            name,
            task="invariant_set",
            applies=lambda b: None if b.id == "acc2d_l4dc" else "only acc2d",
            sources=[cmp.Citation("makdesi2021datadriven", "test")],
        )
        def _(b, ctx):
            X, U, Xn = ctx.data(10)
            g = cmp.GuaranteeSummary("controlled_invariance", confidence=0.99)
            return cmp.Outcome(g, _Ball([20.0, 20.0], 0.5, [0.0]), {"n_samples": len(X)}, "discs")

        res = cmp.compare(["acc2d_l4dc", "lorenz_tac"], [name])
        ok, skipped = res.runs
        assert ok.status == "ok" and skipped.status == "not_applicable"
        assert skipped.message == "only acc2d"
        # the disc covers about pi/4 * (10 * 1) / (20 * 2) of the safe box
        assert abs(ok.metrics["safe_set_fraction"] - np.pi * 0.25 * 10 / 40) < 0.02
        assert ok.metrics["invariance_violation_rate"] > 0  # a constant input is not enough
        assert ok.guarantee.kind == "probabilistic"
        assert "1-beta = 0.99" in ok.guarantee.describe()
        with pytest.raises(ValueError):
            cmp.register(name, task="invariant_set")(lambda b, c: None)
    finally:
        cmp.unregister(name)


def test_errors_are_reported_or_raised():
    name = "test.broken"
    try:

        @cmp.register(name, task="model", sources=[])
        def _(b, ctx):
            raise RuntimeError("boom")

        r = cmp.run_method(name, "scalar_map_tac", cmp.Budget(n_data=10, n_test=10))
        assert r.status == "error" and "boom" in r.message
        assert cmp.get_method(name).sources == ()
        with pytest.raises(RuntimeError):
            cmp.run_method(name, "scalar_map_tac", cmp.Budget(n_data=10), raise_errors=True)
    finally:
        cmp.unregister(name)
    with pytest.raises(ValueError):
        cmp.register("test.x", task="no_such_task")
    with pytest.raises(KeyError):
        cmp.get_method("no.such.method")


def test_guarantee_summary_kinds():
    G = cmp.GuaranteeSummary
    assert G("none").kind == "none"
    assert G("model_containment").kind == "deterministic"
    assert G("value_bounds", confidence=0.9).kind == "probabilistic"
    assert G("controlled_invariance", conditional=True).kind == "conditional"
    assert G("controlled_invariance", confidence=None).kind == "conditional"
    assert G("x").status == "new_unproven"
    assert G("x", sources=(cmp.Citation("k"),)).status == "published"


def test_exports(quick, tmp_path):
    md = quick.to_markdown()
    assert "**model** on `scalar_map_tac`" in md and "ddma.growth_map" in md
    assert "not_applicable" not in md
    assert "not_applicable" in quick.to_markdown(show_skipped=True)
    cov = quick.coverage()
    assert "ddma.symbolic.monotone" in cov and "`lorenz_tac`" in cov
    p = tmp_path / "runs.json"
    quick.to_json(p, preset="quick")
    data = json.loads(p.read_text())
    assert data["preset"] == "quick" and len(data["runs"]) == len(quick.runs)
    from ddma.comparison._core import _plain

    assert json.dumps(_plain(np.array([np.inf, 1.0]))) == '["inf", 1.0]'
    assert _plain(np.float64("nan")) == "nan"
    header, rows = quick.table("model", "scalar_map_thesis")
    assert header[0] == "method" and header[-1] == "guarantee" and rows
    assert len(quick.filter(benchmark="lorenz_tac").runs) == len(cmp.methods())


def test_command_line(capsys, tmp_path):
    from ddma.comparison.__main__ import main

    assert main(["--list"]) == 0
    assert "ddma.symbolic.monotone" in capsys.readouterr().out
    md, js = tmp_path / "t.md", tmp_path / "t.json"
    rc = main(
        [
            "--benchmarks",
            "scalar_map_thesis",
            "--methods",
            "ddma.growth_map",
            "--markdown",
            str(md),
            "--json",
            str(js),
        ]
    )
    assert rc == 0 and "ddma.growth_map" in md.read_text()
    assert json.loads(js.read_text())["runs"][0]["status"] == "ok"


def test_presets():
    assert cmp.default_budget("lorenz_tac", "full").n_data > cmp.default_budget("lorenz_tac").n_data
    assert cmp.default_budget("no_such_entry") == cmp.Budget()
    with pytest.raises(ValueError):
        cmp.default_budget("lorenz_tac", "huge")


@pytest.mark.slow
def test_full_comparison():
    """The full preset (minutes): opt in with ``pytest -m slow``."""
    res = cmp.compare(preset="full")
    assert not [r for r in res.runs if r.status == "error"]
    for r in res.ok("model"):
        assert r.metrics["soundness_rate"] == 1.0
        if r.guarantee.kind == "deterministic":
            assert r.metrics.get("soundness_rate_vertices", 1.0) == 1.0
    for r in res.ok("invariant_set"):
        assert r.metrics.get("invariance_violation_rate", 0.0) == 0.0
        if r.guarantee.kind == "deterministic":
            assert r.metrics.get("invariance_violation_rate_vertices", 0.0) == 0.0


class _Everything:
    """A fake result that claims the whole space and always applies one input."""

    def __init__(self, u):
        self.u = np.asarray(u, float)

    def contains(self, x):
        return np.ones(np.atleast_2d(x).shape[0], bool)

    def safe_input(self, x):
        return self.u


def test_a_set_larger_than_the_safe_set_is_caught():
    # contains() is True everywhere, so successors are always "in the set"; the one-step
    # check must still count successors that leave the safe set
    name = "test.everything"
    try:

        @cmp.register(name, task="invariant_set", sources=[])
        def _(b, ctx):
            g = cmp.GuaranteeSummary("controlled_invariance")
            return cmp.Outcome(g, _Everything(b.sets["U"].lo), {}, "everything")

        (run,) = cmp.compare(["acc2d_l4dc"], [name]).runs
        assert run.status == "ok"
        assert run.metrics["safe_set_fraction"] == 1.0
        assert run.metrics["invariance_violation_rate"] > 0
    finally:
        cmp.unregister(name)


def test_disturbance_vertices():
    from ddma.comparison._tasks import disturbance_vertices

    assert disturbance_vertices(None) is None
    W = benchmarks.get("lorenz_tac").noise.process
    V = disturbance_vertices(W)
    assert V.shape == (8, 3)
    assert len({tuple(v) for v in V}) == 8
    assert np.all((V == W.lo) | (V == W.hi))
    # many vertices: the two extreme corners plus distinct random ones
    from ddma.core import Box

    big = Box(np.zeros(10), np.ones(10))
    V = disturbance_vertices(big, np.random.default_rng(1), max_vertices=16)
    assert V.shape == (16, 10) and len({tuple(v) for v in V}) == 16
    assert any(np.all(v == 0) for v in V) and any(np.all(v == 1) for v in V)
    with pytest.raises(ValueError):
        disturbance_vertices(big, max_vertices=1)


class _Gap:
    """A two-box set on the first axis with a gap; the vertices of W jump over the gap."""

    def __init__(self, S, u, gap):
        self.S, self.u, self.gap = S, np.asarray(u, float), gap

    def contains(self, x):
        x = np.atleast_2d(x)
        g0, g1 = self.gap
        return np.asarray(self.S.contains(x), bool) & ~((x[:, 0] > g0) & (x[:, 0] < g1))

    def safe_input(self, x):
        return self.u


def test_vertex_rate_is_never_below_the_random_rate_for_a_non_convex_set():
    name = "test.gap"
    try:

        @cmp.register(name, task="invariant_set", sources=[])
        def _(b, ctx):
            from ddma.comparison._tasks import safe_box

            S, U = safe_box(b), b.sets["U"]
            c = (S.lo[0] + S.hi[0]) / 2
            g = cmp.GuaranteeSummary("controlled_invariance")
            return cmp.Outcome(g, _Gap(S, (U.lo + U.hi) / 2, (c - 1e-3, c + 1e-3)), {}, "gap")

        (run,) = cmp.compare(["lorenz_tac"], [name]).runs
        m = run.metrics
        assert m["invariance_violation_rate_vertices"] >= m["invariance_violation_rate"]
    finally:
        cmp.unregister(name)


class _ShrunkW:
    """An unsound model of F(z) = f(z) + w: the exact value set for W shrunk by half."""

    def __init__(self, benchmark):
        self.s, W = benchmark.system, benchmark.noise.process
        self.c, self.r = (W.lo + W.hi) / 2, (W.hi - W.lo) / 4

    def bounds(self, z):
        z = np.atleast_2d(z)
        y = self.s.evaluate(z, np.tile(self.c, (len(z), 1)))
        return y - self.r, y + self.r


def test_vertex_soundness_catches_a_model_built_with_a_smaller_W():
    name = "test.shrunk_w"
    try:

        @cmp.register(name, task="model", sources=[])
        def _(b, ctx):
            g = cmp.GuaranteeSummary("model_containment")
            return cmp.Outcome(g, _ShrunkW(b), {}, "box")

        (run,) = cmp.compare(["scalar_map_tac"], [name]).runs
        m = run.metrics
        assert run.status == "ok"
        # random w is often inside the shrunk box, every vertex of W is outside it
        assert m["soundness_rate"] > 0.1
        assert m["soundness_rate_vertices"] == 0.0
    finally:
        cmp.unregister(name)


class _SafeBox:
    """The whole safe set with one fixed input (not invariant at the edges)."""

    def __init__(self, S, u):
        self.S, self.u = S, np.asarray(u, float)

    def contains(self, x):
        return np.asarray(self.S.contains(np.atleast_2d(x)), bool)

    def safe_input(self, x):
        return self.u


def test_vertex_invariance_is_at_least_as_strict_for_a_box_set():
    # for a box set and an additive box W, a random w that leads outside implies a vertex
    # of W that leads outside, so the vertex rate is never below the random one
    name = "test.safe_box"
    try:

        @cmp.register(name, task="invariant_set", sources=[])
        def _(b, ctx):
            from ddma.comparison._tasks import safe_box

            U = b.sets["U"]
            g = cmp.GuaranteeSummary("controlled_invariance")
            return cmp.Outcome(g, _SafeBox(safe_box(b), (U.lo + U.hi) / 2), {}, "box")

        (run,) = cmp.compare(["lorenz_tac"], [name]).runs
        m = run.metrics
        assert m["invariance_violation_rate_vertices"] >= m["invariance_violation_rate"]
        assert m["invariance_violation_rate_vertices"] > 0
        # no disturbance: no vertex metric
        (run,) = cmp.compare(["acc2d_l4dc"], [name]).runs
        assert "invariance_violation_rate_vertices" not in run.metrics
    finally:
        cmp.unregister(name)


@pytest.mark.parametrize(
    "bid",
    [
        "lotka_volterra_2d",
        "lotka_volterra_2d_euler",
        "nonlinear_chain_10d",
        "nonlinear_chain_10d_open",
    ],
)
def test_knowledge_jacobian_bounds_hold_on_the_entry(bid):
    """The registered Jacobian bounds contain central-difference Jacobians of the entry's
    dynamics at random points of X x U (and the open chain has no wrap-around entries)."""
    b = benchmarks.get(bid)
    k = cmp.knowledge(b)
    s = b.system
    n, m = s.n_x, s.n_u
    rng = np.random.default_rng(3)
    X, U = b.sets["X"].sample(rng, 300), b.sets["U"].sample(rng, 300)
    h = 1e-6
    for j in range(n + m):
        e = np.zeros(n + m)
        e[j] = h
        col = (s.step(X + e[:n], U + e[n:]) - s.step(X - e[:n], U - e[n:])) / (2 * h)
        assert np.all(col >= k.J_lo[:, j] - 1e-6) and np.all(col <= k.J_hi[:, j] + 1e-6)
    if bid == "nonlinear_chain_10d_open":
        assert k.J_lo[0, n - 1] == k.J_hi[0, n - 1] == 0 == k.J_lo[n - 1, 0] == k.J_hi[n - 1, 0]
