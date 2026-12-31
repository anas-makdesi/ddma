"""Abstractions from modules (Kim, Arcak, Zamani 2018; Kim, Arcak 2018), theory page R-0160."""

import importlib.util
import itertools
import pickle
from pathlib import Path

import numpy as np
import pytest

from ddma.core import Box, DiscreteTime, DiscreteTimeSystem
from ddma.core.finite_model.finite import as_finite
from ddma.methods.jacobian_image import JacobianBoundImage, build_jacobian_bound_abstraction
from ddma.methods.modular_abstraction import (
    FiniteModule,
    Module,
    Wire,
    abstract_module,
    compose,
    compose_all,
    is_approximation,
    modular_abstraction,
)
from ddma.numerics.decision_diagrams import DecisionDiagrams

# ---------------------------------------------------------------- finite modules by brute force

SIZES = {"x": 3, "j": 2, "k": 2, "y": 3, "z": 4}


def composed_table(M1, M2):
    """Def. 6 read literally; M1[x, k, y], M2[j, y, z]; result [x, j, k, y, z]."""
    n = [SIZES[v] for v in "xjkyz"]
    out = np.zeros(n, bool)
    for x, j, k, y, z in np.ndindex(*n):
        good = all(
            M2[j, b].any() for a, b in itertools.product(range(n[2]), range(n[3])) if M1[x, a, b]
        )
        out[x, j, k, y, z] = M1[x, k, y] and M2[j, y, z] and good
    return out


def series(rng, density=0.5):
    store = DecisionDiagrams(SIZES)
    M1 = rng.random([SIZES[v] for v in "xky"]) < density
    M2 = rng.random([SIZES[v] for v in "jyz"]) < density
    f1 = FiniteModule(("x",), ("k", "y"), store.table(tuple("xky"), M1))
    f2 = FiniteModule(("j", "y"), ("z",), store.table(tuple("jyz"), M2))
    return f1, f2, M1, M2


def test_series_composition_is_definition_6():
    rng = np.random.default_rng(0)
    for density in (0.3, 0.3, 0.5, 0.5, 0.8):
        f1, f2, M1, M2 = series(rng, density)
        whole = compose(f2, f1)  # either order
        assert (whole.inputs, whole.outputs) == (("x", "j"), ("k", "y", "z"))
        T = composed_table(M1, M2)
        assert np.array_equal(whole.relation.to_table(tuple("xjkyz")), T)
        # eq. (13)
        assert np.array_equal(whole.nonblocking.to_table(tuple("xj")), T.any(axis=(2, 3, 4)))
        hidden = whole.hide(["k", "y"])
        assert hidden.outputs == ("z",)
        assert np.array_equal(hidden.relation.to_table(tuple("xjz")), T.any(axis=(2, 3)))


def test_parallel_composition_is_the_conjunction():
    rng = np.random.default_rng(1)
    f1, _, _, _ = series(rng)
    store = f1.relation.store
    f2 = FiniteModule(("x", "j"), ("z",), store.table(tuple("xjz"), rng.random((3, 2, 4)) < 0.5))
    assert compose(f1, f2).relation == (f1.relation & f2.relation)
    assert compose(f1, f2).relation == compose(f2, f1).relation


def test_composition_does_not_depend_on_the_order():
    rng = np.random.default_rng(2)
    sizes = dict.fromkeys("abcde", 3)
    for _ in range(10):
        store = DecisionDiagrams(sizes)

        def rel(names, store=store):
            return store.table(tuple(names), rng.random([3] * len(names)) < 0.6)

        A = FiniteModule("a", "b", rel("ab"))
        B = FiniteModule(tuple("ab"), "c", rel("abc"))
        C = FiniteModule(tuple("bc"), "d", rel("bcd"))
        D = FiniteModule("b", "e", rel("be"))
        left = compose(compose(compose(A, B), C), D)
        right = compose(A, compose(D, compose(B, C)))
        assert left.relation == right.relation
        for order in itertools.permutations((A, B, C, D)):
            assert compose_all(order).relation == left.relation


def test_example_3_of_the_source():
    # |y - x| <= 2 feeds z = sqrt(y): accepted exactly for x >= 2. Integers from -8 to 8.
    v = np.arange(-8, 9)
    store = DecisionDiagrams({"x": 17, "y": 17, "z": 17})
    M1 = FiniteModule("x", "y", store.table(tuple("xy"), np.abs(v[:, None] - v) <= 2))
    root = (v[:, None] >= 0) & (v == np.floor(np.sqrt(np.maximum(v, 0)))[:, None])
    M2 = FiniteModule("y", "z", store.table(tuple("yz"), root))
    accepted = compose(M1, M2).nonblocking
    assert np.array_equal(v[accepted.to_table("x")], np.arange(2, 9))
    # without the last term of Def. 6 the inputs from -2 on would be accepted
    careless = (M1.relation & M2.relation).exists(["y", "z"])
    assert np.array_equal(v[careless.to_table("x")], np.arange(-2, 9))


def test_outputs_that_do_not_feed_the_next_module_count():
    # M1 may give (k, y) = (0, 0) or (0, 1) and M2 refuses y = 0: refused, although no y comes with
    # every k (the narrow reading of eq. (19) of the source would accept, R-0160)
    store = DecisionDiagrams({"x": 1, "k": 2, "y": 2, "z": 1})
    f1 = FiniteModule("x", ("k", "y"), store.table(("x", "k", "y"), [[[1, 1], [0, 0]]]))
    f2 = FiniteModule("y", "z", store.table(("y", "z"), [[False], [True]]))
    assert compose(f1, f2).nonblocking.is_false()
    narrow = f1.relation.forall("k").implies(f2.nonblocking).forall("y")
    assert (narrow & (f1.relation & f2.relation).exists(("k", "y", "z"))).is_true()


# ------------------------------------------------------------------------- Theorems 2 and 3


def related(rng, n, m, strict=True):
    """A random relation between n concrete and m abstract values."""
    Q = rng.random((n, m)) < 0.4
    if strict:
        Q[np.arange(n), rng.integers(m, size=n)] = True
    return Q


def loosest_and_random_abstraction(rng, M, Qi, Qo):
    """A random module that approximates M (Def. 4): refuse at least what (5) demands and allow
    at least what (6) demands. M[i, o], Qi[i, ih], Qo[o, oh]."""
    must_refuse = (Qi & ~M.any(axis=1)[:, None]).any(axis=0)
    needed = np.einsum("ia,io,ob->ab", Qi, M, Qo, dtype=int) > 0
    extra = rng.random(needed.shape) < 0.15
    refuse = must_refuse | (rng.random(len(must_refuse)) < 0.15)
    return (needed | extra) & ~refuse[:, None]


def random_pair(rng, strict=True):
    """Concrete and abstract modules x -> y and y -> z, with their relations."""
    sizes = {"x": 4, "y": 4, "z": 4, "X": 3, "Y": 3, "Z": 3}
    store = DecisionDiagrams(sizes)
    Q = {k: related(rng, 4, 3, strict or k != "y") for k in "xyz"}
    M1, M2 = (rng.random((4, 4)) < 0.4 for _ in range(2))
    H1 = loosest_and_random_abstraction(rng, M1, Q["x"], Q["y"])
    H2 = loosest_and_random_abstraction(rng, M2, Q["y"], Q["z"])
    q = {k: store.table([k, k.upper()], Q[k]) for k in "xyz"}
    c = [FiniteModule(a, b, store.table((a, b), M)) for a, b, M in (("x", "y", M1), ("y", "z", M2))]
    h = [FiniteModule(a, b, store.table((a, b), M)) for a, b, M in (("X", "Y", H1), ("Y", "Z", H2))]
    return c, h, q


def test_composition_and_hiding_keep_the_approximation():
    rng = np.random.default_rng(3)
    accepting = 0
    for _ in range(300):
        c, h, q = random_pair(rng)
        assert is_approximation(h[0], c[0], q["x"], q["y"])
        assert is_approximation(h[1], c[1], q["y"], q["z"])
        C, H = compose(*c), compose(*h)
        assert is_approximation(H, C, q["x"], q["y"] & q["z"])
        assert is_approximation(H.hide("Y"), C.hide("y"), q["x"], q["z"])
        accepting += not H.nonblocking.is_false()
    assert accepting > 50


def test_theorem_2_needs_related_outputs():
    # The middle value y = 1 is related to nothing. Def. 4 as printed holds for both modules,
    # but M1 can send it and M2 refuses it, while the abstraction accepts.
    store = DecisionDiagrams({"x": 1, "y": 2, "z": 1, "X": 1, "Y": 1, "Z": 1})
    one, qy = store.table(tuple("xX"), [[1]]), store.table(tuple("yY"), [[1], [0]])
    c1 = FiniteModule("x", "y", store.table(tuple("xy"), [[1, 1]]))
    c2 = FiniteModule("y", "z", store.table(tuple("yz"), [[1], [0]]))
    h1 = FiniteModule("X", "Y", store.table(tuple("XY"), [[1]]))
    h2 = FiniteModule("Y", "Z", store.table(tuple("YZ"), [[1]]))
    # eqs. (5) and (6) of Def. 4 for the first module
    assert (one & h1.nonblocking) <= c1.nonblocking
    assert (one & h1.nonblocking & c1.relation & qy) <= h1.relation
    assert is_approximation(h2, c2, qy, store.table(tuple("zZ"), [[1]]))
    assert compose(c1, c2).nonblocking.is_false()
    assert not compose(h1, h2).nonblocking.is_false()
    assert not is_approximation(h1, c1, one, qy)  # ddma's check sees the missing relation


def test_is_approximation_finds_violations():
    rng = np.random.default_rng(4)
    found = 0
    for _ in range(50):
        c, h, q = random_pair(rng)
        t = h[0].relation.to_table(tuple("XY"))
        needed = np.argwhere(
            np.einsum(
                "ia,io,ob->ab",
                q["x"].to_table(tuple("xX")),
                c[0].relation.to_table(tuple("xy")),
                q["y"].to_table(tuple("yY")),
                dtype=int,
            )
            > 0
        )
        for a, b in needed:
            if t[a].sum() < 2:
                continue
            worse = t.copy()
            worse[a, b] = False
            m = FiniteModule("X", "Y", h[0].relation.store.table(tuple("XY"), worse))
            assert not is_approximation(m, c[0], q["x"], q["y"])
            found += 1
    assert found > 20


# --------------------------------------------------------------------------- wires and images


def test_cells_hit_by_an_interval():
    w = Wire.grid(0, 4, 4)
    hit, fits = w.hit([1.0, 1.2, 0, -0.1, np.nan], [2.0, 1.8, 4, 1, 1])
    assert np.array_equal(hit[0], [1, 1, 1, 0]) and np.array_equal(hit[1], [0, 1, 0, 0])
    assert hit[2].all() and np.array_equal(fits, [1, 1, 1, 0, 0]) and not hit[3:].any()
    hit, _ = w.hit([1.0, 4.0], [2.0, 4.0], "half_open", rounding=0)
    assert np.array_equal(hit, [[0, 1, 1, 0], [0, 0, 0, 1]])
    v = Wire(values=[-1, 0, 2])  # an interval would lose the numbers between the values
    hit, fits = v.hit([-0.5, 0.5, 2, 0], [2, 0.5, 2 + 1e-13, 0])
    assert np.array_equal(hit, [[0] * 3, [0] * 3, [0, 0, 1], [0, 1, 0]])
    assert np.array_equal(fits, [0, 0, 1, 1])
    with pytest.raises(ValueError, match="no safety margin"):
        w.hit([0], [1], rounding=0.02)


@pytest.mark.parametrize("rule", ["closed", "half_open"])
@pytest.mark.parametrize("periodic", [False, True])
def test_every_point_lies_in_a_cell_that_was_hit(rule, periodic):
    rng = np.random.default_rng(5)
    w = Wire(edges=[-1.0, -0.2, 0.5, 0.75, 2.0], periodic=periodic)
    grid = np.concatenate([w.edges, w.edges[1:3] + 3.0]) if periodic else w.edges
    lo = np.concatenate([rng.uniform(-1, 2, 400), np.repeat(grid, 40)])
    width = rng.choice([0, 0.3, 1.0, 2.9, 3.5], lo.size)
    hi = lo + width if periodic else np.minimum(lo + width, 2.0)
    if periodic:
        lo, hi = lo - 6.0, hi - 6.0
    lo = lo if periodic else np.minimum(lo, 2.0)
    hit, fits = w.hit(lo, hi, rule)
    assert fits.all()
    for t in (0.0, 0.21, 0.5, 0.83, 1.0):
        q = w.index(lo + t * (hi - lo))
        assert np.all(q >= 0) and np.all(hit[np.arange(lo.size), q])
    # nothing far away is hit
    a, b = w.cells()
    far = (a - hi[:, None] > 1e-6) | (lo[:, None] - b > 1e-6)
    if not periodic:
        assert not np.any(hit & far)
    else:
        short = hi - lo < 0.31
        assert hit[short].sum(axis=1).max() <= 3


def test_abstract_module_contains_the_module():
    rng = np.random.default_rng(6)

    def f(z):
        return np.stack([z[:, 0] - z[:, 1] ** 3, z[:, 0] * 0.5], axis=1)

    wires = {"a": Wire.grid(-1, 1, 7), "b": Wire.grid(-1, 1, 5)}
    wires |= {"p": Wire.grid(-1.5, 1.5, 11), "q": Wire.grid(-1, 1, 6)}
    store = DecisionDiagrams({k: w.n for k, w in wires.items()})
    z = rng.uniform(-1, 1, (4000, 2))
    y = f(z)
    cells = {k: wires[k].index(z[:, j]) for j, k in enumerate("ab")}
    for m in (
        Module.monotone(tuple("ab"), tuple("pq"), f, [[1, -1], [1, -1]]),
        Module.lipschitz(tuple("ab"), tuple("pq"), f, [[1, 3], [0.5, 0]]),
    ):
        M = abstract_module(m, wires, store)
        accepted = M.nonblocking(**cells)
        assert 0.3 < accepted.mean() < 1
        # every refused cell really has an input whose image is near or beyond the border
        assert np.all(np.abs(y[accepted, 0]) <= 1.5)
        out = {k: wires[k].index(y[accepted, j]) for j, k in enumerate("pq")}
        assert M.relation(**{k: c[accepted] for k, c in cells.items()}, **out).all()


def test_unions_of_boxes_and_refused_boxes():
    # a square root with both signs, and nothing for negative inputs (Sec. II of the source)
    def image(lo, hi):
        with np.errstate(invalid="ignore"):
            a, b = np.sqrt(lo), np.sqrt(hi)
        return np.stack([a, -b]), np.stack([b, -a])

    wires = {"a": Wire.grid(-2, 4, 6), "r": Wire.grid(-2, 2, 8)}
    store = DecisionDiagrams({"a": 6, "r": 8})
    M = abstract_module(Module("a", "r", image), wires, store)
    t = M.relation.to_table(tuple("ar"))
    assert not t[:2].any() and np.array_equal(t[2:], t[2:, ::-1])
    assert np.array_equal(np.flatnonzero(t[4]), [0, 1, 6, 7])  # sqrt of [2, 3], and minus


def test_large_modules_are_built_in_steps(monkeypatch):
    m = Module.monotone(tuple("abc"), "y", lambda z: z.mean(axis=1))
    wires = {k: Wire.grid(0, 1, 64) for k in "abcy"}
    store = DecisionDiagrams(dict.fromkeys("abcy", 64))
    whole = abstract_module(m, wires, store)
    import ddma.methods.modular_abstraction as mod

    monkeypatch.setattr(mod, "_ROWS", 1000)
    fixed = [
        Module.monotone(tuple("abc"), "y", lambda z: z.mean(axis=1)),
        {**wires, "a": Wire.grid(0, 1, 256)},
        DecisionDiagrams({"a": 256, "b": 64, "c": 64, "y": 64}),
    ]
    fine = abstract_module(*fixed)  # 2^26 entries: the first input is fixed value by value
    assert whole.count() == abstract_module(m, wires, store).count()
    rng = np.random.default_rng(7)
    q = {k: rng.integers(64, size=2000) for k in "bcy"}
    a = rng.integers(256, size=2000)
    inside = fine.relation(a=a, **q)
    assert np.all(whole.relation(a=a // 4, **q)[inside])
    assert inside.any()


# ------------------------------------------------------------------------------ control systems


def coupled(n_cells=8, share_inner=True, rule="closed", **kw):
    """Two states driven by a shared inner value m = (x1 + x2) / 2 and one input each."""
    modules = [
        Module.monotone(["x1", "x2"], "m", lambda z: z.mean(axis=1)),
        Module.monotone(["x1", "m", "u1"], "x1'", lambda z: z @ [1.1, -0.4, 1], [1, -1, 1]),
        Module.monotone(["x2", "m", "u2"], "x2'", lambda z: z @ [0.9, 0.3, 1]),
    ]
    g, u = Wire.grid(-1, 1, n_cells), Wire(values=[-0.4, 0, 0.4])
    wires = {"x1": g, "x2": g, "m": Wire.grid(-1, 1, 6), "u1": u, "u2": u}
    return modular_abstraction(
        modules, wires, ["x1", "x2"], ["u1", "u2"], share_inner=share_inner, rule=rule, **kw
    )


def step(x, u):
    m = x.mean(axis=1)
    return np.stack([1.1 * x[:, 0] - 0.4 * m + u[:, 0], 0.9 * x[:, 1] + 0.3 * m + u[:, 1]], axis=1)


@pytest.mark.parametrize("share_inner", [True, False])
def test_the_predecessor_without_the_full_relation(share_inner):
    A = coupled(share_inner=share_inner)
    R = A.relation()
    assert (R.inputs, R.outputs) == (
        tuple(R.inputs),
        tuple(k for k in R.outputs if k in A.next_states),
    )
    rng = np.random.default_rng(8)
    T = A.finite_transitions()
    for density in (0.0, 0.5, 0.9, 1.0):
        Z = rng.random((8, 8)) < density
        got = A.allowed(A.store.table(A.states, Z)).to_table(A.states + A.inputs)
        assert np.array_equal(got.reshape(64, 9), T.all_in(Z.ravel()))
    assert A.n_transitions() == T.n_transitions()
    T.validate()


@pytest.mark.parametrize("rule", ["closed", "half_open"])
@pytest.mark.parametrize("share_inner", [True, False])
def test_controllers_agree_with_the_table_and_hold_in_simulation(share_inner, rule):
    A = coupled(share_inner=share_inner, rule=rule)
    T = A.finite_transitions()
    safe, target = Box([-0.75] * 2, [0.75] * 2), Box([-0.5] * 2, [0.5] * 2)
    avoid = Box([0.8, 0.8], [1, 1])
    S = A.cells_inside(safe).to_table(A.states).ravel()
    assert S.sum() == 36
    c, res = A.safety(safe), T.safety(S)
    assert res.winning.any()
    assert np.array_equal(c.winning.to_table(A.states).ravel(), res.winning)
    assert np.array_equal(c.policy.to_table(A.states + A.inputs).reshape(64, 9), res.allowed)
    goal = A.cells_inside(target).to_table(A.states).ravel()
    bad = A.cells_meeting(avoid).to_table(A.states).ravel()
    assert bad.sum() == 1
    r, res = A.reach_avoid(target, avoid), T.reach_avoid(goal & ~bad, bad)
    centres = A.partition.cell_centers(A.partition.all_indices())
    assert np.array_equal(r.steps_bound(centres), res.value)
    assert np.array_equal(r.policy.to_table(A.states + A.inputs).reshape(64, 9), res.allowed)
    assert np.isfinite(res.value).sum() > goal.sum()

    rng = np.random.default_rng(9)
    x = rng.uniform(-1, 1, (3000, 2))
    x = x[c.contains(x)]
    for _ in range(30):
        u, has = c.safe_inputs(x)
        assert has.all() and np.all(np.abs(x) <= 0.75 + 1e-9)
        x = step(x, u)
    x = rng.uniform(-1, 1, (3000, 2))
    x = x[r.contains(x)]
    left = r.steps_bound(x)
    while left.max() > 0:
        go = left > 0
        u, has = r.safe_inputs(x[go])
        assert has.all()
        x[go] = step(x[go], u)
        now = r.steps_bound(x)
        assert np.all(now[go] <= left[go] - 1)
        assert not np.any(np.all(x >= 0.8, axis=1))
        left = now
    assert np.all(np.abs(x) <= 0.5 + 1e-9)


def test_one_shared_value_is_tighter_than_separate_ones():
    # R-0160, item 6: hiding the inner wire per next state forgets that it is the same value
    A, B = coupled(), coupled(share_inner=False)
    a = A.relation().relation.to_table(A.states + A.inputs + A.next_states)
    b = B.relation().relation.to_table(A.states + A.inputs + A.next_states)
    assert np.array_equal(a.any(axis=(4, 5)), b.any(axis=(4, 5)))
    assert np.all(a <= b) and a.sum() < b.sum()


def test_modules_in_parallel_give_the_usual_grid_abstraction():
    # x1' depends on (x1, x2, u), x2' on (x2, u): the same abstraction as gridding all at once
    M, B = np.array([[0.9, 0.3], [0.0, 0.8]]), np.array([[0.5], [1.0]])
    # inputs for which no corner of an image lies on a grid line: there, the last bit of a sum
    # (another one on macOS) decides whether the image leaves X or touches one more cell
    X, u = Box([-1, -1], [1, 1]), np.linspace(-0.37, 0.41, 5)
    image = JacobianBoundImage(lambda x, u: x @ M.T + u @ B.T, M, M, B, B)
    whole = build_jacobian_bound_abstraction(image, X, u[:, None], [10, 10])
    modules = [
        Module.monotone(["x1", "x2", "u"], "x1'", lambda z: z @ [0.9, 0.3, 0.5]),
        Module.monotone(["x2", "u"], "x2'", lambda z: z @ [0.8, 1.0]),
    ]
    g = Wire.grid(-1, 1, 10)
    wires = {"x1": g, "x2": g, "u": Wire(values=u)}
    A = modular_abstraction(modules, wires, ["x1", "x2"], ["u"])
    a, b = A.finite_transitions(), as_finite(whole)
    assert np.array_equal(a.enabled_mask, b.enabled_mask)
    assert all(np.array_equal(s, t) for s, t in zip(a.rows(), b.rows()))


def test_record_and_relation_check():
    A = coupled(12, time=DiscreteTime())
    system = DiscreteTimeSystem(
        lambda x, u, w: step(x, u),
        state_space=Box([-1, -1], [1, 1]),
        input_space=Box([-0.4, -0.4], [0.4, 0.4]),
    )
    record = A.as_abstraction(system)
    assert record.relation.kind == "feedback_refinement"
    assert record.guarantees[0].results == ("R-0160",)
    assert {a.name for a in A.assumptions} == {"monotone"}
    assert A.safety(Box([-0.75] * 2, [0.75] * 2)).guarantee.claim.specification == "safety"
    # sampled runs stay in the listed successors
    rng, T, P = np.random.default_rng(0), A.finite_transitions(), A.partition
    x, p = rng.uniform(-1, 1, (3000, 2)), rng.integers(9, size=3000)
    q = P.index_of(x)
    on = T.enabled_mask[q, p]
    after = P.index_of(step(x[on], A.input_points[p[on]]))
    assert on.sum() > 1000
    for a, b, c in zip(q[on], p[on], after):
        assert c in T.successors(a, b)


def test_the_list_of_transitions_is_the_relation():
    A = coupled(5)
    names = A.states + A.inputs + A.next_states
    row, col = np.nonzero(A.relation().relation.to_table(names).reshape(25 * 9, 25))
    T = A.finite_transitions()
    assert np.array_equal(np.repeat(np.arange(25 * 9), np.diff(T._ptr)), row)
    assert np.array_equal(T._idx, col)


def test_reuse_of_a_module():
    wires = {k: Wire.grid(0, 1, 8) for k in "abpq"}
    store = DecisionDiagrams(dict.fromkeys("abpq", 8))
    M = abstract_module(Module.monotone("a", "p", lambda z: z**2), wires, store)
    N = M.renamed({"a": "b", "p": "q"})
    direct = abstract_module(Module.monotone("b", "q", lambda z: z**2), wires, store)
    assert N.inputs == ("b",) and N.relation == direct.relation


def test_wrong_networks_are_refused():
    g, u = Wire.grid(-1, 1, 4), Wire(values=[0.0, 1.0])
    f = Module.monotone(["x", "u"], "x'", lambda z: z.sum(axis=1))
    wires = {"x": g, "u": u, "m": g, "n": g}
    with pytest.raises(ValueError, match="no module computes"):
        modular_abstraction([Module.monotone(["x", "m"], "x'", None)], wires, ["x"], [])
    with pytest.raises(ValueError, match="algebraic loop"):
        loop = [Module.monotone("m", "n", None), Module.monotone("n", "m", None)]
        modular_abstraction([f, *loop], wires, ["x"], ["u"])
    with pytest.raises(ValueError, match="not used"):
        modular_abstraction([f, Module.monotone("x", "m", None)], wires, ["x"], ["u"])
    with pytest.raises(ValueError, match="list of values"):
        modular_abstraction([f], {**wires, "u": g}, ["x"], ["u"])
    with pytest.raises(ValueError, match="cannot feed"):
        modular_abstraction([f, Module.monotone("x'", "m", None)], wires, ["x"], ["u"])
    with pytest.raises(ValueError, match="same output|have the output"):
        modular_abstraction([f, f], wires, ["x"], ["u"])


def test_a_step_onto_the_border_keeps_its_input():
    # x+ = 1.2 x + u from the corner -0.7 ends at -0.7000000000000001 in floating point
    u = np.linspace(-0.7, 0.7, 6)
    m = Module.monotone(["x", "u"], "x'", lambda z: 1.2 * z[:, 0] + z[:, 1])
    A = modular_abstraction([m], {"x": Wire.grid(-0.7, 0.7, 11), "u": Wire(values=u)}, ["x"], ["u"])
    c = A.safety(Box([-0.7], [0.7]))
    x = np.array([[-0.7], [0.7], [0.0]])
    assert c.contains(x).all() and not c.contains([[0.7 + 1e-6], [-0.7 - 1e-6]]).any()
    for _ in range(50):
        x = 1.2 * x + c.safe_inputs(x)[0]
        assert c.contains(x).all()


def test_an_inner_list_of_values_does_not_hide_outputs():
    # l = x on the values {0, 1} and x' = 4 l (1 - l): x = 0.4 goes to 0.96
    m = [
        Module.monotone("x", "l", lambda z: z),
        Module("l", "x'", lambda lo, hi: (4 * lo * (1 - lo), 4 * lo * (1 - lo))),
    ]
    wires = {"x": Wire.grid(0, 1, 2), "l": Wire(values=[0.0, 1.0])}
    A = modular_abstraction(m, wires, ["x"], [])
    assert A.enabled().is_false()


def test_boxes_on_an_angle_wrap_around():
    turn = Module.monotone(["t", "u"], "t'", lambda z: z.sum(axis=1))
    wires = {"t": Wire.grid(-np.pi, np.pi, 8, periodic=True), "u": Wire(values=[0, np.pi / 4])}
    A = modular_abstraction([turn], wires, ["t"], ["u"])
    q = np.pi / 4

    def cells(f, a, b):
        return np.flatnonzero(f(Box([a], [b])).to_table("t")).tolist()

    assert cells(A.cells_meeting, 3.0, 3.5) == [0, 7]
    assert cells(A.cells_meeting, np.pi, np.pi) == [0, 7]
    assert cells(A.cells_meeting, 2 * np.pi, 2 * np.pi + 0.1) == [3, 4]
    assert cells(A.cells_meeting, -np.inf, np.inf) == list(range(8))
    assert cells(A.cells_inside, 2 * q, 6 * q) == [0, 1, 6, 7]
    assert cells(A.cells_inside, 0.5, 0.5 + 2 * np.pi) == list(range(8))
    c = A.reach_avoid(Box([-3 * q], [-q]), Box([3.0], [3.5]))
    assert not c.contains([[-3.0]])[0] and c.contains([[-1.0]])[0]


def test_modules_and_systems_without_inputs():
    # x+ = a x + d with a bounded d and nothing to choose
    noise = Module((), "d", lambda lo, hi: (np.full((1, 1), -0.1), np.full((1, 1), 0.1)))
    for a, wins in ((0.5, True), (2.0, False)):
        m = [noise, Module.monotone(["x", "d"], "x'", lambda z, a=a: a * z[:, 0] + z[:, 1])]
        A = modular_abstraction(
            m, {"x": Wire.grid(-1, 1, 8), "d": Wire.grid(-0.1, 0.1, 1)}, ["x"], []
        )
        c = A.safety(Box([-1], [1]))
        x = np.array([[-0.9], [0.3]])
        assert np.array_equal(c.contains(x), [wins] * 2)
        assert np.array_equal(c.safe_inputs(x)[1], [wins] * 2)
        assert (c([0.3]) is not None) == wins
        assert A.input_points.shape == (1, 0) and A.finite_transitions().n_inputs == 1


def test_angles_next_to_the_seam():
    w = Wire.grid(-np.pi, np.pi, 8, periodic=True)
    for x in (np.nextafter(-np.pi, -10), np.nextafter(np.pi, 0), 3 * np.pi, -np.pi, 1e4 * np.pi):
        for rule in ("closed", "half_open"):
            assert w.hit([x], [x], rule, rounding=0)[0][0, w.index([x])[0]]


def test_a_listed_value_stands_for_itself_only():
    w = Wire(values=[0.0, 1000.0])
    assert not w.hit([5e-7], [5e-7], rounding=1e-9)[1][0] and w.index([5e-7])[0] == -1
    assert w.hit([0.0, 1000 + 1e-7], [0.0, 1000 + 1e-7], rounding=1e-9)[1].all()
    modules = [
        Module.monotone("y", "l", lambda z: 0 * z + 5e-7),
        Module.monotone("l", "y'", lambda z: 1e6 * z),
    ]
    wires = {"y": Wire.grid(-1, 1, 20), "l": Wire(values=[0.0, 1e6])}
    A = modular_abstraction(modules, wires, ["y"], [])
    assert not A.safety(Box([-0.1], [0.1])).contains([[0.05]])[0]  # the next state is 0.5


def test_states_next_to_a_grid_line_of_a_circle_keep_their_cell():
    t = Wire.grid(-1, 1, 2, periodic=True)
    assert t.index([-1e-17, 0.0, 2 - 1e-9]).tolist() == [0, 1, 0]


def test_functions_with_a_wrong_layout_are_refused():
    wires = {k: Wire.grid(-1, 1, 4) for k in ("x", "a", "b")}
    store = DecisionDiagrams(dict.fromkeys(wires, 4))
    for f in (lambda z: np.stack([z[:, 0], 0 * z[:, 0]]), lambda z: np.tile(z, 3)):
        for m in (
            Module.monotone("x", ("a", "b"), f),
            Module.lipschitz("x", ("a", "b"), f, [[1], [0]]),
        ):
            with pytest.raises(ValueError, match="shape"):
                abstract_module(m, wires, store)


def test_many_inputs_whose_sizes_are_no_powers_of_two():
    names = tuple("abcdefg")
    wires = {k: Wire.grid(0, 1, 5) for k in names} | {"y": Wire.grid(0, 1, 5)}
    store = DecisionDiagrams({k: 5 for k in wires}, [("y", *names)])
    M = abstract_module(Module.monotone(names, "y", lambda z: z.mean(axis=1)), wires, store)
    q = np.random.default_rng(0).integers(5, size=(200, 7))
    y = wires["y"].index((q.mean(axis=1) + 0.5) / 5)
    assert M.relation(**dict(zip(names, q.T)), y=y).all()
    assert M.nonblocking.count(names) == 5**7


# ---------------------------------------------------------------- the examples of the sources


def script():
    path = Path(__file__).resolve().parents[1] / "reproductions" / "arxiv2018_kim.py"
    spec = importlib.util.spec_from_file_location("arxiv2018_kim", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_example_with_two_states_by_counting():
    # Sec. VII of the preprint for N = 2, without decision diagrams: 32 cells around 0..31
    c = np.arange(32)

    def cells(lo, hi):  # half-open cells [i - 1/2, i + 1/2) that meet [lo, hi]
        i, first, last = c, np.floor(lo + 0.5), np.floor(hi + 0.5)
        return (i >= first[..., None]) & (i <= np.minimum(last, 31)[..., None])

    # the averages of one state are the state; l1 is their mean
    copy = cells(c - 0.5, c + 0.5).astype(float)
    mean = cells((c[:, None] + c - 1) / 2, (c[:, None] + c + 1) / 2)
    average = np.einsum("al,bm,lmk->abk", copy, copy, mean) > 0
    u = np.array([-2, -1, 1, 2])
    x, u, k = np.meshgrid(c, u, c, indexing="ij")

    def f(x, average):
        return 31 / (1 + np.exp(-0.2 * (x + u + 0.2 * (x - average) - 15.5)))

    move = cells(f(x - 0.5, k + 0.5), f(x + 0.5, k - 0.5))
    one = np.einsum("abk,aukp->abup", average, move) > 0
    two = np.einsum("abk,bvkq->abvq", average, move) > 0
    apart = np.einsum("abup,abvq->", one, two, dtype=float)
    together = np.einsum("abk,aukp,bvkq->abuvpq", average, move, move, optimize=True) > 0
    example = script().average_example
    assert example(2).n_transitions() == apart
    assert example(2, share=True).n_transitions() == together.sum() < apart


def test_the_vehicle_of_the_sources():
    # CAV 2019: the predecessor through the modules is the one of the whole relation
    kim = script()
    A = kim.dubins(n=16)
    target = Box([-0.5, -0.5, -np.inf], [0.5, 0.5, np.inf])
    c = A.reach_avoid(target)
    T = A.finite_transitions()
    goal = A.cells_inside(target).to_table(A.states).ravel()
    res = T.reach_avoid(goal, np.zeros_like(goal))
    assert np.array_equal(c.winning.to_table(A.states).ravel(), res.winning)
    assert res.winning.sum() > goal.sum() == 16 * 16
    # runs of the vehicle reach the square in the promised number of steps
    x = np.random.default_rng(0).uniform([-2, -2, -np.pi], [2, 2, np.pi], (3000, 3))
    x = x[c.contains(x)]
    left = c.steps_bound(x)
    while left.max() > 0:
        go = left > 0
        u, has = c.safe_inputs(x[go])
        assert has.all()
        v, w, t = u[:, 0], u[:, 1], x[go, 2]
        x[go] += np.stack([v * np.cos(t), v * np.sin(t), v / 1.4 * np.sin(w)], axis=1)
        now = c.steps_bound(x)
        assert np.all(now[go] <= left[go] - 1)
        left = now


# ------------------------------------------------------------------------- comparison harness


def test_harness_gives_the_cells_of_the_grid_over_everything():
    from ddma import comparison as cmp

    names = ["ddma.jacobian_image", "ddma.modular_abstraction"]
    entries = ["acc2d_l4dc", "dc_motor_pola", "jet_engine_lavaei", "lotka_volterra_2d"]
    entries += ["marine_vessel", "polynomial_samari_reach"]
    res = cmp.compare(entries, [f"{n}.{t}" for n in names for t in ("safety", "reach")])
    by = {(r.method, r.benchmark): r.metrics for r in res.ok()}
    assert len(by) == 2 * len(entries)
    for (method, entry), old in by.items():
        if method.startswith(names[0]):
            new = by[(method.replace(*names), entry)]
            for key in set(old) - {"n_samples", "points_per_cell", "runtime_s"}:
                assert new[key] == old[key], (entry, key)


def test_stored_controllers_come_back():
    from ddma.comparison._store import codecs

    A = coupled()
    x = np.random.default_rng(0).uniform(-1.1, 1.1, (500, 2))
    for c in (
        A.safety(Box([-0.75] * 2, [0.75] * 2)),
        A.reach_avoid(Box([-0.5] * 2, [0.5] * 2)),
        A.safety(Box([-0.01] * 2, [0.01] * 2)),
    ):
        codec = codecs()["modular_controller"]
        assert codec.matches(c) and c.guarantee is not None
        arrays, meta = codec.encode(c, "set")
        back = codec.decode(arrays, meta)
        assert np.array_equal(back.contains(x), c.contains(x))
        assert np.array_equal(back.steps_bound(x), c.steps_bound(x))
        for a, b in zip(back.safe_inputs(x), c.safe_inputs(x)):
            assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f")
        assert not hasattr(back, "guarantee")
        # the whole object, as the store keeps it at level "full"
        back = pickle.loads(pickle.dumps(c))
        assert np.array_equal(back.contains(x), c.contains(x))
        assert back.abstraction.n_transitions() == A.n_transitions()
        assert back.abstraction.safety(Box([-0.75] * 2, [0.75] * 2)).n_winning() == 36


def test_a_step_computed_beyond_the_border_is_refused():
    # 1.3 * (-0.3) + 0.09 is computed as -0.30000000000000004, a state in no cell (F-525)
    f = Module.monotone(["x", "u"], "x'", lambda z: 1.3 * z[:, 0] + z[:, 1])
    x = Wire.grid(-0.3, 0.3, 6)
    for rounding in (0.0, 1e-12, 1e-9):
        A = modular_abstraction(
            [f], {"x": x, "u": Wire(values=[0.09, 0.0900001])}, ["x"], ["u"], rounding=rounding
        )
        assert A.finite_transitions().enabled_mask[0].tolist() == [False, True]
    # one that ends exactly on the border is kept
    assert x.hit([-0.3, 0.25], [-0.25, 0.3])[1].all()
    assert not x.hit([np.nextafter(-0.3, -1), 0.25], [-0.25, np.nextafter(0.3, 1)])[1].any()


def test_small_and_narrow_ranges_and_rounding():
    x = Wire.grid(0, 1e-3, 10)
    f = Module.monotone(["x"], "x'", lambda z: (z + 300.0 + 2e-14) - 300.0)
    lo, hi = f.image(np.array([[0.0]]), np.array([[1e-4]]))
    assert hi[0, 0] < 1e-4 + 2e-14  # rounding has lost the small shift into the next cell
    assert x.hit(lo, hi)[0][0, :3].tolist() == [True, True, False]
    far = Wire.grid(1e9, 1e9 + 1, 4)
    assert far.index([1e9 - 1, 1e9 - 1e-7, 1e9, 1e9 + 1, 1e9 + 2]).tolist() == [-1, 0, 0, 3, -1]
    assert Wire.grid(0, 1e9, 10**6).index([-0.9, 0.0]).tolist() == [-1, 0]


def test_harness_refuses_steps_out_of_X_on_a_grid_that_sticks_out():
    from ddma import comparison as cmp

    o = {"grid": "centred_unclipped", "input_cells": 7, "max_pairs": None}
    budget = cmp.Budget(n_data=500, cells=11, n_test=200, options=o)
    for entry in ("polynomial_samari_reach", "vehicle_reach_course"):
        old, new = (
            cmp.run_method(f"ddma.{m}.reach", entry, budget).metrics
            for m in ("jacobian_image", "modular_abstraction")
        )
        for key in ("n_transitions", "representation_size"):
            assert new[key] == old[key], (entry, key)
