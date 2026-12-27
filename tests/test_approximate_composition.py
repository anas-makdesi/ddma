"""Networks of different abstractions composed with a tolerance (Saoud et al. 2021)."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from ddma.core import Box, DiscreteTimeSystem, split_system
from ddma.methods import approximate_composition as ac

RNG = np.random.default_rng
SCRIPT = runpy.run_path(
    str(Path(__file__).parents[1] / "reproductions" / "tcns2021_saoud.py"), run_name="script"
)
eye2 = np.eye(2, dtype=bool)


def from_bounds(f, lo, hi, X, cells, U, **kw):
    """The parts of x+ = f(x, u), taken apart by the derivative bounds."""
    m = np.shape(lo)[1] - len(X.lo)
    system = DiscreteTimeSystem(lambda x, u, w: f(x, u), X, Box([-3.0] * m, [3.0] * m))
    net = split_system(system, depends=np.maximum(np.abs(lo), np.abs(hi)))
    return ac.from_bounds(net, lo, hi, X, cells, U, **kw)


def random_component(rng, k, m, outputs, near, density=0.35):
    """A component with ``outputs``, reading one neighbour's outputs ``near``."""
    T = rng.random((k, m, len(near), k)) < density
    T &= (rng.random((k, m, len(near))) < 0.8)[..., None]
    return ac.TableComponent(outputs, T, (1,), near)


def random_pair(rng):
    comps = []
    for i in (0, 1):
        k = int(rng.integers(2, 5))
        W = np.sort(rng.choice(np.arange(6), size=int(rng.integers(3, 7)), replace=False))
        c = random_component(rng, k, 2, rng.integers(0, 6, k), W.astype(float))
        comps.append(ac.TableComponent(c.outputs, c.table, (1 - i,), c.internal))
    return tuple(comps)


def test_example_5_4():
    net, safe = SCRIPT["example_5_4"]()
    T = net.transitions()
    assert (T.n_states, T.n_transitions()) == (6, 6)
    for up in (True, False):
        W, _ = net.safety(safe, bottom_up=up).full()
        assert np.flatnonzero(W).tolist() == [4]  # (b, beta)
    assert net.safety(safe).n_played == 2


def test_composition_by_hand():
    """The composed successors against Def. 3.1, one by one, for both rules."""
    rng = RNG(0)
    for _ in range(40):
        comps, M = random_pair(rng), rng.integers(0, 3, 2)
        for rule in ("all", "some"):
            T = ac.Composition(comps, M, rule).transitions()
            shape = [c.n_states for c in comps]
            for q in range(T.n_states):
                x = np.unravel_index(q, shape)
                for p in range(T.n_inputs):
                    u, parts = np.unravel_index(p, (2, 2)), []
                    for i in (0, 1):
                        y = comps[1 - i].outputs[x[1 - i], 0]
                        ws = np.flatnonzero(np.abs(comps[i].internal[:, 0] - y) <= M[i])
                        rows = comps[i].table[x[i], u[i], ws]
                        on = rows.any(axis=1)
                        ok = len(ws) and (on.all() if rule == "all" else on.any())
                        parts.append(set(np.flatnonzero(rows.any(axis=0))) if ok else set())
                    want = {np.ravel_multi_index((a, b), shape) for a in parts[0] for b in parts[1]}
                    assert set(T.successors(q, p).tolist()) == want


def test_bottom_up_equals_at_once_for_every_tolerance():
    rng, some_differs, seen = RNG(1), 0, 0
    for _ in range(300):
        comps, M = random_pair(rng), rng.integers(0, 3, 2)
        safe = [rng.random(c.n_states) < 0.8 for c in comps]
        for rule in ("all", "some"):
            net = ac.Composition(comps, M, rule)
            once = net.safety(safe, bottom_up=False).full()
            up = net.safety(safe).full()
            assert np.array_equal(once[0], up[0]) and np.array_equal(once[1], up[1])
            # with the controlled components of the source (Sec. 5.3)
            C = tuple(c.restrict(c.largest_controller(s)) for c, s in zip(comps, safe))
            src = ac.Composition(C, M, rule).safety(safe, bottom_up=False).full()
            same = np.array_equal(once[0], src[0]) and np.array_equal(once[1], src[1])
            if rule == "all" or not M.any():
                assert same
            else:
                some_differs += not same
        seen += bool(once[0].any())
    assert some_differs > 0 and seen > 20


def test_theorem_4_1_needs_the_corrected_order():
    follow, zero = np.zeros((2, 1, 2, 2), bool), np.zeros((2, 1, 2, 2), bool)
    follow[:, 0, 0, 0] = follow[:, 0, 1, 1] = zero[:, 0, :, 0] = True
    one = ac.TableComponent([1.0], np.ones((1, 1, 1, 1), bool))
    S, Sh = (ac.TableComponent([0.0, 1.0], T, (1,), [0.0, 1.0]) for T in (follow, zero))
    assert ac.local_counterexample(S, Sh, eye2, mu=1.0, rule="some") is None
    assert ac.local_counterexample(S, Sh, eye2, mu=1.0) == ("move", 0, 0, 0)
    nets = ac.Composition((S, one)), ac.Composition((Sh, one), [1.0, 0.0])
    assert ac.network_counterexample(*nets, [eye2, np.ones((1, 1), bool)])[0] == "move"


def test_corrected_local_relations_compose():
    """Random components: whenever the corrected local condition holds, the networks are
    related. The condition as printed holds in cases where they are not."""
    rng, good, printed_fails = RNG(2), 0, 0
    for _ in range(6000):
        S, Sh, R, eps = [], [], [], []
        mu = int(rng.integers(0, 2))
        for i in (0, 1):
            y, yh = rng.integers(0, 3, 2), rng.integers(0, 3, 2)
            W, Wh = np.arange(3.0), np.arange(3.0)[rng.random(3) < 0.8]
            if not len(Wh):
                Wh = np.array([1.0])
            T = rng.random((2, 1, 3, 2)) < 0.5
            T[~T.any(axis=3), 0] = True
            Th = rng.random((2, 1, len(Wh), 2)) < 0.8
            S.append(ac.TableComponent(y, T, (1 - i,), W))
            Sh.append(ac.TableComponent(yh, Th, (1 - i,), Wh))
            R.append(rng.random((2, 2)) < 0.7)
            d = np.abs(y[:, None] - yh)[R[-1]]
            eps.append(float(d.max()) if d.size else 0.0)
        local = {
            rule: all(
                ac.local_counterexample(a, b, r, eps=e, mu=mu, rule=rule) is None
                for a, b, r, e in zip(S, Sh, R, eps)
            )
            for rule in ("all", "some")
        }
        if not (local["all"] or local["some"]) or not all(r.any() for r in R):
            continue
        concrete = ac.Composition(tuple(S), [0.0, 0.0])
        if local["all"]:
            good += 1
            net = ac.Composition(tuple(Sh), [mu + eps[1], mu + eps[0]])
            assert ac.network_counterexample(concrete, net, R, eps=max(eps)) is None
        if local["some"]:
            net = ac.Composition(tuple(Sh), [mu + max(eps)] * 2, "some")
            printed_fails += ac.network_counterexample(concrete, net, R, eps=max(eps)) is not None
    assert good > 50 and printed_fails > 0


def test_sequence_component_error():
    a, b, xs = 0.6, np.array([0.0, 2.0]), 1.0
    c = ac.sequence_component(a, b, 4, xs)
    assert c.error == pytest.approx(a**4 / 0.4 * max(abs(a - 1), abs(a + 1)), rel=1e-6)
    y, rng = c.outputs[:, 0], RNG(3)
    for _ in range(300):
        q, p = rng.integers(16), rng.integers(2)
        x = y[q] + rng.uniform(-1, 1) * c.error
        after = np.flatnonzero(c.table[q, p, 0])
        assert len(after) == 1 and abs(a * x + b[p] - y[after[0]]) <= c.error * (1 + 1e-9)
    # the case of the source: far from the printed 0.0016
    s = ac.sequence_component(1 - 7 / 9 / 1.6, [0.0, 5.0], 8, 10.0)
    assert s.error == pytest.approx(0.0486, abs=1e-4)


@pytest.mark.parametrize("sequences", [True, False])
def test_traffic_network(sequences):
    f, net, safe = SCRIPT["traffic"](10, 4, 10.0, sequences)
    up, once = net.safety(safe), net.safety(safe, bottom_up=False)
    assert all(np.array_equal(a, b) for a, b in zip(up.full(), once.full()))
    rng = RNG(4)
    x = rng.uniform([2, 5, 5, 5], 25, (300, 4))
    x = x[up.contains(x)]
    assert len(x) > 20
    for _ in range(25):
        u, has = up.safe_inputs(x)
        assert has.all() and np.isin(u, (0, 1)).all()
        x = f(x, u)
        assert np.all(x >= [2, 5, 5, 5]) and np.all(x <= 25)
    assert up.safe_input(np.full(4, 40.0)) is None


def nonlinear():
    A = np.array([[0.6, -0.3], [0.2, 0.5]])

    def f(x, u):
        y = np.asarray(x) @ A.T + u
        y[:, 0] += 0.2 * np.sin(3 * np.asarray(x)[:, 1])
        return y

    lo, hi = np.hstack([A, np.eye(2)]), np.hstack([A, np.eye(2)])
    lo[0, 1], hi[0, 1] = -0.9, 0.3
    return f, lo, hi


def test_cells_contain_every_successor_and_record():
    f, lo, hi = nonlinear()
    X, U = Box([-1, -1], [1, 1]), [np.linspace(-0.5, 0.5, 3)[:, None]] * 2
    net = from_bounds(f, lo, hi, X, 12, U, w_lo=-0.01, w_hi=0.01)
    T = net.transitions()

    system = DiscreteTimeSystem(
        lambda x, u, w: f(x, u) + w, X, Box([-0.5] * 2, [0.5] * 2),
        disturbance=Box([-0.01] * 2, [0.01] * 2),
    )  # fmt: skip
    a = net.as_abstraction(system)
    W, V, rng = a.relation.witness, a.relation.interface.points, RNG(5)
    tried = 0
    for _ in range(3000):
        x, p = rng.uniform(-1, 1, 2), int(rng.integers(9))
        q = W.related(x)[0]
        if len(T.successors(q, p)):
            y = f(x[None], V[p][None])[0] + rng.choice([-0.01, 0.01], 2)
            assert set(W.related(y)) <= set(T.successors(q, p).tolist())
            tried += 1
    assert tried > 500
    edge = net.components[0].edges[3]
    assert len(W.related([edge, 0.05])) == 2 and not W.contains([edge, 0.05], 0)


def test_refusals():
    one = ac.TableComponent([1.0], np.ones((1, 1, 1, 1), bool))
    with pytest.raises(ValueError, match="rule"):
        ac.Composition((one,), rule="any")
    with pytest.raises(ValueError, match="neighbour"):
        ac.Composition((ac.TableComponent([1.0], np.ones((1, 1, 1, 1), bool), (3,), [1.0]),))
    with pytest.raises(ValueError, match="shape"):
        ac.TableComponent([1.0, 2.0], np.ones((1, 1, 1, 1), bool))
    f, lo, hi = nonlinear()
    J = lo.copy()
    J[1, 2] = 1  # input 1 moves both states
    with pytest.raises(ValueError, match="one state"):
        from_bounds(f, J, J, Box([-1, -1], [1, 1]), 5, [np.zeros((1, 2))])


def test_harness_run_and_codec(tmp_path):
    from ddma import comparison as cmp

    r = cmp.compare(
        benchmarks=["traffic_ring_saoud"],
        methods=["ddma.approximate_composition.safety", "ddma.jacobian_image.safety"],
        store=str(tmp_path), raise_errors=True,
    )  # fmt: skip
    a, b = (x.metrics["safe_set_fraction"] for x in r.runs)
    assert a == b > 0.5  # the same grid and, for a linear map, the same images
    f, lo, hi = nonlinear()
    net = from_bounds(
        f, lo, hi, Box([-1, -1], [1, 1]), 12, [np.linspace(-0.5, 0.5, 3)[:, None]] * 2
    )
    g = net.safety([np.ones(12, bool)] * 2)
    codecs = cmp.codecs()
    codec = next(
        c for c in (codecs.values() if hasattr(codecs, "values") else codecs)
        if c.name == "network_cells"
    )  # fmt: skip
    d = codec.decode(*codec.encode(g, "set"))
    x = RNG(6).uniform(-1.1, 1.1, (200, 2))
    assert g.winning.any() and np.array_equal(g.contains(x), d.contains(x))
    assert np.array_equal(g.safe_inputs(x)[0], d.safe_inputs(x)[0], equal_nan=True)


def names(guarantee, certified=None):
    return [a.name for a in guarantee.assumptions if certified in (None, a.certified)]


def test_the_guarantee_names_what_it_rests_on():
    A = np.array([[0.3, 2.0], [0.0, 0.9]])
    J, U = np.hstack([A, np.eye(2)]), np.linspace(-1, 1, 5)[:, None]

    def make(**kw):
        return from_bounds(lambda x, u: x @ A.T + u, J, J, Box([-1, -1], [1, 1]), 5, [U, U], **kw)

    net, safe = make(), [np.ones(5, bool)] * 2
    good = net.safety(safe).guarantee
    assert names(good, False) == ["rounding"] and "derivative_bounds" in names(good)
    # tolerance 0 is smaller than the error of the neighbour's cells: claimed states leave
    bad = ac.Composition(net.components, [0, 0], u_index=net.u_index).safety(safe)
    assert "tolerance" in names(bad.guarantee, False)
    x = RNG(0).uniform(-1, 1, (2000, 2))
    x = x[bad.contains(x)]
    assert (np.abs(x @ A.T + bad.control(x)).max(axis=1) > 1).any()
    noisy = make(w_lo=-0.01, w_hi=0.01, certified=False).safety(safe).guarantee
    assert names(noisy).count("disturbance") == 2 and "derivative_bounds" in names(noisy, False)
    with pytest.raises(ValueError, match="disturbance"):
        make(w_lo=1.9, w_hi=0)
    # a table is the caller's claim, and its own internal error widens the default tolerance
    T = np.ones((1, 1, 1, 1), bool)
    a, b = ac.TableComponent([0.0], T, error=0.2), None
    b = ac.TableComponent([0.0], T, (0,), [0.0], internal_error=0.1)
    c = ac.Composition((a, b))
    assert np.allclose(c.tolerance[1], 0.3)
    assert "component_relation" in [h.name for h in c.assumptions() if not h.certified]


def test_sequences_with_default_inputs():
    c = ac.sequence_component(0.5, [0.0, 1.0], 3, 0.0)
    g = ac.Composition((c,)).safety([np.ones(8, bool)])
    u, has = g.safe_inputs([[0.5], [90.0]])
    assert has.tolist() == [True, False] and u[0] == g.safe_input([0.5])
    assert "component_relation" not in names(g.guarantee)


def test_codec_keeps_the_assumptions():
    from ddma.methods import approximate_composition_recipe as recipe

    J = np.array([[0.5, 0.1, 1.0, 0.0], [0.1, 0.5, 0.0, 1.0]])
    U = np.linspace(-1, 1, 3)[:, None]
    net = from_bounds(
        lambda x, u: x @ J[:, :2].T + u, J, J, Box([-1, -1], [1, 1]), 4, [U, U], w_lo=-0.1, w_hi=0.1
    )
    g = net.safety([np.ones(4, bool)] * 2)
    arrays, meta = recipe._encode(g, "full")
    back = recipe._decode(arrays, json.loads(json.dumps(meta)))
    assert back.guarantee.to_dict() == g.guarantee.to_dict()


def test_a_wide_tolerance_does_not_leave_the_box_of_the_bounds():
    """The derivative bounds hold on the box only: the map turns down beyond x_2 = 1."""

    def f(x, u):
        z = x[:, 1]
        y = np.where(z <= 1, 0.9 * z, 0.9 - 5 * (z - 1))
        return np.stack([y + 0 * u[:, 0], 0 * z + 0.99], axis=1)

    J = np.array([[0.0, 0.9, 0, 0], [0, 0, 0, 0]])
    zero = np.zeros((1, 1))
    net = from_bounds(f, J, J, Box([-1, -1], [1, 1]), 4, [zero, np.zeros((1, 1))])
    safe = [net.components[0].edges[1:] <= 0.5, np.ones(4, bool)]
    for tol in (None, [0.35, 0.35]):
        g = ac.Composition(net.components, tol, u_index=net.u_index).safety(safe)
        assert not g.contains([[0.0, 0.99]])[0]


def test_assumptions_are_merged_by_content_and_stored_in_full():
    from ddma.core import Assumption
    from ddma.methods import approximate_composition_recipe as recipe

    J = np.array([[0.5, 0.1, 1.0, 0.0], [0.1, 0.5, 0.0, 1.0]])
    U = np.linspace(-1, 1, 3)
    net = from_bounds(lambda x, u: x @ J[:, :2].T + u, J, J, Box([-1, -1], [1, 1]), 4, [U, U])
    assert names(net.safety([np.ones(4, bool)] * 2).guarantee).count("derivative_bounds") == 1
    guess = Assumption(
        "guess",
        origin="estimated",
        confidence=0.9,
        violation=0.1,
        parameters={"a": np.array([1.0, 2.0]), "n": np.int64(3)},
    )
    c = ac.CellComponent(
        -1.0, 1.0, 2, lambda a, b, u, v, w: (a / 2, b / 2), [0.0, 1.0], (), (guess,)
    )
    g = ac.Composition((c,), u_index=((0,),)).safety([np.ones(2, bool)])
    assert g.safe_inputs([[0.5]])[0].shape == (1, 1)
    arrays, meta = recipe._encode(g, "full")
    back = recipe._decode(arrays, json.loads(json.dumps(meta)))
    assert back.guarantee.to_dict() == g.guarantee.to_dict()
    odd = ac.TableComponent([0.0], np.ones((1, 2, 1, 1), bool))
    assert odd.inputs.shape == (2, 1)


def test_unused_states_and_inputs_take_values_in_their_sets():
    """A derivative that is zero on the box says nothing about the map at 0 outside of it."""

    def f(x, u):
        return np.stack([0.5 * x[:, 0] + np.clip(x[:, 1], 0, 1), 0 * x[:, 1] + 2.5], axis=1)

    J = np.array([[0.5, 0.0, 0, 0], [0, 0, 0, 0]])
    one = np.zeros((1, 1))
    net = from_bounds(f, J, J, Box([-1, 2], [1, 3]), 4, [one, one])
    assert not net.safety([np.ones(4, bool)] * 2).contains([[0.9, 2.5]])[0]

    def h(x, u):
        return np.stack([0.5 * x[:, 0] + np.clip(u[:, 1], 0, 1), u[:, 1] - 2.5], axis=1)

    J = np.array([[0.5, 0.0, 0, 0], [0, 0, 0, 1.0]])
    net = from_bounds(h, J, J, Box([-1, -1], [1, 1]), 4, [one, np.array([[2.0], [3.0]])])
    assert not net.safety([np.ones(4, bool)] * 2).contains([[0.9, 0.0]])[0]


def test_cells_of_a_wired_network_with_input_points():
    from ddma.core import FiniteSet, interconnect

    p = DiscreteTimeSystem(
        lambda x, u, w: 0.5 * x + u, Box([-1], [1]), FiniteSet([[0.0], [0.5]])
    )  # fmt: skip
    J = np.hstack([0.5 * np.eye(2), np.eye(2)])
    c = ac.cell_component(interconnect([p, p]), J, J, 0, -1, 1, 5, [[0.0], [0.5]])
    assert c.n_states == 5 and c.n_inputs == 2


def test_choice_among_internal_inputs_without_neighbours_is_not_certified():
    T = np.zeros((2, 1, 2, 2), bool)
    T[0, 0, 0, 1] = T[1, 0, :, 1] = True
    c = ac.TableComponent([0.0, 1.0], T, (), np.zeros((2, 0)))
    for rule, open_ in (("all", False), ("some", True)):
        a = ac.Composition((c,), rule=rule).assumptions()
        assert ("order_of_choices" in [h.name for h in a if not h.certified]) == open_
