"""Tests of ddma.methods.linear_bisimulation (Tabuada and Pappas 2006; Tabuada 2009, Sec. 8.3)."""

from pathlib import Path

import numpy as np
import pytest

from ddma.core import read_hoa
from ddma.methods.linear_bisimulation import (
    REST,
    AdaptedSet,
    FlatCoordinates,
    Interval,
    adapted_vectors,
    bisimulation_quotient,
    synthesize,
)

I = Interval  # noqa: E741
HOA = Path(__file__).resolve().parent.parent / "reproductions" / "data" / "tabuada2006"


def vehicles():
    F = FlatCoordinates(
        np.array([[0.0, 1.0], [0.0, 0.0]]), np.array([[0.0], [1.0]]), Upsilon=[[1, 0]]
    )
    return bisimulation_quotient(F, {"S1": AdaptedSet.box({(0, 0): I.open(-0.5, 0.5)}),
                                     "S2": REST})  # fmt: skip


def ex_2_14():
    A = np.array([[2.0, 0.0, -1.0], [-1.0, -7.0, 11.0], [0.0, 4.0, 6.0]])
    B = np.array([[1.0, 2.0], [1.0, 1.0], [1.0, 1.0]])
    F = FlatCoordinates(A, B, Upsilon=[[0.0, 1.0, -1.0], [1.0, 1.0, -2.0]])
    pos, neg = I.gt(0.0), I.le(0.0)
    pairs = [(pos, pos), (pos, neg), (neg, pos), (neg, neg)]
    obs = {f"S{k + 1}": AdaptedSet.box({(0, 0): a, (1, 0): b}) for k, (a, b) in enumerate(pairs)}
    return bisimulation_quotient(F, obs)


def camera():
    F = FlatCoordinates(np.array([[1.0, 1.0], [0.0, 1.0]]), np.array([[0.5], [1.0]]),
                        Upsilon=[[1.0, -0.5]])  # fmt: skip
    a, b = I.closed(-0.5, 0.5), I.closed(3.5, 4.5)
    return bisimulation_quotient(F, {"home": AdaptedSet.box({(0, 0): a, (0, 1): a}),
                                     "pointed": AdaptedSet.box({(0, 0): b, (0, 1): b}),
                                     "elsewhere": REST})  # fmt: skip


# ----------------------------------------------------------------------------- intervals


def test_interval_constructors_and_contains():
    assert I.gt(1).contains([1.0, 1.5]).tolist() == [False, True]
    assert I.ge(1).contains([1.0, 0.5]).tolist() == [True, False]
    assert I.lt(1).contains([1.0, 0.5]).tolist() == [False, True]
    assert I.le(1).contains([1.0, 1.5]).tolist() == [True, False]
    assert I.eq(2).contains([2.0, 2.1]).tolist() == [True, False]
    assert I.open(0, 1).contains([0.0, 0.5, 1.0]).tolist() == [False, True, False]
    assert I.closed(0, 1).contains([0.0, 0.5, 1.0]).tolist() == [True, True, True]
    assert I.gt(1).endpoints() == (1.0,)
    assert str(I.closed(0, 1)) == "[0, 1]"
    with pytest.raises(ValueError):
        I(1, 0)
    with pytest.raises(ValueError):
        I.open(1, 1)
    with pytest.raises(ValueError):
        I(np.nan, 1)
    assert not I(-np.inf, 0, lo_closed=True).lo_closed  # an infinite end is open


def test_adapted_box_and_set():
    s = AdaptedSet.box({(0, 0): I.gt(0)}) | AdaptedSet.box({(0, 1): I.lt(-1)})
    assert s.coordinates() == {(0, 0), (0, 1)}
    z = np.array([[1.0, 0.0], [-1.0, -2.0], [-1.0, 0.0]])
    assert s.contains_flat(z, ((0, 0), (0, 1))).tolist() == [True, True, False]
    assert "chi[0,0]" in str(s)
    with pytest.raises(ValueError):
        AdaptedSet.box({(-1, 0): I.gt(0)})
    with pytest.raises(TypeError):
        AdaptedSet.box({(0, 0): (0, 1)})


# ----------------------------------------------------------------------------- coordinates


def test_adapted_vectors_book_example_8_12():
    A = np.array([[1, 5, 3, 4], [-2, 4, -1, 3], [0, 0, 3, 1], [2, -1, 0, 1]], float)
    B = np.array([[1, 3], [0, 2], [2, -4], [-1, 1]], float)
    C, nu = adapted_vectors(A, B)
    assert nu == (2, 2)
    assert np.allclose(144 * C, [[8, -8, 8, 24], [0, 18, 18, 36]], atol=1e-9)
    F = FlatCoordinates(A, B)  # default vectors are these
    assert F.nu == (2, 2) and np.allclose(F.Upsilon, C)
    # the shift structure (8.10): c_r^T A^l B = 0 below nu_r - 1
    for r in range(2):
        assert np.allclose(C[r] @ B, 0)


def test_adapted_vectors_rejects():
    with pytest.raises(ValueError, match="controllable"):
        adapted_vectors(np.eye(2), np.array([[1.0], [0.0]]))
    with pytest.raises(ValueError, match="independent"):
        adapted_vectors(np.eye(2), np.array([[1.0, 2.0], [1.0, 2.0]]))


def test_flat_coordinates_checks():
    A = np.array([[0.0, 1.0], [0.0, 0.0]])
    B = np.array([[0.0], [1.0]])
    F = FlatCoordinates(A, B, Upsilon=[[1.0, 0.0]])
    assert F.nu == (2,) and F.coords == ((0, 0), (0, 1))
    assert np.allclose(F.chi([[3.0, 4.0]]), [[3.0, 4.0]])
    with pytest.raises(ValueError, match="one row"):
        FlatCoordinates(A, B, Upsilon=[[1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="square"):
        FlatCoordinates(np.ones((2, 3)), B)
    with pytest.raises(ValueError, match="not adapted"):  # c^T A^l B = 0 for all l
        FlatCoordinates(np.zeros((2, 2)), B, Upsilon=[[1.0, 0.0]])


def test_printed_definition_gap_is_refused():
    # Def. 8.8 as printed holds (conditions on b_r only), (8.10) does not: refused
    A = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    B = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="singular"):
        FlatCoordinates(A, B, Upsilon=[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


# ----------------------------------------------------------------------------- quotient


def _naive_alg_2_10(Q):
    """Alg. 2.10 / 8.1 literally on the grid graph: split P' by Pre(P) until stable."""
    from ddma.methods.linear_bisimulation import _keys

    pre_key, shift_key, n_key = _keys(Q.flat, Q.shape)
    N = Q.n_grid_cells
    obs = Q.class_obs[Q.cell_class]
    blocks = [frozenset(np.flatnonzero(obs == o).tolist()) for o in np.unique(obs)]
    changed = True
    while changed:
        changed = False
        for P in list(blocks):
            has = np.zeros(n_key, bool)
            has[pre_key[list(P)]] = True
            pre = set(np.flatnonzero(has[shift_key]).tolist())
            for P2 in list(blocks):
                a = P2 & pre
                if a and a != P2:
                    blocks.remove(P2)
                    blocks += [frozenset(a), frozenset(P2 - a)]
                    changed = True
                    break
            if changed:
                break
    lab = np.zeros(N, int)
    for k, b in enumerate(blocks):
        lab[list(b)] = k
    return lab


def _same_partition(a, b):
    pairs = set(zip(a.tolist(), b.tolist()))
    return len(pairs) == len(set(a.tolist())) == len(set(b.tolist()))


@pytest.mark.parametrize("make, n", [(vehicles, 4), (ex_2_14, 8), (camera, 5)])
def test_quotient_sizes_and_coarsest(make, n):
    Q = make()
    assert Q.n_classes == n
    assert _same_partition(Q.cell_class, _naive_alg_2_10(Q))
    # observations constant on classes
    for q in range(Q.n_classes):
        assert len(set(Q.class_obs[[q]].tolist())) == 1


def test_vehicle_transitions():
    Q = vehicles()
    assert Q.n_grid_cells == 25 and Q.n_transitions == 8
    assert Q.rounds >= 1


def _states(Q, rng, k=200):
    """Random states, a third with flat coordinates exactly on cut points."""
    F = Q.flat
    z = rng.normal(scale=4.0, size=(k, len(F.coords)))
    for i, (r, _) in enumerate(F.coords):
        if len(Q.cuts[r]):
            on = rng.random(k) < 0.33
            z[on, i] = rng.choice(Q.cuts[r], size=on.sum())
    # x with Phi x = z (Phi has full row rank); add a null-space part
    x = np.linalg.lstsq(F.Phi, z.T, rcond=None)[0].T
    null = np.eye(F.n_x) - np.linalg.pinv(F.Phi) @ F.Phi
    x = x + rng.normal(size=x.shape) @ null.T
    return x


@pytest.mark.parametrize("make", [vehicles, ex_2_14, camera])
def test_bisimulation_by_sampling(make):
    Q = make()
    # states on cut points are built in floating point: read them with a tolerance
    Q = bisimulation_quotient(Q.flat, dict(zip(Q.names, Q.sets)), tol=1e-9)
    rng = np.random.default_rng(0)
    X = _states(Q, rng)
    q = Q.class_of(X)
    for x, qx in zip(X, q):
        # every successor class is reached by the chosen input (for all x of the class)
        for p in np.flatnonzero(Q.post[qx]):
            u = Q.pick_input(x, p)
            assert Q.class_of(Q.step(x, u)[None, :])[0] == p
        for p in np.flatnonzero(~Q.post[qx]):
            assert Q.input_boxes(x, p) == []
        # random inputs only reach successor classes
        U = rng.normal(scale=5.0, size=(20, Q.flat.n_u))
        succ = Q.class_of((Q.flat.A @ x)[None, :] + U @ Q.flat.B.T)
        assert np.all(Q.post[qx, succ])


def test_pick_input_raises_for_non_successor():
    Q = vehicles()
    x = np.array([0.0, 3.0])  # S11: y1 in, y2 out
    bad = int(np.flatnonzero(~Q.post[Q.class_of(x[None])[0]])[0])
    with pytest.raises(ValueError, match="not a successor"):
        Q.pick_input(x, bad)


def test_pre_example_2_14():
    Q = ex_2_14()
    s1 = np.isin(Q.cell_class, Q.classes_in("S1"))
    pre = Q.pre_cells(s1)
    reps = Q.representatives()
    assert np.array_equal(pre, reps[:, 1] > 0)  # {-x1 - 11 x2 + 5 x3 > 0}


def test_describe_and_labels():
    Q = vehicles()
    assert sum(len(Q.describe_class(q)) for q in range(Q.n_classes)) == Q.n_grid_cells
    L = Q.labels()
    assert L.inside.sum() == Q.n_classes and not np.any(L.inside & L.outside)
    T = Q.finite_transitions()
    assert T.n_states == Q.n_classes and T.n_inputs == Q.n_classes


def test_observation_errors():
    F = FlatCoordinates(
        np.array([[0.0, 1.0], [0.0, 0.0]]), np.array([[0.0], [1.0]]), Upsilon=[[1, 0]]
    )
    a = AdaptedSet.box({(0, 0): I.gt(0)})
    with pytest.raises(ValueError, match="overlaps"):
        bisimulation_quotient(F, {"a": a, "b": AdaptedSet.box({(0, 0): I.gt(-1)})})
    with pytest.raises(ValueError, match="cover"):
        bisimulation_quotient(F, {"a": a})
    with pytest.raises(ValueError, match="REST"):
        bisimulation_quotient(F, {"a": REST, "b": REST})
    with pytest.raises(ValueError, match="outside"):
        bisimulation_quotient(F, {"a": AdaptedSet.box({(0, 2): I.gt(0)}), "b": REST})
    with pytest.raises(TypeError):
        bisimulation_quotient(F, {"a": I.gt(0), "b": REST})


def test_grid_too_large(monkeypatch):
    import ddma.methods.linear_bisimulation as lb

    monkeypatch.setattr(lb, "MAX_GRID_CELLS", 10)
    with pytest.raises(ValueError, match="cells"):
        vehicles()


def test_tolerance_reads_cut_points():
    F = FlatCoordinates(
        np.array([[0.0, 1.0], [0.0, 0.0]]), np.array([[0.0], [1.0]]), Upsilon=[[1, 0]]
    )
    obs = {"a": AdaptedSet.box({(0, 0): I.ge(0)}), "b": REST}
    exact = bisimulation_quotient(F, obs, tol=0.0)
    loose = bisimulation_quotient(F, obs)  # default: 1e-9 relative
    x = np.array([[-1e-12, 0.0]])
    assert exact.names[exact.observation_of(x)[0]] == "b"
    assert loose.names[loose.observation_of(x)[0]] == "a"


# ----------------------------------------------------------------------------- control


def test_automaton_on_words():
    aut = read_hoa((HOA / "within3.hoa").read_text())
    assert aut.n_states == 4

    def run(word):
        s = 0
        for w in word:
            es = aut.step(s, frozenset({"S1"}) if w else frozenset())
            if not es:
                return False
            s = es[0].dst[0]
        return True

    assert run([0, 0, 0, 1, 0, 0, 0, 1])
    assert not run([1, 0, 0, 0, 0])


def test_synthesis_vehicles():
    Q = vehicles()
    ctrl = synthesize(Q, read_hoa((HOA / "within3.hoa").read_text()))
    assert ctrl.winning.all()
    assert ctrl.contains(np.array([[9.0, -9.0]])).all()
    s12 = Q.class_of(np.array([[0.0, 0.0]]))[0]  # both coordinates in (-1/2, 1/2)
    (box,) = Q.input_boxes([0.1, -0.2], s12)
    assert (box[0].lo, box[0].hi, box[0].lo_closed, box[0].hi_closed) == (-0.5, 0.5, False, False)
    rng = np.random.default_rng(1)
    for x0 in rng.normal(scale=6.0, size=(10, 2)):
        X, U, W = ctrl.simulate(x0, 30)
        gap = 0
        for w in W:
            gap = 0 if w == "S1" else gap + 1
            assert gap <= 3
    g = ctrl.guarantee
    assert g.status == "published"
    assert "R-0085" in g.results


def test_synthesis_rejects_unknown_proposition():
    from ddma.core.goal.automata import Acceptance, Automaton, Edge
    from ddma.core.goal.ltl import Formula

    aut = Automaton(1, ((0,),), ("nope",), 1, Acceptance("Inf", set=0),
                    (Edge(0, Formula.ap("nope"), (0,), frozenset({0})),))  # fmt: skip
    with pytest.raises(ValueError, match="observation names"):
        synthesize(vehicles(), aut)


def test_controller_outside_winning_raises():
    from ddma.core.goal.automata import Acceptance, Automaton, Edge
    from ddma.core.goal.ltl import Formula

    Q = camera()  # "always home": only home states that can stay home win
    aut = Automaton(1, ((0,),), ("home",), 1, Acceptance("Inf", set=0),
                    (Edge(0, Formula.ap("home"), (0,), frozenset({0})),))  # fmt: skip
    ctrl = synthesize(Q, aut)
    home = Q.classes_in("home")
    assert set(np.flatnonzero(ctrl.winning)) <= set(home.tolist())
    with pytest.raises(ValueError, match="winning"):
        ctrl.input(ctrl.start(), np.array([10.0, 10.0]))


def test_abstraction_record():
    Q = ex_2_14()
    ab = Q.as_abstraction()
    rel = ab.relation
    assert rel.kind == "alternating_simulation" and rel.two_sided and rel.left == "abstract"
    rng = np.random.default_rng(2)
    X = _states(Q, rng, 30)
    for x in X:
        q = rel.witness.abstract_state(x)
        assert rel.witness.contains(x, q)
        for p in np.flatnonzero(Q.post[q]):
            U = rel.interface.concrete_inputs(x, q, p)
            assert U.contains(Q.pick_input(x, p)[None, :])[0]
        # outputs agree
        assert ab.concrete.output_map(x) == ab.abstract.output_map(q)
    assert Q.guarantee.status == "published"
    assert rel.witness.to_dict()["n_classes"] == 8
    assert rel.interface.to_dict()["n_inputs"] == 8


# ----------------------------------------------------------------------------- review fixes


def test_point_targets_are_hit_with_default_tolerance():
    # single input, nu = 3; observation on a point: inputs land exactly on a cut point
    A = np.array([[0.3, 1.0, 0.2], [0.1, 0.5, 1.0], [0.7, -0.4, 0.9]])
    B = np.array([[0.0], [0.0], [1.0]])
    F = FlatCoordinates(A, B)
    assert F.nu == (3,)
    Q = bisimulation_quotient(F, {"on": AdaptedSet.box({(0, 0): I.eq(0.1)}), "off": REST})
    rng = np.random.default_rng(3)
    hits = total = 0
    for x in rng.normal(size=(100, 3)):
        q = Q.class_of(x[None])[0]
        for p in np.flatnonzero(Q.post[q]):
            total += 1
            hits += Q.class_of(Q.step(x, Q.pick_input(x, p))[None])[0] == p
    assert hits == total > 0


def test_adapted_vectors_scale_invariant():
    A = np.array([[1.0, 1.0, 0.0], [0.0, 50.0, 1.0], [0.0, 0.0, 2500.0]])
    B = np.array([[0.0], [0.0], [1.0]])  # controllable: det[b, Ab, A^2 b] = +-1
    C, nu = adapted_vectors(A, B)
    assert nu == (3,)
    FlatCoordinates(A, B)
    A2 = np.array([[1, 5, 3, 4], [-2, 4, -1, 3], [0, 0, 3, 1], [2, -1, 0, 1]], float)
    B2 = np.array([[1, 3], [0, 2], [2, -4], [-1, 1]], float)
    C2, _ = adapted_vectors(A2, B2)
    small = FlatCoordinates(A2, B2, Upsilon=1e-5 * C2)
    assert small.nu == (2, 2)


def test_larger_grid_memory():
    # 19^4 = 130,321 grid cells: the refinement keeps memory linear in the cells
    A = np.diag(np.ones(3), 1)
    B = np.array([[0.0], [0.0], [0.0], [1.0]])
    F = FlatCoordinates(A, B, Upsilon=[[1.0, 0.0, 0.0, 0.0]])
    obs = {f"o{k}": AdaptedSet.box({(0, 0): I.open(k, k + 1)}) for k in range(8)}
    obs["rest"] = REST
    Q = bisimulation_quotient(F, obs)
    assert Q.n_grid_cells == 19**4
    assert Q.n_classes == 9**4  # one class per sequence of four observations
