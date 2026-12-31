"""The shared finite contract (ddma.core.finite_model.finite): every form gives the same sets as the
explicit table and the textbook fixed points, and the synthesis functions read it."""

import numpy as np
import pytest

from ddma import compiled_backend_available, generalized_buchi, reach_avoid, safety
from ddma.core import (
    DeterministicTransitions,
    ExplicitTransitions,
    FiniteDynamics,
    FiniteTransitions,
    GridFiniteSystem,
    IndexBoxTransitions,
    LazyIndexBoxTransitions,
    OnDemandTransitions,
    as_finite,
    has,
)
from ddma.synthesis.omega import _successors

BACKENDS = ["numpy"] + (["cpp"] if compiled_backend_available() else [])


def random_boxes(rng, shape, n_inputs, parts=0, p_enabled=0.85):
    """Index boxes (optionally L = parts boxes per pair) on a product numbering."""
    sh = np.array(shape)
    n = len(shape)
    nq = int(np.prod(shape))
    sub = np.stack(np.unravel_index(np.arange(nq), shape), axis=1)[:, None, :]
    L = max(parts, 1)
    first = sub[:, :, None, :] + rng.integers(-2, 3, size=(nq, n_inputs, L, n))
    last = first + rng.integers(0, 3, size=first.shape)
    inside = np.all((first >= 0) & (last < sh), axis=(2, 3))
    en = inside & (rng.random((nq, n_inputs)) < p_enabled)
    first = np.where(en[..., None, None], first, 0).astype(np.int32)
    last = np.where(en[..., None, None], last, 0).astype(np.int32)
    hull_f, hull_l = first.min(axis=2), last.max(axis=2)
    if parts:
        return IndexBoxTransitions(shape, en, hull_f, hull_l, first, last)
    return IndexBoxTransitions(shape, en, hull_f, hull_l)


def explicit_of(T):
    ptr, idx = T.rows("numpy")
    return ExplicitTransitions(T.enabled_mask, ptr, idx)


def textbook_safety(T, safe):
    W = safe.copy()
    while True:
        good = T.all_in(W, "numpy")
        Wn = W & good.any(axis=1)
        if np.array_equal(Wn, W):
            return W, good & W[:, None]
        W = Wn


def textbook_reach(T, target, avoid):
    R = target & ~avoid
    value = np.where(R, 0.0, np.inf)
    allowed = np.zeros(T.enabled_mask.shape, bool)
    k = 0
    while True:
        k += 1
        good = T.all_in(R, "numpy")
        new = ~R & ~avoid & good.any(axis=1)
        if not new.any():
            return R, value, allowed
        allowed[new] = good[new]
        value[new] = k
        R = R | new


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("parts", [0, 2])
@pytest.mark.parametrize("shape", [(17,), (7, 6), (4, 5, 3)])
def test_index_boxes_match_explicit_table(shape, parts, backend):
    rng = np.random.default_rng(len(shape) * 10 + parts)
    for _ in range(4):
        T = random_boxes(rng, shape, 4, parts)
        E = explicit_of(T)
        nq = T.n_states
        assert T.n_transitions() == E.n_transitions()
        for q in range(0, nq, 3):
            for p in range(4):
                assert np.array_equal(T.successors(q, p), np.sort(E.successors(q, p)))
        safe = rng.random(nq) < 0.8
        W, allowed = textbook_safety(E, safe)
        for S in (T, E):
            r = S.safety(safe, backend=backend)
            assert np.array_equal(r.winning, W)
            assert np.array_equal(r.allowed, allowed)
            assert np.array_equal(S.all_in(safe, backend), E.all_in(safe))
        target = rng.random(nq) < 0.15
        avoid = (rng.random(nq) < 0.1) & ~target
        R, value, allowed = textbook_reach(E, target, avoid)
        for S in (T, E):
            r = S.reach_avoid(target, avoid, backend=backend)
            assert np.array_equal(r.winning, R)
            assert np.array_equal(r.value, value)
            assert np.array_equal(r.allowed, allowed)


def test_rows_backends_agree():
    rng = np.random.default_rng(3)
    for parts in (0, 3):
        T = random_boxes(rng, (6, 5), 3, parts)
        p1, i1 = T.rows("numpy")
        for b in BACKENDS:
            p2, i2 = T.rows(b)
            assert np.array_equal(p1, p2) and np.array_equal(i1, i2)


def test_union_versus_hull_of_a_grid_abstraction():
    """``as_finite`` reads a union of boxes exactly or as its hull (exact by default,
    decision F-60; the object's own ``successor_sets`` is the default reading)."""
    rng = np.random.default_rng(5)
    T = random_boxes(rng, (6, 6), 3, parts=2)

    class Grid:  # a duck-typed grid abstraction
        class X:
            shape = (6, 6)

    g = Grid()
    g.enabled, g.first, g.last = T.enabled_mask, T.first, T.last
    g.parts_first, g.parts_last = T.parts_first, T.parts_last
    assert as_finite(g, "union").parts_first is not None
    assert as_finite(g, "hull").parts_first is None
    hull, union = as_finite(g, "hull"), as_finite(g, "union")
    for q, p in zip(*np.nonzero(T.enabled_mask)):
        assert set(union.successors(q, p)) <= set(hull.successors(q, p))
    # a smaller successor set can only enlarge the winning set (sound either way)
    safe = rng.random(36) < 0.85
    assert np.all(hull.safety(safe).winning <= union.safety(safe).winning)
    assert as_finite(g).parts_first is not None  # default: the exact union
    g.successor_sets = "hull"
    assert as_finite(g).parts_first is None  # the object's own choice
    assert as_finite(g, "union").parts_first is not None  # an explicit reading wins
    with pytest.raises(ValueError):
        as_finite(g, "exact")


def test_deterministic_and_validation():
    S = np.array([[1, -1], [2, 0], [-1, -1], [0, 3]])
    D = DeterministicTransitions(S)
    assert D.n_states == 4 and D.n_inputs == 2
    assert np.array_equal(D.enabled_mask, S >= 0)
    assert list(D.successors(1, 0)) == [2] and D.successors(0, 1).size == 0
    D.validate()
    E = explicit_of(D)
    safe = np.array([True, True, False, True])
    assert np.array_equal(D.all_in(safe), E.all_in(safe))
    r = D.safety(safe)
    assert np.array_equal(r.winning, safe) and r.iterations == 1
    # a chain 0 -> 1 -> 2 (blocking) loses one state per round, plus the round that stops
    r = DeterministicTransitions([[1], [2], [-1]]).safety(np.ones(3, bool))
    assert not r.winning.any() and r.iterations == 4
    # the convention: an enabled pair needs a successor
    with pytest.raises(ValueError, match="no successor"):
        ExplicitTransitions([[True, False]], [0, 0, 0], [])
    with pytest.raises(ValueError):
        ExplicitTransitions([[True]], [0, 1], [5])


def test_capability_and_any_numbering():
    """The contract is the FiniteDynamics capability; states need no geometry."""
    D = DeterministicTransitions([[1], [0]])
    assert isinstance(D, FiniteTransitions) and has(D, FiniteDynamics)
    assert list(D.enabled(0)) == [0]
    # synthesis functions accept a bare contract object
    c = safety(D, np.array([True, True]))
    assert c.domain.all()
    c = reach_avoid(D, np.array([False, True]))
    assert list(c.value) == [1.0, 0.0]
    g = generalized_buchi(D, np.array([[True, False]]))
    assert g.domain.all()


def test_lazy_matches_eager():
    rng = np.random.default_rng(11)
    T = random_boxes(rng, (8, 7), 5)

    class Source:
        def __init__(self, T):
            self.T, self.calls = T, 0

        def pair_boxes(self, Q, P):
            self.calls += np.size(Q)
            Q, P = np.asarray(Q), np.asarray(P)
            return self.T.enabled_mask[Q, P], self.T.first[Q, P], self.T.last[Q, P]

    src = Source(T)
    Lz = LazyIndexBoxTransitions(src, T.shape, T.n_inputs)
    assert not Lz.explicit
    safe = rng.random(T.n_states) < 0.8
    r = Lz.safety(safe)
    e = T.safety(safe, backend="numpy")
    assert np.array_equal(r.winning, e.winning) and r.allowed is None
    full = np.ones(T.n_states, bool)  # a safe set with a nonempty winning set
    r, e = Lz.safety(full), T.safety(full, backend="numpy")
    assert r.winning.any() and np.array_equal(r.winning, e.winning)
    for q in np.flatnonzero(r.winning):
        assert np.array_equal(Lz.all_in_row(q, r.winning, cache={}), e.allowed[q])
    assert np.array_equal(Lz.enabled_mask, T.enabled_mask)
    assert np.array_equal(Lz.all_in(safe), T.all_in(safe, "numpy"))
    assert np.array_equal(Lz.successors(3, 1), T.successors(3, 1))
    # reach-avoid on demand: a shift on a 2-D grid (input p moves the first index by
    # p - 2, with an uncertainty of one cell), so that many states are won in many rounds
    sh = (12, 3)
    q = np.stack(np.unravel_index(np.arange(36), sh), axis=1)
    f = q[:, None, :] + np.array([[k - 2, 0] for k in range(5)])[None]
    la = f + np.array([1, 0])
    en = (f[..., 0] >= 0) & (la[..., 0] < 12)
    f, la = np.where(en[..., None], f, 0), np.where(en[..., None], la, 0)
    T = IndexBoxTransitions(sh, en, f.astype(np.int32), la.astype(np.int32))
    Lz = LazyIndexBoxTransitions(Source(T), sh, 5)
    target = np.zeros(36, bool)
    target[:6] = True  # rows 0 and 1 of the first index
    avoid = np.zeros(36, bool)
    avoid[6 * 3 + 1] = True
    rl, re = Lz.reach_avoid(target, avoid), T.reach_avoid(target, avoid, backend="numpy")
    assert rl.winning.sum() > target.sum()
    assert np.array_equal(rl.winning, re.winning) and np.array_equal(rl.value, re.value)
    assert np.array_equal(rl.allowed, re.allowed) and rl.iterations == re.iterations


def test_grid_finite_system_reads_the_contract():
    rng = np.random.default_rng(2)
    T = random_boxes(rng, (5, 4), 3)

    class Grid:
        class X:
            shape = (5, 4)
            n_cells = 20

        class U:
            n_cells = 3

    g = Grid()
    g.enabled, g.first, g.last = T.enabled_mask, T.first, T.last
    g.n_inputs = 3
    G = GridFiniteSystem(abstraction=g)
    for q in range(20):
        assert np.array_equal(G.enabled(q), T.enabled(q))
        for p in range(3):
            assert np.array_equal(G.successors(q, p), T.successors(q, p))
    assert isinstance(as_finite(G), IndexBoxTransitions)


def test_product_game_rows_from_any_contract():
    D = DeterministicTransitions([[1, -1], [0, 1]])
    ptr, idx = _successors(D)
    assert list(ptr) == [0, 1, 1, 2, 3] and list(idx) == [1, 0, 1]


def test_as_finite_rejects_other_objects():
    with pytest.raises(TypeError):
        as_finite(object())


def test_controllers_on_one_contract_object_do_not_share_work():
    """Review finding: cached tables belong to the controller, not to the shared object."""
    from ddma import safety_horizon

    en = np.ones((5, 2), bool)
    en[4, 0] = False
    f = np.stack([np.minimum(np.arange(5) + 1, 4), np.arange(5)], axis=1)[..., None]
    T = IndexBoxTransitions((5,), en, f, f)
    h1 = safety_horizon(T, np.ones((2, 5), bool))
    assert list(h1.allowed_row(1, 0)) == [True, True]
    s2 = np.ones((2, 5), bool)
    s2[1, 2] = False
    h2 = safety_horizon(T, s2)
    assert list(h2.allowed_row(1, 0)) == [False, True]
    assert list(h1.allowed_row(1, 0)) == [True, True]
    # the last step allows every enabled input, also on a bare contract object
    D = DeterministicTransitions([[1, -1], [0, 1]])
    h = safety_horizon(D, np.ones((3, 2), bool))
    assert list(h.allowed_row(0, 2)) == [True, False]


def test_successor_sets_is_honoured_for_contract_objects():
    rng = np.random.default_rng(8)
    T = random_boxes(rng, (5, 5), 2, parts=2)
    assert as_finite(T, "union") is T
    H = as_finite(T, "hull")
    assert H.parts_first is None and np.array_equal(H.first, T.first)


def test_controller_without_geometry_is_symbolic_only():
    D = DeterministicTransitions([[1], [0]])
    c = safety(D, np.array([True, True]))
    assert c.allowed_inputs(0).tolist() == [0]
    for call in (lambda: c(np.zeros(1)), lambda: c.guarantee, lambda: c.domain_grid()):
        with pytest.raises(TypeError, match="symbolic level"):
            call()


def test_kept_parts_are_not_read_as_hull():
    rng = np.random.default_rng(9)
    T = random_boxes(rng, (5, 5), 2, parts=2)
    K = IndexBoxTransitions(T.shape, T.enabled_arr, T.first, T.last, T.parts_first,
                            T.parts_last, keep_parts=True)  # fmt: skip
    assert as_finite(K, "hull") is K
    safe = rng.random(25) < 0.9
    assert np.array_equal(safety(K, safe).domain, K.safety(safe).winning)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_on_demand_form_gives_the_same_sets(seed):
    """A successor function evaluated on demand (no table) gives the same safety,
    reach-avoid, generalized Büchi and finite-horizon sets as the explicit table, and the
    solvers evaluate only pairs of states they still need."""
    from ddma import safety_horizon

    rng = np.random.default_rng(seed)
    nq, npi = 40, 4
    succ = {}
    for q in range(nq):
        for p in range(npi):
            if rng.random() < 0.85:
                c = int(rng.integers(0, nq))
                succ[q, p] = np.unique(np.clip(c + rng.integers(-1, 2, size=2), 0, nq - 1))
    for p in range(npi):  # state 7 has no enabled input
        succ.pop((7, p), None)
    en = np.zeros((nq, npi), bool)
    lens = np.zeros(nq * npi, np.int64)
    rows = []
    for (q, p), s in sorted(succ.items()):
        en[q, p] = True
        lens[q * npi + p] = s.size
    for i in range(nq * npi):
        if lens[i]:
            rows.append(succ[divmod(i, npi)])
    E = ExplicitTransitions(en, np.concatenate([[0], np.cumsum(lens)]), np.concatenate(rows))
    calls = []

    def post(q, p):
        calls.append(q)
        return succ.get((q, p), np.zeros(0, np.intp))

    D = OnDemandTransitions(nq, npi, post)
    assert not D.explicit
    safe = rng.random(nq) < 0.8
    assert np.array_equal(D.pre(safe), E.pre(safe))
    assert np.array_equal(D.pre(safe), E.all_in(safe).any(axis=1))
    calls.clear()
    a, b = D.safety(safe), E.safety(safe)
    assert np.array_equal(a.winning, b.winning) and np.array_equal(a.allowed, b.allowed)
    assert set(calls) <= set(np.flatnonzero(safe))  # states outside safe never evaluated
    target = rng.random(nq) < 0.2
    avoid = ~target & (rng.random(nq) < 0.1)
    a, b = D.reach_avoid(target, avoid), E.reach_avoid(target, avoid)
    assert np.array_equal(a.winning, b.winning) and np.array_equal(a.value, b.value)
    assert np.array_equal(a.allowed, b.allowed) and a.iterations == b.iterations
    assert b.winning.sum() > (target & ~avoid).sum()  # states won beyond the target
    c = E.reach_avoid_rounds(target, avoid)  # the rounds form equals the worklist form
    assert np.array_equal(c.winning, b.winning) and np.array_equal(c.allowed, b.allowed)
    ga, gb = generalized_buchi(D, [target], safe), generalized_buchi(E, [target], safe)
    assert np.array_equal(ga.domain, gb.domain) and np.array_equal(ga.stay, gb.stay)
    S = np.stack([safe] * 4)
    assert np.array_equal(safety_horizon(D, S).domains, safety_horizon(E, S).domains)
    assert np.array_equal(D.enabled_mask, en) and np.array_equal(D.rows()[1], E.rows()[1])
    with pytest.raises(ValueError, match="outside"):
        OnDemandTransitions(2, 1, lambda q, p: [5]).successors(0, 0)
    with pytest.raises(ValueError, match="integer"):
        OnDemandTransitions(2, 1, lambda q, p: np.array([True, False])).successors(0, 0)
    # the solvers on a set Z evaluate only states of Z; a state with no enabled input is
    # evaluated once by reach-avoid, not in every round
    calls.clear()
    D.all_in_among(safe, safe)
    assert set(calls) <= set(np.flatnonzero(safe))
    target[7] = avoid[7] = False
    dead = np.flatnonzero(~en.any(axis=1) & ~target & ~avoid)
    assert 7 in dead
    calls.clear()
    OnDemandTransitions(nq, npi, post).reach_avoid(target, avoid)  # no mask known yet
    for q in dead:
        assert calls.count(q) == npi

    # a form with explicit = False that answers only all_in_rows never lists its table
    class RowsOnly(FiniteTransitions):
        explicit = False
        n_states, n_inputs = nq, npi

        @property
        def enabled_mask(self):
            return en

        def all_in_rows(self, states, W, backend="auto"):
            return E.all_in(W)[np.asarray(states)]

        def rows(self, backend="auto"):
            raise AssertionError("listed the table")

    R = RowsOnly()
    assert np.array_equal(R.all_in(safe), E.all_in(safe))
    assert np.array_equal(generalized_buchi(R, [target], safe).domain, gb.domain)
