"""Progress facts (core change CR-2, requirement 5): reach-avoid and generalized Büchi
under facts "no run stays for ever in G using only inputs of V", the two ways a fact is
made (computed from an increment bound, declared and tested on samples), and the
cruise-control example of TAC 2024 (makdesi2024datadriven, Sec. V-B, eq. (38))."""

import numpy as np
import pytest

from ddma import generalized_buchi, reach_avoid
from ddma.benchmarks import acc3d_tac as acc
from ddma.core import (
    Box,
    ExplicitTransitions,
    OnDemandTransitions,
    ProgressFact,
    affine_increment_bound,
    as_finite,
    declare_progress,
    progress_from_increment_bound,
)
from ddma.methods.symbolic import build_box_abstraction


def explicit(succ, nq, npi):
    """ExplicitTransitions from a dict (q, p) -> successor list."""
    en = np.zeros((nq, npi), bool)
    lens = np.zeros(nq * npi, np.int64)
    rows = []
    for (q, p), s in sorted(succ.items()):
        en[q, p] = True
        lens[q * npi + p] = len(s)
        rows.append(np.asarray(s, np.int64))
    return ExplicitTransitions(en, np.concatenate([[0], np.cumsum(lens)]), np.concatenate(rows))


def fact(states, inputs, n_states, n_inputs):
    s = np.zeros(n_states, bool)
    s[list(states)] = True
    v = np.zeros(n_inputs, bool)
    v[list(inputs)] = True
    return ProgressFact(s, v, "computed", True)


def test_self_loops_are_resolved_by_a_fact():
    """A chain 0 <- 1 <- 2 <- 3 where every move may also stay put: without a fact only
    the target wins; with the fact "no run stays in {1, 2, 3} for ever" every state wins."""
    succ = {(q, 0): [q - 1, q] for q in range(1, 4)}
    succ[0, 0] = [0]
    T = explicit(succ, 4, 1)
    target = np.array([True, False, False, False])
    plain = T.reach_avoid(target)
    assert plain.winning.tolist() == [True, False, False, False]
    f = fact({1, 2, 3}, {0}, 4, 1)
    r = T.reach_avoid(target, progress=[f])
    assert r.winning.all() and r.group.tolist() == [-1, 0, 0, 0]
    assert r.value.tolist() == [0, 1, 1, 1] and r.allowed[1:, 0].all()
    assert r.progress == (f,)
    assert T.reach_avoid(target, progress=f).winning.all()  # a single fact is accepted
    # a fact that the abstraction contradicts (input 1 keeps every state where it is) is
    # refused instead of winning vacuously; the fact on input 0 still applies
    T2 = explicit({**succ, (1, 1): [1], (2, 1): [2], (3, 1): [3], (0, 1): [0]}, 4, 2)
    with pytest.raises(ValueError, match="contradicts"):
        T2.reach_avoid(target, progress=[fact({1, 2, 3}, {1}, 4, 2)])
    assert T2.reach_avoid(target, progress=[fact({1, 2, 3}, {0}, 4, 2)]).winning.all()
    avoid = np.array([False, False, True, False])
    r = T.reach_avoid(target, avoid, progress=[f])
    assert r.winning.tolist() == [True, True, False, False]
    # facts are used only when passed, never from the form's slot
    T.progress = (f,)
    assert T.reach_avoid(target).winning.sum() == 1


def test_affine_bound_with_a_vector_b_and_refusals_on_grids():
    bound = affine_increment_bound([1.0, 0.0], [[1.0, 0.1], [0.0, 1.0]], B=[0.0, 0.1])
    lo, hi = np.array([[0.0, 1.0]]), np.array([[1.0, 2.0]])
    assert np.allclose(bound(lo, hi, np.array([[0.0]]), np.array([[1.0]])), [0.2])
    a = _acc_abstraction((3, 3, 3))
    V = np.ones(a.n_inputs, bool)
    with pytest.raises(ValueError, match="at least one"):
        progress_from_increment_bound(a, np.zeros(a.n_states, bool), V, bound, 0.5)
    a.periodic = (0,)
    with pytest.raises(TypeError, match="periodic"):
        progress_from_increment_bound(a, np.ones(a.n_states, bool), V, bound, 0.5)


def test_wrong_sizes_and_bad_facts_are_refused():
    with pytest.raises(ValueError, match="at least one"):
        ProgressFact(np.zeros(3, bool), np.ones(1, bool), "computed", True)
    with pytest.raises(ValueError, match="never certified"):
        ProgressFact(np.ones(3, bool), np.ones(1, bool), "declared", True)
    with pytest.raises(ValueError, match="origin"):
        ProgressFact(np.ones(3, bool), np.ones(1, bool), "guessed", False)
    T = explicit({(0, 0): [0], (1, 0): [0]}, 2, 1)
    with pytest.raises(ValueError, match="system has"):
        T.reach_avoid([True, False], progress=[fact({0}, {0}, 3, 1)])


def _check_ranks(T, r, target, avoid, facts):
    """Soundness invariant of reach-avoid under progress facts: every allowed input of a
    won state leads only to won states of smaller value, or of the same value and the same
    fact, with the state in the fact's set and the input among its inputs; avoid is never
    won. Then a run either lowers its value or stays in one fact's set with that fact's
    inputs, which the fact excludes for ever, so it reaches the target."""
    won = r.winning if hasattr(r, "winning") else r.domain
    assert not (won & avoid).any()
    for q in np.flatnonzero(won & ~(target & ~avoid)):
        ps = np.flatnonzero(r.allowed[q])
        assert ps.size
        for p in ps:
            s = T.successors(q, p)
            assert s.size and won[s].all()
            same = r.value[s] == r.value[q]
            assert np.all(r.value[s] <= r.value[q])
            if same.any():
                j = r.group[q]
                assert j >= 0 and facts[j].inputs[p]
                assert np.all(r.group[s[same]] == j) and facts[j].states[s[same]].all()
    assert np.all(r.allowed[~won] == False)  # noqa: E712


def _lfp(T, target, avoid, facts):
    """Least fixed point of Z -> Z u ((Pre(Z) u U_j Y_j(Z)) \\ A), every fact at once."""
    Z = target & ~avoid
    while True:
        new = Z | (T.pre(Z) & ~avoid)
        for f in facts:
            new |= T.progress_set(f, Z, avoid)[0]
        if np.array_equal(new, Z):
            return Z
        Z = new


@pytest.mark.parametrize("seed", range(12))
def test_random_systems_ranks_sound_and_fixed_point_least(seed):
    rng = np.random.default_rng(seed)
    nq, npi = 30, 3
    succ = {}
    for q in range(nq):
        for p in range(npi):
            if rng.random() < 0.9:
                k = int(rng.integers(1, 4))
                loop = {q} if rng.random() < 0.5 else set()
                succ[q, p] = sorted(set(rng.integers(0, nq, k).tolist()) | loop)
    T = explicit(succ, nq, npi)
    target = rng.random(nq) < 0.15
    avoid = ~target & (rng.random(nq) < 0.1)
    facts = []
    for _ in range(int(rng.integers(1, 4))):
        s = rng.random(nq) < 0.5
        v = rng.random(npi) < 0.6
        if s.any() and v.any():
            f = ProgressFact(s, v, "computed", True)
            S = T.progress_set(f, np.zeros(nq, bool))[0]
            if S.any():  # contradicted by the abstraction: refused
                with pytest.raises(ValueError, match="contradicts"):
                    T.check_progress(f)
                continue
            facts.append(f)
    r = T.reach_avoid(target, avoid, progress=facts)
    plain = T.reach_avoid(target, avoid)
    assert np.all(plain.winning <= r.winning)  # facts can only help
    _check_ranks(T, r, target, avoid, facts)
    assert np.array_equal(r.winning, _lfp(T, target, avoid, facts))
    # the same game on demand, and generalized Büchi with the facts
    D = OnDemandTransitions(nq, npi, lambda q, p: succ.get((q, p), []))
    rd = D.reach_avoid(target, avoid, progress=facts)
    assert np.array_equal(rd.winning, r.winning) and np.array_equal(rd.allowed, r.allowed)
    gb = generalized_buchi(T, [target], ~avoid, progress=facts)
    gb0 = generalized_buchi(T, [target], ~avoid)
    assert np.all(gb0.domain <= gb.domain) and gb.progress == tuple(facts)
    for c in gb.reach:
        _check_ranks(as_finite(T), c, gb.goal[0], ~gb.domain, facts)


# ---------------------------------------------------------------- cruise control (TAC 2024)
def _acc_abstraction(cells=(15, 30, 20)):
    """Box abstraction of eq. (38) of makdesi2024datadriven (the true model, exact interval
    image), with the leader's speed kept in [5, 25] as contract (39) assumes."""
    T0 = acc.T0

    def box_image(lo, hi, u):
        u = u[:, 0]
        d = (lo[:, 0] + (lo[:, 1] - hi[:, 2]) * T0, hi[:, 0] + (hi[:, 1] - lo[:, 2]) * T0)
        f = (lo[:, 1] + acc.gamma(u, lo[:, 1]) * T0, hi[:, 1] + acc.gamma(u, hi[:, 1]) * T0)
        w = acc.W_BOUND * T0
        v = (np.clip(lo[:, 2] - w, 5, 25), np.clip(hi[:, 2] + w, 5, 25))
        return np.stack([d[0], f[0], v[0]], 1), np.stack([d[1], f[1], v[1]], 1)

    X = Box(acc.X_LO, acc.X_HI)
    return build_box_abstraction(box_image, X, np.linspace(-3, 3, 13)[:, None], cells)


def test_cruise_control_gap_progress():
    """TAC 2024 cruise control: the gap changes by (v_f - v_l) T_0 per step, T_0 = 0.7 s, so
    while the follower is at least 1 m/s faster the gap shrinks by at least 0.7 m per step
    [elementary]. On a grid with 3 m gap cells a cell has a transition back to itself, so
    the plain solver cannot win there; the fact, computed or declared, removes those loops
    and the set from which the follower closes the gap to 15 m roughly doubles."""
    a = _acc_abstraction()
    target = a.cells_inside([-15.0, 0.0, 5.0], [-5.0, 30.0, 25.0])
    lo, hi = a.X.cell_boxes(np.arange(a.n_states))
    G = (lo[:, 1] - hi[:, 2] >= 1.0) & ~target  # follower at least 1 m/s faster everywhere
    V = np.ones(a.n_inputs, bool)
    bound = affine_increment_bound([-1.0, 0.0, 0.0], acc.A_KNOWN)  # h = -d, the gap
    with pytest.raises(ValueError, match="no progress"):  # cells where v_f - v_l < 1 fail
        progress_from_increment_bound(a, np.ones(a.n_states, bool), V, bound, 0.69)
    # the gap equation is the known part of eq. (38), so the bound holds by construction
    computed = progress_from_increment_bound(
        a, G, V, bound, 0.69, certified=True, source="known gap equation"
    )
    assert computed.certified and computed.parameters["largest_increment"] <= -0.69
    declared = declare_progress(
        a, acc.benchmark().system, G, V, lambda x: -x[:, 0], 0.69, n_samples=50_000
    )
    assert not declared.certified and declared.origin == "declared"
    assert declared.parameters["smallest_drop_seen"] >= 0.69
    plain = reach_avoid(a, target)
    c = reach_avoid(a, target, progress=[computed])
    cd = reach_avoid(a, target, progress=[declared])
    assert np.array_equal(c.domain, cd.domain)
    assert plain.domain.sum() == 2202 and c.domain.sum() == 4262
    assert np.all(plain.domain <= c.domain) and (c.group == 0).any()

    # closed loop on the concrete system: from won cells the follower reaches the target
    sysm = acc.benchmark().system
    rng = np.random.default_rng(1)
    starts = rng.choice(np.flatnonzero(c.domain & ~target & (c.group == 0)), 40)
    for q in starts:
        clo, chi = a.X.cell_boxes([q])
        x = clo[0] + rng.random(3) * (chi[0] - clo[0])
        for _ in range(400):
            cell = a.X.index_of(x[None])[0]
            if target[cell]:
                break
            assert c.domain[cell]
            p = rng.choice(np.flatnonzero(c.allowed[cell]))
            ulo, uhi = a.U.cell_boxes([p])
            u = ulo[0] + rng.random(ulo.shape[1]) * (uhi[0] - ulo[0])
            w = rng.uniform(-acc.W_BOUND, acc.W_BOUND, 1)
            x = sysm.step(x, u, w)
            x[2] = np.clip(x[2], 5.0, 25.0)  # the leader keeps its speed in [5, 25] (39)
            nxt = a.X.index_of(x[None])[0]
            # the rank never grows, and stays the same only inside the fact's cells
            assert c.value[nxt] <= c.value[cell]
            if c.value[nxt] == c.value[cell]:
                assert c.group[cell] == c.group[nxt] == 0 and G[nxt]
        else:
            raise AssertionError("did not reach the target")
    # a declared fact that is false is refused by the sample test
    with pytest.raises(ValueError, match="contradicted"):
        declare_progress(a, sysm, G, V, lambda x: -x[:, 0], 5.0, n_samples=2000)


def test_guarantee_carries_declared_facts():
    """A controller that uses a declared fact is conditional and cites R-0061."""
    from ddma import (
        PartitionedSimulatingMap,
        RectangularPartition,
        SymbolicAbstraction,
        transitions_to_data,
    )

    rng = np.random.default_rng(0)
    Xp = RectangularPartition.uniform([-1.0], [1.0], [10])
    Up = RectangularPartition.uniform([-1.0], [1.0], [3])
    X, U = rng.uniform(-1, 1, (3000, 1)), rng.uniform(-1, 1, (3000, 1))
    Xn = 0.5 * X + 0.4 * U
    Zd, Y = transitions_to_data(X, U, Xn)
    joint = RectangularPartition.product(Xp, Up)
    sigma = PartitionedSimulatingMap.from_data(Zd, Y, joint, [0.0], [0.02])
    a = SymbolicAbstraction(Xp, Up, sigma)
    target = np.zeros(a.n_states, bool)
    target[4:6] = True
    f = ProgressFact(~target, np.ones(a.n_inputs, bool), "declared", False, source="test")
    c = reach_avoid(a, target, progress=[f])
    g = c.guarantee
    assert "R-0061" in g.results and g.status == "new_unproven"
    names = [x.name for x in g.assumptions]
    assert "progress" in names
    assert not [x for x in g.assumptions if x.name == "progress"][0].certified


def test_controllers_with_facts_are_not_refined_through_other_relations():
    """R-0061 transfers facts only through the cells (feedback refinement relation); a
    tracking controller or refine() through another relation would drop them."""
    from types import SimpleNamespace

    from ddma.core import refine, tracking_controller

    f = fact({1}, {0}, 2, 1)
    ctrl = SimpleNamespace(progress=(f,))
    with pytest.raises(ValueError, match="progress facts"):
        tracking_controller(None, ctrl)
    with pytest.raises(ValueError, match="progress facts"):
        refine(ctrl, _record_with_control())


def _record_with_control():
    """Any abstraction record whose relation transfers controllers."""
    from ddma.core import Abstraction

    a = _acc_abstraction((3, 3, 3)).as_abstraction()
    assert isinstance(a, Abstraction) and "control" in a.relation.transfers
    return a
