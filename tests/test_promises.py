"""Promises about whole signals and contracts with a time limit (core part 14b, R-0239)."""

import itertools

import numpy as np
import pytest

from ddma.core import (
    Box,
    Contract,
    LinearCoupling,
    LinearSystem,
    Promise,
    check_compatibility,
    check_component,
    check_contracts,
    falsify_contracts,
    interconnect,
    read_hoa,
    steps_within,
)
from ddma.core.network._timed_contracts import compatible
from ddma.core.network.promises import Region, _from_regions


def I(a, b=None):  # noqa: E743 - an interval
    return Box([-a], [a]) if b is None else Box([a], [b])


VALUES = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)


# ------------------------------------------------------------------------------ the forms


def histories(n, count=400, seed=0):
    return np.random.default_rng(seed).choice(VALUES, size=(count, n))


@pytest.mark.parametrize("within", [0, 1, 3])
def test_forms_agree_with_their_definitions(within):
    T, X = I(0.5), I(1.5)

    def inside(v, B):
        return B.lo[0] <= v <= B.hi[0]

    def deadline(h):  # every beginning of h can still be continued to a kept history
        hit = [k for k, v in enumerate(h) if inside(v, T)]
        if not hit:
            return len(h) <= within and all(inside(v, X) for v in h)
        k = hit[0]
        rest = all(inside(v, I(1.0)) for v in h[k + 1 :])
        return k <= within and all(inside(v, X) for v in h[:k]) and rest

    def back(h):
        for k, v in enumerate(h):
            if not inside(v, X):
                return False
            later = h[k + 1 : k + 1 + within]
            if not inside(v, T) and len(later) == within and not any(inside(w, T) for w in later):
                return False
        return True

    def once(h):  # at most one exception in any within + 1 steps in a row
        out = [not inside(v, T) for v in h]
        return all(inside(v, X) for v in h) and all(
            sum(out[k : k + within + 1]) <= 1 for k in range(len(h))
        )

    def table(h):
        return all(inside(v, X if k < within else T) for k, v in enumerate(h))

    forms = {
        "deadline": (Promise.deadline(T, within, before=X, then=I(1.0)), deadline),
        "back": (Promise.back_within(T, within, limits=X), back),
        "once": (Promise.at_most_once(T, X, within + 1), once),
        "table": (Promise.timetable([X] * within + [T]), table),
        "always": (Promise.always(X), lambda h: all(inside(v, X) for v in h)),
    }
    P, Q = forms["deadline"], forms["back"]
    forms["both"] = (P[0].both(Q[0]), lambda h: P[1](h) and Q[1](h))
    for name, (promise, definition) in forms.items():
        kept = 0
        for n in (1, 2, 4, 7):
            for h in histories(n, 150, seed=n):
                assert promise.keeps(h) == definition(list(h)), (name, h)
                kept += definition(list(h))
        assert kept > 0


def test_stack_reads_each_part_alone():
    P, Q = Promise.deadline(I(0.5), 2, before=I(1.5)), Promise.back_within(I(1.0), 1)
    S = Promise.stack([P, Q, I(1.5)])
    assert S.dim == 3 and S.n_states == P.n_states * Q.n_states
    listed = Promise(S.guards, S.initial)
    for h in np.random.default_rng(1).choice(VALUES, size=(300, 4, 3)):
        want = P.keeps(h[:, 0]) and Q.keeps(h[:, 1]) and np.all(np.abs(h[:, 2]) <= 1.5)
        assert S.keeps(h) == want == listed.keeps(h)
    for s in range(S.n_states):  # the regions are disjoint and are what the guards catch
        for v in itertools.product((-2.0, -0.5, 0.2, 1.0, 1.7), repeat=3):
            hits = [
                t
                for R, t in S.regions(s)
                if np.all(np.where(R.lo_open, v > R.lo, v >= R.lo))
                and np.all(np.where(R.hi_open, v < R.hi, v <= R.hi))
            ]
            assert len(hits) <= 1 and S.step(s, v) == (hits[0] if hits else None)


def test_regions_subtract():
    whole, hole = Region.of(Box([-2, -2], [2, 2])), Region.of(Box([-1, 0], [1, 3]))
    parts = whole.minus(hole)
    rng = np.random.default_rng(0)
    for v in rng.choice(VALUES, size=(300, 2)):

        def has(R, v=v):
            low = np.where(R.lo_open, v > R.lo, v >= R.lo)
            return bool(np.all(low & np.where(R.hi_open, v < R.hi, v <= R.hi)))

        assert sum(map(has, parts)) == (has(whole) and not has(hole))


@pytest.mark.parametrize("limit", [None, float("inf")])
def test_some_day_is_refused(limit):
    with pytest.raises(ValueError, match="time limit"):
        Promise.deadline(I(1), limit)
    with pytest.raises(ValueError, match="time limit"):
        Promise.back_within(I(1), limit)


def test_wrong_promises_are_refused():
    with pytest.raises(ValueError, match="whole number"):
        Promise.deadline(I(1), 2.5)
    with pytest.raises(ValueError, match="at least one"):
        Promise.timetable([])
    with pytest.raises(ValueError, match="same dimension"):
        Promise(((),))
    with pytest.raises(ValueError, match="dimension"):
        Promise.always(I(1)).both(Box([0, 0], [1, 1]))
    with pytest.raises(TypeError, match="box"):
        Promise.always(3.0)


def test_steps_within():
    assert steps_within(10, 3) == 3 and steps_within(0.3, 0.1) == 3 and steps_within(0, 1) == 0
    for bad in ((float("inf"), 1), (1, 0), (-1, 1)):
        with pytest.raises(ValueError):
            steps_within(*bad)


def test_from_automaton():

    # "warm (|v| <= 1) at step 0, afterwards never two cold steps in a row"
    A = read_hoa(
        'HOA: v1 States: 2 Start: 0 AP: 1 "warm" acc-name: all Acceptance: 0 t '
        "properties: deterministic --BODY-- State: 0 [0] 1 State: 1 [0] 1 [!0] 0 --END--"
    )
    P = Promise.from_automaton(A, {"warm": I(1)})
    for h in histories(6):
        cold = np.abs(h) > 1
        assert P.keeps(h) == (not cold[0] and not np.any(cold[1:] & cold[:-1]))
    buchi = read_hoa(
        'HOA: v1 States: 1 Start: 0 AP: 1 "warm" acc-name: Buchi Acceptance: 1 Inf(0) '
        "--BODY-- State: 0 [0] 0 {0} [!0] 0 --END--"
    )
    with pytest.raises(ValueError, match="some day"):
        Promise.from_automaton(buchi, {"warm": I(1)})
    with pytest.raises(ValueError, match="without a box"):
        Promise.from_automaton(A, {"cold": I(1)})


def test_a_single_forbidden_value_stays_forbidden():
    """The tolerance of 1e-12 must not close a gap that a promise leaves on purpose: a mode coded
    as 0 or 1 is a box without width (found by the maths review)."""
    A = read_hoa(
        'HOA: v1 States: 1 Start: 0 AP: 1 "bad" acc-name: all Acceptance: 0 t '
        "--BODY-- State: 0 [!0] 0 --END--"
    )
    never = Promise.from_automaton(A, {"bad": I(1, 1)})
    for P in (never, never.both(I(5)), Promise.stack([never])):
        assert not P.keeps([1.0]) and P.keeps([1 - 1e-13, 1 + 1e-13, 0.0])
        assert not P.branches(0, Region.of(I(1, 1)))[1]
        assert not P.branches(0, Region.of(I(0, 2)))[1]
        assert P.branches(0, Region.of(I(0, 0.5)))[1]
    still = LinearSystem([[1.0]], [[0.0]], input_space=I(0), state_space=I(3), initial=I(1, 1))
    for P in (never, Promise.stack([never])):
        assert not check_component(still, Contract(P), reads="state").holds
    ok, _ = compatible(never, [(np.eye(1), Promise.always(I(1, 1)))], np.random.default_rng(0), 50)
    assert ok is False
    assert Promise.always(I(1)).keeps([1 + 1e-13])  # rounding at a closed side is still forgiven


def test_limits_cut_the_target():
    P = Promise.back_within(I(19, 21), 10, limits=I(20, 30))
    assert P.keeps([20.0, 29.0, 21.0]) and not P.keeps([19.0])
    with pytest.raises(ValueError, match="outside the limits"):
        Promise.back_within(I(1), 2, limits=I(3, 4))


def test_unbounded_signals_are_tried_on_both_sides():
    values = Region.of(Box([-np.inf], [np.inf])).sample(np.random.default_rng(0), 200)
    assert values.min() < -100 and values.max() > 100
    copy = LinearSystem(
        [[0.0]],
        [[0.0]],
        E=[[1.0]],
        input_space=I(0),
        state_space=I(30),
        disturbance=Box([-np.inf], [np.inf]),
        initial=I(1),
    )
    assert not check_component(copy, Contract(Promise.always(Box([-1], [np.inf])))).holds


def test_long_stacked_guarantees_visit_reachable_states_only():
    s = falling(60)
    G = Promise.stack([Promise.timetable([I(v) for v in s])] * 3)
    assert G.n_states == 61**3 and len(G.reachable()) == 61
    part = LinearSystem(
        0.9 * np.eye(3),
        np.zeros((3, 1)),
        E=np.eye(3),
        input_space=I(0),
        state_space=Box([-30] * 3, [30] * 3),
        disturbance=Box([-WEATHER] * 3, [WEATHER] * 3),
        initial=Box([-5] * 3, [5] * 3),
    )
    assert check_component(part, Contract(G), reads="state").proven


# ------------------------------------------------------------------------- compatibility


def test_histories_that_another_promise_ends_do_not_count():
    """Part 1 hears a value that is too large at step 1, but the promise of the outside allows no
    history of two values, so this never happens."""
    heard = Promise.timetable([I(1), I(3)])
    once = _from_regions([[(Region.of(I(1)), 1)], []], "monitor", "one value only", 1)
    assert once.longest() == 1 and heard.longest() == np.inf
    rng = np.random.default_rng(0)
    drivers = [(np.eye(1), heard)]
    assert compatible(Promise.always(I(1)), drivers, rng, 50)[0] is False
    assert compatible(Promise.always(I(1)), drivers, rng, 50, [heard, once])[0] is True


def random_promise(rng):
    """A monitor with 1 to 3 states and guards with corners in {-2, -1, 0, 1, 2}."""
    n = int(rng.integers(1, 4))

    def guard():
        a, b = np.sort(rng.integers(-2, 3, 2)).astype(float)
        return Box([a], [b]), int(rng.integers(n))

    states = [[guard() for _ in range(rng.integers(1, 3))] for _ in range(n)]
    return Promise(tuple(tuple(s) for s in states))


def test_compatibility_agrees_with_all_short_histories():
    """Against a search over every history with values on a grid finer than the guards (their
    corners are whole numbers, so halves meet every region)."""
    rng, answers = np.random.default_rng(3), {True: 0, False: 0}
    for _ in range(150):
        P, A = random_promise(rng), random_promise(rng)
        f = float(rng.choice([1.0, -1.0]))
        ok, _ = compatible(A, [(np.array([[f]]), P)], rng, 200)
        broken, seen, todo = False, {(0, 0)}, [(0, 0)]
        for p, a in todo:
            for v in np.arange(-2, 2.5, 0.5):
                p2 = P.step(p, [v])
                if p2 is None:
                    continue
                a2 = A.step(a, [f * v])
                if a2 is None:
                    broken = True
                elif (p2, a2) not in seen:
                    seen.add((p2, a2))
                    todo.append((p2, a2))
        # with one signal and factor 1 or -1 the check is exact
        assert ok is not True or not broken
        assert (ok is True) == (not broken)
        answers[not broken] += 1
    assert min(answers.values()) > 10


# ------------------------------------------------------------------------------ networks

SWAP = LinearCoupling(F_y=[[0, 1], [0, 0], [1, 0], [0, 0]], F_v=[[0, 0], [1, 0], [0, 0], [0, 1]])
WEATHER = 0.1


def room(a=0.8, c=0.1, start=5.0):  # x+ = a x + c (other room) + weather, heater inside a
    return LinearSystem(
        [[a]],
        [[0.0]],
        input_space=I(0),
        state_space=I(30),
        E=[[c, 1.0]],
        disturbance=Box([-30, -WEATHER], [30, WEATHER]),
        initial=I(start),
    )


def rooms(G, parts=None):
    """Two rooms that promise ``G`` if the other one does."""
    c = Contract(G, disturbances=Promise.stack([G, I(WEATHER)]))
    return interconnect(
        parts or [room(), room()],
        disturbance_coupling=SWAP,
        disturbance=Box([-WEATHER] * 2, [WEATHER] * 2),
        reads="state",
        contracts=[c, c],
        input_coupling=LinearCoupling(None, np.zeros((2, 1))),
        input_space=I(0),
    )


def falling(steps=12, start=5.0):  # what the rooms can promise: s+ = 0.9 s + 0.1
    s = [start]
    for _ in range(steps):
        s.append(0.9 * s[-1] + WEATHER)
    return s


def test_two_rooms_keep_a_timetable():
    s = falling()
    net = rooms(Promise.timetable([I(v) for v in s]))
    r = check_contracts(net)
    assert r.proven and r.guarantee.results == ("R-0239",)
    assert falsify_contracts(net) is None
    # the timetable is as fast as the rooms: from x = 5 both follow it exactly
    x = np.array([[5.0, 5.0]])
    for v in s:
        assert np.allclose(x, v)
        x = net.system.step(x, np.zeros((1, 1)), np.full((1, 2), WEATHER))


def test_a_faster_timetable_is_refuted_with_a_run():
    s = [5.0] + [0.99 * v for v in falling()[1:]]
    r = check_contracts(rooms(Promise.timetable([I(v) for v in s])))
    assert not r.holds and not r.proven and "at step" in " ".join(r.failures())


def test_deadline_proven_and_refuted():
    T = I(3.2)  # while the other room is at 5, this one gets no closer than 3
    ok = rooms(Promise.deadline(T, 12, before=I(5), then=T))
    assert check_contracts(ok).proven and falsify_contracts(ok) is None
    late = rooms(Promise.deadline(T, 2, before=I(5), then=T))
    assert not check_contracts(late).holds


def test_always_in_a_box_gives_the_old_answer():
    """A promise "always in B" and the box B: same verdicts, for good and bad boxes."""
    for size, start in ((5.0, 5.0), (0.9, 0.5), (1.1, 1.0), (1.1, 2.0)):
        parts = [room(start=start), room(start=start)]
        B = I(size)
        box = Contract(B, disturbances=Box([-size, -WEATHER], [size, WEATHER]))
        old = check_contracts(rooms(Promise.always(B), parts), [box, box])
        new = check_contracts(rooms(Promise.always(B), parts))
        assert old.proven == new.proven
        assert old.guarantee is None or old.guarantee.results == ("R-0079",)


def copying(limits, assumed):
    """Two rooms that take over each other's last temperature (Abadi and Lamport 1995,
    Sec. 2.2), with "warm at some step up to ..." as promises."""

    def copy():
        return LinearSystem(
            [[0.0]],
            [[0.0]],
            input_space=I(0),
            state_space=I(30),
            E=[[1.0]],
            disturbance=I(30),
            initial=I(0, 25),
        )

    warm = I(19, 21)
    return interconnect(
        [copy(), copy()],
        disturbance_coupling=LinearCoupling([[0, 1], [1, 0]]),
        reads="state",
        contracts=[
            Contract(Promise.deadline(warm, g), disturbances=Promise.deadline(warm, a))
            for g, a in zip(limits, assumed)
        ],
        input_coupling=LinearCoupling(None, np.zeros((2, 1))),
        input_space=I(0),
    )


@pytest.mark.parametrize("limits", list(itertools.product((1, 3, 4), repeat=2)))
def test_rooms_that_copy_each_other_never_pass(limits):
    """Room 1 is warm by step d + 1 if room 2 is by step d: each part keeps such a contract, but
    no choice of limits closes the circle."""
    parts_fine = copying(limits, (limits[0] - 1, limits[1] - 1))
    assert all(
        check_component(c, k, reads="state").proven
        for c, k in zip(parts_fine.components, parts_fine.contracts)
    )
    fits = [c.holds for c in check_compatibility(parts_fine)]
    assert not all(fits)
    # assuming exactly what the other one promises: now a part cannot keep its own contract
    r = check_contracts(copying(limits, limits[::-1]))
    assert not r.proven and not r.holds
    assert r.guarantee is None
    assert falsify_contracts(parts_fine) is not None


def test_two_outside_signals_with_promises():
    """The weather may be bad once in 20 steps; without this promise the rooms fail."""
    calm = Promise.at_most_once(I(0.1), I(2.0), 20)
    G = Promise.back_within(I(1.5), 8, limits=I(4))
    c = Contract(G, disturbances=Promise.stack([G, calm]))
    part = LinearSystem(
        [[0.5]],
        [[0.0]],
        input_space=I(0),
        state_space=I(30),
        E=[[0.1, 1.0]],
        disturbance=Box([-30, -2], [30, 2]),
        initial=I(1),
    )
    net = interconnect(
        [part, part],
        disturbance_coupling=SWAP,
        disturbance=Box([-2, -2], [2, 2]),
        reads="state",
        contracts=[c, c],
        input_coupling=LinearCoupling(None, np.zeros((2, 1))),
        input_space=I(0),
    )
    both = Promise.stack([calm, calm])
    r = check_contracts(net, disturbances=both)
    assert r.proven, [c.how for c in r.components]
    assert falsify_contracts(net, disturbances=both) is None
    without = check_contracts(net)
    assert not without.holds
    assert falsify_contracts(net) is not None


def test_nonlinear_coupling_is_only_sampled():
    s = falling()
    net = rooms(Promise.timetable([I(v) for v in s]))
    good = check_compatibility(net)
    assert all(c.proven for c in good)
    net = interconnect(
        list(net.components),
        disturbance_coupling=lambda y, w: np.stack([y[:, 1], w[:, 0], y[:, 0], w[:, 1]], axis=1),
        disturbance=Box([-WEATHER] * 2, [WEATHER] * 2),
        reads="state",
        contracts=net.contracts,
        input_coupling=LinearCoupling(None, np.zeros((2, 1))),
        input_space=I(0),
    )
    c = check_compatibility(net)[1]
    assert c.holds and not c.proven


def test_random_parts_proofs_hold_in_simulation():
    """Whatever is proven survives simulation, whatever is refuted is refuted by a run."""
    rng, count = np.random.default_rng(5), {"proven": 0, "refuted": 0}
    for _ in range(40):
        a, c = rng.uniform(-0.9, 0.9), rng.uniform(-0.3, 0.3)
        T, D = I(rng.uniform(0.6, 3)), int(rng.integers(1, 12))
        G = [
            Promise.deadline(T, D, before=I(6), then=I(4)),
            Promise.back_within(T, D, limits=I(6)),
            Promise.timetable([I(6)] * D + [T]),
        ][rng.integers(3)]
        net = rooms(G, [room(a, c, 4.0), room(a, c, 4.0)])
        r = check_contracts(net)
        if r.proven:
            count["proven"] += 1
            assert falsify_contracts(net, seed=1) is None
        elif not r.holds:
            count["refuted"] += 1
            assert r.failures()
    assert min(count.values()) >= 5, count


def test_contract_fields_and_plain_data():
    P = Promise.deadline(I(1), 2)
    c = Contract(P, disturbances=I(1), invariant={0: I(2)})
    assert c.timed and c.to_dict()["guarantee"]["form"] == "deadline"
    assert not Contract(I(1)).timed
    with pytest.raises(TypeError, match="one box"):
        Contract(I(1), invariant={0: I(2)})
    with pytest.raises(ValueError, match="dimension"):
        check_compatibility(rooms(Promise.always(Box([0, 0], [1, 1]))))
