"""Finite models of random systems and what they prove (R-0096)."""

from __future__ import annotations

import itertools
import json

import numpy as np
import pytest

import ddma
from ddma import core

KIND = "probabilistic_alternating_simulation"
GRID = ddma.RectangularPartition.uniform([-2.0], [2.0], [40])
INPUTS = core.FinitePointPartition([[-0.5], [0.0], [0.5]])
SAFE = core.Box([-1.0], [1.0])


def _system(disturbed=True, law=None, clip_to=None):
    extra = {"E": [[1.0]], "disturbance": core.Box([-0.05], [0.05])} if disturbed else {}
    nominal = core.LinearSystem(
        [[0.9]], [[1.0]], core.Box([-2.0], [2.0]), core.FiniteSet(INPUTS.points), **extra
    )
    law = core.GaussianNoise(std=[0.3]) if law is None else law
    return core.StochasticSystem.from_nominal(nominal, law, clip_to=clip_to)


@pytest.fixture(scope="module")
def built():
    return core.interval_abstraction(_system(), GRID, INPUTS)


def _with_model(A, model, kind=None, precision=None, **change):
    """The record of ``A`` with another finite model (and other relation fields)."""
    r = A.relation
    fields = {"left": "abstract", "two_sided": False, "output_match": core.Equal(),
              "witness": r.witness, "interface": r.interface, **change}  # fmt: skip
    relation = core.Relation(kind or r.kind, precision=precision or r.precision, **fields)
    system = core.FiniteStochasticSystem(model, output_space=A.abstract.output_space)
    g = core.Guarantee(core.RelationHolds(relation), sources=(core.Citation("x"),))
    return core.Abstraction(A.concrete, system, relation, (g,), core.Method("test"))


# ------------------------------------------------------------------ membership and coupling


def test_membership_in_the_sets_of_distributions():
    m = core.MarkovTransitions.from_dense([[[0.3, 0.7, 0]], [[0, 0, 0]], [[0, 0, 1.0]]])
    assert m.contains(0, [0.3, 0.7, 0]) and not m.contains(0, [0.31, 0.69, 0])
    assert not m.contains(1, [1, 0, 0])  # not enabled
    i = core.IntervalTransitions.from_dense([[[0.2, 0, 0]]] * 3, [[[0.5, 0.8, 0]]] * 3)
    assert i.contains(0, [0.2, 0.8, 0]) and i.contains(0, [0.5, 0.5, 0])
    assert not i.contains(0, [0.1, 0.9, 0])
    assert not i.contains(0, [0.4, 0.5, 0.1])  # a state outside the row
    assert not i.contains(0, [0.4, 0.4, 0])  # no distribution
    with pytest.raises(ValueError, match="out of range"):
        i.contains(9, [1, 0, 0])


def test_membership_with_clusters_equals_the_subset_condition():
    # gamma is in the set iff every set of states holds the clusters inside it (Hall/Strassen)
    rng = np.random.default_rng(0)
    for _ in range(300):
        n, k = 5, int(rng.integers(1, 5))
        prob = rng.dirichlet(np.ones(k))
        clusters = [rng.choice(n, rng.integers(1, 4), replace=False) for _ in range(k)]
        model = core.SetValuedTransitions.from_clusters([[list(zip(prob, clusters))]] * n)
        gamma = rng.dirichlet(np.full(n, 0.6))
        if rng.random() < 0.5:  # a member by construction
            gamma = sum(
                p * np.bincount(c, rng.dirichlet(np.ones(len(c))), n)
                for p, c in zip(prob, clusters)
            )
        want = all(
            sum(p for p, c in zip(prob, clusters) if set(c) <= set(A))
            <= gamma[list(A)].sum() + 1e-9
            for r in range(n + 1)
            for A in itertools.combinations(range(n), r)
        )
        assert model.contains(0, gamma) == want


def test_largest_coupling_equals_strassen_bound():
    # W(R) = min over sets A of 1 - p(A) + q(R(A)) (Strassen's theorem)
    rng = np.random.default_rng(1)
    for _ in range(200):
        p, q = rng.dirichlet(np.ones(4)), rng.dirichlet(np.ones(5))
        R = rng.random((4, 5)) < 0.4
        want = min(
            1 - p[list(A)].sum() + q[R[list(A)].any(axis=0)].sum()
            for r in range(5)
            for A in itertools.combinations(range(4), r)
        )
        assert core.largest_coupling(p, q, R) == pytest.approx(want, abs=1e-12)
    p, q = [0.5, 0.5, 0], [0.4, 0.3, 0.3]
    assert core.largest_coupling(p, q) == pytest.approx(0.7)
    assert core.largest_coupling(p, q, np.eye(3)) == pytest.approx(0.7)
    with pytest.raises(ValueError, match="sum 1"):
        core.largest_coupling([0.5, 0.4], [1, 0])


# ------------------------------------------------------------------ the relation kind


def test_kind_and_side_conditions(built):
    k = core.relation_kind(KIND)
    assert (
        k.transfers["abstract"] == {"control_with_probability"}
        and k.compose is None
        and not k.stochastic
    )
    json.dumps(built.to_dict())
    model = built.abstract.model
    assert not core.has(built.abstract, core.FiniteDynamics)
    for change, why in [
        ({"left": "concrete"}, "on the left"),
        ({"two_sided": True}, "one-sided"),
        ({"witness": None}, "witness"),
        ({"interface": None}, "interface"),
        ({"output_match": core.Distance()}, "Equal"),
        ({"precision": core.Precision(0.0, 0.1)}, "delta"),
    ]:
        with pytest.raises(core.RelationError, match=why):
            _with_model(built, model, **change)
    # a worst-case system on either side is refused
    r = built.relation
    worst = core.UnknownSystem(
        core.Box([-2.0], [2.0]), built.concrete.input_space, output_space=core.IndexSet(41)
    )
    with pytest.raises(core.RelationError, match="random successors"):
        r.kind_record.check(worst, built.abstract, r)
    finite = core.FiniteTransitionSystem(model.support(), output_space=core.IndexSet(41))
    with pytest.raises(core.RelationError, match="finite random model"):
        r.kind_record.check(built.concrete, finite, r)


def test_built_relation_is_not_refuted_and_wrong_ones_are(built):
    rng = np.random.default_rng(0)
    states = np.array([[-2.0], [-1.0], [-0.95], [0.3], [2.0], [2.5]])
    for more in ({"states": states}, {"n": 40}):
        rep = core.check_relation(built, rng=rng, successors=2, **more)
        assert not rep.refuted and rep.n_moves > 0 and rep.skipped == 0
    ptr, idx, lo, hi = built.abstract.model.table()
    # the bounds of a system without the disturbance do not hold for the one with it
    quiet = core.interval_abstraction(_system(False), GRID, INPUTS).abstract.model
    rep = core.check_relation(_with_model(built, quiet), rng=rng, states=states)
    assert rep.refuted and rep.n_violations["distribution"] > 0
    assert rep.counterexamples[0].condition == "distribution"
    # one lower bound raised a little (the model still admits a distribution)
    row = 20 * 3 + 1
    k = ptr[row] + int(np.argmax(lo[ptr[row] : ptr[row + 1]]))
    raised = lo.copy()
    raised[k] = 0.5 * (lo[k] + hi[k])
    wrong = _with_model(built, core.IntervalTransitions(3, ptr, idx, raised, hi))
    assert core.check_relation(wrong, rng=rng, states=[[0.0], [0.0999]]).refuted
    # a representative per cell is no exact relation
    one = core.markov_abstraction(_system(False), GRID, INPUTS)
    wrong = _with_model(core.interval_abstraction(_system(False), GRID, INPUTS), one.abstract.model)
    assert core.check_relation(wrong, rng=rng, states=[[0.01]]).refuted


def test_the_other_kinds_still_need_a_simulator():
    from test_core_coverage import _parts

    concrete, abstract, r = _parts()
    r = core.Relation("alternating_simulation", "abstract", r.output_match, core.Precision(),
                      r.witness, r.interface)  # fmt: skip
    g = core.Guarantee(core.RelationHolds(r), sources=(core.Citation("x"),))
    A = core.Abstraction(concrete, abstract, r, (g,), core.Method("test"))
    with pytest.raises(TypeError, match="simulator"):
        core.check_relation(A)


def test_atoms_on_cell_boundaries_are_counted_once():
    # clipping puts mass on the edge of the grid, uniform noise has none on the edges
    system = _system(law=core.UniformNoise([-0.4], [0.4]), clip_to=core.Box([-2.0], [2.0]))
    A = core.interval_abstraction(system, GRID, INPUTS)
    rep = core.check_relation(
        A, rng=np.random.default_rng(0), states=[[2.0], [1.95], [-2.0], [0.0]]
    )
    assert not rep.refuted
    # clipping at the edge between two cells: the atom at 1.0 belongs to the upper cell
    system = _system(False, core.UniformNoise([-0.4], [0.4]), clip_to=core.Box([-1.0], [1.0]))
    A = core.interval_abstraction(system, GRID, INPUTS)
    x = np.array([0.95])
    u = np.array([0.5])
    law = np.zeros(41)
    y = system.sample_step(np.random.default_rng(0), np.repeat(x[None], 20000, axis=0), u)
    np.add.at(law, A.relation.witness.abstract_state(y), 1 / 20000)
    assert law[30] > 0.5  # [1.0, 1.1)
    pair = A.relation.witness.abstract_state(x) * 3 + 2
    assert A.abstract.model.contains(pair, law, tol=0.02)
    assert not core.check_relation(A, rng=np.random.default_rng(0), states=[x]).refuted


# ------------------------------------------------------------------ probability bounds


def _runs(controller, x0, n, seed, worst):
    rng = np.random.default_rng(seed)
    return [controller.closed_loop(x0, rng, worst)[0].ravel() for _ in range(n)]


def test_bounds_hold_in_simulation(built):
    b = core.probability_bounds(built, 8, safe=SAFE)
    assert np.all(b.lower <= b.upper) and b.upper[-1] == 0 and b.lower[0] == 0
    worst = lambda t, x, u: 0.05 * np.sign(x)  # noqa: E731
    n = 1500
    for x0 in (0.05, 0.85):
        ok = np.mean([r.size == 9 and np.all(abs(r) <= 1) for r in _runs(b.controller, [x0], n, 0,
                                                                        worst)])  # fmt: skip
        lower, upper = b.at([x0])
        sd = 4 * np.sqrt(0.25 / n)
        assert lower - sd <= ok <= upper + sd
    b = core.probability_bounds(built, 4, target=core.Box([1.2], [1.6]), avoid=core.Box([-2], [-1]))
    runs = _runs(b.controller, [0.0], n, 1, lambda t, x, u: np.array([-0.05]))
    hit = [np.any((r >= 1.2) & (r <= 1.6)) and r.min() > -1 for r in runs]
    lower, upper = b.at([0.0])
    assert 0.3 < lower <= np.mean(hit) + 0.05 and np.mean(hit) <= upper
    assert core.refine(b, built) is b.controller
    with pytest.raises(TypeError, match="probability_bounds"):
        core.refine(np.zeros((2, 41), int), built)
    other = core.interval_abstraction(_system(), GRID, INPUTS)
    with pytest.raises(ValueError, match="another abstraction"):
        core.refine(b, other)


def test_bounds_enclose_a_fine_grid_solution():
    # without disturbance: the value by quadrature on a fine grid lies between the bounds
    system = _system(False)
    A = core.interval_abstraction(system, GRID, INPUTS)
    b = core.probability_bounds(A, 5, safe=SAFE)
    x = np.linspace(-1, 1, 801)
    w = np.full(801, x[1] - x[0])
    w[[0, -1]] /= 2
    kernels = [
        np.exp(-0.5 * ((x[None] - 0.9 * x[:, None] - u) / 0.3) ** 2)
        / (0.3 * np.sqrt(2 * np.pi))
        * w
        for u in (-0.5, 0.0, 0.5)
    ]
    V = np.ones(801)
    for _ in range(5):
        V = np.max([K @ V for K in kernels], axis=0)
    lower, upper = b.at(x[1:-1, None])
    assert np.all(lower <= V[1:-1] + 1e-4) and np.all(V[1:-1] <= upper + 1e-4)
    assert np.max(upper - lower) < 0.15
    assert "every controller" in b.guarantee.claim.conditions


def test_sets_that_cut_cells_and_leaving_the_grid(built):
    # a set inside half a cell gives nothing to the lower bound and something to the upper one
    half = core.Box([0.0], [0.05])
    b = core.probability_bounds(built, 0, target=half)
    q = built.relation.witness.abstract_state([0.02])
    assert b.lower[q] == 0 and b.upper[q] == 1
    b = core.probability_bounds(built, 0, target=SAFE, avoid=half)
    assert b.lower[q] == 0 and b.upper[q] == 1
    # a run that leaves the grid may come back: only the upper bound knows
    b = core.probability_bounds(built, 3, target=core.Box([1.0], [1.5]))
    assert b.lower[-1] == 0 and b.upper[-1] == 1
    b = core.probability_bounds(built, 3, target=core.Box([1.0], [1.5]), safe=SAFE)
    assert b.upper[-1] == 0  # leaving the grid leaves the safe set
    # a set that sticks out of the grid: staying outside may be safe
    b = core.probability_bounds(built, 2, safe=core.Box([-1.0], [5.0]))
    assert b.lower[-1] == 0 and b.upper[-1] == 1
    mask = np.zeros(41, bool)
    mask[10:30] = True
    assert np.array_equal(
        core.probability_bounds(built, 3, safe=mask).lower,
        core.probability_bounds(built, 3, safe=SAFE).lower,
    )


def test_upper_bound_names_its_controllers():
    system = _system(False)
    some = core.FinitePointPartition([[0.0], [0.5]])
    b = core.probability_bounds(core.interval_abstraction(system, GRID, some), 2, safe=SAFE)
    assert "answers an abstract input" in b.guarantee.claim.conditions
    enabled = np.ones((40, 3), bool)
    enabled[20, 0] = False
    A = core.interval_abstraction(system, GRID, INPUTS, enabled=enabled)
    assert list(A.abstract.enabled(20)) == [1, 2]
    b = core.probability_bounds(A, 2, safe=SAFE)
    assert "answers an abstract input" in b.guarantee.claim.conditions


def test_input_cells_answer_with_all_their_inputs():
    nominal = core.LinearSystem([[0.9]], [[1.0]], core.Box([-2.0], [2.0]), core.Box([-0.5], [0.5]))
    system = core.StochasticSystem.from_nominal(nominal, core.GaussianNoise(std=[0.3]))
    U = ddma.RectangularPartition.uniform([-0.5], [0.5], [5])
    A = core.interval_abstraction(system, GRID, U)
    rng = np.random.default_rng(0)
    assert not core.check_relation(A, rng=rng, n=30, concrete_inputs=3).refuted
    assert "every controller" in core.probability_bounds(A, 1, safe=SAFE).guarantee.claim.conditions
    points = core.interval_abstraction(
        system, GRID, core.FinitePointPartition(U.cell_centers(U.all_indices()))
    ).abstract.model
    assert core.check_relation(_with_model(A, points), rng=rng, n=30, concrete_inputs=3).refuted


def test_noise_known_from_samples_gives_a_confidence():
    draws = np.random.default_rng(0).normal(0, 0.3, (4000, 1))
    grid = ddma.RectangularPartition.uniform([-2.0], [2.0], [10])
    sampled = _system(False, core.SampledNoise(draws))
    A = core.interval_abstraction(sampled, grid, INPUTS, alpha=0.01)
    b = core.probability_bounds(A, 3, safe=SAFE)
    assert b.guarantee.overall_confidence() == pytest.approx(0.99)
    known = core.interval_abstraction(_system(False), grid, INPUTS)
    k = core.probability_bounds(known, 3, safe=SAFE)
    assert np.all(b.lower <= k.lower) and np.all(b.upper >= k.upper)
    with pytest.raises(ValueError, match="alpha"):
        core.interval_abstraction(sampled, grid, INPUTS)
    with pytest.raises(ValueError, match="law is known"):
        core.interval_abstraction(_system(False), grid, INPUTS, alpha=0.01)
    with pytest.raises(TypeError, match="law of the next cell"):
        core.check_relation(A)


def test_wrong_calls(built):
    with pytest.raises(ValueError, match="give safe"):
        core.probability_bounds(built, 2)
    with pytest.raises(ValueError, match="horizon"):
        core.probability_bounds(built, -1, safe=SAFE)
    with pytest.raises(ValueError, match="mask"):
        core.probability_bounds(built, 1, safe=np.ones(3, bool))
    with pytest.raises(TypeError, match="LandingRanges"):
        s = core.StochasticSystem(lambda x, u, w, s: x + s, core.Box([0], [1]), core.Box([0], [1]),
                                  noise=core.GaussianNoise(std=[1.0]))  # fmt: skip
        core.interval_abstraction(s, GRID, INPUTS)
    with pytest.raises(TypeError, match="StochasticTransitions"):
        core.FiniteStochasticSystem(None)


def test_transfer_for_every_event_needs_adversaries_with_memory():
    """R-0096, item 3: the example against `badings2025probabilistic`, Thm. 2, as printed.

    Concrete chain: s goes to b or c with probability 1/2, both to a state of cell d that
    remembers the way, then surely to g after b and to h after c. In the model d may go to g or h.
    """
    s, b, c, db, dc, g, h = range(7)
    P = np.zeros((7, 1, 7))
    P[s, 0, [b, c]] = 0.5
    for i, j in ((b, db), (c, dc), (db, g), (dc, h), (g, g), (h, h)):
        P[i, 0, j] = 1
    concrete = core.FiniteStochasticSystem(core.MarkovTransitions.from_dense(P))
    cell = np.array([0, 1, 2, 3, 3, 4, 5])
    lo, hi = np.zeros((2, 6, 1, 6))
    lo[0, 0, [1, 2]] = hi[0, 0, [1, 2]] = 0.5
    for i, j in ((1, 3), (2, 3), (4, 4), (5, 5)):
        lo[i, 0, j] = hi[i, 0, j] = 1
    hi[3, 0, [4, 5]] = 1

    class Cell:
        name = "cell"

        def abstract_state(self, x):
            return int(cell[int(np.ravel(x)[0])])

        def contains(self, x, q):
            return self.abstract_state(x) == int(q)

    A = core.FiniteStochasticSystem(core.IntervalTransitions.from_dense(lo, hi))
    concrete = core.with_output(concrete, core.IndexSet(6), Cell().abstract_state)
    r = core.Relation(KIND, "abstract", core.Equal(), witness=Cell(), interface=core.SameInput())
    guarantee = core.Guarantee(core.RelationHolds(r), sources=(core.Citation("x"),))
    pair = core.Abstraction(concrete, A, r, (guarantee,), core.Method("test"))
    assert not core.check_relation(pair, states=np.arange(7)).refuted

    def success(path):  # neither "b then g" nor "c then h"
        return (path[1], path[3]) not in ((1, 4), (2, 5))

    concrete_paths = [(0, 1, 3, 4), (0, 2, 3, 5)]  # probability 1/2 each
    assert not any(success(p) for p in concrete_paths)
    for r_g in np.linspace(0, 1, 11):  # every adversary that sees only the step and the state
        value = sum(
            0.5 * (r_g if last == 4 else 1 - r_g)
            for way in (1, 2)
            for last in (4, 5)
            if success((0, way, 3, last))
        )
        assert value == pytest.approx(0.5)


def test_one_fixed_choice_is_not_enough_for_goals_that_count_steps():
    """R-0096, item 3, second example: reach g within 5 steps."""
    s, e, e2, d, f, c, c2, g, h = range(9)

    def model(first, r):  # d at step 1 (early) or 3 (late) with its own choice
        P = np.zeros((9, 1, 9))
        P[s, 0, [d, e] if first is None else first] = 0.5 if first is None else 1
        for i, j in ((e, e2), (e2, d), (c, c2), (c2, g), (g, g), (h, h)):
            P[i, 0, j] = 1
        P[f, 0, [g, h]] = 0.5
        P[d, 0, [f, c]] = r, 1 - r
        target = np.arange(9) == g
        return (
            core.MarkovTransitions.from_dense(P).reach_avoid_probability(target, horizon=5).lower[s]
        )

    assert 0.5 * model(d, 1.0) + 0.5 * model(e, 0.0) == pytest.approx(0.25)
    for r in np.linspace(0, 1, 6):
        assert model(None, r) == pytest.approx(0.5)


# ------------------------------------------------------------------ what a random relation is not


def test_exact_state_and_single_valued_witness_are_needed(built):
    from dataclasses import replace

    noisy = replace(_system(), measurement_noise=core.Uncertainty(core.Box([-0.5], [0.5])))
    with pytest.raises(core.RelationError, match="measurement noise"):
        core.interval_abstraction(noisy, GRID, INPUTS)
    with pytest.raises(core.RelationError, match="one abstract state"):
        _with_model(built, built.abstract.model, witness=core.relation.relations.BoxMembership(1))


def test_every_controller_needs_every_input_in_every_real_cell():
    system = _system(False)
    enabled = np.ones((40, 3), bool)
    enabled[39, 0] = False
    A = core.interval_abstraction(system, GRID, INPUTS, enabled=enabled)
    order = np.append(40, np.arange(40))  # the outside first, a real cell last
    number = np.argsort(order)

    class Moved:
        name = "moved"

        def abstract_state(self, x):
            return number[A.relation.witness.abstract_state(x)]

        def contains(self, x, q):
            return bool(np.all(self.abstract_state(x) == q))

    ptr, idx, lo, hi = A.abstract.model.table()
    low, high = np.zeros((2, 41 * 3, 41))
    row = np.repeat(np.arange(ptr.size - 1), np.diff(ptr))
    low[row, idx], high[row, idx] = lo, hi
    low, high = (v.reshape(41, 3, 41)[order][:, :, order] for v in (low, high))
    B = _with_model(A, core.IntervalTransitions.from_dense(low, high), witness=Moved())
    mask = np.zeros(41, bool)
    mask[number[10:30]] = True
    b = core.probability_bounds(B, 2, safe=mask)
    assert "answers an abstract input" in b.guarantee.claim.conditions


def test_random_relations_give_no_sure_answer(built):
    P = np.zeros((41, 3, 41))
    P[np.arange(41), :, np.arange(41)] = 1
    chain = core.MarkovTransitions.from_dense(P)
    quiet = core.interval_abstraction(_system(False), GRID, INPUTS)
    A = _with_model(quiet, chain, "stochastic_simulation", core.Precision(0.0, 0.5))
    for x in (A, built):
        assert x.relation.transfers == {"control_with_probability"}
    member = core.FamilyMember.__dict__["gives"]
    get = member.fget if isinstance(member, property) else member
    assert get(type("M", (), {"relation": A.relation})()) == frozenset()
    # a random chain is no concrete system of a relation for most states of a cell
    r = core.Relation("pac_alternating_simulation", "abstract", core.Equal(),
                      witness=core.Identity(), interface=core.SameInput(),
                      coverage=core.MostStates(0.1))  # fmt: skip
    finite = core.FiniteTransitionSystem(chain.support())
    with pytest.raises(core.RelationError, match="random successors"):
        r.kind_record.check(core.FiniteStochasticSystem(chain), finite, r)


def test_a_saved_probability_is_read_back():
    from ddma.comparison import _core as harness
    from ddma.comparison._store import _state_from_json

    g = harness.GuaranteeSummary(
        "satisfied_with_probability",
        sources=(core.Citation("haesaert2017verification"),),
        probability=0.9,
    )
    run = harness.Run(method="m", benchmark="x", task="safety", status="ok", guarantee=g)
    assert _state_from_json(run.as_dict())["guarantee"].probability == 0.9
