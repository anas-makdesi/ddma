"""The shared check of certificate functions on one system and on two (R-0295)."""

import math
from dataclasses import replace

import numpy as np
import pytest

import ddma.core.certificates as certificates
from ddma.core import (
    AffineFeedback,
    Assumption,
    Box,
    CertificateNotProven,
    Citation,
    DataDrivenSystem,
    Decrease,
    DiscreteTimeSystem,
    Evidence,
    Guarantee,
    LinearSystem,
    MaxAffine,
    ModelContainment,
    Quadratic,
    SystemPair,
    barrier_decrease,
    certificate_rules,
    check_certificate,
    check_relation,
    refine,
    register_certificate_rule,
)

W = Box([-1.0], [1.0])
NONE = Box(np.zeros(0), np.zeros(0))


def scalar(a=0.5, x=10.0, u=None, w=W):
    """x+ = a x + u + w on [-x, x]."""
    if u is None:
        return LinearSystem([[a]], None, Box([-x], [x]), NONE, E=[[1.0]], disturbance=w)
    U = Box([-u], [u])
    if w is None:
        return LinearSystem([[a]], [[1.0]], Box([-x], [x]), U)
    return LinearSystem([[a]], [[1.0]], Box([-x], [x]), U, E=[[1.0]], disturbance=w)


ABS = MaxAffine.distance([0.0])


# ------------------------------------------------------------------------- the worked example


def test_lyapunov_reading_of_the_example():
    """x+ = 0.5 x + w, V = |x|: 10, 6, 4, 3, 2.5."""
    c = check_certificate(scalar(), ABS, Decrease(0.5, 1.0))
    assert c.rule == "linear"
    assert c.slacks["decrease"] == pytest.approx(0, abs=1e-12)  # tight at every state
    assert c.slacks["stays"] == pytest.approx(4)  # 0.5 * 10 + 1 = 6 of 10
    g = c.settles(Box([-2.5], [2.5]))
    assert g.claim.kind == "settles_in" and g.claim.steps == 4
    assert g.claim.level == pytest.approx(2.5, abs=1e-5)
    assert g.status == "published" and g.results == ("R-0295",)
    assert c.settles(Box([-2.5], [2.5]), start=3.0).claim.steps == 1
    assert c.settles(Box([-3], [3]), start=Box([-1], [2])).claim.steps == 0
    with pytest.raises(CertificateNotProven, match="settles"):
        c.settles(Box([-1.9], [1.9]))
    with pytest.raises(CertificateNotProven, match="start set"):
        c.settles(Box([-3], [3]), start=Box([-11], [2]))


def test_barrier_reading_of_the_example():
    """From |x| <= 4 the next is at most 3."""
    c = check_certificate(scalar(), ABS, barrier_decrease(4.0))
    assert c.slacks["decrease"] == pytest.approx(1)
    g = c.safety(Box([-5], [5]))
    assert g.claim.kind == "specification_satisfied" and g.claim.specification == "safety"
    with pytest.raises(CertificateNotProven, match="outside"):
        c.safety(Box([-3.9], [5]))
    with pytest.raises(CertificateNotProven, match="not known"):
        c.safety(level=5.0)
    with pytest.raises(CertificateNotProven):
        c.settles(Box([-3], [3]))  # a barrier function does not say where runs settle
    assert c.contains([3.0]) and not c.contains([4.5])


def test_simulation_reading_of_the_example():
    """The gap of x+ = 0.5 x + u + w and its model without w: at most 2."""
    pair = SystemPair(scalar(x=100, u=9), scalar(x=90, u=5, w=None))
    V = MaxAffine.gap([[1.0]], [[1.0]])
    c = check_certificate(pair, V, Decrease(0.5, 1.0, level=2.0))
    assert c.precision() == pytest.approx(2.0)
    ab = c.as_abstraction()
    assert ab.relation.kind == "alternating_simulation" and ab.relation.left == "abstract"
    assert ab.relation.transfers == {"control"}
    assert ab.relation.precision.epsilon == pytest.approx(2.0)
    assert ab.relation.witness.contains([3.0], [1.5])
    assert not ab.relation.witness.contains([3.0], [0.5])
    u = ab.relation.interface.concrete_inputs([3.0], [1.5], [4.0])
    np.testing.assert_allclose(u.elements(), [[4.0]])
    assert ab.conditional()  # the first pair is up to whoever runs the two systems
    # the other order of choices: verification
    back = check_certificate(
        SystemPair(scalar(x=100, u=5), scalar(x=90, u=9, w=None), answers="abstract"),
        V, Decrease(0.5, 1.0, level=2.0),
    ).as_abstraction()  # fmt: skip
    assert back.relation.kind == "simulation" and back.relation.left == "concrete"
    assert back.relation.interface is None


def test_answer_must_be_an_allowed_input():
    """The abstraction may use |u| <= 5, the system only 4: the condition 'input' fails."""
    pair = SystemPair(scalar(x=100, u=4), scalar(x=90, u=5, w=None))
    with pytest.raises(CertificateNotProven) as e:
        check_certificate(pair, MaxAffine.gap([[1.0]], [[1.0]]), Decrease(0.5, 1.0, level=2.0))
    assert e.value.slacks["input"] == pytest.approx(-1)
    assert e.value.counterexample["condition"] == "input"


# --------------------------------------------------------------------- the check, both rules


def random_problem(rng, n=2, m=1):
    A = rng.uniform(-0.6, 0.6, (n, n))
    B = rng.uniform(-1, 1, (n, m))
    s = LinearSystem(
        A, B, Box([-5] * n, [5] * n), Box([-1] * m, [1] * m), E=np.eye(n),
        disturbance=Box([-0.1] * n, [0.2] * n), c=rng.uniform(-0.1, 0.1, n),
    )  # fmt: skip
    V = MaxAffine(rng.uniform(-1, 1, (5, n)), rng.uniform(-0.2, 0.2, 5))
    F = AffineFeedback(rng.uniform(-0.1, 0.1, (m, n)))
    return s, V, F


@pytest.mark.parametrize("form", ["sum", "max"])
@pytest.mark.parametrize("free", [False, True])
def test_linear_rule_gives_the_exact_smallest_slack(form, free):
    """Against a dense sample with all vertices: never above it, and close to it."""
    rng = np.random.default_rng(3)
    for _ in range(5):
        s, V, F = random_problem(rng)
        d = Decrease(0.7, 0.3, gain=0.4 if free else 0.0, form=form, level=1.0)
        p = certificates.CertificateProblem(s, V, d, None if free else F)
        slacks = certificates._linear_rule(p).slacks
        g = np.linspace(-5, 5, 161)
        z = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
        z = z[V(z) <= 1.0]
        least = math.inf
        for v in np.linspace(-1, 1, 21) if free else [0.0]:
            for w in ([-0.1, -0.1], [-0.1, 0.2], [0.2, -0.1], [0.2, 0.2]):
                nxt = p.successor(z, np.full((len(z), int(free)), v), np.tile(w, (len(z), 1)))
                room = np.array([d.next(a, abs(v)) for a in V(z)]) - V(nxt)
                least = min(least, room.min())
        assert slacks["decrease"] <= least + 1e-9
        assert slacks["decrease"] >= least - 0.15


@pytest.mark.parametrize("form", ["sum", "max"])
def test_box_rule_is_below_the_linear_rule(form):
    rng = np.random.default_rng(5)
    s, V, F = random_problem(rng)
    exact = certificates._linear_rule(
        certificates.CertificateProblem(s, V, Decrease(0.7, 0.3, form=form, level=1.0), F)
    ).slacks
    d = Decrease(0.7, 0.3 - exact["decrease"] + 0.1, form="sum", level=1.0)
    a = check_certificate(s, V, d, F, rule="linear")
    b = check_certificate(s, V, d, F, rule="boxes")
    for k in a.slacks:
        assert 0 <= b.slacks[k] + 1e-9 <= a.slacks[k] + 1e-6


def test_two_systems_with_a_gain():
    """The error e = x - xh follows e+ = 0.2 e + w when u = v - 0.3 (x - xh); with an abstract
    system that moves at half the input, the gap grows by the gain 0.5 |v|."""
    S = scalar(x=100, u=30)
    A = LinearSystem([[0.5]], [[0.5]], Box([-20], [20]), Box([-4], [4]))
    F = AffineFeedback([[-0.3, 0.3]], L=[[1.0]])
    V = MaxAffine.gap([[1.0]], [[1.0]])
    c = check_certificate(SystemPair(S, A), V, Decrease(0.2, 1.0, gain=0.5, level=4.0), F)
    assert c.slacks["decrease"] == pytest.approx(0, abs=1e-9)
    assert c.problem.numbers.c == pytest.approx(3.0)  # 1 + 0.5 * 4
    assert c.precision() == pytest.approx(4.0)
    with pytest.raises(CertificateNotProven) as e:
        check_certificate(SystemPair(S, A), V, Decrease(0.2, 1.0, gain=0.4, level=4.0), F)
    ce = e.value.counterexample
    assert ce["condition"] == "decrease"
    gap = abs(ce["successor"][0] - ce["successor"][1])
    assert gap > 0.2 * abs(ce["state"][0] - ce["state"][1]) + 1 + 0.4 * abs(ce["free_input"][0])


def test_failure_is_not_a_verdict():
    """V = |x| for a stable rotation: true for V = x'x only, and no wrong yes."""
    a = 0.95 * np.array([[0.8, -0.6], [0.6, 0.8]])
    s = LinearSystem(a, None, Box([-1, -1], [1, 1]), NONE)
    with pytest.raises(CertificateNotProven) as e:
        check_certificate(s, MaxAffine.distance([0, 0]), barrier_decrease(1.0))
    assert e.value.counterexample is not None
    assert check_certificate(s, Quadratic(np.eye(2)), barrier_decrease(0.9)).rule == "matrix"
    c = check_certificate(s, Quadratic(np.eye(2)), barrier_decrease(0.9), rule="boxes")
    assert c.rule == "boxes"
    assert c.safety(Box([-0.96, -0.96], [0.96, 0.96])).claim.specification == "safety"
    with pytest.raises(CertificateNotProven):
        c.safety(Box([-0.9, -0.9], [0.9, 0.9]))  # sqrt(0.9) = 0.949


def test_too_few_boxes_say_so():
    a = 0.95 * np.array([[0.8, -0.6], [0.6, 0.8]])
    s = LinearSystem(a, None, Box([-1, -1], [1, 1]), NONE)
    with pytest.raises(CertificateNotProven, match="no state where it fails was found") as e:
        check_certificate(
            s, Quadratic(np.eye(2)), barrier_decrease(0.9), rule="boxes", max_boxes=10
        )
    assert e.value.counterexample is None


def test_leaving_the_state_set_is_refused():
    """V may shrink while x leaves the set where the model is known."""
    s = LinearSystem([[1.0]], None, Box([-1], [1]), NONE, c=[0.5])
    with pytest.raises(CertificateNotProven) as e:
        check_certificate(s, MaxAffine([[-1.0]]), Decrease(1.0, 0.0))
    assert e.value.slacks["stays"] == pytest.approx(-0.5)
    assert e.value.slacks["decrease"] == pytest.approx(0.5)


def test_model_learned_from_data_keeps_its_guarantee():
    class Learned:
        guarantee = Guarantee(
            ModelContainment(), confidence=0.99, sources=(Citation("makdesi2024datadriven"),)
        )

        def successor_box(self, x_lo, x_hi, u_lo, u_hi):
            return 0.5 * x_lo - 1, 0.5 * x_hi + 1

    s = DataDrivenSystem(Box([-10], [10]), Box([-1], [1]), Learned())
    c = check_certificate(s, ABS, Decrease(0.5, 1.1))
    assert c.rule == "boxes"
    g = c.settles(Box([-3], [3]))
    assert g.overall_confidence() == pytest.approx(0.99)
    assert Learned.guarantee in g.depends_on


def test_empty_answer_of_a_model_proves_nothing():
    class Nothing:
        def successor_box(self, x_lo, x_hi, u_lo, u_hi):
            return np.ones_like(x_lo), -np.ones_like(x_lo)

    s = DataDrivenSystem(Box([-1], [1]), Box([-1], [1]), Nothing())
    with pytest.raises(CertificateNotProven):
        check_certificate(s, ABS, Decrease(0.5, 100.0), max_boxes=100)


def test_empty_region_is_refused():
    for rule in ("linear", "boxes"):
        with pytest.raises(CertificateNotProven, match="no state"):
            check_certificate(scalar(), ABS, barrier_decrease(-1.0), rule=rule)


def test_strict_check_without_allowance():
    s = scalar(a=0.5)
    c = check_certificate(s, ABS, Decrease(0.5, 1.0 + 1e-6), tol=0.0)
    assert c.slacks["decrease"] > 0
    assert "allowance" not in c.safety(level=4.0).note


# ----------------------------------------------------------------------------- safe inputs


def test_safe_inputs_of_the_example():
    """At x = 4: 2 + u + 1 <= 4 and 2 + u - 1 >= -4, so u in [-5, 1]; 3 becomes 1."""
    c = check_certificate(scalar(u=9), ABS, barrier_decrease(4.0), AffineFeedback([[0.0]]))
    hull = c.safe_inputs([4.0]).box_hull()
    np.testing.assert_allclose([hull.lo[0], hull.hi[0]], [-5, 1])
    assert c.correct([4.0], [3.0])[0] == pytest.approx(1)
    assert c.correct([4.0], [-0.5])[0] == -0.5  # safe already: unchanged
    with pytest.raises(ValueError, match="not in the set"):
        c.safe_inputs([4.5])
    most = replace(c, evidence=Evidence("most_states", share=0.01, law="uniform"))
    with pytest.raises(ValueError, match="share"):
        most.correct([4.0], [3.0])


def test_corrected_inputs_are_nearest_and_keep_the_level():
    rng = np.random.default_rng(2)
    A = np.array([[1.1, 0.2], [0.0, 1.05]])
    K = np.array([[0.5, 0.0], [0.0, 0.5]]) - A
    s = LinearSystem(A, np.eye(2), Box([-3, -3], [3, 3]), Box([-4, -4], [4, 4]), E=np.eye(2),
                     disturbance=Box([-0.3, -0.3], [0.3, 0.3]))  # fmt: skip
    V = MaxAffine([[1, 0], [-1, 0], [0, 1], [0, -1], [0.7, 0.7]])
    c = check_certificate(s, V, barrier_decrease(1.0), AffineFeedback(K))
    x = np.zeros(2)
    for _ in range(200):
        ask = rng.uniform(-4, 4, 2)
        u = c.correct(x, ask)
        P = c.safe_inputs(x)
        assert P.contains(u)
        some = rng.uniform(-4, 4, (200, 2))
        some = some[P.contains(some)]
        assert np.all(np.linalg.norm(some - ask, axis=1) >= np.linalg.norm(u - ask) - 1e-9)
        x = s.step(x, u, rng.choice([-0.3, 0.3], 2))
        assert V(x) <= 1 + 1e-9
        x = x / max(1.0, V(x))


# ------------------------------------------------------------------------- the finite model


def test_two_cells_win_the_safety_game():
    s = scalar(a=1.2, u=3.0)
    c = check_certificate(s, ABS, barrier_decrease(4.0), AffineFeedback([[-0.7]]))
    ab = c.as_abstraction()
    assert ab.relation.kind == "alternating_simulation" and ab.relation.left == "abstract"
    game = ab.abstract.finite_transitions().safety([True, False])
    won = np.asarray(getattr(game, "winning", game))
    assert won.tolist() == [True, False]
    assert ab.relation.witness.abstract_state(np.array([[3.0], [5.0]])).tolist() == [0, 1]
    report = check_relation(
        ab,
        lambda x, u, rng: s.step(x, u, rng.uniform(-1, 1, 1)),
        rng=np.random.default_rng(0),
        n=200,
    )
    assert report.n_moves > 0 and not report.refuted


def test_a_controller_of_the_two_cells_refines_to_the_feedback():
    class Stay:
        def allowed_inputs(self, q):
            return [0] if q == 0 else []

    c = check_certificate(
        scalar(a=1.2, u=3.0), ABS, barrier_decrease(4.0), AffineFeedback([[-0.7]])
    )
    refined = refine(Stay(), c.as_abstraction())
    np.testing.assert_allclose(np.ravel(refined(np.array([2.0]))), [-1.4])
    assert refined(np.array([5.0])) is None  # outside the level set


def test_without_controller_the_two_cells_simulate_every_run():
    ab = check_certificate(scalar(), ABS, barrier_decrease(4.0)).as_abstraction()
    assert ab.relation.kind == "simulation" and ab.relation.left == "concrete"
    assert ab.relation.transfers == {"verification"}
    assert ab.abstract.successors(0, 0).tolist() == [0]
    assert ab.abstract.successors(1, 0).tolist() == [0, 1]


# ------------------------------------------------------------------------------- evidence


def test_most_states_never_become_a_claim_about_runs():
    c = check_certificate(scalar(), ABS, Decrease(0.5, 1.0, level=4.0))
    most = replace(c, evidence=Evidence("most_states", share=0.01, law="uniform", confidence=0.99))
    for ask in (most.safety, most.as_abstraction, lambda: most.settles(Box([-3], [3]))):
        with pytest.raises(ValueError, match="share 0.01"):
            ask()
    with pytest.raises(ValueError):
        most.new_run()


def test_new_run_gives_its_own_statement_only():
    c = check_certificate(scalar(), ABS, Decrease(0.5, 1.0, level=4.0))
    e = Evidence("new_run", share=0.05, law="uniform on [-1, 1]", steps=20, confidence=0.999)
    run = replace(c, evidence=e)
    with pytest.raises(ValueError, match="new_run"):
        run.safety()
    with pytest.raises(ValueError, match="new_run"):
        run.as_abstraction()
    g = run.new_run()
    assert g.claim.probability == pytest.approx(0.95) and g.claim.steps == 20
    assert g.confidence == 0.999
    assert g.status == "new_unproven"  # no source given with the evidence
    with pytest.raises(ValueError, match="all times"):
        replace(c, evidence=Evidence(steps=5)).safety()


def test_confidences_and_assumptions_reach_the_guarantee():
    slope = Assumption("slope", origin="estimated", confidence=0.95,
                       parameters={"norm": "inf", "region": "[-10, 10]"})  # fmt: skip
    e = Evidence(confidence=0.99, assumptions=(slope,), fixed_first=False, correction="3 numbers")
    g = check_certificate(scalar(), ABS, barrier_decrease(4.0), evidence=e).safety()
    assert g.overall_confidence() == pytest.approx(0.94)
    assert "3 numbers" in g.note
    unknown = Assumption("slope", origin="estimated", certified=False)
    e = Evidence(assumptions=(unknown,))
    g = check_certificate(scalar(), ABS, barrier_decrease(4.0), evidence=e).safety()
    assert g.overall_confidence() is None


@pytest.mark.parametrize(
    "bad",
    [
        {"coverage": "some"},
        {"coverage": "most_states"},
        {"share": 0.1},
        {"coverage": "new_run", "law": "uniform"},
        {"fixed_first": False},
        {"confidence": 2},
        {"steps": 0},
    ],
)
def test_incomplete_evidence_is_refused(bad):
    with pytest.raises(ValueError):
        Evidence(**bad)


# -------------------------------------------------------------------------- parts and rules


def test_bounds_on_boxes_contain_the_values():
    rng = np.random.default_rng(0)
    for V in (
        MaxAffine(rng.normal(size=(4, 3)), rng.normal(size=4)),
        Quadratic(np.diag([1.0, 2, 3]) + 0.3),
        Quadratic([[1.0, 2, 0], [2, -1, 0], [0, 0, 0.5]]),
    ):
        c, r = rng.normal(size=(50, 3)), rng.uniform(0, 1, (50, 3))
        low, high = V.bounds(c - r, c + r)
        for _ in range(100):
            v = V(c + r * rng.uniform(-1, 1, c.shape))
            assert np.all(low <= v + 1e-12) and np.all(v <= high + 1e-12)
        point, same = V.bounds(c, c)
        np.testing.assert_allclose(point, V(c), atol=1e-12)
        np.testing.assert_allclose(same, V(c), atol=1e-12)


def test_problems_that_no_rule_takes():
    f = DiscreteTimeSystem(lambda x, u, w: np.sin(x), Box([-1], [1]), Box([0], [0]))
    with pytest.raises(TypeError, match="no rule"):
        check_certificate(f, ABS, barrier_decrease(1.0))
    with pytest.raises(TypeError, match="does not take"):
        check_certificate(scalar(), Quadratic([[1.0]]), barrier_decrease(1.0), rule="linear")
    with pytest.raises(KeyError):
        check_certificate(scalar(), ABS, barrier_decrease(1.0), rule="other")
    with pytest.raises(ValueError, match="mean"):
        check_certificate(scalar(), ABS, Decrease(0.5, 1, average=True))
    with pytest.raises(ValueError, match="steps"):
        check_certificate(scalar(), ABS, Decrease(0.5, 1, time="continuous"))
    with pytest.raises(ValueError, match="every state"):
        e = Evidence("most_states", share=0.1, law="uniform")
        check_certificate(scalar(), ABS, Decrease(0.5, 1), evidence=e)
    with pytest.raises(ValueError, match="different inputs"):
        A = LinearSystem([[0.5]], [[1.0, 0.0]], Box([-1], [1]), Box([-1, -1], [1, 1]))
        check_certificate(SystemPair(scalar(u=1), A), MaxAffine([[1.0, -1.0]]), Decrease(1))


def test_list_of_rules_is_open():
    name = "test_rule"
    register_certificate_rule(
        name, lambda p: False, lambda p: certificates.RuleResult({"decrease": 1.0}, True)
    )
    try:
        assert name in certificate_rules()
        with pytest.raises(ValueError):
            register_certificate_rule(name, None, None)
    finally:
        del certificates._RULES[name]


def test_plain_data():
    import json

    c = check_certificate(
        scalar(a=1.2, u=3.0), ABS, barrier_decrease(4.0), AffineFeedback([[-0.7]])
    )
    assert json.loads(json.dumps(c.to_dict()))["type"] == "certificate"
    json.dumps(c.as_abstraction().to_dict())
    assert "slack" in repr(c)
