"""Relations measured in energy (R-0164): the bound, the two relation kinds, two steps in a row."""

import json
from dataclasses import replace

import numpy as np
import pytest

from ddma import core
from ddma.core import Box, EnergyBound, EnergyDistance, LinearSystem, Precision, Relation

CT = core.ContinuousTime()


def _holds(relation):
    """The one guarantee an abstraction needs: its relation holds."""
    return (core.Guarantee(core.RelationHolds(relation), results=("R-0164",)),)


RN = {n: Box([-np.inf] * n, [np.inf] * n) for n in (1, 2, 3)}


def linear(A, B=None, E=None, C=None, **kw):
    A = np.atleast_2d(np.asarray(A, float))
    n = len(A)
    B = np.ones((n, 1)) if B is None else np.asarray(B, float).reshape(n, -1)
    C = np.eye(n) if C is None else np.atleast_2d(np.asarray(C, float))
    args = dict(E=None if E is None else np.asarray(E, float).reshape(n, -1), C=C, time=CT,
                state_space=RN[n], input_space=RN[B.shape[1]], output_space=RN[len(C)])  # fmt: skip
    return LinearSystem(A, B, **{**args, **kw})


def similarity(bound, **kw):
    args = dict(left="concrete", output_match=EnergyDistance(), precision=Precision(bound))
    return Relation("energy_similarity", **{**args, **kw})


def step(concrete, abstract, bound, **kw):
    r = similarity(bound, **kw)
    g = core.Guarantee(core.RelationHolds(r), results=("R-0164",))
    return core.Abstraction(concrete, abstract, r, (g,), core.Method("test"))


def run(A, B, inputs, h):
    """States of x' = A x + B u with u held over steps of length h, from zero."""
    n, m = np.shape(B)
    M = core.matrix_exponential(np.block([[A, B], [np.zeros((m, n + m))]]) * h)
    X = [np.zeros(n)]
    for u in inputs[:-1]:
        X.append(M[:n, :n] @ X[-1] + M[:n, n:] @ u)
    return np.array(X)


# ---------------------------------------------------------------- the bound
def test_total_and_quadratic_form_agree():
    e = EnergyBound(0.7, 0.2, 1.5, 0.1)
    rng = np.random.default_rng(0)
    uc, ua = rng.normal(size=(2, 3))
    z = np.r_[uc, ua]
    want = e.total(np.sum((uc - ua) ** 2), np.sum(z**2))
    assert z @ e.input_matrix(3) @ z == pytest.approx(want)
    assert e.total(1, 2, disturbance=3, answer=4) == pytest.approx(0.7 + 0.4 + 4.5 - 0.4)
    assert e.same_input_gain == pytest.approx(np.sqrt(0.4))
    json.dumps(e.to_dict())


def test_unknown_weights_and_wrong_numbers_are_refused():
    e = EnergyBound(1, 1)
    with pytest.raises(ValueError, match="disturbance_weight is not known"):
        e.total(0, 0, disturbance=1)
    with pytest.raises(ValueError, match="virtual_weight is not known"):
        e.total(0, 0, virtual=1)
    assert e.total(1, 0, answer=5) == 1  # an unknown answer weight only loses a gain
    with pytest.raises(ValueError, match="an energy"):
        e.total(-1, 0)
    with pytest.raises(ValueError, match="an energy"):
        e.total(np.nan, 0)
    for bad in ((0, 1), (1, -1), (np.inf, 1), (1, 1, 0)):
        with pytest.raises(ValueError, match="finite and > 0"):
            EnergyBound(*bad)
    with pytest.raises(ValueError, match="positive definite"):
        EnergyBound(1, 1, storage=np.diag([1.0, -1.0]))
    with pytest.raises(ValueError, match="symmetric"):
        EnergyBound(1, 1, storage=[[1, 1], [0, 1]])
    units = np.diag([1e9, 1e-9])  # the same storage in other units of the states
    assert EnergyBound(1, 1, storage=units @ [[2, 1], [1, 2]] @ units).storage is not None
    with pytest.raises(ValueError, match="whole number"):
        EnergyBound(1, 1, external=1.5)


def test_storage_gives_first_states_and_single_times():
    P = np.array([[2.0, -0.5], [-0.5, 1.0]])
    e = EnergyBound(1, 1, storage=P)
    assert e.start_cost([1], [2]) == pytest.approx(2 - 2 + 4)
    xi = e.peak([[1.0]], [[1.0]], 1.0, 0.0) ** 2
    C = np.array([[1.0, -1.0]])
    assert np.linalg.eigvalsh(xi * P - C.T @ C)[0] == pytest.approx(0, abs=1e-12)  # smallest
    assert EnergyBound(1, 1).start_cost([0], [0]) == 0
    with pytest.raises(ValueError, match="no storage"):
        EnergyBound(1, 1).start_cost([1], [0])
    with pytest.raises(ValueError, match="needs the storage"):
        EnergyBound(1, 1).peak([[1.0]], [[1.0]], 1.0, 0.0)


def test_signal_energy():
    t = np.linspace(0, np.pi, 2001)
    assert core.signal_energy(np.sin(t), t) == pytest.approx(np.pi / 2, rel=1e-6)
    y = np.c_[np.sin(t), np.cos(t)]
    assert EnergyDistance().distance(y, 0 * y, t) == pytest.approx(np.pi)
    with pytest.raises(ValueError):
        core.signal_energy([1, 2], [0, 0])
    with pytest.raises(ValueError, match="whole runs"):
        EnergyDistance().matches([0], [0])


# ---------------------------------------------------------------- the definition on runs
def test_remark_1_of_the_source_on_runs():
    """x' = -x + u + 2d and x' = -x + u + d with the answer d_a = 2 d_c: the gap is the response
    to u_c - u_a alone (Pirastehzad et al. 2024, Remark 1)."""
    e = EnergyBound(1.0, 1e-9, disturbance_weight=4.0, answer_weight=1.0)
    h, N = 0.01, 3000
    t = h * np.arange(N)
    rng = np.random.default_rng(1)
    on = (t < 20)[:, None]
    uc, ua, dc = (np.repeat(rng.normal(size=(N // 500, 1)), 500, 0) * on for _ in range(3))
    yc = run(-np.eye(1), np.array([[1.0, 2.0]]), np.c_[uc, dc], h)
    ya = run(-np.eye(1), np.array([[1.0, 1.0]]), np.c_[ua, 2 * dc], h)

    def en(v):
        return float(np.sum(v**2) * h)  # exact for held signals

    rhs = e.total(en(uc - ua), en(uc) + en(ua), disturbance=en(dc), answer=en(2 * dc))
    assert EnergyDistance().distance(yc, ya, t) <= rhs
    assert EnergyDistance().distance(yc, ya, t) > 0.5 * en(uc - ua)  # slow inputs use it up


def test_a_free_disturbance_follows_the_wrong_model():
    """R-0164, item 5: x' = -x + u and x' = -x - u + d with d = k e. The joint system has the gain
    that the proof promises, for delta as small as wanted; the price is the answer weight."""
    for delta in (1e-2, 1e-6):
        k = 1 + np.sqrt(8 / delta)
        F = np.array([[-1.0, 0.0], [k, -1.0 - k]])  # states x_c, x_a
        G = np.array([[1.0, 0.0], [0.0, -1.0]])  # inputs u_c, u_a
        eta = 1 / k**2
        C = np.array([[1.0, -1.0], [np.sqrt(eta) * k, -np.sqrt(eta) * k]])
        w = np.r_[0, np.logspace(-3, 6, 400)]
        gain = max(
            np.linalg.norm(C @ np.linalg.solve(1j * v * np.eye(2) - F, G), 2) ** 2 for v in w
        )
        assert gain <= delta / 2


# ---------------------------------------------------------------- the relation kinds
C1 = linear(-1.0, E=[2.0])
A1 = linear(-1.0, E=[1.0])
E1 = EnergyBound(1.0, 0.1, 4.0, 1.0)


def test_similarity_record():
    a = step(C1, A1, E1)
    assert a.relation.transfers == {"verification_in_energy"}
    assert not a.relation.precision.exact
    assert a.relation.precision.to_dict()["epsilon"]["type"] == "energy_bound"
    json.dumps(a.relation.to_dict())
    assert "energy_similarity" in a.describe()


@pytest.mark.parametrize(
    "concrete, abstract, bound, kw, message",
    [
        (C1, A1, E1, {"left": "abstract"}, "concrete system on the left"),
        (C1, linear(0.0, E=[1.0]), E1, {}, "abstract system is not stable"),
        (C1, linear(-1.0, B=[[1.0, 1.0]], E=[1.0]), E1, {}, "as many"),
        (C1, A1, EnergyBound(1, 1, external=1), {}, "belong to energy_abstraction"),
        (C1, A1, EnergyBound(1, 1, feedback_bound=1), {}, "belong to energy_abstraction"),
        (C1, A1, E1, {"two_sided": True}, "symmetric only"),
        (C1, A1, 0.1, {}, "go together"),
        (C1, A1, E1, {"output_match": core.Distance()}, "go together"),
        (C1, A1, E1, {"witness": core.Identity()}, "no witness"),
        (C1, A1, EnergyBound(1, 1, storage=np.eye(3)), {}, "does not fit"),
        (C1, linear(-1.0, E=[1.0], disturbance=Box([-1], [1])), E1, {}, "bounded or random"),
        (C1, linear(-1.0, E=[1.0], c=[1.0]), E1, {}, "constant term"),
        (C1, linear(-1.0, E=[1.0], state_space=Box([-1], [1])), E1, {}, "drive the abstraction"),
        (linear(-1.0, E=[2.0], initial=Box([3], [4])), A1, E1, {}, "starts elsewhere"),
        (replace(C1, time=core.DiscreteTime()), A1, E1, {}, "continuous time"),
    ],
)
def test_similarity_refusals(concrete, abstract, bound, kw, message):
    with pytest.raises(core.RelationError, match=message):
        step(concrete, abstract, bound, **kw)


def test_sets_that_do_not_limit_the_definition():
    step(C1, linear(-1.0, E=[1.0], disturbance=Box([-np.inf], [np.inf])), E1)
    zero = Box([0], [0])
    step(linear(-1.0, E=[2.0], initial=zero), linear(-1.0, E=[1.0], initial=zero), E1)
    step(linear(-1.0, E=[2.0], initial=Box([3], [4])), A1, replace(E1, storage=np.eye(2)))


def test_time_scope_is_the_whole_run():
    a = step(C1, A1, E1)
    assert a.time_scope.kind == "whole_runs" and not a.time_scope.all_times
    assert "not at single instants (from zero first states)" in a.describe()
    b = step(C1, A1, replace(E1, storage=np.eye(2)))
    assert b.time_scope.note == ""
    # a chain that states no relation keeps the scope of its steps
    c = core.compose(a, step(linear(-3.0, E=[1.0]), A1, E1), strict=False)
    assert c.relation is None and c.time_scope.kind == "whole_runs"
    assert a.to_dict()["time_scope"]["kind"] == "whole_runs"


def test_peak_does_not_take_the_answer_off():
    """x_c' = -x_c + u_c, x_a' = -x_a - u_a + d, d = 5 (x_c - x_a), eta = 0.05 and a storage P that
    satisfies the inequality: from x(0) = P^-1 C' the first gap uses the bound up, although the
    answer spends energy later."""
    e = EnergyBound(1, 1, 1, 0.05, storage=[[0.19467, -0.19379], [-0.19379, 0.19391]])
    P, C = e.storage, np.array([[1.0, -1.0]])
    A = np.array([[-1.0, 0.0], [5.0, -6.0]])
    M = np.block([[A.T @ P + P @ A + (1 + 0.05 * 25) * C.T @ C, P @ np.diag([1.0, -1.0])],
                  [np.diag([1.0, -1.0]) @ P, -e.input_matrix(1)]])  # fmt: skip
    assert np.linalg.eigvalsh(M)[-1] < 0
    x0 = np.linalg.solve(P, C[0])
    start = e.start_cost(x0[:1], x0[1:])
    peak = e.peak([[1.0]], [[1.0]], 0, 0, start=start)
    assert peak == pytest.approx(abs(C[0] @ x0))
    with pytest.raises(TypeError):
        e.peak([[1.0]], [[1.0]], 0, 0, start=start, answer=1.0)


def test_an_energy_bound_never_enters_a_pointwise_relation():
    for kind, left in (("simulation", "concrete"), ("behaviour_inclusion", "concrete")):
        r = Relation(kind, left, EnergyDistance(), Precision(E1))
        with pytest.raises(core.RelationError, match="single instants"):
            core.Abstraction(C1, A1, r, _holds(r), core.Method("test"))
    with pytest.raises(ValueError, match="EnergyDistance"):
        core.Distance().matches([0.0], [0.0], Precision(E1))
    assert not {"control", "verification", "negative"} & step(C1, A1, E1).relation.transfers


def test_two_sided_without_disturbance():
    a = step(linear(-1.0), linear(-1.1), EnergyBound(1.0, 0.1), two_sided=True)
    assert a.relation.two_sided


class _Interface:
    name = "test"

    def concrete_inputs(self, x_c, x_a, u_a):
        return np.zeros(1)

    def to_dict(self):
        return {"type": "interface", "name": self.name}


def test_abstraction_record_and_refusals():
    plant = linear([[0.0, 1.0], [0.0, 0.0]], B=[0, 1], E=[[1, 0], [0, 1]], C=[1, 0])  # not stable
    model = linear(0.0, E=[[1.0, 1.0]])
    e = EnergyBound(1, 1, 1, virtual_weight=1, feedback_bound=1.5, external=1, storage=np.eye(3))

    def build(bound=e, plant=plant, model=model, **kw):
        args = dict(left="abstract", output_match=EnergyDistance(), precision=Precision(bound),
                    interface=_Interface())  # fmt: skip
        r = Relation("energy_abstraction", **{**args, **kw})
        return core.Abstraction(plant, model, r, _holds(r), core.Method("test"))

    a = build()
    assert a.relation.transfers == {"control_in_energy"}
    # an outside signal may be bounded: only d_a is picked in answer
    build(model=linear(0.0, E=[[1.0, 1.0]], disturbance=Box([-1, -np.inf], [1, np.inf])))
    for kw, message in (
        ({"left": "concrete"}, "abstraction on the left"),
        ({"interface": None}, "interface"),
        ({"bound": replace(e, external=None)}, "external signals"),
        ({"bound": replace(e, external=3)}, "external signals"),
        ({"bound": replace(e, feedback_bound=None)}, "feedback_bound"),
        ({"bound": replace(e, answer_weight=1.0)}, "no answer weight"),
        ({"bound": replace(e, storage=None)}, "needs the storage"),
        ({"plant": replace(plant, input_space=Box([-1], [1]))}, "may ask for any input"),
        ({"model": linear(0.0, E=[[1.0, 1.0]], disturbance=Box([-9, -9], [9, 9]))}, "is bounded"),
    ):
        with pytest.raises(core.RelationError, match=message):
            build(**kw)
    with pytest.raises(ValueError, match="not the output at each instant"):
        core.refine(None, a)


# ---------------------------------------------------------------- two steps
def test_two_steps_have_the_numbers_of_the_source():
    mid = linear(-1.2, E=[1.0])
    e12, e23 = EnergyBound(1.0, 0.1, 4.0, 0.5), EnergyBound(2.0, 0.2, 3.0, 0.7)
    a = core.compose(step(C1, mid, e12), step(mid, A1, e23))
    e = a.relation.precision.epsilon
    # a = mu_23 = 3, b = eta_12 = 0.5, k = 0.5
    assert e.gap_weight == pytest.approx((3 * 1 + 0.5 * 2) / (2 * 0.5))
    assert e.input_weight == pytest.approx(3 * (3 * 0.1 + 0.5 * 0.2) / 0.5)
    assert e.disturbance_weight == pytest.approx(2 * 3 * 4 / 0.5)
    assert e.answer_weight == pytest.approx(2 * 0.5 * 0.7 / 0.5)
    assert a.guarantees[0].results == ("R-0164",)


def test_two_steps_follow_from_the_two_inequalities():
    """The combination of the proof, term by term on random energies: whenever the two bounds
    hold, so does the third."""
    rng = np.random.default_rng(2)
    for middle in (True, False):
        for _ in range(200):
            w = rng.uniform(0.05, 5, size=8)
            e12, e23 = EnergyBound(*w[:4]), EnergyBound(*w[4:])
            u1, u3, d1, d2, d3, a, b = rng.normal(size=(7, 4)) * rng.uniform(0, 3, size=(7, 1))
            d2 = d2 * middle
            u2 = (u1 + u3) / 2

            def sq(v):
                return float(v @ v)

            r12 = e12.total(sq(u1 - u2), sq(u1) + sq(u2), disturbance=sq(d1), answer=sq(d2))
            r23 = e23.total(sq(u2 - u3), sq(u2) + sq(u3), disturbance=sq(d2), answer=sq(d3))
            if min(r12, r23) < 0:
                continue
            g12, g23 = a * np.sqrt(r12 / sq(a)), b * np.sqrt(r23 / sq(b))  # gaps that use it up
            r13 = e12.then(e23, middle).total(
                sq(u1 - u3), sq(u1) + sq(u3), disturbance=sq(d1), answer=sq(d3)
            )
            assert sq(g12 + g23) <= r13 * (1 + 1e-12)


def test_two_steps_without_the_weights_they_need():
    mid = linear(-1.2, E=[1.0])
    known, unknown = EnergyBound(1, 0.1, 1.0, 1.0), EnergyBound(1, 0.1)
    with pytest.raises(core.ChainError, match="does not apply"):
        core.compose(step(C1, mid, unknown), step(mid, A1, known))
    with pytest.raises(core.ChainError, match="does not apply"):
        core.compose(step(C1, mid, known), step(mid, A1, unknown))
    plain = linear(-1.2)  # no disturbance in the middle: nothing to cancel
    a = core.compose(step(C1, plain, unknown), step(plain, A1, unknown))
    e = a.relation.precision.epsilon
    assert (e.gap_weight, e.input_weight) == pytest.approx((1.0, 0.6))
    assert e.disturbance_weight is None and e.answer_weight is None


def test_two_steps_need_one_free_middle_system():
    e = EnergyBound(1.0, 0.1, 4.0, 1.0)
    mid, other = linear(-1.2, E=[1.0]), linear(-7.0, E=[1.0])
    with pytest.raises(core.ChainError, match="different matrices"):
        core.compose(step(C1, mid, e), step(other, A1, e))
    with pytest.raises(core.ChainError, match="different matrices"):
        core.compose(step(C1, linear(-1.2), e), step(mid, A1, e))
    core.compose(step(C1, mid, e), step(linear(-1.2, E=[1.0]), A1, e))  # equal matrices
    small = linear(-1.2, E=[1.0], input_space=Box([-1], [1]))
    with pytest.raises(core.ChainError, match="takes any input"):
        core.compose(step(C1, small, e), step(small, A1, e))
    with pytest.raises(ValueError, match="added abstract input"):
        e.then(replace(e, virtual_weight=1.0))


def test_other_chains_are_refused():
    assert "interface" in core.refused_chain_reason(
        Relation("energy_abstraction", "abstract", EnergyDistance(), Precision(E1)),
        Relation("energy_abstraction", "abstract", EnergyDistance(), Precision(E1)),
    )
