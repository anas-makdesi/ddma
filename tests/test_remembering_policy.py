"""A controller that remembers the abstract state (R-0100, items 1 and 2), on finite chains whose
probabilities are computed exactly."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import linprog

from ddma import core

KIND = "stochastic_simulation"
Y_C = np.array([0.0, 0.1, 0.2, 0.3, 1.0])  # outputs of the concrete chain
Y_A = np.array([0.05, 0.15, 0.25, 1.0])  # outputs of the smaller chain
EPS = 0.11
RELATED = np.abs(Y_C[:, None] - Y_A[None]) <= EPS  # up to three abstract states per state
N, N_P = 3, 2


def _rows(rng, n_from, common, spread):
    """Rows (n_from, N_P, n) close to ``common[p]``."""
    noise = rng.dirichlet(np.ones(common.shape[1]), (n_from, N_P))
    return (1 - spread) * common[None] + spread * noise


def _joint(p, q):
    """A joint law of ``p`` and ``q`` with the largest probability of related pairs."""
    m, n = RELATED.shape
    rows = np.kron(np.eye(m), np.ones(n))
    cols = np.kron(np.ones(m), np.eye(n))
    res = linprog(-RELATED.ravel().astype(float), A_eq=np.vstack([rows, cols]), b_eq=np.r_[p, q])
    assert -res.fun == pytest.approx(core.largest_coupling(p, q, RELATED), abs=1e-9)
    return np.maximum(res.x.reshape(m, n), 0.0)


class Coupled:
    """The relation with the joint laws of :func:`_joint`."""

    name = "test_coupling"

    def __init__(self, P_c, P_a):
        self.joint = {}
        self.delta = 0.0
        for x, q in np.argwhere(RELATED):
            for p in range(N_P):
                J = _joint(P_c[x, p], P_a[q, p])
                self.joint[x, q, p] = J
                self.delta = max(self.delta, 1 - J[RELATED].sum())

    def contains(self, x, q):
        return bool(RELATED[int(np.ravel(x)[0]), int(np.ravel(q)[0])])

    def first_abstract_state(self, x):
        related = np.flatnonzero(RELATED[int(np.ravel(x)[0])])
        return int(related[0]) if related.size else None

    def next_abstract_state(self, rng, x_next, x, q, p, u):
        row = self.joint[int(np.ravel(x)[0]), int(q), int(p)][int(np.ravel(x_next)[0])]
        return int(rng.choice(len(row), p=np.maximum(row, 0) / row.sum()))

    def sample_related(self, rng, x):
        related = np.flatnonzero(RELATED[int(np.ravel(x)[0])])
        return int(rng.choice(related)) if related.size else None

    def to_dict(self):
        return {"type": "witness", "name": self.name}


def _finite(P, y):
    model = core.MarkovTransitions.from_dense(P)
    space = core.Box([0.0], [1.0])
    return core.FiniteStochasticSystem(
        model, output_space=space, output_map=core.PointOutput(y[:, None])
    )


@pytest.fixture(scope="module")
def pair():
    rng = np.random.default_rng(3)
    good_c = np.array([[0.3, 0.3, 0.2, 0.17, 0.03], [0.1, 0.2, 0.3, 0.38, 0.02]])
    good_a = np.array([[0.45, 0.32, 0.2, 0.03], [0.2, 0.3, 0.48, 0.02]])
    P_c, P_a = _rows(rng, 5, good_c, 0.05), _rows(rng, 4, good_a, 0.05)
    return P_c, P_a, Coupled(P_c, P_a)


def _abstraction(pair, delta=None):
    P_c, P_a, w = pair
    r = core.Relation(
        KIND, "abstract", core.Distance(), core.Precision(EPS, w.delta if delta is None else delta),
        w, core.SameInput(),
    )  # fmt: skip
    g = core.Guarantee(core.RelationHolds(r), sources=(core.Citation("haesaert2017verification"),))
    return core.Abstraction(_finite(P_c, Y_C), _finite(P_a, Y_A), r, (g,), core.Method("test"))


SAFE = core.Box([-0.1], [0.45])


def _exact(pair, policy, x0, q0, recovery):
    """The probability that the first N + 1 states are safe, by listing the pairs."""
    P_c, _, w = pair
    good = SAFE.contains(Y_C[:, None])
    now, total = {(x0, q0): 1.0}, 0.0
    for t in range(N + 1):
        now = {k: v for k, v in now.items() if good[k[0]]}
        if t == N:
            total = sum(now.values())
            break
        after = {}
        for (x, q), v in now.items():
            if q is None or policy[t, q] < 0:
                for x1, p1 in enumerate(P_c[x, recovery]):
                    after[x1, None] = after.get((x1, None), 0.0) + v * p1
                continue
            J = w.joint[x, q, policy[t, q]]
            for x1, q1 in np.ndindex(J.shape):
                key = (x1, q1 if RELATED[x1, q1] else None)
                after[key] = after.get(key, 0.0) + v * J[x1, q1]
        now = after
    return total


def test_bounds_hold_for_the_exact_probabilities(pair):
    A = _abstraction(pair)
    assert 0 < A.relation.precision.delta < 0.1
    b = core.probability_bounds(A, N, safe=SAFE, recovery=lambda x, t: [0])
    assert isinstance(b.controller, core.RememberingPolicy)
    assert b.guarantee.results[0] == "R-0100"
    assert "remember the abstract state" in b.guarantee.claim.conditions
    rng = np.random.default_rng(0)
    for x, q in np.argwhere(RELATED):
        # the worst use of the time after a separation still meets the bound
        value = min(_exact(pair, b.controller.policy, x, q, p) for p in range(N_P))
        assert b.lower[q] <= value + 1e-12
        # every policy on the memory stays below the upper number
        for _ in range(5):
            other = rng.integers(N_P, size=(N, 4))
            assert _exact(pair, other, x, q, 0) <= b.upper[q] + 1e-12
    assert b.lower[0] > 0.5


def test_the_simulated_controller_is_the_exact_one(pair):
    A = _abstraction(pair)
    b = core.probability_bounds(A, N, safe=SAFE, recovery=lambda x, t: [0])
    x0, runs, rng = 1, 4000, np.random.default_rng(1)
    q0 = b.controller.start([x0])
    good = SAFE.contains(Y_C[:, None])
    ok = separated = 0
    for _ in range(runs):
        xs, memory, us = b.controller.closed_loop([x0], rng)
        assert len(xs) == N + 1 == len(memory) == len(us) + 1
        ok += np.all(good[xs[:, 0].astype(int)])
        lost = [m is None for m in memory]
        assert lost == sorted(lost)  # without resume the memory does not come back
        separated += lost[-1]
    exact = _exact(pair, b.controller.policy, x0, q0, 0)
    assert abs(ok / runs - exact) < 4 * np.sqrt(exact * (1 - exact) / runs)
    delta = A.relation.precision.delta
    assert 0 < separated / runs < 1 - (1 - delta) ** N + 4 * np.sqrt(delta * N / runs)


def test_a_run_longer_than_the_bounds(pair):
    A = _abstraction(pair)
    b = core.probability_bounds(A, N, safe=SAFE, recovery=lambda x, t: [1])
    xs, memory, us = b.controller.closed_loop([1.0], np.random.default_rng(0), horizon=N + 3)
    assert len(us) == N + 3 and np.all(us[N:] == 1) and memory[-1] is None


def test_at_uses_the_first_memory(pair):
    b = core.probability_bounds(_abstraction(pair), N, safe=SAFE)
    low, high = b.at(np.array([[0.0], [2.0]]))
    q = [b.controller.start([x]) for x in (0, 2)]
    np.testing.assert_array_equal(low, b.lower[q])
    np.testing.assert_array_equal(high, b.upper[q])
    assert b.controller.recovery is None
    # no recovery: no input is known once the two have separated
    assert b.controller.choose([0.0], 0, None) == (None, None)


def test_resume_starts_the_memory_again(pair):
    A = _abstraction(pair)
    base = core.probability_bounds(A, N, safe=SAFE).controller
    again = core.RememberingPolicy(A, policy=base.policy, resume=True)

    class Away(Coupled):
        def next_abstract_state(self, *args):
            return 3  # related to state 4 only

    w = Away(*pair[:2])
    far = core.Relation(KIND, "abstract", core.Distance(), A.relation.precision, w,
                        core.SameInput())  # fmt: skip
    g = core.Guarantee(core.RelationHolds(far), sources=(core.Citation("x"),))
    B = core.Abstraction(A.concrete, A.abstract, far, (g,), core.Method("test"))
    rng = np.random.default_rng(0)
    for resume, expected in ((False, None), (True, 0)):
        c = core.RememberingPolicy(B, policy=base.policy, resume=resume)
        assert c.update(rng, [1.0], [1.0], 0, 0, [0]) == expected
    with pytest.raises(ValueError, match="horizon"):
        again.closed_loop([1.0], rng)
    with pytest.raises(ValueError, match="either policy"):
        core.RememberingPolicy(A)


def test_the_test_of_a_coupled_relation(pair):
    A = _abstraction(pair)
    states = np.arange(5)
    ok = core.check_relation(A, states=states, successors=2000, rng=np.random.default_rng(0))
    assert not ok.refuted and ok.n_moves > 0
    wrong = _abstraction(pair, delta=1e-4)
    bad = core.check_relation(wrong, states=states, successors=4000, rng=np.random.default_rng(0))
    assert bad.refuted and bad.counterexamples[0].condition == "distribution"


def test_wrong_calls(pair):
    A = _abstraction(pair)
    b = core.probability_bounds(A, N, safe=SAFE)
    with pytest.raises(ValueError, match="not a model of the abstract system"):
        core.probability_bounds(A, N, safe=SAFE, model=_other_model())
    single = _other_model()
    with pytest.raises(ValueError, match="recovery"):
        core.probability_bounds(single, 1, safe=SAFE, recovery=lambda x, t: [0])
    with pytest.raises(ValueError, match="CoupledWitness"):
        core.probability_bounds(single, 1, safe=SAFE, model=single)
    with pytest.raises(TypeError, match="joint law"):
        core.RememberingPolicy(single, b.guarantee, policy=b.controller.policy)


def _other_model():
    import ddma

    s = core.StochasticSystem.from_nominal(
        core.LinearSystem([[0.5]], [[1.0]], core.Box([-1], [1]), core.FiniteSet([[0.0]])),
        core.GaussianNoise(std=[0.1]),
    )
    grid = ddma.RectangularPartition.uniform([-1.0], [1.0], [4])
    return core.interval_abstraction(s, grid, core.FinitePointPartition([[0.0]]))
