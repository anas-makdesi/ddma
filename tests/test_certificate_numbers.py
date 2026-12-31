"""The certificate functions that ddma had before the common record (R-0295) give the same numbers
through it."""

from types import SimpleNamespace

import numpy as np
import pytest

from ddma.core import Box, DriftCondition, LinearSystem
from ddma.core.system.timedomain import ContinuousTime
from ddma.methods import small_gain as sg
from ddma.methods.approximate_bisimulation import bisimulation_function
from ddma.methods.compositional import NetworkSimulationFunction
from ddma.methods.hierarchical_control import simulation_function
from ddma.methods.incremental_stability import incremental_certificate
from ddma.methods.stochastic_neural_simulation import TransferCertificate
from ddma.numerics.certificates import quadratic_decay_certificate


def test_hierarchical_simulation_function():
    """`girard2009hierarchical`, Thm. 1: max(V_0, gamma(nu)), and the runs keep to it."""
    U, X = Box([-1], [1]), Box([-9, -9], [9, 9])
    s = LinearSystem([[0, 1.0], [0, 0]], [[0], [1.0]], X, U, C=[[1.0, 0]], time=ContinuousTime())
    a = LinearSystem([[0.0]], [[1.0]], Box([-9], [9]), U, C=[[1.0]], time=ContinuousTime())
    f = simulation_function(s, a, [[1.0], [0.0]], K=[[-2.0, -3.0]]).function
    d = f.decrease()
    for nu, v0 in ((0.0, 0.0), (0.3, 0.0), (0.3, 5.0), (2.0, 0.1)):
        assert d.largest(v0, nu) == pytest.approx(f.output_bound(nu, v0), rel=1e-12)
    # the inequality itself at random states: V' <= -rate V + rate gain |uh|
    rng = np.random.default_rng(0)
    h = 1e-6
    for _ in range(200):
        x, xh, uh = rng.uniform(-1, 1, 2), rng.uniform(-1, 1, 1), rng.uniform(-1, 1, 1)
        u = f.interface.concrete_inputs(x, xh, uh)
        v = f.value(x, xh)
        after = f.value(x + h * s.rhs(x, u), xh + h * a.rhs(xh, uh))
        assert (after - v) / h <= -d.kappa * v + d.offset(abs(uh[0])) + 1e-4


def test_network_functions():
    f = sg.AlternatingFunction(1.0, 0.8, 0.1, 0.02, rho_ext=0.5)
    V = sg.compose([f, f], [(1,), (0,)])
    d = V.decrease()
    assert (d.form, d.kappa) == ("max", V.rate)
    for v in (0.0, 0.01, 2.0):
        assert d.offset(v) == V.level(v) == d.limit(v)
        assert d.keeps(V.level(v), v)
    N = SimpleNamespace(rate=0.7, input_coeff=0.3)
    e = NetworkSimulationFunction.decrease(N)
    for nu, v0 in ((0.0, 1.0), (2.0, 0.1)):
        assert e.largest(v0, nu) == pytest.approx(NetworkSimulationFunction.level(N, nu, v0))


def test_incremental_function():
    A, B = np.array([[0.5, 0.1], [0.0, 0.4]]), np.array([[1.0], [0.5]])
    c = incremental_certificate(A, A, B, B, time="discrete", P=np.eye(2))
    d = c.decrease()
    assert d.offset(0.2) == c.input_term(0.2) and d.kappa == c.rate
    ct = incremental_certificate(A - np.eye(2), A - np.eye(2), B, B, time="continuous", P=np.eye(2))
    assert ct.decrease().limit(0.2) == pytest.approx(ct.input_term(0.2))
    with pytest.raises(ValueError, match="gain"):
        incremental_certificate(A, A, time="discrete", P=np.eye(2)).decrease()


def test_bisimulation_function_never_grows():
    U = Box([-1], [1])
    s = LinearSystem([[0.5]], [[1.0]], Box([-9], [9]), U)
    f = bisimulation_function(s, s, U, U)
    d = f.decrease()
    assert d.keeps(0.3) and d.largest(3.0) == 3.0 and not d.decreases
    q = quadratic_decay_certificate(np.array([[0.5]]), np.array([[1.0]]), rate=0.6, time="discrete")
    assert q.decrease().settling_time(1.0, 0.3) == 3  # 0.6^2 = 0.36, 0.6^3 = 0.216


def test_functions_of_random_systems():
    t = DriftCondition(0.5, 0.1)
    d = t.decrease()
    for time in (0.0, 1.0, 7.0):
        assert d.bound(2.0, time) == pytest.approx(t.mean(2.0, time), rel=1e-12)
    assert d.chance(0.5, 4.0, 3.0) == t.exceedance(0.5, 4.0, 3.0)
    c = TransferCertificate(lambda q: q[:, 0], None, None, 0.1, 1.0, ((0.9, 0.01), (1.0, 1e-3)), 1)
    least = min(r.chance(0.2, 1.0, 10) for r in c.decreases())
    assert c.failure([[0.2]], 10)[0] == least
