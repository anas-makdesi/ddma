"""Finite dynamic Bayesian networks (ddma.methods.bayesian_network, R-0144)."""

import numpy as np
import pytest

from ddma.core import Box, DiscreteTimeSystem, FiniteSet, GaussianNoise, StochasticSystem
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.methods.bayesian_network import network_safety, out_weights, slices_needed

A = np.array([[0.7, 0.0], [-0.2, 0.7]])


def system(noise=None, **options):
    plane = Box([-np.inf] * 2, [np.inf] * 2)
    f = DiscreteTimeSystem(lambda x, u, w=None: x @ A.T, plane, FiniteSet(np.zeros((1, 1))))
    noise = GaussianNoise([0, 0], 0.16 * np.eye(2)) if noise is None else noise
    return StochasticSystem.from_nominal(f, noise, **options)


def test_slices_of_table_1():
    """Table 1 of soudjani2015dynamic, row of the network (two digits)."""
    printed = [1.2e3, 3.6e3, 6.0e3, 8.5e3, 1.1e4, 1.3e4, 1.6e4, 1.8e4]
    for n, m in enumerate(printed, start=1):
        Phi = np.eye(n) + np.eye(n, k=-1)
        need = slices_needed(Phi, [0.2] * n, [2.0] * n, 10, 0.2)
        assert np.all(need == need[0]) and float(f"{need[0]:.1e}") == m
        width = 2.0 / need
        assert 10 * out_weights(Phi, [0.2] * n, [2.0] * n) @ width <= 0.2 * (1 + 1e-9)


def test_error_bound_against_simulation():
    X = RectangularPartition.uniform([-1, -1], [1, 1], [41, 41])
    r = network_safety(system(), X, A, 3)
    assert r.error == pytest.approx(r.source_error / 2)
    rng, x0 = np.random.default_rng(0), np.array([0.99, -0.6])
    x, inside = np.tile(x0, (100_000, 1)), np.ones(100_000, bool)
    for _ in range(3):
        x = x @ A.T + rng.normal(0, 0.4, x.shape)
        inside &= np.all(np.abs(x) <= 1, axis=1)
    q = int(X.index_of(x0[None])[0])
    assert abs(inside.mean() - r.probability[q]) < 0.02
    assert r.lower[q] <= inside.mean() <= r.upper[q]
    # one row per value of what a coordinate depends on, not one per cell
    assert r.model.marginals[0].n_rows == 41 + 1


def test_wrong_arguments():
    X = RectangularPartition.uniform([-1, -1], [1, 1], [3, 3])
    with pytest.raises(TypeError, match="independent"):
        network_safety(system(GaussianNoise([0, 0], [[0.1, 0.05], [0.05, 0.1]])), X, A, 3)
    with pytest.raises(ValueError, match="constant noise size"):
        network_safety(system(clip_to=Box([-1, -1], [1, 1])), X, A, 3)
    with pytest.raises(ValueError, match="slopes"):
        out_weights(np.eye(3), [1, 1], [1, 1])
