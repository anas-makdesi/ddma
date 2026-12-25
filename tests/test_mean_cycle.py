"""Cycles of smallest average weight (Karp 1978; Chaturvedi and McConnell 2017)."""

import itertools

import numpy as np
import pytest

from ddma.synthesis.mean_cycle import (
    largest_mean_cycle,
    smallest_mean_cycle,
    smallest_mean_cycles,
)


def all_cycles(edges, n):
    """Every simple cycle by trying all orders of all subsets: (average, states)."""
    out = []
    for m in range(1, n + 1):
        for c in itertools.permutations(range(n), m):
            if c[0] == min(c) and all(e in edges for e in zip(c, c[1:] + c[:1])):
                out.append((sum(edges[e] for e in zip(c, c[1:] + c[:1])) / m, c))
    return out


@pytest.mark.parametrize("seed", range(25))
def test_against_all_cycles(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 6))
    edges = {
        (a, b): int(rng.integers(-3, 4)) for a in range(n) for b in range(n) if rng.random() < 0.45
    }
    s, t = np.array(list(edges), int).reshape(-1, 2).T
    w = list(edges.values())
    cycles = all_cycles(edges, n)
    best, worst = smallest_mean_cycle(s, t, w, n), largest_mean_cycle(s, t, w, n)
    if not cycles:
        assert best is None and worst is None and smallest_mean_cycles(s, t, w, n) == []
        return
    assert best.value == pytest.approx(min(cycles)[0])
    assert worst.value == pytest.approx(max(cycles)[0])
    found = smallest_mean_cycles(s, t, w, n, limit=1000)
    turned = {c.states[(i := c.states.index(min(c.states))) :] + c.states[:i] for c in found}
    assert turned == {c for v, c in cycles if v == pytest.approx(best.value)}
    assert len(turned) == len(found) and found[0] == best


def test_limits_and_refusals():
    # complete graph, all weights 1: every cycle is a best one
    s, t = np.array(list(itertools.product(range(5), repeat=2))).T
    assert len(smallest_mean_cycles(s, t, np.ones(25), 5, limit=7)) == 7
    assert len(smallest_mean_cycles(s, t, np.ones(25), 5, limit=1)) == 1
    with pytest.raises(ValueError, match="one entry per edge"):
        smallest_mean_cycle([0], [0, 0], [1], 1)
    with pytest.raises(ValueError, match="finite"):
        smallest_mean_cycle([0], [0], [np.nan], 1)
    with pytest.raises(ValueError, match="outside"):
        smallest_mean_cycle([0], [3], [1], 2)
