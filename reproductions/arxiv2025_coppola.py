"""Multi-resolution bisimulations (Coppola, Schnitzer, Giacobbe, Abate and Mazo 2025,
arXiv:2509.17739v1), Examples 1 to 3 and Sec. VII.

1. Examples 1 to 3 (x+ = 2 x): the models that the source draws, checked by the solver.
2. Sec. VII-A, B, D: two linear systems and one with two pieces.
3. Sec. VII-C: the nonlinear system on the source's box, which some runs leave, and on a larger box
   that none leaves; the bound that shows it is incrementally stable there.
4. Table I, ddma's column against the source's own column.
5. The same accuracy with a plain grid of equal cells, and with one factor per cell as in the
   source's (17).

The source's clusters are random and its code is not published, so the numbers of states can only
agree roughly. Not reproduced (docs/REPRODUCTION.md): the column of Tazaki and Imura in Table I, the
curves of Figs. 5 to 8, and the run times.

Run: python reproductions/arxiv2025_coppola.py [--full]
     (about a minute; about five minutes with --full)
"""

import argparse
from fractions import Fraction

import numpy as np

from ddma.core import Box
from ddma.core.system.exponential import matrix_exponential
from ddma.core.system.statespace import DiscreteTimeSystem, LinearSystem
from ddma.methods.multiresolution_bisimulation import (
    Mesh,
    MeshTooCoarse,
    MultiresolutionBisimulation,
    multiresolution_bisimulation,
    piecewise,
)

NO_INPUT = Box(np.zeros(0), np.zeros(0))
SQUARE = Box([-1, -1], [1, 1])


def linear(A, X=SQUARE):
    return LinearSystem(A=A, B=np.zeros((len(A), 0)), state_space=X, input_space=NO_INPUT)


ROTATION = linear(0.4 * np.array([[1, -1], [1, 1.0]]))  # (28)
SAMPLED = linear(matrix_exponential(0.05 * np.array([[-7, 1], [8, -10.0]])))  # (29)


def nonlinear(X):
    """(30)"""
    return DiscreteTimeSystem(
        lambda x, u, w: np.column_stack([0.5 * x[:, 0], 0.5 * x[:, 1] + 0.5 * x[:, 0] ** 2]),
        state_space=X, input_space=NO_INPUT,
    )  # fmt: skip


PIECES = DiscreteTimeSystem(  # (31); the source gives no domain
    lambda x, u, w: np.column_stack([
        0.8 * x[:, 0],
        piecewise(x[:, 1] * x[:, 1] - 0.25, 3.2 * x[:, 1] ** 3, 0.8 * x[:, 1]),
    ]),
    state_space=SQUARE, input_space=NO_INPUT,
)  # fmt: skip


def bound(a, b):
    """The bound a |xi| + b."""
    return lambda p: a * np.linalg.norm(p, axis=1) + b


def grid(X, k):
    """The centres of k equal cells per axis."""
    axes = [lo + (np.arange(k) + 0.5) / k * (hi - lo) for lo, hi in zip(X.lo, X.hi)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, X.dim)


def intervals(lo, hi, points, asked):
    """The model of x+ = 2 x whose state q stands for [lo_q, hi_q], proven or an error."""
    lo, hi, points = (np.asarray(v, float) for v in (lo, hi, points))
    X = Box([lo.min()], [hi.max()])
    rows = tuple(
        (([Fraction(1)], Fraction(b) - Fraction(p)), ([Fraction(-1)], Fraction(p) - Fraction(a)))
        for a, b, p in zip(lo, hi, points)
    )
    assert np.array_equal(np.sort(lo)[1:], np.sort(hi)[:-1])  # they cover X
    mesh = Mesh(X, points[:, None], rows)
    after = mesh.index_of(2 * points[:, None])
    m = MultiresolutionBisimulation(
        linear(np.array([[2.0]]), X), mesh, after, np.ones(2 * len(points)),
        np.maximum(hi - points, points - lo), np.broadcast_to(asked, len(points)).astype(float),
        np.array([hi.max()]),
    )  # fmt: skip
    m.verify()
    return m


def examples():
    print("1. Examples 1 to 3, x+ = 2 x, proven until the domain is left")

    def halved(points, half, levels=4):
        k = 0.5 ** np.arange(levels)[:, None]
        p, h = (k * np.array(points, float)).ravel(), (k * np.array(half, float)).ravel()
        return p - h, p + h, p

    found = [
        ("Example 1, [1, 16], bound 1", intervals(*halved([9, 11, 13, 15], [1] * 4), 1.0), 16),
        ("Example 1, [1, 16], bound 0.5",
         intervals(*halved(np.arange(8.5, 16), [0.5] * 8), 0.5), 32),
    ]  # fmt: skip
    lo, hi, p = halved([13, 9], [3, 1])
    slope = (3 - 0.5) / (13 - 1)  # the affine bound with 3 at 13 and 0.5 at 1
    found.append(
        ("Example 2, [1, 16], affine bound", intervals(lo, hi, p, 0.5 + slope * (p - 1)), 8)
    )
    p = 1.5 * 2.0 ** np.arange(10)
    found.append(
        ("Example 3, [1, 1024], bound xi/3", intervals(p * 2 / 3, p * 4 / 3, p, p / 3), 10)
    )
    for name, m, said in found:
        print(f"  {name}: {m.n_states} states (source {said}), "
              f"bounds {m.bounds.min():.3g} to {m.bounds.max():.3g}")  # fmt: skip


def attempt(system, resolution, n=None, **kw):
    try:
        m = multiresolution_bisimulation(system, resolution, n, **kw)
    except MeshTooCoarse as e:
        return None, f"none found ({e.mesh.n_cells} cells tried)"
    kind = "bisimulation" if m.two_sided else "simulation"
    tried = " -> ".join(map(str, m.rounds))
    return m, f"{tried} states, bounds {m.bounds.min():.2f} to {m.bounds.max():.2f}, {kind}"


def section_seven():
    print("2. Sec. VII-A, B, D")
    for name, s, r, n, said in (
        ("A, bound 0.3 |xi| + 0.5", ROTATION, bound(0.3, 0.5), 30, "30"),
        ("A, bound 0.3 |xi| + 0.3", ROTATION, bound(0.3, 0.3), 200, "200"),
        ("B, bound 0.5", SAMPLED, 0.5, 150, "150 -> 171, worst bound about 0.4"),
        ("D, bound 0.3 |xi| + 0.5", PIECES, bound(0.3, 0.5), 300, "300"),
    ):
        print(f"  {name}: {attempt(s, r, n)[1]} (source {said})", flush=True)


def nonlinear_system(full):
    print("3. Sec. VII-C, bound 0.3 |xi| + 0.5")
    small, large = Box([-0.5, -0.5], [3, 5]), Box([-0.5, -0.5], [3, 9])
    for name, X, n, said in (
        ("source's box", small, 400, "source 400"),
        ("source's box", small, 300, "source 300 -> 358"),
        ("box [-0.5, 3] x [-0.5, 9]", large, 400, "not in the source"),
    )[None if full else 1 : None if full else 2]:
        m, text = attempt(nonlinear(X), bound(0.3, 0.5), n, samples=10_000)
        print(f"  {name}: {text} ({said})", flush=True)
        if m.leaves is not None:
            x = np.array([[3.0, 5.0]])
            y = nonlinear(X).step(x, np.zeros((1, 0)))[0]
            print(f"    leaves the box, for example (3, 5) -> ({y[0]:g}, {y[1]:g})")
    # incremental stability: |x_k - x'_k| = |x_0 - x'_0| / 2^k and
    # |y_k - y'_k| <= (|y_0 - y'_0| + 2 |x_0 + x'_0| |x_0 - x'_0|) / 2^k
    rng, f = np.random.default_rng(0), nonlinear(large)
    a, b = (large.lo + (large.hi - large.lo) * rng.random((10_000, 2)) for _ in range(2))
    limit = np.abs(a - b)
    limit[:, 1] += 2 * np.abs(a[:, 0] + b[:, 0]) * limit[:, 0]
    worst = 0.0
    for k in range(1, 21):
        a, b = f.step(a, np.zeros((len(a), 0))), f.step(b, np.zeros((len(b), 0)))
        worst = max(worst, float(np.max(np.abs(a - b) / (limit / 2**k))))
    print(f"  distance of two runs over its bound that halves in each step: at most {worst:.3f}")


def table_one(full):
    print("4. Table I, x+ = (28), one bound everywhere")
    for eps, starts, said in ((0.3, 60, 152), (0.2, 200, 203), (0.1, 1100, 1431)):
        if eps > 0.1 or full:
            text = attempt(ROTATION, eps, starts)[1]
            print(f"  bound {eps}: {text} (source {said})", flush=True)


def comparisons(full):
    print("5. Fewest cells k x k of a plain grid that do, one factor per side")
    box = Box([-0.5, -0.5], [3, 5])
    for name, s, r in (
        ("A, 0.3 |xi| + 0.5", ROTATION, bound(0.3, 0.5)),
        ("A, 0.3 |xi| + 0.3", ROTATION, bound(0.3, 0.3)),
        ("A, 0.3", ROTATION, 0.3),
        ("A, 0.2", ROTATION, 0.2),
        ("B, 0.5", SAMPLED, 0.5),
        ("C, 0.3 |xi| + 0.5", nonlinear(box), bound(0.3, 0.5)),
        ("D, 0.3 |xi| + 0.5", PIECES, bound(0.3, 0.5)),
    ):
        for k in range(2, 20):
            points = grid(s.state_space, k)
            m, text = attempt(s, r, points=points, max_refinements=0)
            if m is not None:
                break
        print(f"  {name}: {k} x {k}, {text}", flush=True)
    if full:
        text = attempt(ROTATION, 0.1, points=grid(SQUARE, 33), max_refinements=0)[1]
        print(f"  A, 0.1: 33 x 33 (smaller ones not tried), {text}", flush=True)
    print("   One factor per cell, as in (17), from the source's first number of cells")
    for name, r, n in (
        ("0.3 |xi| + 0.5", bound(0.3, 0.5), 30),
        ("0.3 |xi| + 0.3", bound(0.3, 0.3), 200),
    ):
        for seed in range(3 if full else 1):
            text = attempt(ROTATION, r, n, template="cell", refine="cut", seed=seed,
                           max_states=2500)[1]  # fmt: skip
            print(f"  A, {name}, seed {seed}: {text}", flush=True)


def main(full):
    examples()
    section_seven()
    nonlinear_system(full)
    table_one(full)
    comparisons(full)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    main(parser.parse_args().full)
