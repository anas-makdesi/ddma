"""Badings, Poonawala, Stoelinga and Jansen, "Correct-by-construction reach-avoid control of
partially observable linear stochastic systems" (``badings2023correct``, read as
arXiv:2103.02398v4), Table I: controllers that act on the estimate of a Kalman filter.

What is compared:

1. ``margins``, the method of the paper (Thm. 2): the target is made smaller and the sets to avoid
   larger by a distance that the error of the estimate keeps with probability 0.999. The paper
   computes ranges of probabilities (each widened by a small number); ddma computes the
   probabilities themselves, so its numbers should be equal or a little larger.
2. ``risk``, the variant of ddma without a distance (R-0281), on the same cells.
3. how often both controllers succeed in simulated runs. A run counts when the controller stops, the
   state is then in the target, and it was never in a set to avoid.

**Printed settings that do not give the printed numbers.** Taken from the public code of the authors
(https://github.com/LAVA-LAB/FBA, commit 959ed82) instead, each with the printed value behind it:

- package delivery: target [-5, -2]^2 (printed [-4, -2]^2); cells of width 1, 0.8, 0.6, 0.5, 0.25
  around (0, -0.5) (printed: the box [-6, 6]^2);
- drone in space: first covariance diag(0.5, 0.01, ...) (printed: 2 in place of 0.5). The system,
  target and obstacles are scenario 3 of the code; the paper shows them in a figure.

The term (1 - 0.999)(N + 1) of Thm. 2 is printed here separately. The numbers of the paper agree
with the ones *before* it is subtracted. With two steps as one, target and obstacles are checked
only at every second step, here as in the paper (N = 24 steps are 12 double steps).

**Not reproduced**: the spacecraft rows and Table II (its estimate jumps in four coordinates that
depend on each other, ddma has exact probabilities for two); the 48 x 48 grid (0.961 in the paper,
0.922 when the rounding of the code is imitated); the drone in space with much noise in the system
and little in the sensors (0.731). The other rows of the drone in space fit the distance for 0.99,
the present setting of the code, and not the printed 0.999.

Run:  python reproductions/arxiv2023_badings_filter.py
"""

import sys

import numpy as np
from scipy.linalg import block_diag
from scipy.stats import norm

from ddma import RectangularPartition
from ddma.core import (
    Box,
    FiniteSet,
    GaussianFilter,
    GaussianNoise,
    LinearSystem,
    NoisySensor,
    StochasticSystem,
    UnionSet,
)
from ddma.methods.kalman_abstraction import kalman_bounds
from ddma.methods.target_point_abstraction import group_steps

BETA = 0.999
INF = np.inf


def linear(A, B, W, bound, c=None):
    """x+ = A x + B u + c + w, w ~ N(0, W), |u_i| <= bound."""
    n, m = np.shape(B)
    nominal = LinearSystem(A, B, Box([-INF] * n, [INF] * n), Box([-bound] * m, [bound] * m), c=c)
    return StochasticSystem.from_nominal(nominal, GaussianNoise(0.0, W))


# ------------------------------------------------------------------ package delivery
DELIVERY = {12: 1.0, 16: 0.8, 20: 0.6, 24: 0.5, 48: 0.25}  # cells per axis: width
DELIVERY_PAPER = {12: 0.000, 16: 0.028, 20: 0.952, 24: 0.952, 48: 0.961}
CODE_TARGET, PRINTED_TARGET = Box([-5, -5], [-2, -2]), Box([-4, -4], [-2, -2])
BUILDING = Box([0, -5], [1, 1])


def delivery():
    return GaussianFilter(
        linear(np.diag([0.9, 0.8]), 1.4 * np.eye(2), 0.1 * np.eye(2), 1.0),
        NoisySensor(GaussianNoise(0.0, 0.1 * np.eye(2))),
        GaussianNoise([4.25, -4.25], 0.5 * np.eye(2)),
    )


def delivery_cells(n):
    half = 0.5 * n * DELIVERY[n]
    return RectangularPartition.uniform([-half, -half - 0.5], [half, half - 0.5], [n, n])


def like_the_code(n, theta=1e-3, floor=1e-4):
    """The number of the authors' code for the package delivery: every probability is cut to four
    digits and widened by ``theta`` on both sides, and the lowest mean is taken. Only for this
    example: the coordinates are independent and there is one target and one set to avoid."""
    from ddma.methods.kalman_abstraction import _enabled_targets, error_margin

    F, X, N = delivery(), delivery_cells(n), 24
    A, B = F.nominal.A, F.nominal.B
    points = X.cell_centers(X.all_indices())
    first, row = _enabled_targets(
        X, points, A, np.linalg.inv(B) @ A, F.drift, np.linalg.inv(B), F.nominal.input_space, 10**6
    )
    V = np.zeros(X.n_cells)
    for k in range(N, 0, -1):
        e = error_margin(F.step(k).cov, BETA)
        std = np.sqrt(np.diag(F.step(k).spread))

        def mass(box, std=std):
            """Per coordinate (points, cells): the probability of landing in the cell and the
            box."""
            out = []
            for i, g in enumerate(X.edges):
                c = 0.5 * (g[1:] + g[:-1])
                cut = np.clip(g, box.lo[i], box.hi[i])
                out.append(np.diff(norm.cdf((cut - c[:, None]) / std[i]), axis=1))
            return out

        down = lambda p: np.floor(p / floor) * floor  # noqa: E731
        goal = Box(CODE_TARGET.lo + e, CODE_TARGET.hi - e)
        bad = Box(BUILDING.lo - e, BUILDING.hi + e)
        whole, g, b = (np.kron(*mass(S)) for S in (Box(X.lo, X.hi), goal, bad))
        P = down(np.maximum(whole - g - b, 0.0))
        P = np.c_[P, down(g.sum(axis=1)), down(b.sum(axis=1))]
        P = np.c_[P, np.maximum(1.0 - P.sum(axis=1), 0.0)]
        value = np.r_[V, 1.0, 0.0, 0.0]
        low = np.where(P > 0, np.maximum(P - theta, 1e-4), 0.0)
        high = np.where(P > 0, np.minimum(P + theta, 1.0), 0.0)
        high[:, -1] = np.minimum(P[:, -1] + theta, 1.0)
        order = np.argsort(value)
        low, high, value = low[:, order], high[:, order], value[order]
        room, left = high - low, 1.0 - low.sum(axis=1)
        before = np.cumsum(room, axis=1) - room
        mean = (low + np.clip(left[:, None] - before, 0.0, room)) @ value
        best = np.full(X.n_cells, 0.0)
        some = np.flatnonzero(np.diff(first))
        best[some] = np.maximum.reduceat(mean[row], first[some])
        V = best
    return V[X.index_of([[4.25, -4.25]])[0]]


# ------------------------------------------------------------------ drones
def _drone_box(*sides):
    """A box in the positions; the speeds are free."""
    lo = [v for a, _ in sides for v in (a, -INF)]
    return Box(lo, [v for _, b in sides for v in (b, INF)])


FLAT_TARGET = _drone_box((-11, -5), (5, 11))
FLAT_WALLS = UnionSet(
    _drone_box(*p)
    for p in (
        ((-9.5, -3.5), (-2, 3)),
        ((0, 4.5), (-10, -6)),
        ((-0.7, 5), (-1.5, 3)),
        ((1, 4), (8, 11)),
    )
)
TARGET_3D = _drone_box((6, 10), (5, 9), (-5, -2))
WALLS_3D = UnionSet(
    _drone_box(*p)
    for p in (
        ((-5, 0), (1, 9), (-5, -2)),
        ((-5, 0), (1, 4.5), (-2, 6)),
        ((-5, 0), (7.5, 9), (-2, 6)),
        ((-5, 0), (1, 9), (6, 9)),
        ((0.5, 5.5), (1, 4), (-5, 3)),
        ((-11, -9), (-2, 2), (-5, -1)),
        ((-6, 2), (-9, -4), (-5, -1)),
        ((6, 10), (-9, -3.6), (-5, -1)),
        ((-4, 1), (-3.4, -0.5), (-5, 4)),
    )
)
FLAT_PAPER = {0.1: 0.983, 1.0: 0.782}
#: size of the noise of the system, of the three position sensors: number of the paper
PAPER_3D = {
    (0.1, (0.1, 0.1, 0.1)): 0.982,
    (1.0, (0.1, 0.1, 0.1)): 0.731,
    (0.1, (1.0, 1.0, 1.0)): 0.972,
    (1.0, (1.0, 1.0, 1.0)): 0.518,
    (1.0, (0.1, 0.1, 1.0)): 0.628,
    (1.0, (0.1, 1.0, 0.1)): 0.653,
}


def flat_drone(f):
    A = block_diag([[1, 0.95], [0, 0.9]], [[1, 0.93], [0, 0.96]])
    B = block_diag([[0.48], [0.94]], [[0.43], [0.92]])
    return GaussianFilter(
        group_steps(linear(A, B, f * np.diag([0.1, 0.02] * 2), 4.0), 2),
        NoisySensor.linear(np.eye(4)[::2], GaussianNoise(0.0, 0.1 * f * np.eye(2))),
        GaussianNoise([-8.0, 0, -8, 0], np.diag([2.0, 0.01] * 2)),
    )


def drone(f, g):
    A = block_diag(*[[[1, 1], [0, 1]]] * 3)
    B = block_diag(*[[[0.5], [1]]] * 3)
    return GaussianFilter(
        group_steps(linear(A, B, f * np.diag([0.1, 0.02] * 3), 4.0), 2),
        NoisySensor.linear(np.eye(6)[::2], GaussianNoise(0.0, 0.1 * np.diag(g))),
        GaussianNoise([-9.5, 0, 7.5, 0, -4, 0], np.diag([0.5, 0.01] * 3)),
    )


FLAT_CELLS = RectangularPartition.uniform([-11, -3.75] * 2, [11, 3.75] * 2, [11, 5] * 2)
CELLS_3D = RectangularPartition.uniform(
    [-11, -2.25, -9, -2.25, -5, -2.25], [11, 2.25, 9, 2.25, 9, 2.25], [11, 3, 9, 3, 7, 3]
)


# ------------------------------------------------------------------ heated room
def heated_room():
    """The room of the guide on noisy readings (tac2017_lesser.py, second part)."""
    nominal = LinearSystem(
        [[1 - 0.0167]], [[0.8]], Box([-INF], [INF]), FiniteSet([[0.0], [1.0]]), c=[0.0167 * 6]
    )
    return GaussianFilter(
        StochasticSystem.from_nominal(nominal, GaussianNoise(0.0, std=[0.5])),
        NoisySensor(GaussianNoise(0.0, std=[1.0])),
        GaussianNoise(20.0, std=[1.0]),
    )


def room_bounds(n):
    return kalman_bounds(
        heated_room(),
        RectangularPartition.uniform([15.0], [24.5], [n]),
        5,
        safe=Box([17.5], [22.0]),
        inputs=[[0.0], [1.0]],
    )


# ------------------------------------------------------------------ comparison
def success(r, target, avoid, runs=4000):
    """The share of simulated runs that succeed."""
    x, _, ended = r.controller.simulate(runs, np.random.default_rng(1))
    good = ended >= 0
    good[good] = target.contains(x[good, ended[good]])
    hit = avoid.contains(np.nan_to_num(x, nan=1e6).reshape(-1, x.shape[2]))
    return float(np.mean(good & ~hit.reshape(x.shape[:2]).any(axis=1)))


def both(F, X, N, target, avoid, runs=4000):
    """For ``margins`` and ``risk``: proven before the term of Thm. 2, proven, simulated."""
    out = []
    for account in ("margins", "risk"):
        r = kalman_bounds(F, X, N, target=target, avoid=avoid, account=account, beta=BETA)
        before = r.proven + r.loss if r.proven > 0 else 0.0
        out += [before, r.proven, success(r, target, avoid, runs)]
    return out


HEAD = (
    f"{'':28}{'paper':>7} | margins: {'before':>7}{'proven':>8}{'runs':>7}"
    f" | risk:{'proven':>8}{'runs':>7}"
)


def line(name, paper, v):
    paper = f"{paper:.3f}" if np.isfinite(paper) else "-"
    left = f"{v[0]:>7.3f}{v[1]:>8.3f}{v[2]:>7.3f}"
    print(f"{name:28}{paper:>7} | {'':9}{left} | {'':5}{v[4]:>8.3f}{v[5]:>7.3f}")


def main(large=True):
    print("Package delivery, target of the authors' code")
    print(HEAD)
    for n in DELIVERY:
        line(f"  {n} x {n} cells", DELIVERY_PAPER[n],
             both(delivery(), delivery_cells(n), 24, CODE_TARGET, BUILDING))  # fmt: skip
    print("\n  with the widened four-digit probabilities of the authors' code, before the term:")
    for n in (12, 16, 20, 24):
        print(f"  {n} x {n} cells: {like_the_code(n):.3f} (paper {DELIVERY_PAPER[n]:.3f})")
    print("\nPackage delivery, target as printed (no number in the paper belongs to it)")
    print(HEAD)
    for n in DELIVERY:
        line(f"  {n} x {n} cells", np.nan,
             both(delivery(), delivery_cells(n), 24, PRINTED_TARGET, BUILDING))  # fmt: skip
    print("\nDrone in the plane")
    print(HEAD)
    for f, value in FLAT_PAPER.items():
        line(f"  noise {f:g}", value, both(flat_drone(f), FLAT_CELLS, 12, FLAT_TARGET, FLAT_WALLS))
    if large:
        print("\nDrone in space (noise of the system; of the sensors)")
        print(HEAD)
        for (f, g), value in PAPER_3D.items():
            name = f"  {f:g}; {', '.join(f'{v:g}' for v in g)}"
            F = drone(f, g)
            line(name, value, both(F, CELLS_3D, 12, TARGET_3D, WALLS_3D, 2000))
            r = kalman_bounds(
                F, CELLS_3D, 12, target=TARGET_3D, avoid=WALLS_3D, account="margins", beta=0.99
            )
            print(
                f"{'     distance for 0.99':35} | {'':9}{r.proven + r.loss:>7.3f}{r.proven:>8.3f}"
            )
    print("\nHeated room of the guide, between 17.5 and 22 degrees for 5 steps (risk)")
    for n in (38, 95, 190, 380):
        r = room_bounds(n)
        x, _, _ = r.controller.simulate(40_000, np.random.default_rng(0))
        ok = np.mean(np.all((x >= 17.5) & (x <= 22.0), axis=(1, 2)))
        print(f"  {n} cells: proven {r.proven:.3f}, simulated {ok:.3f}")


if __name__ == "__main__":
    main("--short" not in sys.argv)
