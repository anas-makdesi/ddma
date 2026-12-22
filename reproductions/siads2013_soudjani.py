"""Soudjani and Abate, SIADS 12 (2013), Sec. 6: errors of Markov chains on a grid (M4.6, #29).

Source: `soudjani2013adaptive`, read in the authors' copy. What runs here:

1. Gene model, Tables 6.2 and 6.3: the five error numbers E1 to E5 (bounds (3.7), (3.8), (3.9),
   (3.11)/(3.12), (3.14)) for two uniform grids, in the global and the local form. The sampling
   interval is not printed with the model, but follows from the numbers of Sec. 6.2.2: 1 s.
   The maxima are searched numerically, as in the source.
   Found: E4 and E5 agree. E1 to E3 agree only when the derivative of the density with respect to
   the mean is halved, (z - m) / (2 v) instead of (z - m) / v; with the right derivative they are
   about twice as large. In the local form of Table 6.2 the printed numbers are close to those
   obtained when a cell's neighbours along x3 are left out.
2. Gene model, Fig. 6.6: the safety probability on an adaptive grid (Alg. 3 with the faster cut
   the source suggests), against a direct numerical integration of the recursion of Thm. 2.1.
3. Benchmark of Sec. 6.1 in two dimensions: number of cells of the uniform and the adaptive grid.
   The source does not print the random matrices, so its Figs. 6.1 to 6.5 cannot be matched.
4. ddma's addition: the bounds beside those of an interval model on the same cells.

Not run: the version with two random modes (Sec. 6.2.2, Tables 6.4, 6.5, Fig. 6.7).

Run:  python reproductions/siads2013_soudjani.py
"""

from __future__ import annotations

import itertools

import numpy as np

import ddma
from ddma import benchmarks, core
from ddma.benchmarks import gene_regulation as gene
from ddma.methods.density_gridding import (
    GaussianSlopes,
    adaptive_grid,
    cell_errors,
    density_abstraction,
    uniform_grid,
)

N = 10
LO, HI = gene.SAFE.lo, gene.SAFE.hi
SIDE = HI - LO
F = np.array(
    [
        [1 - 2 * gene.K_D, 0, 0],
        [gene.K_R, 1 - gene.GAMMA_R, 0],
        [0, gene.K_P, 1 - gene.GAMMA_P],
    ]
)
#: variance of the noise = VAR x + VAR0
VAR = np.array([[0, 0, 0], [gene.K_R, gene.GAMMA_R, 0], [0, gene.K_P, gene.GAMMA_P]])
VAR0 = np.array([2 * gene.K_D * gene.D_SS, 0, 0])
MEAN0 = np.array([2 * gene.K_D * gene.D_SS, 0, 0])

GRIDS = {"Table 6.2": (4, 4, 4), "Table 6.3": (1, 1, 41)}
PRINTED = {
    ("Table 6.2", "global"): (7095.1, 1376.5, 799.3, 230.9, 13.6),
    ("Table 6.2", "local"): (1577.3, 283.4, 167.3, 48.6, 13.5),
    ("Table 6.3", "global"): (864.3, 402, 300, 219.2, 13.6),
    ("Table 6.3", "local"): (90.3, 42.4, 33.5, 24.1, 7.8),
}


def scale_slope(lo, hi):
    """Bounds of ds/dx for s = sqrt(VAR x + VAR0), which increases in x: VAR / (2 s)."""
    s1, s2 = (gene.noise_size(v, None, None)[:, :, None] for v in (lo, hi))
    return VAR / (2 * s2), VAR / (2 * s1)


def gene_slopes() -> GaussianSlopes:
    """The gene model with its slopes."""
    return GaussianSlopes(benchmarks.get("gene_regulation_soudjani").system, F, scale_slope)


# ------------------------------------------------------------------ 1. the two tables


def gradient(z, x, half: float):
    """dt/dx of the density t(z | x) of eq. (6.3), rows; ``half`` multiplies the part that comes
    from the mean (1 is right, 1/2 gives the printed numbers)."""
    m, v = x @ F.T + MEAN0, x @ VAR.T + VAR0
    r = z - m
    t = np.exp(-0.5 * np.sum(r**2 / v, axis=-1)) / np.sqrt(np.prod(2 * np.pi * v, axis=-1))
    return t[..., None] * (half * (r / v) @ F + ((r**2 / v - 1) / (2 * v)) @ VAR)


def sizes(g, d):
    """The three changes over a cell with edges ``d`` in (6.4) for gradients ``g``: rows (3, k)."""
    return np.stack(
        [
            np.linalg.norm(d) * np.linalg.norm(g, axis=-1),
            np.sqrt(3) * np.linalg.norm(g * d, axis=-1),
            np.abs(g) @ d,
        ]
    )


def largest(z_lo, z_hi, x_lo, x_hi, d, half, rng, first=1500, starts=1, rounds=7, shrink=0.5):
    """Largest values of :func:`sizes` over z and x in two boxes: random search, then ever
    smaller boxes around the ``starts`` best points of each."""
    lo, w = np.r_[z_lo, x_lo], np.r_[z_hi, x_hi] - np.r_[z_lo, x_lo]

    def values(y):
        p = lo + y * w
        return sizes(gradient(p[..., :3], p[..., 3:], half), d)

    y = rng.random((first, 6))
    v = values(y)
    best = np.empty(3)
    for q in range(3):
        top = np.argsort(-v[q])[:starts]
        at, value = y[top], v[q, top]
        for k in range(1, rounds):
            move = (rng.random((starts, 200, 6)) - 0.5) * 2.4 * shrink**k
            new = np.clip(at[:, None] + move, 0, 1)
            got = values(new)[q]
            i = got.argmax(axis=1)
            row = np.arange(starts)
            better = got[row, i] > value
            at[better], value[better] = new[row, i][better], got[row, i][better]
        best[q] = value.max()
    return best


def boxes(bins):
    """``(index, lo, edges)`` of the cells of a uniform grid."""
    d = SIDE / np.array(bins)
    index = np.array(list(itertools.product(*map(range, bins))))
    return index, LO + index * d, d


def slope_errors(bins, half):
    """E1, E2, E3: global, local, and local without the neighbours along x3."""
    rng = np.random.default_rng(0)
    index, lo, d = boxes(bins)
    everywhere = N * np.prod(SIDE) * largest(LO, HI, LO, HI, d, half, rng, 50_000, 5, 25, 0.8)
    # a gap of more than 7 standard deviations (0.32) along x3 adds less than 1e-9 of a term
    gap = np.abs(index[:, None, 2] - index[None, :, 2]) - 1
    near = gap * d[2] <= 7 * 0.32
    k = np.zeros((len(lo), len(lo), 3))
    for i, j in zip(*np.nonzero(near)):
        k[i, j] = largest(lo[j], lo[j] + d, lo[i], lo[i] + d, d, half, rng, 600)
    k *= N * np.prod(d)
    own = np.where((gap == -1)[..., None], k, 0.0)
    return everywhere, k.sum(axis=1).max(axis=0), own.sum(axis=1).max(axis=0)


def own_layer_range(slopes, bins):
    """E4 in the local form without the neighbours along x3."""
    index, lo, d = boxes(bins)
    k = slopes.change(lo, lo + d, lo, lo + d, "range")
    return N * np.prod(d) * np.where(index[:, None, 2] == index[None, :, 2], k, 0).sum(1).max()


def rules(n):
    """Gauss-Legendre nodes and weights on the safe set, ``n`` per coordinate."""
    out = []
    for i in range(3):
        x, w = np.polynomial.legendre.leggauss(n[i])
        out.append((LO[i] + SIDE[i] * (x + 1) / 2, w * SIDE[i] / 2))
    return out


def integral_error(bins):
    """E5 in the local form: N times the largest integral over the safe set of |t(z | x) -
    t(z | x')| with x, x' in one cell, over the corners and then around the best pair."""
    q = rules((24, 24, 160))
    rng = np.random.default_rng(0)

    def factors(x):
        m, s = F @ x + MEAN0, np.sqrt(VAR @ x + VAR0)
        return [
            np.exp(-0.5 * ((z - a) / b) ** 2) / (b * np.sqrt(2 * np.pi)) * w
            for (z, w), a, b in zip(q, m, s)
        ]

    def distance(x, y):
        p, r = factors(x), factors(y)
        a = np.einsum("i,j->ij", p[0], p[1])[..., None] * p[2]
        return np.abs(a - np.einsum("i,j->ij", r[0], r[1])[..., None] * r[2]).sum()

    index, lo, d = boxes(bins)
    corners = np.array(list(itertools.product([0.0, 1.0], repeat=3)))
    pairs = [np.r_[a, b] for a, b in itertools.combinations(corners, 2)]
    # the noise is smallest, and so the change largest, for small x2 and x3
    centre = LO + SIDE / 2
    order = np.argsort(np.abs(lo + d / 2 - centre)[:, :2] @ (1 / SIDE[:2]) + 0.01 * index[:, 2])
    best = 0.0
    for c in lo[order[[0, len(lo) // 8]]]:
        v = [distance(c + y[:3] * d, c + y[3:] * d) for y in pairs]
        for first in np.argsort(v)[-2:]:
            y, top = 0.05 + 0.9 * pairs[first], v[first]
            for k in range(80):
                new = np.clip(y + 0.4 * 0.95**k * rng.normal(size=6), 0, 1)
                value = distance(c + new[:3] * d, c + new[3:] * d)
                if value > top:
                    y, top = new, value
            best = max(best, top)
    return N * best


def tables(slopes):
    """Part 1. Returns the numbers for the test."""
    out = {}
    l1, l2, p1 = 0.4295, 0.6311, 0.9990
    # E(next x1 | l1) = p1 l1 + (1 - p1) l2 = (1 - 2 k_d D) l1 + 2 k_d D D_ss  (Sec. 6.2.2)
    interval = (p1 * l1 + (1 - p1) * l2 - l1) / (2 * gene.K_D * (gene.D_SS - l1))
    print(f"Sampling interval from the printed l1, l2, p1: {interval:.2f} s")
    whole = ddma.RectangularPartition.uniform(LO, HI, [1, 1, 1])
    for name, bins in GRIDS.items():
        print(f"{name}, grid {bins}: errors for {N} steps (above 1 they say nothing)")
        print("                                     E1       E2       E3       E4       E5")
        grid = ddma.RectangularPartition.uniform(LO, HI, bins)
        e4 = [cell_errors(slopes, g, N, kind="range").max() for g in (whole, grid)]
        e5 = [integral_error(b) for b in ((1, 1, 1), bins)]
        right, halved = slope_errors(bins, 1.0), slope_errors(bins, 0.5)
        for f, form in enumerate(("global", "local")):
            printed = PRINTED[name, form]
            out[name, form] = (*right[f], e4[f], e5[f]), (*halved[f], e4[f], e5[f]), printed
            show = {"printed": printed, "ddma": out[name, form][0]}
            show["with the slope halved"] = out[name, form][1]
            if form == "local" and bins[0] > 1:
                show["same, no x3 neighbours"] = (*halved[2], own_layer_range(slopes, bins), np.nan)
            for label, row in show.items():
                cells = " ".join("       -" if np.isnan(v) else f"{v:8.4g}" for v in row)
                print(f"  {form:6} {label:24} {cells}")
        for kind in ("norm", "cell", "directional"):
            out[name, kind] = cell_errors(slopes, grid, N, kind=kind).max()
        ours = " ".join(f"{out[name, k]:8.4g}" for k in ("norm", "cell", "directional"))
        print("  local  ddma, closed form       ", ours)
    return out


# ------------------------------------------------------------------ 2. the adaptive grid


def integrate(n=(16, 16, 60)):
    """V_0 of Thm. 2.1 on Gauss-Legendre nodes: ``(nodes, V)``."""
    (a, wa), (b, wb), (c, wc) = rules(n)

    def law(z, w, m, v):
        return np.exp(-((z - m) ** 2) / (2 * v)) / np.sqrt(2 * np.pi * v) * w

    def row(i, x, y):  # mean and variance of coordinate i from its two arguments
        j = max(i - 1, 0)
        m, v = F[i, j] * x + (F[i, i] * y if i else MEAN0[0]), VAR[i, j] * x + VAR[i, i] * y
        return m[..., None], v[..., None] + VAR0[i]

    T1 = law(a, wa, *row(0, a, 0 * a))
    T2 = law(b, wb, *row(1, a[:, None], b[None]))
    T3 = law(c, wc, *row(2, b[:, None], c[None]))
    V = np.ones(n)
    for _ in range(N):
        W = np.einsum("ijk,bck->ijbc", V, T3, optimize=True)
        W = np.einsum("ijbc,abj->iabc", W, T2, optimize=True)
        V = np.einsum("iabc,ai->abc", W, T1, optimize=True)
    return (a, b, c), V


def level_sets(slopes, eps=100.0):
    """Part 2: ``(chain values, integrated values)`` at the nodes of the integration."""
    grid = adaptive_grid(slopes, gene.SAFE, N, eps, kind="norm", scaling=SIDE / 2, cut="above")
    abstraction = density_abstraction(slopes, grid, kind="range", drop_below=1e-12)
    chain = abstraction.safety(N)
    nodes, V = integrate()
    X = np.stack(np.meshgrid(*nodes, indexing="ij"), axis=-1).reshape(-1, 3)
    got, V = chain.value[abstraction.index_of(X)], V.ravel()
    print(f"Fig. 6.6: adaptive grid with {grid.n_cells} cells (error (3.8) at most {eps:g}; "
          f"afterwards {chain.error:.3g} with (3.12))")  # fmt: skip
    print(f"  largest probability: chain {got.max():.5f}, integration {V.max():.5f}; "
          f"largest difference {np.abs(got - V).max():.5f}")  # fmt: skip
    print("  level     share of the safe set above it     x1 range       x2 range")
    for level in (0.0015, 0.0013, 0.0011):
        inside = X[V > level]
        a, b = inside.min(axis=0), inside.max(axis=0)
        print(f"  {level}    chain {np.mean(got > level):.2f}, integration {np.mean(V > level):.2f}"
              f"    {a[0]:.3f}-{b[0]:.3f}    {a[1]:.3f}-{b[1]:.3f}")  # fmt: skip
    print(f"  safe set                                        {LO[0]:.3f}-{HI[0]:.3f}"
          f"    {LO[1]:.3f}-{HI[1]:.3f}")  # fmt: skip
    return got, V


# ------------------------------------------------------------------ 3. the linear benchmark


def closed_loop(n, rng):
    """A + BK of Sec. 6.1: random A scaled to spectral radius 1, one input, Q = I, R = 1. The
    source does not say how A and B are drawn: here uniformly on [0, 1]."""
    A, B = rng.random((n, n)), rng.random((n, 1))
    A = A / np.abs(np.linalg.eigvals(A)).max()
    P = np.eye(n)
    for _ in range(10_000):
        K = -(B.T @ P @ A) / (1 + B.T @ P @ B)
        new = np.eye(n) + A.T @ P @ (A + B @ K)
        done = np.abs(new - P).max() < 1e-12 * np.abs(new).max()
        P = new
        if done:
            break
    return A + B @ K


def linear_slopes(A, std, box) -> GaussianSlopes:
    """x+ = A x + Gaussian noise with the same size in every coordinate."""
    n = len(A)
    nominal = core.LinearSystem(A, np.zeros((n, 0)), box, core.Box([], []))
    noise = core.GaussianNoise(std=np.full(n, std))
    return GaussianSlopes(core.StochasticSystem.from_nominal(nominal, noise), A)


def fewest_cells(A, std, eps, nodes=60):
    """No grid of boxes on [-1, 1]^n with fewer cells has an error (3.7) of at most ``eps``: a cell
    of volume V has a diameter of at least sqrt(n) V^(1/n), some cell has at least the mean
    volume, and its error is at least N diameter min_x int_S |dt/dx (z | x)| dz [elementary].
    Here for n = 2, the integral by quadrature and the minimum over a grid of states."""
    q, w = np.polynomial.legendre.leggauss(nodes)
    Z = np.stack(np.meshgrid(q, q, indexing="ij"), axis=-1).reshape(-1, 2)
    W = np.outer(w, w).ravel()
    x = np.linspace(-1, 1, 21)
    X = np.stack(np.meshgrid(x, x, indexing="ij"), axis=-1).reshape(-1, 2)
    r = Z[None] - (X @ A.T)[:, None]
    t = np.exp(-np.sum(r**2, axis=2) / (2 * std**2)) / (2 * np.pi * std**2)
    c = np.min((np.linalg.norm(r @ A, axis=2) / std**2 * t) @ W)
    return 2 * 4 * (N * c / eps) ** 2


def benchmark(runs=10):
    """Part 3: mean numbers of cells ``{eps: (uniform, adaptive)}``."""
    box, out = core.Box([-1, -1], [1, 1]), {}
    print(f"Sec. 6.1, dimension 2, noise variance 0.5: mean number of cells, {runs} random systems")
    print("  error    uniform (Alg. 2)    adaptive (Alg. 3)    no grid has fewer than")
    matrices = [closed_loop(2, np.random.default_rng(k)) for k in range(runs)]
    systems = [linear_slopes(A, np.sqrt(0.5), box) for A in matrices]
    for eps in (2.0, 1.0):
        u = np.mean([uniform_grid(s, box, N, eps).n_cells for s in systems])
        a = np.mean([adaptive_grid(s, box, N, eps, kind="norm").n_cells for s in systems])
        least = np.mean([fewest_cells(A, np.sqrt(0.5), eps) for A in matrices])
        out[eps] = u, a, least
        print(f"  {eps:<5g}    {u:<16.0f}     {a:<16.0f}     {least:.0f}")
    print("  Fig. 6.1(a) shows about 430 (uniform) and 30 (adaptive) at error 1")
    return out


# ------------------------------------------------------------------ 4. beside an interval model


def beside_intervals():
    """Part 4: half widths of the bounds at the origin, per number of cells and method."""
    box = core.Box([-1], [1])
    only = core.FinitePointPartition([[0.0]])  # an input without effect
    nominal = core.LinearSystem([[0.8]], [[0.0]], box, only.set)
    system = core.StochasticSystem.from_nominal(nominal, core.GaussianNoise(std=[0.3]))
    slopes = GaussianSlopes(system, [[0.8]], u=[0.0])
    out = {}
    print("x+ = 0.8 x + noise (std 0.3), stay in [-1, 1] for 10 steps, from x = 0")
    print("  cells   chain    error (3.9)  (3.12)   (3.14)/2   interval model")
    for cells in (50, 200, 800):
        grid = ddma.RectangularPartition.uniform([-1], [1], [cells])
        errors = [cell_errors(slopes, grid, N, kind=k).max()
                  for k in ("directional", "range", "variation")]  # fmt: skip
        r = density_abstraction(slopes, grid, kind="variation").safety(N)
        model = core.interval_abstraction(system, grid, only)
        lo, hi = core.probability_bounds(model, N, safe=box).at([0.0])
        value = r.value[grid.index_of(np.zeros((1, 1)))[0]]
        out[cells] = value, *errors, lo, hi
        print(f"  {cells:<6}  {value:.4f}   {errors[0]:<10.4f}   {errors[1]:.4f}   {errors[2]:.4f}"
              f"     [{lo:.4f}, {hi:.4f}]")  # fmt: skip
    return out


def main():
    slopes = gene_slopes()
    tables(slopes)
    level_sets(slopes)
    benchmark()
    beside_intervals()


if __name__ == "__main__":
    main()
