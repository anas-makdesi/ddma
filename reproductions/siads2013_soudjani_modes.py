"""Soudjani and Abate, SIADS 12 (2013), Sec. 6.2.2: the gene model with two random modes (M4.37).

Source: `soudjani2013adaptive`, read in the authors' copy. The concentration of the active gene is
replaced by one of two values, and the value changes at random. What runs here:

1. Tables 6.4 and 6.5: the five error numbers E1 to E5 (bounds (3.7), (3.8), (3.9), (3.11), (3.14))
   for uniform grids of 5 x 5 and 30 x 30 cells per mode, in the global and the local form. The
   source counts the error of the landing once per next mode, so twice; here its rule is used for
   the comparison, and ddma's own numbers count it once (theory page R-0286, item 2).
   As in Tables 6.2 and 6.3 (``siads2013_soudjani.py``) the maxima are searched numerically, and E1
   to E3 are also computed with the derivative with respect to the mean halved.
2. Fig. 6.7 (a), (c): the probability of staying in the safe set for ten steps in both modes, on the
   30 x 30 grid, against a direct numerical integration.

Not run: Fig. 6.7 (b), (d), an adaptive grid of its own for each mode (3504 cells, E1 = 14.47,
E5 = 5.21). ddma needs the same cells in all modes.

Run:  python reproductions/siads2013_soudjani_modes.py
"""

from __future__ import annotations

import itertools

import numpy as np

import ddma
from ddma.benchmarks import gene_regulation as gene
from ddma.methods.density_gridding import GaussianSlopes, mode_density_abstraction

N = 10
LO, HI = gene.SAFE.lo[1:], gene.SAFE.hi[1:]
SIDE = HI - LO
F = np.array([[1 - gene.GAMMA_R, 0], [gene.K_P, 1 - gene.GAMMA_P]])
#: variance of the noise = VAR x + VAR0 of the mode, mean = F x + VAR0 of the mode
VAR = np.array([[gene.GAMMA_R, 0], [gene.K_P, gene.GAMMA_P]])
VAR0 = [np.array([gene.K_R * level, 0.0]) for level in gene.LEVELS]

GRIDS = {"Table 6.4": 5, "Table 6.5": 30}
PRINTED = {
    ("Table 6.4", "global"): (3352, 1420.1, 1003.8, 364.7, 15.59),
    ("Table 6.4", "local"): (614.89, 250.18, 178.95, 66.04, 15.58),
    ("Table 6.5", "global"): (558.67, 236.68, 167.30, 111.56, 15.59),
    ("Table 6.5", "local"): (53.67, 28.58, 20.69, 20.04, 8.36),
}


def mode_slopes(system) -> list[GaussianSlopes]:
    """Every mode with its slopes; those of the noise size are VAR / (2 s), and s increases in x."""

    def of(mode):
        def scale_slope(lo, hi):
            s1, s2 = (mode.noise_form.scale(v, None, None)[:, :, None] for v in (lo, hi))
            return VAR / (2 * s2), VAR / (2 * s1)

        return GaussianSlopes(mode, F, scale_slope)

    return [of(mode) for mode in system.systems]


# ------------------------------------------------------------------ 1. the two tables


def law(x, z):
    """Mean and variance of the next state in mode ``z``."""
    return x @ F.T + VAR0[z], x @ VAR.T + VAR0[z]


def sizes(y, x, d, z, half):
    """The three changes of (3.7), (3.8), (3.9) over a cell with edges ``d``, from the gradient at
    ``x`` of the density at ``y``; ``half`` multiplies the part that comes from the mean (1 is
    right, 1/2 gives the printed numbers). Shape (3, ...)."""
    m, v = law(x, z)
    r = y - m
    t = np.exp(-0.5 * np.sum(r**2 / v, axis=-1)) / (2 * np.pi * np.sqrt(np.prod(v, axis=-1)))
    g = t[..., None] * (half * (r / v) @ F + ((r**2 / v - 1) / (2 * v)) @ VAR)
    return np.stack(
        [
            np.linalg.norm(d) * np.linalg.norm(g, axis=-1),
            np.sqrt(2) * np.linalg.norm(g * d, axis=-1),
            np.abs(g) @ d,
        ]
    )


def largest(y_lo, y_hi, x_lo, x_hi, d, z, half, rng, first=600, rounds=14):
    """Largest :func:`sizes` over y and x in pairs of boxes (rows): random search, then ever smaller
    boxes around the best point. Shape (3, rows)."""
    lo = np.hstack([y_lo, x_lo])[:, None]
    w = np.hstack([y_hi, x_hi])[:, None] - lo

    def values(p):
        q = lo + p * w
        return sizes(q[..., :2], q[..., 2:], d, z, half)

    p = rng.random((len(lo), first, 4))
    p[:, :16] = np.array(list(itertools.product([0.0, 1.0], repeat=4)))
    v = values(p)
    out, row = np.empty((3, len(lo))), np.arange(len(lo))
    for q in range(3):
        i = v[q].argmax(axis=1)
        at, best = p[row, i], v[q][row, i]
        for k in range(rounds):
            move = (rng.random((len(lo), 150, 4)) - 0.5) * 0.7**k
            new = np.clip(at[:, None] + move, 0, 1)
            got = values(new)[q]
            i = got.argmax(axis=1)
            better = got[row, i] > best
            at[better], best[better] = new[row, i][better], got[row, i][better]
        out[q] = best
    return out


def cells(bins):
    """Lower corners and edges of the cells of one mode, the x3 number runs fastest."""
    d = SIDE / bins
    index = np.array(list(itertools.product(range(bins), repeat=2)))
    return index, LO + index * d, d


def slope_errors(slopes, bins, half, worst=6):
    """E1, E2, E3 per step without the factor for the modes: ``(global, local, local without the
    neighbours along x3)``, the largest over both modes. The local form is searched in the ``worst``
    cells of ddma's closed form."""
    rng = np.random.default_rng(0)
    index, lo, d = cells(bins)
    volume = np.prod(d)
    out = np.zeros((3, 3))
    for z in range(2):
        box = LO[None], HI[None]
        whole = largest(*box, *box, d, z, half, rng, 60_000, 40)[:, 0]
        out[0] = np.maximum(out[0], whole * np.prod(SIDE))
        for use in (1, 2):
            coarse = slopes[z].change(lo, lo + d, lo, lo + d, "directional")
            # more than 7 standard deviations (0.32) away along x3 adds nothing
            gap = np.abs(index[:, None, 1] - index[None, :, 1])
            near = (gap == 0) if use == 2 else (gap - 1) * d[1] <= 7 * 0.32
            for i in np.argsort((coarse * near).sum(axis=1))[-worst:]:
                j = np.flatnonzero(near[i])
                x = np.repeat(lo[i : i + 1], j.size, axis=0)
                k = largest(lo[j], lo[j] + d, x, x + d, d, z, half, rng)
                out[use] = np.maximum(out[use], k.sum(axis=1) * volume)
    return out


def range_errors(slopes, bins, count=3, ny=25, nx=9):
    """E4 per step: ``(global, local (3.12), local (3.11), local (3.11) without the neighbours along
    x3)``. (3.12) is ddma's closed form; (3.11), the bound of the source, takes the largest change
    at one point: here by a dense sample in the ``count`` worst cells."""
    index, lo, d = cells(bins)
    out = np.zeros(4)
    u = np.linspace(0, 1, ny)[:, None]
    x = np.array(list(itertools.product(np.linspace(0, 1, nx), repeat=2))) * d
    for z in range(2):
        whole = slopes[z].change(LO, HI, LO, HI, "range")[0, 0] * np.prod(SIDE)
        k = slopes[z].change(lo, lo + d, lo, lo + d, "range")
        layer = index[:, None, 1] == index[None, :, 1]
        fine = []
        for use in (np.ones_like(layer), layer):
            coarse, best = (k * use).sum(axis=1), 0.0
            for i in np.argsort(coarse)[-count:]:
                j = np.flatnonzero(use[i] & (k[i] > 1e-9 * k[i].max()))
                y = lo[j] + u[:, None] * d  # (ny, targets, 2)
                m, v = law(lo[i] + x, z)
                p = np.exp(-((y[..., None, :] - m) ** 2) / (2 * v)) / np.sqrt(2 * np.pi * v)
                t = p[:, None, ..., 0] * p[None, ..., 1]  # (ny, ny, targets, states)
                best = max(best, (t.max(axis=-1) - t.min(axis=-1)).max(axis=(0, 1)).sum())
            fine.append(best * np.prod(d))
        new = whole, k.sum(axis=1).max() * np.prod(d), *fine
        out = np.maximum(out, new)
    return out


def nodes(n=(24, 160)):
    """Gauss-Legendre nodes and weights on the safe set, ``n`` per coordinate."""
    out = []
    for i in range(2):
        x, w = np.polynomial.legendre.leggauss(n[i])
        out.append((LO[i] + SIDE[i] * (x + 1) / 2, w * SIDE[i] / 2))
    return out


def integral_error(bins):
    """E5 per step: the largest integral over the safe set of |t(y | x) - t(y | x')| with x, x' in
    one cell, over the corners of every cell, then around the best pairs of the worst cells."""
    q, rng, best = nodes(), np.random.default_rng(0), 0.0

    def densities(x, z):  # rows of states -> (rows, nodes)
        m, v = law(x, z)
        a, b = (
            np.exp(-((y - m[:, i, None]) ** 2) / (2 * v[:, i, None]))
            / np.sqrt(2 * np.pi * v[:, i, None]) * w
            for i, (y, w) in enumerate(q)
        )  # fmt: skip
        return np.einsum("ki,kj->kij", a, b).reshape(len(x), -1)

    _, lo, d = cells(bins)
    corners = np.array(list(itertools.product([0.0, 1.0], repeat=2)))
    pairs = list(itertools.combinations(range(4), 2))
    for z in range(2):
        value = np.empty((len(lo), len(pairs)))
        for i, c in enumerate(lo):
            t = densities(c + corners * d, z)
            value[i] = [np.abs(t[a] - t[b]).sum() for a, b in pairs]
        for i in np.argsort(value.max(axis=1))[-3:]:
            p, top = corners[list(pairs[value[i].argmax()])], value[i].max()
            for k in range(60):
                new = np.clip(p + 0.4 * 0.92**k * rng.normal(size=(20, 2, 2)), 0, 1)
                t = densities(lo[i] + new.reshape(-1, 2) * d, z).reshape(20, 2, -1)
                got = np.abs(t[:, 0] - t[:, 1]).sum(axis=1)
                if got.max() > top:
                    p, top = new[got.argmax()], got.max()
            best = max(best, top)
    return best


def tables(slopes):
    """Part 1. Returns the numbers for the test, with the source's factor 2 for the two modes."""
    out, twice = {}, 2 * N
    for name, bins in GRIDS.items():
        right, halved = (slope_errors(slopes, bins, h) for h in (1.0, 0.5))
        e4 = range_errors(slopes, bins)
        e5 = [integral_error(b) for b in (1, bins)]
        print(f"{name}, {bins} x {bins} cells per mode: errors for {N} steps (above 1 they say "
              "nothing)")  # fmt: skip
        print("                                     E1       E2       E3       E4       E5")
        for f, form in enumerate(("global", "local")):
            rows = {
                "printed": PRINTED[name, form],
                "ddma": twice * np.array([*right[f], e4[2 * f], e5[f]]),
                "slope halved": twice * np.array([*halved[f], e4[2 * f], e5[f]]),
            }
            if form == "local":
                rows["same, no x3 neighbours"] = twice * np.array([*halved[2], e4[3], np.nan])
                rows["landing counted once"] = rows["ddma"] / 2
            for label, row in rows.items():
                out[name, form, label] = np.array(row, float)
                show = " ".join("       -" if np.isnan(v) else f"{v:8.4g}" for v in row)
                print(f"  {form:6} {label:24} {show}")
    return out


# ------------------------------------------------------------------ 2. the probability


def integrate(n=(24, 120)):
    """The recursion of Thm. 2.1 for both modes on Gauss-Legendre nodes: ``(nodes, V)``, V (2,
    ...)."""
    (a, wa), (b, wb) = nodes(n)
    X = np.stack(np.meshgrid(a, b, indexing="ij"), axis=-1).reshape(-1, 2)
    steps = []
    for z in range(2):
        m, v = law(X, z)
        pa, pb = (
            np.exp(-((y - m[:, i, None]) ** 2) / (2 * v[:, i, None]))
            / np.sqrt(2 * np.pi * v[:, i, None]) * w
            for i, (y, w) in enumerate(((a, wa), (b, wb)))
        )  # fmt: skip
        steps.append((pa, pb))
    V, P = np.ones((2, len(X))), np.array(gene.SWITCHING)
    for _ in range(N):
        W = (P @ V).reshape(2, len(a), len(b))
        V = np.stack([np.einsum("ki,ij,kj->k", pa, W[z], pb, optimize=True)
                      for z, (pa, pb) in enumerate(steps)])  # fmt: skip
    return X, V


def figure(system, slopes, bins=30):
    """Part 2: ``(chain, integration)`` at the nodes of the integration, and the error."""
    grid = ddma.RectangularPartition.uniform(LO, HI, [bins, bins])
    chain = mode_density_abstraction(system, slopes, grid)
    r = chain.safety(N)
    X, V = integrate()
    got = r.value[:, chain.index_of(X)]
    print(f"Fig. 6.7 (a), (c): {bins} x {bins} cells per mode, error bound {r.error:.3g} (3.12)")
    print("  mode   chain, smallest to largest   integration at nodes   largest difference")
    for z in range(2):
        print(f"  q{z + 1}     {r.value[z].min():.4f} to {r.value[z].max():.4f}"
              f"            {V[z].min():.4f} to {V[z].max():.4f}"
              f"           {np.abs(got[z] - V[z]).max():.5f}")  # fmt: skip
    print("  color bars of the figure: q1 0.008 to 0.026, q2 0.004 to 0.016")
    return r, got, V


def main():
    system = gene.switching_system()
    slopes = mode_slopes(system)
    tables(slopes)
    figure(system, slopes)


if __name__ == "__main__":
    main()
