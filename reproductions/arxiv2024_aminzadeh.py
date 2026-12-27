"""Aminzadeh, Ashoori, Nejati and Lavaei (arXiv:2412.03932v2, 2024), Section 6 and Table 1:
functions B that separate first from unsafe states, from samples of the state set and one slope L
for all. The paper prints physics models; the systems behind its data are not printed. All numbers
here are about the printed models.

1. The printed functions of the two systems with one state hold, although the printed L is the slope
   of one of the two conditions only, and condition (9) asks for the larger one.
2. For the jet engine the same mistake matters: with the larger slope, (9) fails for the printed
   samples. The time step is not printed; the inequality for the next step needs one of at least
   about 0.01. Runs leave the printed state set at x2 = 1, where the map is assumed to stay.
3. Sample counts. ddma proves the printed functions, and finds functions of its own, with the steps
   that it asks for. The paper's Theorem 2 with an even grid and the right L is shown next to it.
4. With one state, the printed counts and distances of the thinned data fit a coin toss for every
   sample.

Run:  python reproductions/arxiv2024_aminzadeh.py
"""

import math

import numpy as np
from common import save

from ddma.core import Box, Decrease, PolynomialFunction, SystemFromSamples, check_certificate
from ddma.methods.sampled_certificates import find_barrier

#: per system: map, its slope, B as (x^2, x, 1), X, first and unsafe states, alpha, rho, kappa,
#: printed samples (all, thinned), printed distance and L of the thinned data
ONE_STATE = {
    "supply and demand": (lambda x: 0.8 * x + 0.5, lambda x: 0.8 + 0 * x, (0.2, 0.1054, -1.6155),
                          (0.5, 2.7), (0.5, 0.6), (2.6, 2.7), 1e-4, 0.0054, 0.83,
                          (220_000, 109_971), 8e-5, 0.1188),
    "logistic growth": (lambda x: 1.3 * x - 0.5 * x * x, lambda x: 1.3 - x, (0.2, 0.2, -0.2338),
                        (0.1, 1.0), (0.1, 0.3), (0.7, 1.0), 1e-4, 0.0022, 0.83,
                        (90_000, 45_138), 7.5e-5, 0.3415),
}  # fmt: skip


def conditions(name, n=100_001):
    """Largest slope and value of the conditions "unsafe" and "next step" of the printed B."""
    f, df, (p, q, r), X, _, unsafe, _, rho, kappa, *_ = ONE_STATE[name]
    B, dB = (lambda x: p * x * x + q * x + r), (lambda x: 2 * p * x + q)
    x, xu = np.linspace(*X, n), np.linspace(*unsafe, n)
    return {
        "L1": float(np.abs(dB(xu)).max()),
        "L2": float(np.abs(dB(f(x)) * df(x) - kappa * dB(x)).max()),
        "unsafe": float((rho - B(xu)).max()),
        "next": float((B(f(x)) - kappa * B(x)).max()),
    }


def system(name):
    f, df, _, X, *_ = ONE_STATE[name]
    ends = sorted([float(df(X[0])), float(df(X[1]))])
    return SystemFromSamples(Box([X[0]], [X[1]]), [[ends[0]]], [[ends[1]]], ask=lambda x, u: f(x))


def steps_of(proof):
    return int(proof.note.split()[0])


def even_grid(name):
    """Samples of an even grid for Theorem 2 with the printed B: L eps <= margin, per condition."""
    f, _, _, X, _, unsafe, *_ = ONE_STATE[name]
    c = conditions(name)
    eps = min(-c["next"] / c["L2"], -c["unsafe"] / c["L1"])
    return math.ceil((X[1] - X[0]) / (2 * eps))


def coin_toss(name, runs=5):
    """Keep every sample with probability one half: how many stay, and the largest distance."""
    _, _, _, X, *_, (total, _), _, _ = ONE_STATE[name]
    rng = np.random.default_rng(0)
    out = []
    for _ in range(runs):
        kept = np.flatnonzero(rng.random(total) < 0.5)
        gap = np.diff(kept).max() * (X[1] - X[0]) / total
        out.append((len(kept), gap / 2))
    return out


def jet(out):
    def B(a, b):
        return 0.5 * a * a + 0.5 * b * b + 0.5 * a - 2.4726 * b + 5 * a * b - 1.5117

    def step(a, b, t):
        return a + t * (-b - 1.5 * a**2 - 0.5 * a**3), b + t * a

    a, b = np.meshgrid(np.linspace(0.7, 1, 301), np.linspace(0.7, 1, 301))
    slope = np.hypot(a + 0.5 + 5 * b, b - 2.4726 + 5 * a)
    low = B(a, b) - 0.0254
    least, most = float(slope.min()), float(slope.max())
    print("jet engine")
    print(f"  B - rho on the unsafe states: at least {low.min():.4f}, so the claim itself holds")
    print(f"  slope of B there: {least:.1f} to {most:.1f}, printed L 0.2737")
    print(f"  largest slope times the printed distance 0.0056: {most * 0.0056:.3f} (with the "
          f"smallest one {least * 0.0056:.3f}),")  # fmt: skip
    print("  more than the printed margin 0.0253, so (9) does not hold")
    a, b = np.meshgrid(np.linspace(0.1, 1, 451), np.linspace(0.1, 1, 451))
    worst = {t: float((B(*step(a, b, t)) - 0.95 * B(a, b)).max()) for t in (0.001, 0.005, 0.01)}
    print("  largest B(next) - 0.95 B by time step (not printed): "
          + ", ".join(f"{t}: {v:+.4f}" for t, v in worst.items()))  # fmt: skip
    after = step(0.1, 1.0, 0.01)
    print(f"  from (0.1, 1) the next state has x2 = {after[1]:.3f} > 1, outside the state set")
    rounded = {str(t): round(v, 4) for t, v in worst.items()}
    out["jet engine"] = {"slope": round(most, 3), "worst": rounded}


def main():
    out = {}
    for name, row in ONE_STATE.items():
        _, _, c, _, start, unsafe, _, _, kappa, (total, kept), eps, L = row
        r = conditions(name)
        print(name)
        print(f"  slope of the condition for the next step {r['L2']:.4f} (printed L {L}), for the "
              f"unsafe states {r['L1']:.4f}")  # fmt: skip
        print(f"  largest B(next) - {kappa} B: {r['next']:.4f}, largest rho - B on the unsafe "
              f"states: {r['unsafe']:.4f}, so the printed B holds")  # fmt: skip
        V = PolynomialFunction.of(lambda x, c=c: x * x * c[0] + x * c[1] + c[2], 1)
        printed = steps_of(check_certificate(system(name), V, Decrease(kappa), rule="samples"))
        first, last = Box([start[0]], [start[1]]), Box([unsafe[0]], [unsafe[1]])
        found = find_barrier(system(name), first, last)
        found.safety(start=first, avoid=last)
        grid = even_grid(name)
        print(f"  samples: paper {total} and {kept}; Theorem 2 with an even grid and both "
              f"slopes {grid}; ddma {printed} for the printed B, "
              f"{steps_of(found)} to find one")  # fmt: skip
        tosses = coin_toss(name)
        n, d = [v[0] for v in tosses], [v[1] for v in tosses]
        print(f"  coin toss per sample, 5 times: {min(n)} to {max(n)} "
              f"stay (printed {kept}), "
              f"distance {min(d):.1e} to {max(d):.1e} (printed {eps:.1e})")  # fmt: skip
        out[name] = {**{k: round(v, 4) for k, v in r.items()}, "grid": grid, "printed B": printed,
                     "found": steps_of(found)}  # fmt: skip
    jet(out)
    save("arxiv2024_aminzadeh", out)


if __name__ == "__main__":
    main()
