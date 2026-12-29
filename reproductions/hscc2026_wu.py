"""Wu, Wagner, Ong and Xue, "PAC Finite-Time Safety Guarantees for Stochastic Systems with Unknown
Disturbance Distributions" (HSCC 2026, arXiv:2603.01918), Section 4 and Appendix C.

The equation is known, the noise only from samples. Two programs of the paper:

A. (Tables 1, 2, 4, 5, "Data-Driven RBFs") a polynomial h, positive on a set that no noise sample
   leads out of. Printed: the share V of the safe set where h > 0. With the sample number of the
   paper's Theorem 2, V depends on a few extreme samples, so it is shown for several draws.
   Then the set of ddma: found with one part of the samples, proven and counted with the rest.
B. (Tables 3, 5, "SBFs") a function h whose mean grows by at most lambda per step. Printed:
   J = lambda + mean of h, for the known law and for samples. Its statement is about one step from
   one given state; for that question counting the samples that land in the safe set is enough.

Run:  python reproductions/hscc2026_wu.py [--quick]      (all: some minutes; quick: Tables 1, 3)
"""

import argparse
import itertools
import math
import warnings

import numpy as np
from common import save

from ddma.core import (
    Box,
    CertificateNotProven,
    Ellipsoid,
    PolynomialSystem,
    check_with_noise_samples,
    failure_bound,
    noise_samples_needed,
)
from ddma.methods.noise_certificates import find_barrier, find_safe_set, scenario_steps_bound
from ddma.methods.polynomial_certificates import _Condition
from ddma.numerics.polynomials import Polynomial, as_polynomial, polynomial_variables

DELTA = 1e-3


def beta(a, s):
    from scipy.stats import beta as law

    return law(a, a, -s, 2 * s)


def normal(s, end):
    from scipy.stats import truncnorm

    return truncnorm(-end / s, end / s, 0, s)


def uniform(s):
    from scipy.stats import uniform as law

    return law(-s, 2 * s)


def lorenz(x, u, w, t=0.01):
    return [x[i] + ((x[(i + 1) % 6] - x[(i + 4) % 6]) * x[(i + 5) % 6] - x[i]
                    + (w[0] if i == 0 else 0)) * t for i in range(6)]  # fmt: skip


T = 0.01
#: map, number of states, laws of the noise coordinates, radius of the safe ball, a box
#: [-b, b]^n around the states after one step
EXAMPLES = {
    "1 van der Pol": (lambda x, u, w: [x[0] + (x[1] + x[0] * w[0]) * 0.1,
                                       x[1] + (-x[0] + x[0]**3 / 3 - x[1]) * 0.1],
                      2, [beta(20, 0.6)], 1.0, 1.07),
    "2 Lotka-Volterra": (lambda x, u, w: [x[0] * 0.5 - x[1] * x[0],
                                          x[1] * (w[0] - 0.5) + x[1] * x[0]],
                         2, [normal(0.15, 1)], 1.0, 1.87),
    "3 jet engine": (lambda x, u, w: [x[0] + (-x[1] - 1.5 * x[0]**2 - 0.5 * x[0]**3 + w[0]) * 0.1,
                                      x[1] + (3 * x[0] - x[1] + w[0]) * 0.1],
                     2, [uniform(1.5)], 0.8, 1.13),
    "4": (lambda x, u, w: [x[0] + (-2 * x[0] + x[0]**2 + x[1]) * T,
                           x[1] + (x[0] - 2 * x[1] + x[1]**2 + w[0]) * T],
          2, [normal(0.15, 1)], 1.0, 1.02),
    "5": (lambda x, u, w: [x[0] + (x[1] - x[0] * w[0]) * T,
                           x[1] + (-x[0] + x[0]**3 - x[1]) * T],
          2, [beta(250, 2)], 0.8, 0.82),
    "6": (lambda x, u, w: [x[0] + (-x[0] + 2 * x[0]**2 * x[1] + x[0] * w[0]) * T,
                           x[1] + (-x[1] + x[1] * w[1]) * T],
          2, [uniform(0.5)] * 2, 1.0, 1.02),
    "7": (lambda x, u, w: [x[0] + (-x[0] + x[1] - x[2] - w[0]) * T,
                           x[1] + (-x[0] * (x[2] + 1) - x[1] - w[1]) * T,
                           x[2] + (0.76524 * x[0] - 4.7037 * x[2] - w[2]) * T],
          3, [uniform(0.5)] * 3, 1.0, 1.03),
    "8": (lambda x, u, w: [x[0] - 2 * x[1] * T,
                           x[1] + (0.8 * x[0] - 2.1 * x[1] + x[2] + 10 * x[0]**2 * x[1]) * T,
                           x[2] + (-x[2] + x[2]**3 + w[0]) * T],
          3, [uniform(0.5)], 1.0, 1.05),
    "9": (lambda x, u, w: [x[0] + (-x[0] + x[1]**3 - 3 * x[2] * x[3] + w[0]) * T,
                           x[1] + (-x[0] - x[1]**3) * T,
                           x[2] + (x[0] * x[3] - x[2]) * T,
                           x[3] + (x[0] * x[2] - x[3]**3) * T],
          4, [uniform(1)], 1.0, 1.04),
    "10": (lorenz, 6, [normal(0.5, 3)], 1.0, 1.05),
}  # fmt: skip


def example(name):
    f, n, laws, r, b = EXAMPLES[name]
    s = PolynomialSystem.of(f, Box([-b] * n, [b] * n), n_w=len(laws))
    return s, laws, Ellipsoid(np.eye(n) / r**2)


def draw(laws, n, seed):
    rng = np.random.default_rng(seed)
    return np.column_stack([law.rvs(n, random_state=rng) for law in laws])


def paper_samples(zeta, m):
    return math.ceil(2 / zeta * (math.log(1 / DELTA) + m))


def share(system, W, safe, degree, **more):
    """V of the paper's program, 0 when only h = 0 was found."""
    try:
        return find_barrier(system, W, safe, degree=degree, room=0.0, **more).share
    except CertificateNotProven:
        return 0.0


def limit_share(name, W, starts=1000, steps=2000):
    """No set of this kind can be larger. A set that no sample leads out of is also kept when one
    sample comes again and again, so only starts whose runs stay in the safe set for each extreme
    sample (repeated) can belong to it. By simulation from random starts."""
    system, laws, safe = example(name)
    n, r = system.n_x, EXAMPLES[name][3]
    rng = np.random.default_rng(1)
    X = rng.normal(size=(starts, n))
    X *= rng.random((starts, 1)) ** (1 / n) * r / np.linalg.norm(X, axis=1)[:, None]
    for j in sorted({*W.argmin(axis=0), *W.argmax(axis=0)}):
        now, at = X, np.arange(len(X))
        for _ in range(steps):
            now = system.dynamics(now, np.zeros((len(now), 0)), np.tile(W[j], (len(now), 1)))
            stay = np.sum(now**2, axis=1) <= r**2
            now, at = now[stay], at[stay]
            if not len(now):
                return 0.0
        X = X[at]
    return len(X) / starts


def shares(name, degree, zeta, draws, limit=True):
    """(number of samples, V per draw, largest V possible per draw or 1 without ``limit``)."""
    system, laws, safe = example(name)
    n, got, most = paper_samples(zeta, math.comb(system.n_x + degree, degree)), [], []
    for k in range(draws):
        W = draw(laws, n, k)
        most.append(limit_share(name, W) if limit else 1.0)
        got.append(share(system, W, safe, degree) if most[-1] else 0.0)
    return n, got, most


def span(v):
    return f"{min(v):.3f} to {max(v):.3f}" if max(v) > min(v) else f"{v[0]:.3f}"


# ------------------------------------------------------------------------------- program A


def table1(out, draws):
    print("Table 1: van der Pol, degree 4, V by eps")
    print("  eps    samples (paper)  V printed   V here, several draws   delta by the exact formula"
          "   fresh samples for the same eps")  # fmt: skip
    printed = {0.5: 0.8579, 0.4: 0.7385, 0.3: 0.7144, 0.2: 0.7388, 0.1: 0.6911, 0.05: 0.6652,
               0.01: 0.6452}  # fmt: skip
    for zeta, v in printed.items():
        n, got, _ = shares("1 van der Pol", 4, zeta, draws, limit=False)
        exact, fresh = scenario_steps_bound(n, 15, zeta), noise_samples_needed(zeta, DELTA)
        print(f"  {zeta:<5}  {n:>6}           {v:.4f}      {span(got):<18}      {exact:.1e}"
              f"                      {fresh}")  # fmt: skip
        out[f"table 1, {zeta}"] = [round(g, 3) for g in got]


def kept(name, out, degree=4, n=1000):
    """The set of ddma: search with 200 samples, count with the others."""
    system, laws, safe = example(name)
    W = draw(laws, n, 0)
    s = find_safe_set(system, W, safe, beta=DELTA, search=200, degree=degree)
    s.safety(5, safe)
    X = np.random.default_rng(1).uniform(-1, 1, (100_000, system.n_x)) * EXAMPLES[name][3]
    X = X[np.asarray(safe.contains(X), bool)]
    print(f"  ddma, example {name}: 200 samples to find the set, {s.n} others to count, {s.failed} "
          f"failed; {np.mean(s.contains(X)):.3f} of the")  # fmt: skip
    print(f"    safe set; per step left with probability at most {s.zeta:.4f}, so 5 steps are safe "
          f"with at least {s.chance(5):.4f} (confidence 0.999)")  # fmt: skip
    runs = X[s.contains(X)][:20_000]
    now, inside = runs, np.ones(len(runs), bool)
    for k in range(5):
        now = system.dynamics(now, np.zeros((len(now), 0)), draw(laws, len(now), 100 + k))
        inside &= s.contains(now)
    print(f"    simulated: {np.mean(inside):.4f} of {len(runs)} runs of 5 steps stay in the set")
    out[f"ddma, {name}"] = [s.n, s.failed, round(s.zeta, 5), round(s.chance(5), 4)]


def corners(name):
    """The corners of the range of the noise."""
    return np.array(list(itertools.product(*(law.support() for law in EXAMPLES[name][2]))))


def robust(name, degree):
    """(V, proven): the program for the corners of the noise range, then a proof for all values.
    With a proof, V is the share of the proven set."""
    system, laws, safe = example(name)
    ends = corners(name)
    try:
        b = find_barrier(system, ends, safe, degree=degree, room=0.0)
    except CertificateNotProven:
        return 0.0, False
    s = check_with_noise_samples(system, b.V, b.level, ends, max_boxes=8)
    if s.failed:
        return b.share, False
    X = np.random.default_rng(0).uniform(-1, 1, (20_000, system.n_x)) * EXAMPLES[name][3]
    return float(np.mean(s.contains(X[np.asarray(safe.contains(X), bool)]))), True


def show(out, key, name, degree, zeta, draws, all_printed, v, all_values=True):
    """One row: V of the paper and here."""
    n, got, most = shares(name, degree, zeta, draws)
    print(f"  {n} samples: V {v:.4f} printed, {', '.join(f'{g:.3f}' for g in got)} here, at most "
          f"{', '.join(f'{m:.3f}' for m in most)} possible", flush=True)  # fmt: skip
    text, r = "not run", None
    if not limit_share(name, corners(name)):
        text, r = "0 here, no set is possible", 0.0
    elif all_values:
        r, proven = robust(name, degree)
        text = f"{r:.3f} here" + (" (proven)" if proven else " (not proven)" if r else "")
        r = round(r, 3)
    print(f"    all noise values: {all_printed:.4f} printed, {text}", flush=True)
    out[key] = [r, *(round(g, 3) for g in got)]


def degrees(out, title, name, zeta, rows, draws):
    print(title)
    for degree, all_printed, v in rows:
        print(f"  degree {degree}")
        show(out, f"{title.split(':')[0]}, {degree}", name, degree, zeta,
             draws if degree < 8 else 1, all_printed, v, degree < 6)  # fmt: skip


def lotka_why():
    """No set can be kept when one sample is below -0.5: near x = 0 the next y is (d - 0.5) y."""
    system, laws, _ = example("2 Lotka-Volterra")
    p = float(laws[0].cdf(-0.5))
    for degree in (4, 6, 8):
        n = paper_samples(0.1, math.comb(2 + degree, degree))
        lowest = [draw(laws, n, k).min() for k in range(4)]
        print(f"    {n} samples: lowest value in 4 draws "
              f"{', '.join(f'{v:.2f}' for v in lowest)}; "
              f"chance of one below -0.5: {1 - (1 - p) ** n:.2f}")  # fmt: skip


# ------------------------------------------------------------------------------- program B


def mean_barrier(name, degree, limit, tau, norm="inf"):
    """``(J, lambda)`` of the paper's program for a known law (its moments), ``tau`` as the extra
    room for samples: the empirical mean is the true one up to far less than tau."""
    import cvxpy as cp

    f, n, laws, r, b = EXAMPLES[name]
    q = len(laws)
    x, z = polynomial_variables(n), polynomial_variables(n + q)
    maps = [as_polynomial(p, n + q) for p in f(z[:n], [], z[n:])]
    basis = [e for e in np.ndindex(*[degree + 1] * n) if sum(e) <= degree]
    moment = [[float(law.moment(k)) if k and k % 2 == 0 else float(k == 0)
               for k in range(4 * degree + 1)] for law in laws]  # fmt: skip
    powers = [[as_polynomial(1, n + q)] for _ in maps]
    for i, p in enumerate(maps):
        for _ in range(degree):
            powers[i].append(powers[i][-1] * p)

    def mean(e):
        p, out = as_polynomial(1, n + q), {}
        for i, k in enumerate(e):
            p = p * powers[i][k]
        for t, c in p.terms.items():
            w = math.prod(m[k] for m, k in zip(moment, t[n:]))
            if w:
                out[t[:n]] = out.get(t[:n], 0) + float(c) * w
        return Polynomial(n, out)

    def average(e):  # of a monomial over the ball
        if any(k % 2 for k in e):
            return 0.0
        s = sum(e)
        ball = math.pi ** (n / 2) / math.gamma(n / 2 + 1)
        return math.prod(math.gamma((k + 1) / 2) for k in e) / math.gamma((s + n) / 2 + 1) / ball \
            * r**s  # fmt: skip

    terms, one = [Polynomial(n, {e: 1}) for e in basis], as_polynomial(1, n)
    inside = 1 - sum(v * v for v in x) / r**2
    outer = 1 - sum(v * v for v in x) / b**2
    a, lam = cp.Variable(len(basis)), cp.Variable()
    rules = [lam >= 0, lam <= 1, cp.norm(a, norm) <= limit]
    rules += _Condition(terms, [inside], 0.0, degree).constraint(a, 0.0)
    rules += _Condition([*terms, one], [-inside, outer], 0.0, degree).constraint(
        cp.hstack([a, -1]), 0.0
    )
    grow = [p - mean(e) for p, e in zip(terms, basis)]
    rules += _Condition([*grow, one], [inside], 0.0, degree).constraint(
        cp.hstack([a, lam - tau]), 0.0
    )
    problem = cp.Problem(cp.Minimize(lam + np.array([average(e) for e in basis]) @ a), rules)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem.solve(solver="CLARABEL")
    return float(problem.value), float(lam.value)


def largest_feature(degree, n, radius):
    """Largest length of the vector of monomials up to ``degree`` on a ball (on points)."""
    X = np.random.default_rng(0).normal(size=(4000, n))
    X = np.vstack([X / np.linalg.norm(X, axis=1)[:, None], np.eye(n)]) * radius
    basis = [e for e in np.ndindex(*[degree + 1] * n) if sum(e) <= degree]
    return float(np.sqrt(sum(np.prod(X ** np.array(e), axis=1) ** 2 for e in basis)).max())


def table3(out, rows=((4, 0.5056, 0.5155), (6, 0.2920, 0.3019), (8, 0.1552, 0.1651))):
    print("Table 3: van der Pol, mean growth, J for the known law and for samples (tau = 0.01)")
    root = math.sqrt(2 * math.log(1 / DELTA))
    for degree, known, data in rows:
        a, b = (mean_barrier("1 van der Pol", degree, 8, tau)[0] for tau in (0, 0.01))
        R = largest_feature(degree, 2, 1.066)
        n = (8 / 0.01) ** 2 * (2 * R + root) ** 2
        print(f"  degree {degree}: known law {known} printed, {a:.4f} here; "
              f"samples {data} printed, {b:.4f} here;")  # fmt: skip
        print(f"    features up to R = {R:.1f}, so (11) asks for {n / 1e6:.0f} million samples")
        out[f"table 3, {degree}"] = [round(a, 3), round(b, 3)]
    X = np.array([0.45, 0.75])
    system, laws, safe = example("1 van der Pol")
    W = draw(laws, 1000, 0)
    after = system.dynamics(np.tile(X, (1000, 1)), np.zeros((1000, 0)), W)
    miss = int(np.sum(~np.asarray(safe.contains(after), bool)))
    print(
        f"  the same question by counting: from (0.45, 0.75), {miss} of 1000 samples lead out of "
        "the safe set,"
    )
    print(f"    so one step is safe with at least {1 - failure_bound(miss, 1000, DELTA):.4f}")


def table5(out, draws):
    rows = (("4", 4, 0.0, 0.8571, 10, 10, 0.2044), ("5", 4, 0.0, 0.5286, 10, 10, 0.3698),
            ("6", 4, 0.8312, 0.8521, 10, 10, 0.2251), ("7", 4, 0.7856, 0.8633, 6, 10, 0.3465),
            ("8", 4, 0.0, 0.0, 6, 10, 0.1442), ("9", 2, 0.0, 0.0, 4, 15, 0.3726),
            ("10", 2, 0.0, 0.9692, 4, 5, 0.1274))  # fmt: skip
    print("Table 5: other systems, eps = 0.1")
    for name, degree, all_printed, v, d2, limit, J in rows:
        print(f"  example {name}, degree {degree}")
        small = len(EXAMPLES[name][0]([0] * 9, [], [0] * 9)) == 2
        show(out, f"table 5, {name}", name, degree, 0.1, draws, all_printed, v, small)
        if small:
            j = mean_barrier(name, d2, limit, 0.0)[0]
            print(f"    mean growth, known law: J {J:.4f} printed, {j:.4f} here", flush=True)
            out[f"table 5, {name}"].append(round(j, 3))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--only", default="", help="tables, such as 1,3")
    args = p.parse_args()
    out = {}
    parts = args.only.split(",") if args.only else ["1", "3"] if args.quick else list("12345")
    if "1" in parts:
        table1(out, 3 if args.quick else 5)
        kept("1 van der Pol", out)
    if "2" in parts:
        degrees(out, "Table 2: van der Pol, eps = 0.2", "1 van der Pol", 0.2,
                ((4, 0.0, 0.7388), (6, 0.0, 0.7283), (8, 0.4542, 0.7030)), 3)  # fmt: skip
    if "3" in parts:
        table3(out)
    if "4" in parts:
        degrees(out, "Table 4: Lotka-Volterra, eps = 0.1", "2 Lotka-Volterra", 0.1,
                ((4, 0.0, 0.0), (6, 0.0, 0.7270), (8, 0.0, 0.7430)), 4)  # fmt: skip
        lotka_why()
    if "5" in parts:
        table5(out, 1)
    if not args.only and not args.quick:
        save("hscc2026_wu", out)


if __name__ == "__main__":
    main()
