"""Samari, Akbarzadeh, Zaker and Lavaei (arXiv:2409.10026, 2024), Section 4: a jet engine and a
Lorenz system, kept away from unsafe boxes by a controller that is designed from data.

    jet engine  x1+ = x1 + t (-x2 - 1.5 x1^2 - 0.5 x1^3),  x2+ = x2 + t (x1 - u)
    Lorenz      x1+ = x1 + 10 t (x2 - x1),  x2+ = x2 + t (28 x1 - x2 - x1 x3 + u),
                x3+ = x3 + t (x1 x2 - 8/3 x3),   t = 0.001

The paper does not print these equations; they are the usual ones. The jet engine fits the printed
data up to rounding. The Lorenz system does not: its x2 and x3 miss the printed next states by
0.0017, twice what rounding explains. The data fit up to rounding when the two products change
places, -x1 x2 in the second equation and +x1 x3 in the third. This is most likely the system behind
the printed controller, whose term 1.0254 x1 x2 cancels -x1 x2. So both versions are checked here.

1. The printed functions B and controllers are put into the condition of the paper,
   B(next state) <= B(state) at every state of X (Definition 2.2). All fail, at the states below,
   in exact arithmetic with the printed decimals; and by far more than the digits that are not
   printed could change.
2. ddma finds and proves a controller for both examples: with the known equations, and from noisy
   data. The paper uses 15 exact transitions of one run and prints four digits of them, which does
   not determine the cubic terms; so the data here are our own.

Run:  python reproductions/arxiv2024_samari.py
"""

import math
from fractions import Fraction as Q

import numpy as np
from common import save

from ddma.core import Box, PolynomialSystem
from ddma.methods.matrix_zonotope_nonlinear import MonomialBasis
from ddma.methods.polynomial_certificates import find_controller, model_from_data

T = Q(1, 1000)
U_DATA = [93.41, 9.446, 94.54, 42.96, 39.55, -56.78, 95.25, -98.75, -49.4, -13.04, 55.88, -60.46,
          72.6, 96.68, -67.23]  # fmt: skip
JET_DATA = [
    [.025, .02498, .02505, .02513, .02531, .02553, .02579, .02599, .02629, .02649, .02663, .02677,
     .02696, .02709, .0273, .0276],
    [.02, -.07338, -.0828, -.1773, -.2203, -.2598, -.203, -.2982, -.1994, -.15, -.1369, -.1928,
     -.1323, -.2048, -.3015, -.2342],
]  # fmt: skip
LORENZ_DATA = [
    [1.5, 1.5, 1.501, 1.503, 1.506, 1.51, 1.515, 1.519, 1.525, 1.53, 1.534, 1.539, 1.545, 1.551,
     1.557, 1.565],
    [1.5, 1.632, 1.679, 1.811, 1.892, 1.969, 1.949, 2.082, 2.021, 2.009, 2.034, 2.127, 2.105,
     2.215, 2.35, 2.32],
    [1.5, 1.498, 1.497, 1.495, 1.493, 1.491, 1.49, 1.488, 1.486, 1.484, 1.483, 1.481, 1.479,
     1.478, 1.476, 1.474],
]  # fmt: skip


def jet(x, u, w=None):
    a, b = x
    return [a + T * (-b - Q(3, 2) * a**2 - Q(1, 2) * a**3), b + T * (a - u[0])]


def lorenz(x, u, w=None):
    a, b, c = x
    return [
        a + T * 10 * (b - a),
        b + T * (28 * a - b - a * c + u[0]),
        c + T * (a * b - Q(8, 3) * c),
    ]


def lorenz_of_the_data(x, u, w=None):
    a, b, c = x
    return [
        a + T * 10 * (b - a),
        b + T * (28 * a - b - a * b + u[0]),
        c + T * (a * c - Q(8, 3) * c),
    ]


def printed(terms, x, off=0):
    """The sum of ``coefficient * monomial`` with the printed decimals as they are. ``off`` = 1 or
    -1: every term made larger or smaller by all that rounding can have cut off its coefficient."""
    total = 0
    for coefficient, *powers in terms:
        digits, _, exponent = coefficient.partition("e")
        last = Q(1, 10 ** len(digits.partition(".")[2])) * Q(10) ** int(exponent or 0) / 2
        size = 1
        for v, p in zip(x, powers):
            size = size * abs(v) ** p
        total = total + off * last * size
        value = Q(coefficient)
        for v, p in zip(x, powers):
            value = value * v**p
        total = total + value
    return total


# coefficient, power of x1, power of x2 (and of x3)
JET = {
    "B": [("48272.6605", 2, 0), ("46.9317", 1, 1), ("161.1994", 0, 2)],
    "u": [("0.00162", 3, 0), ("-0.0020741", 2, 1), ("0.00010883", 1, 2), ("-8.9663e-6", 0, 3),
          ("-0.095569", 2, 0), ("-0.51382", 1, 1), ("-0.0026997", 0, 2), ("88.3896", 1, 0),
          ("1000.0175", 0, 1)],
    "alpha": (193920, 303000),
}  # fmt: skip
LORENZ = {
    "B": [("636.2337", 2, 0, 0), ("-686.577", 1, 1, 0), ("417.4737", 1, 0, 1),
          ("1214.2754", 0, 2, 0), ("-5.3721", 0, 1, 1), ("86480.554", 0, 0, 2)],
    "u": [("1.7859e-6", 3, 0, 0), ("-1.9979e-6", 2, 1, 0), ("-0.00010195", 2, 0, 1),
          ("-1.3839e-6", 1, 2, 0), ("0.00020084", 1, 1, 1), ("-0.00017269", 1, 0, 2),
          ("-3.0862e-7", 0, 3, 0), ("3.5187e-5", 0, 2, 1), ("-1.6423e-5", 0, 1, 2),
          ("2.7836e-5", 0, 0, 3), ("-0.010953", 2, 0, 0), ("1.0254", 1, 1, 0), ("-9.975", 1, 0, 1),
          ("0.0086013", 0, 2, 0), ("-0.39793", 0, 1, 1), ("0.34484", 0, 0, 2),
          ("252.5353", 1, 0, 0), ("-988.7662", 0, 1, 0), ("23.0669", 0, 0, 1)],
    "alpha": (357760, 550350),
}  # fmt: skip


def fit(name, f, data):
    """The largest miss of a printed next state from the printed state before it."""
    X = np.array(data)
    y = np.array([[float(v) for v in f(x, [u])] for x, u in zip(X[:, :-1].T, U_DATA)]).T
    print(f"{name}: the equations miss the printed next states by {np.abs(X[:, 1:] - y).max():.5f}")


def check_printed(name, f, given, state, out):
    x = [Q(v) for v in state]
    u = printed(given["u"], x)
    y = f(x, [u])
    before, after = printed(given["B"], x), printed(given["B"], y)
    # with the worst digits behind the printed ones; B is convex in u, so its smallest value over
    # the possible u is not below the tangent at y, which is smallest at one end
    ends = [f(x, [printed(given["u"], x, off)]) for off in (-1, 1)]
    slope = [(printed(given["B"], [v + (i == j) for j, v in enumerate(y)])
              - printed(given["B"], [v - (i == j) for j, v in enumerate(y)])) / 2
             for i in range(len(y))]  # fmt: skip
    drop = max(sum(s * (b - a) for s, a, b in zip(slope, e, y)) for e in ends)
    wide = [max(abs(e[i]) for e in ends) for i in range(len(y))]
    B = given["B"]
    lost = printed(B, wide, 1) - printed(B, wide) + printed(B, x, 1) - before
    sure = after - before - drop - lost
    print(f"  at x = {[float(v) for v in x]}: u = {float(u):.3f}, next state "
          f"{[round(float(v), 6) for v in y]}")  # fmt: skip
    print(f"    B before {float(before):.4f}, after {float(after):.4f}   "
          f"(alpha_1 {given['alpha'][0]}); B grows: {after > before}")  # fmt: skip
    print(
        f"    by at least {math.floor(sure * 10**4) / 10**4:.4f}, whatever digits were rounded off"
    )
    out[f"{name}, {tuple(state)}"] = {"before": round(float(before), 4),
                                      "after": round(float(after), 4)}  # fmt: skip
    return x, y, before, sure


def long_run(out):
    """The printed jet engine controller from a first state of X_0, in floating-point numbers."""
    x, top, passed = [0.0, 2.0], 0.0, None
    B = [(float(Q(c)), *p) for c, *p in JET["B"]]
    K = [(float(Q(c)), *p) for c, *p in JET["u"]]
    t = float(T)
    for k in range(100_000):
        a, b = x
        u = sum(c * a**i * b**j for c, i, j in K)
        x = [a + t * (-b - 1.5 * a * a - 0.5 * a**3), b + t * (a - u)]
        value = sum(c * x[0] ** i * x[1] ** j for c, i, j in B)
        top = max(top, value)
        if passed is None and value > JET["alpha"][1]:
            passed = k + 1
    print("jet engine, run from (0, 2) with the printed controller")
    print(f"  largest B {top:.0f} (alpha_1 193920, alpha_2 303000), last state "
          f"({x[0]:.2f}, {x[1]:.2f})")  # fmt: skip
    print(f"  B passes alpha_2 at step {passed}")
    out["jet engine, run"] = {"largest B": round(top), "last state": np.round(x, 2)}


def own(name, f, L, n, exponents, noise, count, kappa, out, data_too=True):
    X, U = Box([-L] * n, [L] * n), Box([-1000], [1000])
    start = Box([0] + [-2] * (n - 1), [2] * n)
    avoid = [Box([-5] * n, [-2.5] * n), Box([2.5] * n, [5] * n)]
    systems = [("known equations", PolynomialSystem.of(f, state_space=X, input_space=U))]
    rng = np.random.default_rng(0)
    x, u = rng.uniform(-L, L, (count, n)), rng.uniform(-1000, 1000, (count, 1))
    exact = [[float(v) for v in f(a, b)] for a, b in zip(x, u)]
    data = np.array(exact) + rng.uniform(-noise, noise, (count, n))
    if data_too:
        model = model_from_data(
            x, noise, MonomialBasis(exponents, n), X, U, inputs=u, successors=data
        )
        systems.append((f"{count} transitions, noise {noise:g}", model))
    print(f"{name}, own design: u = K x with |u| <= 1000")
    for label, system in systems:
        found = find_controller(system, start, avoid, degree=0, kappas=kappa)
        found.safety(start=start, avoid=avoid)
        value = max(found.largest_value(start), 0.0)
        far = min(found.smallest_value(S) for S in avoid)
        print(f"  {label}: proven in exact arithmetic with the rule {found.rule!r}")
        print(f"    largest V on the first states {value:.4f}, smallest V on the unsafe ones "
              f"{far:.4f}")  # fmt: skip
        out[f"{name}, {label}"] = {"start": round(value, 3), "unsafe": round(far, 3)}


def main():
    out = {}
    fit("jet engine", jet, JET_DATA)
    check_printed("jet engine", jet, JET, ("-2", "1"), out)
    check_printed("jet engine", jet, JET, ("0.026", "-0.0023"), out)  # where the data are
    long_run(out)
    fit("Lorenz", lorenz, LORENZ_DATA)
    check_printed("Lorenz", lorenz, LORENZ, ("-12", "-4", "1.8"), out)
    fit("Lorenz with the products exchanged", lorenz_of_the_data, LORENZ_DATA)
    check_printed(
        "Lorenz, products exchanged", lorenz_of_the_data, LORENZ, ("12", "3.4", "-1.8"), out
    )
    jet_terms = [(i, d - i, 0) for d in (1, 2, 3) for i in range(d, -1, -1)] + [(0, 0, 1)]
    own("jet engine", jet, 10, 2, jet_terms, 1e-4, 400, (0.9995, 0.9999), out)
    lorenz_terms = [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (1, 1, 0, 0), (0, 1, 1, 0),
                    (1, 0, 1, 0), (0, 0, 0, 1)]  # fmt: skip
    own("Lorenz", lorenz, 12, 3, lorenz_terms, 1e-3, 200, (0.999,), out)
    # from noisy data the controller of this version was not proven
    own("Lorenz, products exchanged", lorenz_of_the_data, 12, 3, lorenz_terms, 1e-3, 200, (0.999,),
        out, data_too=False)  # fmt: skip
    save("arxiv2024_samari", out)


if __name__ == "__main__":
    main()
