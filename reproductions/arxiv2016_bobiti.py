"""Bobiti and Lazar (arXiv:1609.00302, 2016), Sections V-A and V-C: sets around 0 that no run
leaves, proven from samples that get finer where the margin is small.

The paper takes V, checks V(M steps later) < V at samples and gets the function
W(x) = V(x) + V(G(x)) + ... + V(G^(M-1)(x)) with the largest level L of W inside the checked set.

1. The printed levels, from a dense grid: the two values whose smaller one is L. The paper's own
   bounds are below ours, as they must be.
2. "From W <= L no run leaves W <= L" for the printed levels, proven by ddma for every state from
   single steps and slope limits, without the equations. Number of steps next to the paper's.

Run:  python reproductions/arxiv2016_bobiti.py
"""

import numpy as np
from common import save

from ddma.core import (
    Box,
    PolynomialFunction,
    SystemFromSamples,
    barrier_decrease,
    check_certificate,
)
from ddma.numerics.polynomials import polynomial_variables

H = 0.1  # step of the Euler rule in Section V-C


def map_2(x):
    a, b = x
    return a * 0.5 + a * a - b * b, b * -0.5 + a * a


def map_3(x):
    a, b, c = x
    r, q = a * a + b * b - 1, c * c + 1
    return a + (a * r - b * q) * H, b + (b * r + a * q) * H, c + c * (c * c - 1) * (10 * H)


def value_2(x):
    return x[0] * x[0] * 10 + x[1] * x[1]


def value_3(x):
    return (x[0] * x[0] + x[1] * x[1]) * (1 / 0.81) + x[2] * x[2] * (1 / 0.98**2)


#: name: map, V, M, the set S, the printed level, the other printed number, printed samples
EXAMPLES = {
    "two states": (map_2, value_2, 4, [1, 1.3], 9.2933, 11.4642, 2012),
    "three states": (map_3, value_3, 2, [0.9, 0.9, 0.98], 1.8459, 1.8584, None),
}  # fmt: skip


def later(f, x, k):
    for _ in range(k):
        x = f(x)
    return x


def total(f, V, M, x):
    """W at x (numbers, arrays or polynomials)."""
    out = V(x)
    for _ in range(M - 1):
        x = f(x)
        out = out + V(x)
    return out


def from_grid(name, points):
    """``(smallest W on the border of S, smallest W where V does not decrease)`` on a grid."""
    f, V, M, half, *_ = EXAMPLES[name]
    x = np.stack(np.meshgrid(*[np.linspace(-h, h, points) for h in half], indexing="ij"))
    with np.errstate(over="ignore", invalid="ignore"):
        W = total(f, V, M, tuple(x))
        grows = ~(V(later(f, tuple(x), M)) < V(tuple(x)))
    border = np.any([np.abs(a) >= h for a, h in zip(x, half)], axis=0)
    away = np.max([np.abs(a) for a in x], axis=0) > 0.1  # around 0 the paper argues differently
    return float(np.nanmin(W[border])), float(np.nanmin(W[grows & away]))


def prove(name, level, **options):
    f, V, M, half, *_ = EXAMPLES[name]
    n = len(half)
    if n == 2:  # a box around W <= 9.2933; smaller than S, so that the slope limits are tighter
        half = [0.9, 1.2]
    lo, hi = -np.array(half, float), np.array(half, float)
    z = polynomial_variables(n)
    slopes = [[PolynomialFunction(p.derivative(j)).bounds(lo[None], hi[None]) for j in range(n)]
              for p in f(z)]  # fmt: skip
    J = [np.array([[float(e[k][0]) for e in row] for row in slopes]) for k in (0, 1)]
    system = SystemFromSamples(Box(lo, hi), *J, ask=lambda x, u: np.stack(f(tuple(x.T)), axis=1))
    W = PolynomialFunction(total(f, V, M, z))
    return check_certificate(system, W, barrier_decrease(level), rule="samples", **options)


def main():
    out = {}
    for name, points in (("two states", 1301), ("three states", 131)):
        *_, level, other, printed = EXAMPLES[name]
        border, grows = from_grid(name, points)
        print(f"{name}: smallest W on the border {border:.2f}, where V grows {grows:.2f}; "
              f"printed level {level}, other printed number {other}")  # fmt: skip
        proof = prove(name, level)
        steps = int(proof.note.split()[0])
        print(f"  no run leaves W <= {level}: proven with {steps} steps"
              + (f" (the paper checks {printed} samples)" if printed else ""))  # fmt: skip
        out[name] = {"border": round(border, 3), "grows": round(grows, 3), "steps": steps}
    save("arxiv2016_bobiti", out)


if __name__ == "__main__":
    main()
