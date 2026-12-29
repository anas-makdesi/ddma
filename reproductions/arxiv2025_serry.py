"""Serry, Li, Zhou, Zhang and Liu (arXiv:2506.13961v1, 2025), Secs. XI-A and XI-B: level sets of a
quadratic function from which every run settles at 0, and where a forbidden set begins.

Two of the three examples, the part without neural networks: V = x'Px from the linear part, a small
level c1 near 0 and a larger level c2. ddma proves the level c2 at once, 0 included. The state set
is the box in which the paper trains its networks.

Run:  python reproductions/arxiv2025_serry.py
"""

import numpy as np
from common import save

from ddma.core import (
    Box,
    Decrease,
    PolynomialSystem,
    Quadratic,
    SystemWithSlopes,
    check_certificate,
)
from ddma.methods.invariant_ellipsoids import _lyapunov

H = 0.1  # the time step
SHIFT = np.pi / 3


def oscillator():
    """The Van der Pol oscillator with reversed time."""
    return PolynomialSystem.of(
        lambda x, u, w: [x[0] - x[1] * H, x[1] + (x[0] + (x[0] * x[0] - 1) * x[1]) * H],
        Box([-2.5, -3.5], [2.5, 3.5]),
    )


def power_step(x, u, w):
    # sin(a + b) - sin(b) = 2 cos(a / 2 + b) sin(a / 2) is exactly 0 at a = 0
    pull = 2 * np.cos(x[:, 0] / 2 + SHIFT) * np.sin(x[:, 0] / 2)
    return np.stack([x[:, 0] + H * x[:, 1], x[:, 1] - H * (x[:, 1] / 2 + pull)], axis=1)


def power_slopes(lo, hi):
    a, b = lo[:, 0] + SHIFT, hi[:, 0] + SHIFT  # between 0 and pi for the states used here
    ends = np.stack([np.cos(a), np.cos(b)])
    most = np.where((a <= 0) & (b >= 0), 1.0, ends.max(axis=0))
    J = np.tile(np.array([[1.0, H], [0.0, 1 - H / 2]]), (len(lo), 1, 1))
    low, high = J.copy(), J.copy()
    low[:, 1, 0], high[:, 1, 0] = -H * most - 1e-15, -H * ends.min(axis=0) + 1e-15
    return low, high


def power_system():
    """Two machines."""
    return SystemWithSlopes(power_step, Box([-1, -0.5], [1, 0.5]), slopes=power_slopes)


#: name: system, printed P, printed c1 and c2, centres and radius of the forbidden balls
EXAMPLES = {
    "oscillator": (oscillator(), [[16.3896, -5.57015], [-5.57015, 11.4027]], 1.78, 11.14,
                   [[1, 1]], 0.25),
    "two machines": (power_system(), [[21.9377, 10.8408], [10.8408, 33.6321]], 0.21, 0.86,
                     [[0.25, 0.25], [0.25, -0.25]], 0.125),
}  # fmt: skip


def main():
    out = {}
    turn = np.linspace(0, 2 * np.pi, 200001)
    circle = np.stack([np.cos(turn), np.sin(turn)], axis=1)
    for name, (s, P, small, large, centres, radius) in EXAMPLES.items():
        zero = np.zeros((1, 2))
        A = 0.5 * sum(s.slope_box(zero, zero))[0]
        gap = float(np.max(np.abs(_lyapunov(A.T, np.eye(2)) - P)))
        V = Quadratic(P)
        ball = min(float(np.min(V(np.array(c) + radius * circle))) for c in centres)
        X = np.random.default_rng(0).uniform(s.state_space.lo, s.state_space.hi, (400000, 2))
        v, after = V(X), V(s.step(X, np.zeros((len(X), 0))))
        grows = float(np.min(v[after >= v], initial=np.inf))
        c = check_certificate(s, V, Decrease(0.997, level=large), rule="slopes")
        claim = c.settles_at().claim
        print(f"{name}: P as printed (difference {gap:.0e}); every run from V <= {claim.level:g} "
              f"settles at 0 (printed: c1 = {small}, c2 = {large})")  # fmt: skip
        print(f"  V on the border of the forbidden set is at least {ball:.4f}"
              + (f"; V first grows at {grows:.1f}" if np.isfinite(grows)
                 else "; V falls at every sampled state"))  # fmt: skip
        out[name] = {"difference": gap < 1e-4, "level": claim.level, "forbidden": round(ball, 4),
                     "grows": round(grows, 1) if np.isfinite(grows) else None}  # fmt: skip
    save("arxiv2025_serry", out)


if __name__ == "__main__":
    main()
