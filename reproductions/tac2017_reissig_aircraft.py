"""Reissig, Weber, Rungger, IEEE TAC 62(4) (2017), Section IX-B: transitions of the aircraft
landing abstraction.

The source models a DC9-30 (velocity x1 in m/s, flight path angle x2 in rad, altitude x3 in
m) with thrust u1 in [0, 160e3] N and angle of attack u2 in [0, 10] deg,

    dx1/dt = (u1 cos u2 - D(u2, x1) - m g sin x2) / m,
    dx2/dt = (u1 sin u2 + L(u2, x1) - m g cos x2) / (m x1),
    dx3/dt = x1 sin x2,

D = (2.7 + 3.08 (1.25 + 4.2 u2)^2) x1^2, L = 68.6 (1.25 + 4.2 u2) x1^2, m g = 60e3 * 9.81,
sampled with tau = 0.25. It covers the box [58, 83] x [-3, 0] deg x [0, 56] (the complement
of the avoid set A_a) by 210^3 cells, inflates every cell by the measurement error
z = (1/20) (0.25, 0.05 deg, 1) (the cells P2^{-1}(Omega), Sec. VI-B), keeps transitions
only out of compact cells that do not meet A_a, takes the inputs {0, 32000} x (10 angles
equally spaced in [0, 8] deg), and obtains the growth bound from Thm. VIII.5 with
w = M (5000, 0.25 deg) <= (0.108, 0.002, 0) (the input disturbance P1) and "a suitable a
priori enclosure". It reports an abstraction with **about 9.38e9 transitions**.

The source does not print L(u). This script takes the matrix of the SCOTS v0.2 example
``examples/aircraft/aircraft.cc`` (Rungger, 2016; it cites this paper and uses the same
system, w and z): L11 = -0.00191867 (2.7 + 3.08 (1.25 + 4.2 u2)^2), L12 = 9.81,
L21 = 0.002933 + 0.004802 u2, L22 = 0.003623, L31 = 0.07483, L32 = 83.22, L_i3 = 0. The
growth bound is ``ddma.symbolic.LipschitzGrowthBound`` (matrix exponential), the centre
successors come from RK4 with 5 steps as in SCOTS.

Counting conventions (the source does not state them; all are printed):

- "source": closed cells as in Def. VIII.3; a successor box that leaves the grid also meets
  the unbounded overflow cells (one per side), which count as transitions.
- "SCOTS": a pair whose inflated successor box leaves the grid is disabled (no
  transitions), and a cell is met when it meets the box (SCOTS's integer truncation,
  faces count once).

Run:  python reproductions/tac2017_reissig_aircraft.py [cells_per_axis]
(default 210, the source's grid; about 5-10 minutes on 4 cores; 9.3 million cells x 20
inputs).
"""

from __future__ import annotations

import sys

import numpy as np

from ddma.symbolic import LipschitzGrowthBound

REPORTED = 9.38e9
TAU = 0.25
DEG = np.pi / 180
LO = np.array([58.0, -3 * DEG, 0.0])
HI = np.array([83.0, 0.0, 56.0])
Z = np.array([0.0125, 0.0025 * DEG, 0.05])  # measurement error (1/20) (0.25, 0.05 deg, 1)
W_BAR = np.array([0.108, 0.002, 0.0])  # M (5000, 0.25 deg), Sec. IX-B
INPUTS = np.array([(u1, u2) for u1 in (0.0, 32000.0) for u2 in np.linspace(0, 8 * DEG, 10)])
MG = 60e3 * 9.81
MASS = 60e3


def f(x, u):
    """The vector field of Sec. IX-B for states x (k, 3) and one input u (2,)."""
    c = 1.25 + 4.2 * u[1]
    v, g = x[:, 0], x[:, 1]
    dv = (u[0] * np.cos(u[1]) - (2.7 + 3.08 * c * c) * v * v - MG * np.sin(g)) / MASS
    dg = (u[0] * np.sin(u[1]) + 68.6 * c * v * v - MG * np.cos(g)) / (MASS * v)
    dh = v * np.sin(g)
    return np.stack([dv, dg, dh], axis=1)


def flow(x, u, tau=TAU, steps=5):
    """RK4 with ``steps`` steps (SCOTS's integrator for this example)."""
    h = tau / steps
    for _ in range(steps):
        k1 = f(x, u)
        k2 = f(x + h / 2 * k1, u)
        k3 = f(x + h / 2 * k2, u)
        k4 = f(x + h * k3, u)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def lipschitz_matrix(u):
    """L(u) of the SCOTS v0.2 aircraft example (see the module docstring)."""
    c = 1.25 + 4.2 * u[1]
    return np.array(
        [
            [-0.00191867 * (2.7 + 3.08 * c * c), 9.81, 0.0],
            [0.002933 + 0.004802 * u[1], 0.003623, 0.0],
            [0.07483, 83.22, 0.0],
        ]
    )


def growth_bound():
    """Thm. VIII.5 with the L(u) above and w = (0.108, 0.002, 0)."""
    return LipschitzGrowthBound(
        lipschitz_matrix, TAU, W_BAR, origin="SCOTS v0.2 example aircraft.cc"
    )


def _met(lo, hi, a, eta, n, convention):
    """Per axis: (first, last) cell indices met by [lo, hi] on cells a + [k, k+1] eta,
    k = 0..n-1 (unclipped)."""
    if convention == "scots":
        # SCOTS: cell k is centred at a + (k + 1/2) eta; index = trunc((x - a) / eta)
        first = np.floor((lo - a) / eta)
        last = np.floor((hi - a) / eta)
    else:  # closed cells: a face shared with the box counts
        first = np.ceil((lo - a) / eta) - 1
        last = np.floor((hi - a) / eta)
    return first, last


def count(cells=210, convention="source", chunk=2_000_000):
    """Number of transitions of the aircraft abstraction on ``cells``^3 cells."""
    n = np.full(3, cells)
    eta = (HI - LO) / n
    r = eta / 2 + Z  # radius of the inflated cells P2^{-1}(Omega)
    beta = growth_bound()
    # compact cells that do not meet A_a: the inflated cell lies in the closed box
    idx = [np.arange(cells)] * 3
    inner = []
    for j in range(3):
        c = LO[j] + (idx[j] + 0.5) * eta[j]
        inner.append(idx[j][(c - r[j] >= LO[j]) & (c + r[j] <= HI[j])])
    g = np.meshgrid(*inner, indexing="ij")
    q = np.stack([a.ravel() for a in g], axis=1)
    centres = LO + (q + 0.5) * eta
    total = 0
    for u in INPUTS:
        rad = beta(r, u)
        for s in range(0, len(centres), chunk):
            y = flow(centres[s : s + chunk], u)
            blo, bhi = y - rad - Z, y + rad + Z  # inflated successor cells meet the box
            k = np.ones(len(y), dtype=np.int64)
            ok = np.ones(len(y), dtype=bool)
            over = np.zeros(len(y), dtype=np.int64)
            for j in range(3):
                fj, lj = _met(blo[:, j], bhi[:, j], LO[j], eta[j], cells, convention)
                if convention == "scots":
                    ok &= (blo[:, j] > LO[j]) & (bhi[:, j] < HI[j])
                else:
                    over += (fj < 0).astype(np.int64) + (lj > cells - 1).astype(np.int64)
                fj, lj = np.clip(fj, 0, cells - 1), np.clip(lj, 0, cells - 1)
                k *= np.maximum(lj - fj + 1, 0).astype(np.int64)
            total += int(k[ok].sum() + over[ok].sum())
    return total, len(centres)


def main():
    cells = int(sys.argv[1]) if len(sys.argv) > 1 else 210
    print("Reissig et al. 2017, Sec. IX-B: transitions of the aircraft abstraction")
    print(f"{cells}^3 cells, {len(INPUTS)} inputs; reported (210^3 cells): about {REPORTED:.3g}")
    for conv in ("source", "scots"):
        n, q = count(cells, conv)
        rel = 100 * (n - REPORTED) / REPORTED
        print(
            f"  {conv:>7} convention: {q:,} cells with transitions, {n:,} transitions "
            f"({n:.3g}; {rel:+.2f} % of the reported)"
        )


if __name__ == "__main__":
    main()
