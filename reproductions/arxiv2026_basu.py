"""Basu, Anand and Jagtap (arXiv:2609.39221v2, 2026), Section 4: a pendulum and a magnetic levitator
"verified safe" from samples.

The printed claim for the pendulum is that no run from [-pi/15, pi/15]^2 leaves [-pi/8, pi/8]^2. It
is false for the values below: the Euler rule without damping adds energy at every step. For all
time steps and all g / l > 0 this is the result R-0320 (new).

1. Runs that leave, for the constants of the earlier paper of one of the authors (time step 0.01,
   g / l = 9.8; this paper prints none) and for slower choices.
2. The energy x2^2 / 2 + (g / l) (1 - cos x1) along such a run.
3. Why the printed numbers can't belong to a true function: (0, 0) stays where it is, so there
   B(next) - B = 0, whatever B is. The paper asks for at most -0.0001 at a sample within 0.00123 of
   it, but over that distance the change is at most 0.033 * 2.1 * 0.00123 = 0.0000852.
4. The levitator as printed: in the safe set the speed x2 is at least 42, and x1(next) = x1 + t x2.
   So the position passes 110, whatever the controller does. A misprint in the sets is likely.

Run:  python reproductions/arxiv2026_basu.py
"""

import numpy as np
from common import save

START, SAFE = np.pi / 15, np.pi / 8


def step(x, t, a):
    return np.stack([x[..., 0] + t * x[..., 1], x[..., 1] - t * a * np.sin(x[..., 0])], axis=-1)


def energy(x, a):
    return 0.5 * x[..., 1] ** 2 + a * (1 - np.cos(x[..., 0]))


def first_exit(t, a, points=21, longest=20_000):
    """``(steps, first state)`` of the run from a grid of first states that leaves first."""
    r = np.linspace(-START, START, points)
    first = np.stack(np.meshgrid(r, r, indexing="ij"), axis=-1).reshape(-1, 2)
    x = first
    for k in range(1, longest + 1):
        x = step(x, t, a)
        out = np.max(np.abs(x), axis=1) > SAFE
        if out.any():
            return k, first[int(np.argmax(out))]
    return None


def main():
    out = {}
    for t, a in ((0.01, 9.8), (0.05, 9.8), (0.1, 1.0), (0.01, 1.0)):
        k, x = first_exit(t, a)
        print(f"time step {t}, g / l = {a}: from ({x[0]:.4f}, {x[1]:.4f}) outside the safe set "
              f"after {k} steps, {k * t:.2f} seconds")  # fmt: skip
        out[f"{t}, {a}"] = k
    x, e = np.array([START, 0.0]), []
    for _ in range(3):
        e.append(float(energy(x, 9.8)))
        for _ in range(500):
            x = step(x, 0.01, 9.8)
    print("energy from (pi/15, 0) after 0, 5 and 10 seconds: " + ", ".join(f"{v:.4f}" for v in e))
    print(f"printed: slope times distance {0.033 * 2.1 * 0.00123:.7f} < 0.0001; at (0, 0) the "
          "change of B is 0, for every B")  # fmt: skip
    out["energy"] = [round(v, 4) for v in e]
    t = 0.01  # the paper prints no time step; a smaller one only needs more steps
    steps = int(np.ceil((110 - 97.5) / (42 * t)))
    print(f"levitator: from position 97.5 with speed at least 42 and time step {t} the position "
          f"passes 110 after at most {steps} steps, "
              "if the run did not leave the safe set before")  # fmt: skip
    out["levitator"] = steps
    save("arxiv2026_basu", out)


if __name__ == "__main__":
    main()
