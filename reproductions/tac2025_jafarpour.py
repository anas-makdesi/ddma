"""Jafarpour, Liu and Chen, IEEE TAC 70 (2025), Sec. VIII: a bound with high probability on the gap
between a random system and its noise-free copy (#267, M4.28).

Source: `jafarpour2025probabilistic`, read in arXiv 2407.12225v2. The values "read" below were read
off its figures and are rough.

What runs here: the linear system of Figs. 3 and 4, the pendulum of Fig. 5 with both kinds of
reachable sets, then ddma's sharper factor, the bound for whole runs, and the plans of Zamani et al.
(2014) with this bound in place of the one on the average.

Found:

- Figs. 3, 4 and 5 are reproduced. Fig. 4 does not say its time and (b) not its delta: the curves
  fit the time 2.5 with the rate -0.4, and delta = 1e-4.
- The transformed start set of Fig. 5 (right) does not hold the set X0 it should hold: 1.04 has to
  be at least 1.127.
- Fig. 6 cannot be run (its reference trajectory is not printed), and its conclusion does not
  follow: a bound at each single time says nothing about all times together, and the tracking law
  has no finite contraction rate near the reference.

Run:  python reproductions/tac2025_jafarpour.py
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter
from scipy.stats import chi2

from ddma import benchmarks
from ddma.benchmarks.random_motion_zamani import pendulum_jacobian
from ddma.core import Box, JumpDiffusionSystem, LinearJumpDiffusion
from ddma.methods.embedding import EmbeddingSystem, natural_inclusion
from ddma.methods.moment_symbolic import build_moment_model, moment_certificate
from ddma.methods.stochastic_deviation import (
    DeviationBound,
    EnlargedBox,
    contraction_bound,
    deviation_factor,
    plan_probability,
)

PAPER = {"rule": "jafarpour2025"}  # the printed factor with eps = 1/16
DELTA = 1e-3

# the pendulum of Sec. VIII-B with its feedback
P = np.array([[35.68, 2.21], [2.21, 1.27]])
G = np.array([[0.0], [0.1]])
VERTICES = [np.array([[0.0, 1.0], [-10.0, -20.0]]), np.array([[0.0, 1.0], [-30.0, -20.0]])]
X0 = Box([-np.pi / 10, -0.2], [np.pi / 10, 0.2])
T = np.array([[1.0, 0.2], [1.0, 0.0]])


def title(text):
    print(f"\n{text}\n" + "-" * len(text))


def free(n):
    return Box([-np.inf] * n, [np.inf] * n)


def corners(box):
    return np.array([[a, b] for a in (box.lo[0], box.hi[0]) for b in (box.lo[1], box.hi[1])])


def fmt(v, digits=3):
    return "  ".join(f"{x:.{digits}f}" for x in np.atleast_1d(v))


def linear_example(n):
    """Eq. (47)."""
    return LinearJumpDiffusion(
        A=-0.4 * np.eye(n), G=np.sqrt(2) * np.eye(n), state_space=free(n), input_space=free(0)
    )


def pendulum():
    """Eq. (48)."""

    def drift(x, u, w):
        a, v = x[:, 0], x[:, 1]
        return np.column_stack([v, 10 * np.sin(a) - 20 * a - 20 * v])

    return JumpDiffusionSystem(
        drift,
        diffusion=lambda x, u, w: np.broadcast_to(G, (len(x), 2, 1)),
        n_brownian=1,
        state_space=free(2),
        input_space=free(0),
    )


def turned_pendulum(y, u, w):
    """The noise-free pendulum in y = T x."""
    y1, y2 = y.T
    return np.stack([-15 * y1 + 11 * y2 + 2 * np.sin(y2), 5 * y1 - 5 * y2], axis=1)


def linear_part():
    title("Linear example: Figs. 3 and 4")
    bound = contraction_bound(linear_example(2), M=np.eye(2))
    print(f"rate {bound.rate[0]:.3f}, noise size {bound.noise[0]:.4f} (paper -0.4, 1.4142)")
    r = bound.radius(1.5, DELTA, **PAPER)
    print(f"Fig. 3, bound at t = 1.5: {r:.2f} (read 7.45); ddma's factor: "
          f"{bound.radius(1.5, DELTA):.2f}")  # fmt: skip
    t, X = linear_example(2).simulate(np.random.default_rng(0), np.zeros(2), 1.5, 300, runs=5000)
    gap = np.linalg.norm(X, axis=2)
    print(f"5000 random runs: largest gap {gap.max():.2f}; runs that ever pass the bound: "
          f"{np.sum(np.any(gap > bound.radius(t, DELTA, **PAPER)[:, None], axis=1))}")  # fmt: skip

    print("\nFig. 4 (a), squared bound at t = 2.5; 'exact' is the true quantile of the gap")
    print("  n   1/delta   paper's formula   read   exact   ddma's factor")
    read = {(3, 10): 64, (5, 10): 98, (10, 10): 184, (10, 8e5): 240}
    for (n, inv), v in read.items():
        b = contraction_bound(linear_example(n), M=np.eye(n))
        psi, d = b.spread(2.5), 1 / inv
        print(f"{n:3d} {inv:9.0f} {b.radius(2.5, d, **PAPER) ** 2:14.1f} {v:9d} "
              f"{psi * chi2.isf(d, n):8.1f} {b.radius(2.5, d) ** 2:12.1f}")  # fmt: skip
    print("\nFig. 4 (b), squared bound for n = 40; delta is not printed, 1e-4 fits")
    for c, t, v in ((-1, 1, 295), (-1, 2.5, 339), (-1.5, 1, 216)):
        b = DeviationBound(np.eye(40), c, np.sqrt(2))
        print(f"  c = {c}, t = {t}: {b.radius(t, 1e-4, **PAPER) ** 2:.1f} (read {v})")


def pendulum_part():
    title("Pendulum with feedback: Fig. 5")
    bound = contraction_bound(pendulum(), jacobian=VERTICES, M=P)
    print(f"printed matrix: rate {bound.rate[0]:.4f} (paper -0.5), noise size "
          f"{bound.noise[0]:.4f} (paper 0.1130)")  # fmt: skip
    print("Left: half the widths (angle, speed) of the enlarged ellipse, delta = 1e-3")
    rounded = DeviationBound(P, -0.5, bound.noise)
    start = bound.norm([np.pi / 10, 0.2])
    read = {1: "0.302, 1.60", 2: "0.235, 1.24", 4: "0.162, 0.86"}
    for t, v in read.items():
        flow = rounded.flow_gap(t, start)
        wide = flow + rounded.radius(t, DELTA, **PAPER)
        print(f"  t = {t}: {fmt(wide * bound.half_widths)} (read {v}); ddma's factor "
              f"{fmt((flow + rounded.radius(t, DELTA)) * bound.half_widths)}")  # fmt: skip

    print("Right: boxes in y = T x")
    need = np.abs(T) @ X0.hi
    print(f"  corner of X0 in y: {fmt(need)}; printed start set reaches "
          f"{1.04 * np.pi / 10:.3f}, so it does not hold X0")  # fmt: skip
    factor = need[0] / (np.pi / 10)
    print(f"  smallest factor that works: {factor:.3f} instead of 1.04")
    inclusion = natural_inclusion(turned_pendulum, 2)
    embedding = EmbeddingSystem(inclusion, time="continuous", tau=0.01, substeps=4)
    rng = np.random.default_rng(1)
    read = {1: "0.288, 2.35", 2: "0.224, 1.68", 4: "0.156, 1.00"}
    for name, k in (("printed start set", 1.04), ("start set with the factor above", factor)):
        lo, hi = embedding.trajectory([-k * np.pi / 10] * 2, [k * np.pi / 10] * 2, steps=400)
        print(f"  {name}: half the widths of the enlarged set")
        Y = rng.uniform(-k, k, (2000, 2)) * np.pi / 10
        _, X = pendulum().simulate(rng, Y @ np.linalg.inv(T).T, 4.0, 4000)
        for t, v in read.items():
            box = Box(np.ravel(lo[100 * t]), np.ravel(hi[100 * t]))
            big = EnlargedBox(box, rounded.radius(t, DELTA, **PAPER), P, T)
            tight = EnlargedBox(box, rounded.radius(t, DELTA), P, T)
            out = np.sum(~tight.contains(X[1000 * t]))
            print(
                f"    t = {t}: {fmt(big.box_hull().hi)}"
                + (f" (read {v})" if k == 1.04 else "")
                + f"; ddma's factor {fmt(tight.box_hull().hi)}, {out} of 2000 runs outside"
            )

    own = contraction_bound(pendulum(), jacobian=VERTICES)
    print("Largest deviation (2-norm, angle) for t -> infinity, delta = 1e-3, ddma's factor:")
    for name, b in (("printed matrix", bound), ("matrix found by ddma", own)):
        top = b.radius(50, DELTA)
        in_2_norm = top / np.sqrt(np.linalg.eigvalsh(b.M)[0])
        print(f"  {name}: rate {b.rate[0]:.3f}, {in_2_norm:.3f}, {top * b.half_widths[0]:.3f}")


def factors():
    title("The factor q for a unit spread: exact for Gaussian gaps, and three bounds")
    eps = np.linspace(0.01, 0.99, 99)
    print("  n   delta   exact   ddma   2026 paper   2025 paper   Markov")
    for n in (1, 2, 10, 40):
        for d in (1e-1, 1e-3, 1e-6):
            liu = min(deviation_factor(n, d, rule="liu2026", eps=e) for e in eps)
            print(f"{n:3d} {d:7.0e} {chi2.isf(d, n) ** 0.5:7.2f} {deviation_factor(n, d):6.2f} "
                  f"{liu:10.2f} {deviation_factor(n, d, **PAPER):12.2f} "
                  f"{np.sqrt(n / d):10.1f}")  # fmt: skip


def whole_runs():
    title("One time or the whole run")
    bound = DeviationBound(np.eye(1), -1.0, np.sqrt(2))
    horizon, delta, h = 500.0, 0.1, 0.01
    r = bound.radius(horizon, delta, **PAPER)
    rng = np.random.default_rng(2)
    steps = round(horizon / h)
    a = np.exp(-h)  # exact samples of dX = -X dt + sqrt(2) dB
    top = np.array([
        np.max(np.abs(lfilter([np.sqrt(1 - a * a)], [1, -a], rng.standard_normal(steps))))
        for _ in range(1000)
    ])  # fmt: skip
    print(f"dX = -X dt + sqrt(2) dB, delta = {delta}, printed bound {r:.2f} for every single time")
    print(f"  true probability to be outside at a late single time: {chi2.sf(r * r, 1):.1e}")
    print(f"  random runs outside at some time up to {horizon:.0f}: {np.mean(top > r):.1%}, "
          "far more than delta")  # fmt: skip
    tube = bound.tube(horizon, delta)
    print(f"  ddma's bound for the whole run: {tube.largest:.2f}, {len(tube.times) - 1} pieces; "
          f"{np.mean(top > tube.largest):.1%} of the runs outside")  # fmt: skip

    print("\nThe same splitting in the 2026 paper (Thm. 3) and in ddma; rate -0.5, spread 0.1")
    c, s2, horizon = -0.5, 0.1, 5.0
    b = DeviationBound(np.eye(1), c, np.sqrt(s2))
    for step in (0.5, 0.05):
        N = round(horizon / step)
        size = np.sqrt(1 - np.exp(2 * c * horizon)) + np.sqrt(np.exp(-2 * c * step) - 1)
        q = deviation_factor(1, DELTA / (2 * N))
        print(f"  {N:3d} pieces: {np.sqrt(s2 / (-2 * c)) * size * q:.3f} (Thm. 3, ddma's factor), "
              f"{b.tube(horizon, DELTA, parts=N).largest:.3f} (ddma)")  # fmt: skip
    best = b.tube(horizon, DELTA)
    print(f"  best number of pieces, {len(best.times) - 1}: {best.largest:.3f}")


def unicycle():
    title("The tracking law of Fig. 6 near its reference")
    Kr, Ka = -0.8, -1.5

    def velocity(x):  # reference at the origin with heading 0
        rho, phi = np.hypot(x[0], x[1]), np.arctan2(x[1], x[0])
        a, b = x[2] - phi, phi
        v = Kr * rho * np.cos(a)
        w = Ka * a + Kr * np.sin(a) * np.cos(a) * (a + b) / a
        return np.array([v * np.cos(x[2]), v * np.sin(x[2]), w])

    print("largest eigenvalue of the symmetric part of the Jacobian (contraction rate, 2-norm)")
    for rho in (1.0, 0.1, 0.01, 0.001):
        x, h = np.array([rho * np.cos(0.5), rho * np.sin(0.5), 0.2]), 1e-5 * rho
        J = np.column_stack(
            [(velocity(x + h * e) - velocity(x - h * e)) / (2 * h) for e in np.eye(3)]
        )
        print(f"  distance {rho}: {np.linalg.eigvalsh((J + J.T) / 2)[-1]:.2f}")
    print("It grows like 1/distance, so no finite rate holds where the vehicle starts.")


def plans():
    title("Plans of Zamani et al. (2014): lower bounds on staying near the plan at all instants")
    motor = benchmarks.get("dc_motor_zamani")
    cert = moment_certificate(motor.system, M=motor.setup["M"])
    model = build_moment_model(
        motor.system, cert, motor.setup["inputs"][:, None], motor.setup["domain"],
        tau=0.01, spacing=0.05,
    )  # fmt: skip
    goal, limits = (model.cells_in(motor.spec.sets[k]) for k in ("goal", "limits"))
    plan = model.plan_visits([-5, 0], [], stay=goal, safe=limits, stay_steps=70)
    jobs = [("motor, about 1 s", plan, (0.5, 0.6, 0.8, 1.0, 1.5))]

    pend = benchmarks.get("pendulum_zamani")
    cert = moment_certificate(
        pend.system, jacobian=pendulum_jacobian(1.2),
        region=Box([-1.2, -np.inf], [1.2, np.inf]), share=0.95,
    )  # fmt: skip
    model = build_moment_model(
        pend.system, cert, pend.setup["inputs"][:, None], pend.setup["domain"],
        tau=pend.setup["tau"], spacing=0.006, substeps=60,
    )  # fmt: skip
    W1, W2 = (model.cells_in(pend.spec.sets[k]) for k in ("W1", "W2"))
    plan = model.plan_visits(np.zeros(2), [W1, W2], stay=W1, stay_steps=20)
    for secs in (15, 27):
        part = model.plan(plan.x0, plan.choices[: round(secs / model.tau)])
        jobs.append((f"pendulum, {secs} s", part, (0.25, 0.31, 0.4, 0.5, 0.6)))
    for name, p, levels in jobs:
        print(name)
        print("  within          " + "  ".join(f"{v:6.2f}" for v in levels))
        print("  average (2014)  " + "  ".join(f"{p.probability_all(v):6.1%}" for v in levels))
        print("  this method     " + "  ".join(f"{plan_probability(p, v):6.1%}" for v in levels))


def main():
    linear_part()
    pendulum_part()
    factors()
    whole_runs()
    unicycle()
    plans()


if __name__ == "__main__":
    main()
