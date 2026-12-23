"""Nadali, Trivedi, Zamani, NeuS 2025 (PMLR 288): learned simulation functions between random
systems (wave 8).

Source: `nadali2025stochastic`, read in the version on the conference's site. The paper prints
the parameters of three cases with a guarantee (App. B), but not the laws of the noise, the
networks or code. What runs here:

1. The printed parameters against the paper's own conditions, the formula behind the printed
   probabilities, and the most its Thm. 10 can give (R-0115, items 1 and 4).
2. Two runs without noise that leave the printed band, whatever the target does.
3. The corrected guarantee for a set number of steps, for the 1D-2D vehicle and the pendulum, with
   networks trained here and noise sizes of our own: 0.005 per state for the vehicle, with which a
   plain linear feedback leaves the printed band about as rarely as the paper's runs (part 4), and
   0.0005 for the pendulum, read off Fig. 5 (the gap wanders by 0.03 in 2000 steps).
4. Runs of these networks under a proportional controller with changing setpoints, as in the
   paper, counted against the printed level 0.1.
5. What the best interface could reach for the vehicle: dynamic programming on a grid, an
   estimate without a proof. It says how narrow a band can be.

Not run: the 3D-5D vehicle beyond part 2, and the marine vessel, for which the paper claims no
guarantee and does not print the sampling time.

Run:  python reproductions/neus2025_nadali.py          (about 1 min)
      python reproductions/neus2025_nadali.py --train  (trains the networks again, 2 to 3 min more)
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

from ddma.methods.neural_network import NeuralNetwork
from ddma.methods.neural_simulation import InterfaceNetwork
from ddma.methods.stochastic_neural_simulation import (
    ExponentialSum,
    GapModel,
    PrintedConditions,
    certify_transfer,
    fit_transfer,
)

DATA = Path(__file__).parent / "data" / "neus2025_nadali.npz"
# eta, delta, e, e_input, L_V, L_K, (L_x, L_u, L_h) of target and source, (N, N_hat), M, beta
PRINTED = {
    "1D-2D": (PrintedConditions(0.001, 0.048, 0.01, 0.01, 0.5, 6.75e-5, (1.1, 0.1, 1),
                                (1, 0.1, 1), (100, 100), 0.01, 0.01), 0.01, 0.1, 0.9467),
    "3D-5D": (PrintedConditions(0.03, 0.02, 0.002, 0.0, 4, 4.1, (1.1, 0.1, 1),
                                (1.1, 0.1, 1), (200, 200), 0.1, 0.01), 0.1, 1.0, 0.9287),
    "pendulum": (PrintedConditions(0.01, 0.01, 0.001, 0.1, 1.2, 5.9, (1.098, 0.39, 1),
                                   (1.098, 0.091, 1), (100, 100), 0.005, 0.01), 0.01, 0.1, 0.8567),
}  # fmt: skip


def vehicle(std: float = 0.005) -> GapModel:
    """1D-2D (App. B.1) in (position gap, target speed), tau = 0.1."""
    S = np.diag([2 * std**2, std**2])
    return GapModel([[1, 0.1], [0, 1]], [[0.005], [0.1]], [[-0.1], [0]], S, [0.5], [0.2], [0.3])


def pendulum(epsilon: float, std: float = 0.0005) -> GapModel:
    """Single to double pendulum (App. B.2) in the gaps of angle and speed of the first joint.

    On the printed box, all states in [-0.5, 0.5], g (sin a - sin b) = g s (a - b) with s between
    cos 0.5 and 1, and |sin(a - b) w^2| <= sin(1) / 4. The middle of the first is the linear
    part, the rest goes into R. The second joint is not an output; its input is free."""
    tau, g, low = 0.01, 9.8, np.cos(0.5)
    R = [0, tau * (g * (1 - low) / 2 * epsilon + np.sin(1.0) / 4)]
    F = [[1, tau], [tau * g * (1 + low) / 2, 1]]
    return GapModel(F, [[0], [tau * 30]], [[0], [-tau * 9.1]], 2 * std**2 * np.eye(2),
                    [1.0], [1.0], [], n_out=2, R=R)  # fmt: skip


TRAINING = dict(drift=1e-6, steepness=16.0, rounds=25000, polish=4000)
CASES = {
    # name: model, epsilon, start gap, step numbers (the last is the paper's run), training.
    # The seeds and settings are the best of a few tried; the proof does not depend on them.
    "vehicle": (vehicle(), 0.3, 0.01, (50, 200, 2500), dict(seed=1, start=0.002) | TRAINING),
    "pendulum": (pendulum(0.1), 0.1, 0.01, (50, 200, 2000), dict(seed=0, start=0.005) | TRAINING),
}


def train() -> None:
    """Train and store the networks of part 3."""
    out = {}
    for name, (model, eps, _, _, kw) in CASES.items():
        kw = dict(kw)
        V, K = fit_transfer(model, eps, rng=np.random.default_rng(kw.pop("seed")), **kw)
        out |= {f"{name}_a": V.a, f"{name}_b": V.b}
        for k, (W, b) in enumerate(zip(K.network.weights, K.network.biases)):
            out |= {f"{name}_W{k}": W, f"{name}_c{k}": b}
    np.savez_compressed(DATA, **out)


def load(name) -> tuple:
    """The stored V and interface of a case."""
    with np.load(DATA) as f:
        V = ExponentialSum(f[f"{name}_a"], f[f"{name}_b"])
        net = NeuralNetwork([f[f"{name}_W{k}"] for k in range(3)],
                            [f[f"{name}_c{k}"] for k in range(3)])  # fmt: skip
    u = CASES[name][0].u_max
    return V, InterfaceNetwork(net, -u, u)


def printed() -> None:
    """Part 1."""
    print("1. Printed parameters: slack of each condition (it holds where the slack is >= 0)")
    for name, (p, gap, level, claimed) in PRINTED.items():
        s = p.slacks()
        print(f"  {name:9s}" + "  ".join(f"({k}) {v:9.4g}" for k, v in s.items()))
        best = p.best_probability(level)
        verdict = "impossible" if claimed > best else "possible"
        print(f"            printed {claimed:.4f}; from (6), starts {gap:g} apart: "
              f"{p.printed_formula(gap, level):.4f}; with (7) at most {best:.3f}: "
              f"{verdict}")  # fmt: skip


def without_noise() -> None:
    """Part 2."""
    print("2. Runs without noise from printed starts, outputs equal at the start")
    s, v, source, worst = 2.0, 0.3, 2.0, 0.0
    for _ in range(12):
        u = max(-0.5, (-0.2 - v) / 0.1)
        s, v, source = s + 0.1 * v + 0.005 * u, v + 0.1 * u, source - 0.02
        worst = max(worst, s - source)
    print(f"  1D-2D: target speed 0.3, source input -0.2, full braking: gap {worst:.3f}, band 0.1")
    # 3D-5D: x = (x1, x2, delta, v, psi); five values per input, every sequence of three steps.
    # The last two inputs do not reach the output in time.
    tau, turn, state = 0.25, 0.2, np.array([[1.0, 1.0, 0.0, -1.0, 1.0]])
    worst, U = np.zeros(1), list(itertools.product(np.linspace(-1, 1, 5), repeat=2))
    for k in range(1, 4):
        source = 1 + tau * 0.9 * k * np.array([np.cos(turn), np.sin(turn)])
        x1, x2, d, v, psi = state.T
        nxt = [np.stack([x1 + tau * v * np.sin(psi), x2 + tau * v * np.cos(psi), d + tau * a,
                         np.clip(v + tau * b, -1, 1), psi + tau * v * np.tan(d)], axis=1)
               for a, b in U]  # fmt: skip
        worst = np.concatenate([np.maximum(worst, np.abs(n[:, :2] - source).max(1)) for n in nxt])
        state = np.concatenate(nxt)
    print(f"  3D-5D: target speed -1, source driving at 0.9: gap {worst.min():.3f} after 3 steps "
          f"for the best of the inputs tried, band 1")  # fmt: skip


def guarantees() -> None:
    """Part 3."""
    print("3. Corrected guarantee, networks and noise sizes of our own")
    for name, (model, eps, gap, steps, _) in CASES.items():
        V, K = load(name)
        c = certify_transfer(V, K, model, eps, tolerance=1e-5)
        signs = np.array(list(itertools.product((-1, 1), repeat=model.n_out)))
        q0 = np.zeros((1 + len(signs), model.F.shape[0]))
        q0[1:, : model.n_out] = gap * signs  # V is convex: the corners are the worst starts
        print(f"  {name}: gap below {eps:g}, proved for every state and source input until a "
              f"system leaves its set, c = {c.rates[0][1]:.2e} per step")  # fmt: skip
        for T in steps:
            f = c.failure(q0, T)
            print(f"    {T:4d} steps: probability at least {1 - f[0]:.3f} from q = 0, "
                  f"{1 - f.max():.3f} from {gap:g} apart")  # fmt: skip


def runs(n: int = 10000) -> None:
    """Part 4."""
    print(f"4. {n} runs with a proportional source controller")
    rng = np.random.default_rng(0)
    model, K = CASES["vehicle"][0], load("vehicle")[1]
    noise = np.sqrt(0.5 * model.S[0, 0])

    def linear(z):  # towards gap 0 and the speed the source has
        return np.clip(-7.0 * z[:, :1] - 3.8 * (z[:, 1:2] - z[:, 2:]), -0.5, 0.5)

    print("  vehicle, 2500 steps (paper: gap above 0.1 in 3 of 10000 runs)")
    for name, control in (("trained interface", K), ("linear feedback", linear)):
        q, xh, top = np.zeros((n, 2)), np.full((n, 1), 2.0), np.zeros(n)
        for t in range(2500):
            uh = np.clip(1.0 * (1.5 + 0.5 * (t // 1000) - xh), -0.2, 0.2)
            w = rng.normal(size=(n, 3)) * noise
            q = model.mean(q, control(np.c_[q, uh]), uh) + np.c_[w[:, 0] - w[:, 2], w[:, 1]]
            xh = xh + 0.1 * uh + w[:, 2:]
            top = np.maximum(top, np.abs(q[:, 0]))
        print(f"    {name}: largest gap {top.mean():.2f} on average, above 0.1 in "
              f"{np.mean(top > 0.1):.2%}, above 0.3 in {np.mean(top > 0.3):.2%}")  # fmt: skip
    K, tau, g, std = load("pendulum")[1], 0.01, 9.8, 0.0005
    x, xh = np.zeros((n, 4)), np.zeros((n, 2))
    x[:, 0] = xh[:, 0] = -0.2
    top = np.zeros(n)
    for t in range(2000):
        goal = 0.0 if t < 1000 else 0.1
        uh = np.clip(-4 * (xh[:, :1] - goal) - 2 * xh[:, 1:] - 9.8 / 9.1 * np.sin(goal), -1, 1)
        u1 = K(np.c_[x[:, :2] - xh, uh])[:, 0]
        a, w, b, v = x.T
        bend = np.sin(a - b)
        u2 = np.clip(-(g * np.sin(b) + bend * v**2 + 4 * b + 4 * v) / 39, -1, 1)
        x = np.stack(
            [
                a + tau * w,
                w + tau * (g * np.sin(a) - bend * w**2 + 30 * u1),
                b + tau * v,
                v + tau * (g * np.sin(b) + bend * v**2 + 39 * u2),
            ],
            axis=1,
        )
        xh = np.stack(
            [xh[:, 0] + tau * xh[:, 1], xh[:, 1] + tau * (g * np.sin(xh[:, 0]) + 9.1 * uh[:, 0])],
            axis=1,
        )
        x, xh = x + std * rng.normal(size=x.shape), xh + std * rng.normal(size=xh.shape)
        top = np.maximum(top, np.abs(x[:, :2] - xh).max(1))
    print(f"  pendulum, 2000 steps: gap above 0.1 in {np.mean(top > 0.1):.2%} of the runs "
          f"(paper 867 of 10000)")  # fmt: skip


def best_possible(ng: int = 61, nv: int = 41) -> None:
    """Part 5: worst source input (its two limits), best of nine target inputs, speed kept inside
    its limits, 5 x 5 Gauss-Hermite points for the noise, bilinear interpolation."""
    print("5. Vehicle, best interface against the worst source inputs (estimate on a grid)")
    t, w = np.polynomial.hermite.hermgauss(5)
    t, w = t * np.sqrt(2), w / np.sqrt(np.pi)
    model = CASES["vehicle"][0]
    s = np.sqrt(np.diag(model.S))
    for eps in (0.1, 0.15, 0.2):
        top = np.array([eps, 0.3])
        grid = np.stack(np.meshgrid(np.linspace(-eps, eps, ng), np.linspace(-0.3, 0.3, nv),
                                    indexing="ij"), axis=-1).reshape(-1, 2)  # fmt: skip
        moves = {}
        for uh, u in itertools.product((-0.2, 0.2), np.linspace(-0.5, 0.5, 9)):
            row = []
            for (a, wa), (b, wb) in itertools.product(zip(t, w), repeat=2):
                q = model.mean(grid, np.full((len(grid), 1), u), np.full((len(grid), 1), uh))
                q = q + s * [a, b]
                pos = (np.clip(q, -top, top) + top) / (2 * top) * [ng - 1, nv - 1]
                i = np.minimum(pos.astype(int), [ng - 2, nv - 2])
                row.append((wa * wb, np.abs(q[:, 0]) >= eps, i[:, 0], i[:, 1], *(pos - i).T))
            moves[uh, u] = row
        P, line = np.zeros((ng, nv)), []
        P[[0, -1]] = 1.0
        for step in range(1, 201):
            value = {uh: np.inf for uh in (-0.2, 0.2)}
            for (uh, _), row in moves.items():
                mean = 0.0
                for weight, out, i, j, a, b in row:
                    inside = (1 - a) * ((1 - b) * P[i, j] + b * P[i, j + 1])
                    inside += a * ((1 - b) * P[i + 1, j] + b * P[i + 1, j + 1])
                    mean = mean + weight * np.where(out, 1.0, inside)
                value[uh] = np.minimum(value[uh], mean)
            P = np.clip(np.maximum(*value.values()), 0, 1).reshape(ng, nv)
            P[[0, -1]] = 1.0
            if step in (10, 50, 200):
                line.append(f"{step} steps {1 - P[ng // 2, nv // 2]:.2f}")
        print(f"  gap below {eps:g} from equal outputs: " + ", ".join(line))


if __name__ == "__main__":
    if "--train" in sys.argv:
        train()
    printed()
    without_noise()
    guarantees()
    runs()
    best_possible()
