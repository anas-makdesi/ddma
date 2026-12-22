"""Julius and Pappas 2009 (TAC): simpler random systems with a bound for the whole run, Sec. V.

- Sec. V-A, six states, Brownian noise and jumps. The three printed 75 % lines (Figs. 2 to 4) do not
  come out with the printed data and starts: they lie below the smallest value any quadratic
  function can give there. The printed matrix M is right after one sign is corrected.
- Sec. V-B, an oscillator that switches at random between 21 frequencies, replaced by one
  oscillator: the 90 % bands of Fig. 7 come out.

The simulations count how often the gap really crosses the line.

Run: python reproductions/tac2009_julius.py [--no-plot]
"""

import argparse

import numpy as np
from common import RESULTS

from ddma import benchmarks
from ddma.benchmarks.jump_linear import ALPHAS, chain_automaton
from ddma.core import joint_system
from ddma.methods.stochastic_bisimulation import (
    LinearHybridAutomaton,
    keep_states,
    stochastic_bisimulation,
    without_jumps,
    without_noise,
)


def gaps_jump_linear(a, b, x_a, x_b, rng, horizon=5.0, steps=5000, runs=400):
    """Output gaps of runs on the same noise, shape (steps + 1, runs)."""
    both = joint_system(a, b)
    t, X = both.simulate(rng, np.concatenate([x_a, x_b]), horizon, steps, runs=runs)
    return t, np.linalg.norm(X @ both.C.T, axis=2)


def gaps_chain(automaton, rng, horizon=1000.0, h=0.1, runs=2000, start=10):
    """Output gaps between the chain and its middle oscillator on the same noise. Inside a
    location the solution is known: a rotation times exp(-0.015 t + 0.1 B(t)). Switches happen
    at the end of a step."""
    speed = np.array([loc.A[1, 0] for loc in automaton.locations])
    out = np.zeros((automaton.n_x, automaton.n_x))
    for t in automaton.transitions:
        out[t.source, t.target] += t.rate
    up = 1 - np.exp(-h * np.array([out[i, i + 1] for i in range(len(speed))]))
    down = 1 - np.exp(-h * np.array([out[i, i - 1] if i else 0.0 for i in range(len(speed))]))
    where = np.full(runs, start)
    angle, angle_1, size = np.full(runs, np.pi / 4), np.pi / 4, np.full(runs, np.sqrt(2.0))
    gaps = [np.zeros(runs)]
    for _ in range(int(round(horizon / h))):
        angle = angle + speed[where] * h
        angle_1 += speed[start] * h
        size = size * np.exp(-0.015 * h + 0.1 * np.sqrt(h) * rng.standard_normal(runs))
        r = rng.random(runs)
        where = where + (r < up[where]) - (r > 1 - down[where])
        gaps.append(size * (np.sin(angle) - np.sin(angle_1)))
    return np.arange(len(gaps)) * h, np.array(gaps)


def example_a():
    """Sec. V-A."""
    b = benchmarks.get("jump_linear_julius")
    S, one, kept = b.system, np.ones(6), list(b.setup["kept_states"])
    cases = {
        "4 of 6 states": (keep_states(S, kept), one[:4], b.reported["level_reduced"]),
        "no Brownian noise": (without_noise(S), one, b.reported["level_no_noise"]),
        "no jumps": (without_jumps(S), one, b.reported["level_no_jumps"]),
    }
    print("Sec. V-A: the gap stays below the level with probability 75 %")
    print(f"  {'simpler system':18s} {'paper':>6s} {'ddma':>6s} {'start (1,1,1,1,0,0)':>20s} "
          f"{'simulated above: ddma':>22s} {'paper':>6s}")  # fmt: skip
    short = np.array([1.0, 1, 1, 1, 0, 0])
    found = {}
    for i, (name, (simple, x, paper)) in enumerate(cases.items()):
        f = stochastic_bisimulation(S, simple, (one, x))
        g = stochastic_bisimulation(S, simple, (short, short[: len(x)]))
        t, gap = gaps_jump_linear(S, simple, one, x, np.random.default_rng(i))
        above, above_paper = (np.mean(gap.max(axis=0) >= v) for v in (f.level(0.25), paper))
        print(f"  {name:18s} {paper:6.2f} {f.level(0.25):6.2f} {g.level(0.25):20.2f} {above:22.1%} "
              f"{above_paper:6.1%}")  # fmt: skip
        found[name] = (t, gap, f.level(0.25), paper)

    print("  printed matrix M (first case):")
    joint = joint_system(S, cases["4 of 6 states"][0])
    for name in ("M_printed", "M_corrected"):
        M = np.array(b.setup[name])
        drift = joint.A + sum(j.rate * j.R for j in joint.jumps)
        Q = M @ drift + drift.T @ M + sum(F.T @ M @ F for F in joint.F)
        Q = Q + sum(j.rate * j.R.T @ M @ j.R for j in joint.jumps)
        low = np.linalg.eigvalsh(M - joint.C.T @ joint.C)[0]
        x = np.ones(10)
        print(f"    {name:12s} smallest eigenvalue of M - C'C {low:8.4f}, largest of Q "
              f"{np.linalg.eigvalsh(Q)[-1]:7.3f}, level {2 * np.sqrt(x @ M @ x):.2f}")  # fmt: skip
    return found


def example_b():
    """Sec. V-B."""
    print("Sec. V-B: 21 frequencies replaced by one, gap below the level with probability 90 %")
    print(f"  {'alpha':>6s} {'Fig. 7':>7s} {'ddma':>6s} {'simulated: above':>17s}")
    found = {}
    for i, (alpha, paper) in enumerate(ALPHAS.items()):
        chain = chain_automaton(alpha)
        middle = LinearHybridAutomaton((chain.locations[10],))
        f = stochastic_bisimulation(chain, middle, (chain.state(10, [1, 1]), [1, 1]))
        t, gap = gaps_chain(chain, np.random.default_rng(i))
        above = np.mean(np.abs(gap).max(axis=0) >= f.level(0.1))
        print(f"  {alpha:6.3f} {paper:7.2f} {f.level(0.1):6.2f} {above:17.1%}")
        found[alpha] = (t, gap, f.level(0.1), paper)
    return found


def plot(a, b):
    """Figs. 2 to 4 (bottom) and Fig. 7."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    for ax, (name, (t, gap, level, paper)) in zip(axes[0], a.items()):
        ax.plot(t, gap[:, :10], lw=0.7, color="0.55")
        ax.axhline(level, color="C0", label=f"ddma, 75 %: {level:.2f}")
        ax.axhline(paper, color="C1", ls="--", label=f"line in the paper: {paper:.2f}")
        ax.set(title=name, xlabel="time", ylabel="output gap", xlim=(0, 3), ylim=(0, None))
        ax.legend(fontsize=8)
    for ax, (alpha, (t, gap, level, paper)) in zip(axes[1], b.items()):
        ax.plot(t[::5], gap[::5, :10], lw=0.7, color="0.55")
        for s in (-1, 1):
            ax.axhline(s * level, color="C0", label=f"ddma, 90 %: {level:.2f}" if s > 0 else None)
            ax.axhline(s * paper, color="C1", ls="--",
                       label=f"line in the paper: {paper:.2f}" if s > 0 else None)  # fmt: skip
        ax.set(title=rf"21 frequencies, $\alpha$ = {alpha}", xlabel="time", ylabel="output gap")
        ax.legend(fontsize=8)
    fig.savefig(RESULTS / "tac2009_julius.png", dpi=150)
    print("figure: tac2009_julius.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    results = example_a(), example_b()
    if not args.no_plot:
        plot(*results)
