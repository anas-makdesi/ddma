"""Banse, Romao, Abate and Jungers 2023 (L4DC): Markov models with memory, Figs. 4 to 7.

The source prints neither the horizon h, the number and length of the trajectories, nor the
initial distributions. Read from its figures (arXiv:2212.01926v1) and fixed here:

- Example 1 (rotation by theta on the circle): theta = (1 + sqrt 5) / 2 is written in Fig. 2.
  The initial state is uniform, so the outputs are stationary and every word probability is the
  length of an arc: Fig. 4 is computed exactly, without samples. h = 20 fits.
- Example 2 (two linear modes switched at random): the initial state is uniform on the circle of
  radius 2 (the three runs of Fig. 3 start there), the sectors have their borders at +-36 degrees
  (Fig. 7; Fig. 3 draws one of them at 54), h = 10, 100,000 trajectories of 100 outputs, drawn
  anew for every memory (Algorithm 1 of the preprint).

Run: python reproductions/l4dc2023_banse.py [--no-plot]
"""

import argparse

import numpy as np
from common import RESULTS

from ddma.core import Signal
from ddma.methods.memory_markov import (
    MemoryMarkovModel,
    behaviour_distance,
    choose_memory,
    memory_markov_model,
)

THETA = (1 + np.sqrt(5)) / 2
TURN = 2 * np.pi

# read off the preprint's figures to about 0.001 (Fig. 4) and 0.002 (Fig. 5)
FIG4_BLUE = [0.089, 0.089, 0.089, 0.065, 0.065, 0.065, 0.065, 0.035, 0.035, 0.035, 0.035,
             0.011, 0.011, 0.011, 0.011, 0.000, 0.000]  # memory 3 .. 19  # fmt: skip
FIG4_RED = {6: 0.0445, 10: 0.038, 14: 0.0275, 18: 0.011}  # 0 at the other memories
FIG5_BLUE = [0.302, 0.198, 0.133, 0.072, 0.040, 0.023, 0.014, 0.010]  # memory 3 .. 10
FIG5_RED = [0.097, 0.061, 0.050, 0.027, 0.017, 0.013, 0.013]  # drawn at 4 .. 10
FIG6 = [0.0, 0.20, 0.38, 1.62, 1.82, 2.00, 3.24, 3.44, 3.63, 4.86, 5.06]  # left ends of the cells


def rotation_words(n):
    """The words of ``n`` outputs of Example 1 and their probabilities (exact arcs)."""
    k = np.arange(n)
    cuts = np.unique(np.round(np.mod(np.concatenate([-k * THETA, THETA - k * THETA]), TURN), 12))
    ends = np.append(cuts, cuts[0] + TURN)
    middle = (ends[:-1] + ends[1:]) / 2
    words = (np.mod(middle[:, None] + k * THETA, TURN) >= THETA).astype(int)
    return words, np.diff(ends) / TURN


def rotation_model(length):
    """The memory-``length`` model of Example 1 with exact probabilities."""
    return MemoryMarkovModel.from_words(*rotation_words(length + 1), alphabet=[0.0, 1.0])


def simulate_rotation(rng, runs, n):
    """Signals of Example 1 from uniform initial states."""
    x = rng.uniform(0, TURN, runs)[:, None] + THETA * np.arange(n)
    return [Signal(y) for y in (np.mod(x, TURN) >= THETA).astype(float)]


# Fig. 3 turns counterclockwise, the printed A_1 clockwise. The picture is symmetric about the
# first axis, so the words only change their names and no distance changes.
C, S = np.cos(np.pi / 6), np.sin(np.pi / 6)
MODES = np.array([[[C, -S], [S, C]], [[1.02, 0], [0, 0.5]]])


def label(x):
    """The output of Example 2 (Fig. 3): sector, + 4 between the circles, 8 outside."""
    r = np.hypot(x[..., 0], x[..., 1])
    angle = np.mod(np.degrees(np.arctan2(x[..., 1], x[..., 0])), 360)
    sector = np.array([0, 3, 2, 1, 0])[np.searchsorted([36, 144, 216, 324], angle, side="right")]
    # points on the circle of radius 2 belong to the ring, whatever rounding does
    return np.where(r <= 1 + 1e-9, sector, np.where(r <= 2 + 1e-9, sector + 4, 8))


def step_switched(rng, x):
    """One step of Example 2: each row takes one of the two modes with probability 1/2."""
    mode = rng.integers(0, 2, len(x))
    return np.einsum("kij,kj->ki", MODES[mode], x)


def simulate_switched(rng, runs, n):
    """Signals of Example 2 from the circle of radius 2."""
    a = rng.uniform(0, TURN, runs)
    x = 2 * np.stack([np.cos(a), np.sin(a)], axis=1)
    y = np.empty((runs, n))
    for k in range(n):
        y[:, k] = label(x)
        x = step_switched(rng, x)
    return [Signal(row) for row in y]


def line(name, values, digits=3):
    print(f"  {name:<28}" + " ".join(f"{v:.{digits}f}" for v in values))


def example_1():
    h = 20
    models = {n: rotation_model(n) for n in range(1, h + 1)}
    blue = {n: behaviour_distance(models[n], models[h], h).value for n in range(1, h + 1)}
    red = {n + 1: behaviour_distance(models[n], models[n + 1], h).value for n in range(1, h)}
    print("Example 1 (rotation), Fig. 4: exact word probabilities, words of 20 outputs")
    line("to memory 20, memory 3..19", [blue[n] for n in range(3, 20)])
    line("  read off Fig. 4", FIG4_BLUE)
    line("step at 6, 10, 14, 18", [red[n] for n in FIG4_RED], 4)
    line("  read off Fig. 4", FIG4_RED.values(), 4)
    others = max(red[n] for n in range(4, h + 1) if n not in FIG4_RED)
    print(f"  largest other step from memory 4 on: {others:.4f} (Fig. 4: 0)")
    print(f"  so the preprint's rule stops at memory 4, {blue[4]:.3f} away from memory 20")

    signals = simulate_rotation(np.random.default_rng(0), 2000, 200)
    found = choose_memory(signals, h, 0.02)
    print(f"  published rule, threshold 0.02, 2000 runs of 200: memory {found.model.length}")
    cells = np.sort(np.mod(np.arange(11) * THETA, TURN))
    print(f"Fig. 6: {models[10].n_states} cells for memory 10")
    line("left ends", cells, 2)
    line("  read off Fig. 6", FIG6, 2)
    return blue, red, cells


def example_2():
    h, runs, n = 10, 100_000, 100
    rng = np.random.default_rng(1)
    models = {m: memory_markov_model(simulate_switched(rng, runs, n), m) for m in range(3, h + 1)}
    again = memory_markov_model(simulate_switched(rng, runs, n), h)
    blue = {m: behaviour_distance(models[m], again, h).value for m in models}
    red = {m + 1: behaviour_distance(models[m], models[m + 1], h).value for m in range(3, h)}
    print("Example 2 (random switching), Fig. 5: 100,000 runs of 100, new runs for each memory")
    line("to memory 10, memory 3..10", blue.values())
    line("  read off Fig. 5", FIG5_BLUE)
    line("step at memory 4..10", red.values())
    line("  read off Fig. 5", FIG5_RED)
    print(f"  two samples of the same model, memory 10: {blue[h]:.3f} apart")
    return blue, red


def two_counterexamples():
    print("Statements of the source that fail (theory page R-0106)")
    # item 4: outputs a b a a a ..., one signal; memory 1 can start with a a
    signal = Signal([0.0, 1.0] + [0.0] * 98)
    model = memory_markov_model(signal, 1)
    truth = MemoryMarkovModel.from_words([[0, 1]], [1.0], [0.0, 1.0])
    d = behaviour_distance(model, truth, 2)
    print(f"  Prop. 6 with horizon 1, outputs a b a a a ...: d = {d.value:.3f}, claimed 0")
    # item 8: F(x) = x^2 on [0, 1], b on [1/2, 1]: the cell of b ... b keeps its width
    for memory in (2, 10, 40):
        x0 = 0.5 ** (0.5 ** (memory - 1))  # the smallest start whose first outputs are all b
        x = x0
        for _ in range(memory - 1):
            x = x * x
        print(f"  F(x) = x^2, cell of {memory:2d} outputs b: [{x:.3f}, 1.000]")


def plot(one, two):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(10, 7.5))
    panels = (
        (ax[0, 0], one, FIG4_BLUE, FIG4_RED, "Fig. 4: rotation, exact"),
        (
            ax[0, 1],
            two,
            FIG5_BLUE,
            dict(enumerate(FIG5_RED, 4)),
            "Fig. 5: random switching, sampled",
        ),
    )
    for a, (blue, red, *_), printed, steps, title in panels:
        x = [m for m in blue if m >= 3]
        a.plot(x, [blue[m] for m in x], "-o", ms=4, color="tab:blue", label="to the memory h")
        x = [m for m in red if m >= 4]
        a.plot(x, [red[m] for m in x], "-s", ms=4, color="tab:red", label="from one memory less")
        a.plot(range(3, 3 + len(printed)), printed, "kx", ms=7, label="read off the source")
        a.plot(list(steps), list(steps.values()), "kx", ms=7)
        a.set(title=title, xlabel="memory (outputs)", ylabel="distance of behaviours")
        a.legend()
    ends = np.append(one[2], TURN)
    colors = plt.get_cmap("tab20").colors
    for k in range(11):
        ax[1, 0].axvspan(ends[k], ends[k + 1], color=colors[k])
    ax[1, 0].set(title="Fig. 6: cells of the rotation, memory 10", xlabel="x", yticks=[])
    ax[1, 0].set_xlim(0, TURN)
    rng = np.random.default_rng(2)
    r, t = 2 * np.sqrt(rng.random(60_000)), rng.uniform(0, TURN, 60_000)
    before = np.stack([r * np.cos(t), r * np.sin(t)], axis=1)
    after = step_switched(rng, before)
    _, word = np.unique(9 * label(before) + label(after), return_inverse=True)
    shade = (word.reshape(-1) * 7) % 20
    ax[1, 1].scatter(*after.T, c=shade, cmap="tab20", s=1, rasterized=True)
    ax[1, 1].set(title="Fig. 7: states by their last two outputs", xlabel="x1", ylabel="x2")
    ax[1, 1].set_aspect("equal")
    fig.tight_layout()
    fig.savefig(RESULTS / "l4dc2023_banse.png", dpi=120)
    print("figure: results/l4dc2023_banse.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    first = example_1()
    second = example_2()
    two_counterexamples()
    if not args.no_plot:
        plot(first, second)
