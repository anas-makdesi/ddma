"""Dubljevic, El-Farra, Mhaskar and Christofides, "Predictive control of parabolic PDEs with state
and control constraints", ACC 2004, 254-260: the example of Sec. V, and a controller with a proof.

Source: `dubljevic2004predictive`, Eqs. 34-45 and Figs. 1-5. A rod with a reaction that makes it
unstable, two actuators, and the limit -0.035 <= y <= 2 at z = 1.156.

1. The numbers of the example, and what ignoring the fast patterns can cost at most.
2. The three controllers of the source. It gives no holding time (here 0.001, so 7 steps for its
   horizon 0.007). Its actuator profile 1/mu on [z - mu, z + mu] has the integral 2; the runs are
   repeated with the integral 1.
3. A controller with a proof for ever at the sampling instants, and bounds of the run at all times.

Run: python reproductions/acc2004_dubljevic.py [--plot]
"""

from __future__ import annotations

import sys

import numpy as np

from ddma.core import Box, PlanningController, small_system
from ddma.methods.slow_fast_planning import (
    LimitPlanner,
    ReactionRod,
    ReactionState,
    narrowed_limits,
    propose_inputs,
    settling_end,
)

LOWEST, HIGHEST, HOLD, STEPS = -0.035, 2.0, 0.001, 7
#: 0.08 sin(z) + 0.001 sin(2 z), in the patterns sqrt(2/pi) sin(k z)
START = ReactionState(np.array([0.08, 0.001]) * np.sqrt(np.pi / 2))


def example(integral=2.0):
    """The rod of Eqs. 34-37; beta_U = 2 multiplies the actuators."""
    return ReactionRod(
        diffusivity=1.0, reaction=1.66, length=np.pi, period=HOLD,
        actuators=(np.pi / 3, 2 * np.pi / 3), strengths=(2 * integral,) * 2, points=(1.156,),
        input_space=Box([-10, -10], [10, 10]),
    )  # fmt: skip


def paper_run(rod, limits, end, steps=60):
    """One controller of the source, planning at every step with 50 patterns, on the equation
    itself. Returns the run, the outputs of the 50 patterns, and how often no plan was found."""
    small = small_system(rod, patterns=50, memory=0)
    x, u, failed, seen = START, None, 0, []
    for _ in range(steps):
        z = small.state(x)
        plan = propose_inputs(small, z, STEPS, LOWEST, HIGHEST, limits=limits, end=end)
        if plan is None:  # keep to the rest of the last plan, then switch off
            failed += 1
            plan = np.vstack([u[1:], np.zeros((1, 2))]) if u is not None else np.zeros((STEPS, 2))
        u = plan
        x = rod.step(x, u[0])
        seen.append(float((small.system.C @ small.state(x))[0]))
    return x, np.array(seen), failed


def numbers(rod):
    a = 50 * 4 * np.exp(-4) - 2
    print(f"1. reaction 50 * 4 * exp(-4) - 2 = {a:.4f} (printed 1.66)")
    print(f"   rates of the first patterns: {np.round(rod.rates(4), 2)}; {rod.growing} grows")
    print("   largest error at z = 1.156 of a model with n patterns and N last inputs:")
    for n, N in ((2, 0), (50, 0), (50, 1), (40, 2)):
        print(f"   n = {n:2d}, N = {N}: {small_system(rod, patterns=n, memory=N).error:.4f}")


def controllers():
    print("2. lowest value at z = 1.156 (the limit is -0.035)")
    print("   integral  limits read from             end    50 patterns  equation  no plan")
    names = {
        "slow": "slow patterns",
        "all": "slow and fast patterns",
        "start": "fast, no new inputs",
    }
    runs = {}
    cases = [(limits, end) for limits in names for end in ("zero", None)]
    for integral, chosen in ((2.0, cases), (1.0, cases[::2])):
        rod = example(integral)
        for limits, end in chosen:
            x, seen, failed = paper_run(rod, limits, end)
            low = rod.between(x)[0].min()
            runs[integral, limits, end] = x
            print(f"   {integral:<8g}  {names[limits]:<27s}  {end or '-':<5s}  {seen.min():11.4f}"
                  f"  {low:8.4f}  {failed:7d}")  # fmt: skip
    return runs


def proven(rod, steps=100, again=10):
    small = small_system(rod, patterns=40, memory=2)
    end = settling_end(small, LOWEST, HIGHEST)
    planner = LimitPlanner(small, LOWEST, HIGHEST, 60, end, room=2e-4)
    count = iter(range(steps))

    def now_and_then(z):  # a new plan every 10 steps; between them the old one is used
        return planner(z) if next(count) % again == 0 else None

    control = PlanningController(
        small.system, now_and_then, end, narrowed_limits(small, LOWEST, HIGHEST), rule="boxes"
    )
    x, sources = START, []
    for _ in range(steps):
        step = control.step(small.state(x))
        sources.append(step.source)
        x = rod.step(x, step.input)
        if len(sources) == 1:
            first = step.plan.guarantee
    low, high = rod.between(x)
    print(f"3. proven controller: 40 patterns, 2 last inputs, error {small.error:.4f}")
    print(
        f"   claim from the first plan on: {first.claim.specification}, for ever, "
        f"at the sampling instants; needs an allowance for rounding: {first.conditional()}"
    )
    print(f"   steps from a new plan {sources.count('new')}, from the last one "
          f"{sources.count('old')}, from the safe end {sources.count('end')}")  # fmt: skip
    print(f"   the run at all times: between {low.min():.4f} and {high.max():.4f}")
    print(f"   after {steps} steps: {rod.output_map(x)[0]:.4f}")
    return x


def plot(rod, runs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for label, x in runs.items():
        t = (np.arange(1, x.steps + 1)) * HOLD
        ax.plot(
            np.r_[0, t], np.r_[rod.output_map(START), rod.outputs(x, [1.0])[:, 0, 0]], label=label
        )
    ax.axhline(LOWEST, color="k", lw=0.8, ls=":")
    ax.set(xlabel="time", ylabel="y at z = 1.156", xlim=(0, 0.06))
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("reproductions/results/acc2004_dubljevic.png", dpi=130)


def main():
    rod = example()
    numbers(rod)
    runs = controllers()
    x = proven(rod)
    if "--plot" in sys.argv:
        plot(rod, {
            "limit on slow patterns (Eqs. 40-41)": runs[2.0, "slow", "zero"],
            "slow and fast patterns (Eqs. 42-43)": runs[2.0, "all", None],
            "fast patterns without new inputs (Eqs. 44-45)": runs[2.0, "start", None],
            "proven controller": x,
        })  # fmt: skip


if __name__ == "__main__":
    main()
