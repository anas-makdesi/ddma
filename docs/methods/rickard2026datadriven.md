# Certificates from whole recorded runs (Rickard, Abate and Margellos 2026)

**Source:** `rickard2026datadriven` (Automatica 185, 2026, 112798; arXiv:2502.05510v3), Propositions 1 to 6, Theorem 1, Algorithms 1 and 2, Section 6; `paccagnan2025pick` (arXiv:2512.04781v1), Theorems 1 and 2; `campi2023compression`, Theorems 4 and 17.
Theory register [R-0322](../theory/R-0322.md).
**Code:** {mod}`ddma.methods.run_certificates`, {func}`ddma.core.count_runs`; reproduction `reproductions/automatica2026_rickard.py`; tests `tests/test_run_certificates.py`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the harness scores sets of first states from which *every* run is safe. This method speaks about one new run with a random first state, so its number can't be put beside them.

## Problem

Nobody knows the equations of a system, and no limits of its slopes either. What you have are $N$ complete recordings: each begins at a random first state and lasts $T$ steps. What can be said about the next one?

## Idea

1. **Count.** If none of 1000 recorded runs was bad, a new one is bad with probability at most $1.15\,\%$, with confidence $99.999\,\%$.
2. **Explain.** Look for a function $V$ that is low where runs begin, high on the forbidden set, and climbs so slowly along the recorded runs that no run can get from low to high within $T$ steps. For a target: $V$ falls fast enough to be below a level that is only taken in the target.
3. $V$ was chosen by looking at the runs. So the bound must be paid for: it grows with the number of runs that shaped $V$.

**The plain count never gives a worse number, and with more than a few runs always a better one**, since a run that is explained is good. A function is worth its price when you want to see *why* runs are good: its level sets show which way they can't go. So every result of ddma carries the count beside its own number.

## Guarantee

"With confidence $1 - \beta$ over the recorded runs, **one** new run, drawn in the same way, meets the goal within $T$ steps with probability at least $1 - \varepsilon$" ({class}`~ddma.core.SatisfiedOnNewRun`). It says nothing about a chosen first state, another law of first states, or steps after $T$. For "every state, for ever" see {doc}`bobiti2016sampling` (needs slope limits) and {doc}`samari2024trajectory` (needs polynomials).

## Use

```python
import numpy as np
from ddma.core import Box, RunGoal, count_runs
from ddma.methods.run_certificates import find_run_certificate

rng = np.random.default_rng(0)  # 1000 recorded runs of 100 steps
x = np.c_[rng.uniform(-1, 1, 1000), rng.uniform(4, 4.5, 1000)]
runs = [x]
for _ in range(100):
    x = np.c_[x[:, 0] - 0.5 * x[:, 1], x[:, 1] + 0.5 * (x[:, 0] - x[:, 1])]
    runs.append(x)
runs = np.stack(runs, axis=1)  # (runs, steps + 1, states)

start = Box([-1, 4], [1, 4.5])
goal = RunGoal(100, avoid=Box([-5, -1], [-4.5, 1]))
count_runs(runs, goal).risk  # 0.0114, the plain count
found = find_run_certificate(runs, start, goal, degree=2)
found.risk, found.count.risk, len(found.used)
found.V([[0.0, 0.0]])  # the function itself
```

`find_run_certificate` finds a polynomial: it begins without runs, adds the run that is explained worst, solves a linear program for the runs added so far, and goes on until all others are explained (`paccagnan2025pick`). `train_run_certificate` is the way of the source, a small network by subgradient steps. `check_run_certificate` takes a function that was chosen without these runs, for example on the first 100, and counts on the others.

## Reproduction

1000 runs, $\beta = 10^{-5}$ (DC motor $10^{-2}$), means over 5 sets of runs. The numbers are bounds $\varepsilon$; smaller is better.

| example | paper: network | ddma: network | ddma: polynomial (degree) | **plain count** | paper: count |
|---|---|---|---|---|---|
| reach | 0.026 | 0.134 (see below) | 0.020 (2) | **0.011** | 0.018 |
| safety | 0.052 | 0.039 | 0.025 (2) | **0.011** | 0.018 |
| reach and avoid | 0.037 | 0.050 | 0.029 (6) | **0.011** | 0.018 |
| partly unsafe | 0.388 | 0.141 | 0.060 (6) | **0.035** | 0.042 |
| eight states | 0.019 | 0.031 | 0.017 (1) | **0.011** | 0.018 |
| DC motor | 0.010 | 0.009 | 0.009 (1) | **0.005** | not given |
| four states | 0.020 | 0.032 | 0.022 (2) | **0.011** | not given |

On 20,000 new runs each function leaves fewer unexplained than its bound allows. A polynomial takes 0.1 to 25 seconds, a network 0.4 to 60 seconds on average, and 160 for "reach"; the paper prints up to 20,120 seconds, on another machine and with another program.

- *Networks for "reach".* Three of the five trainings end with about 0.047. The other two got stuck in a bad place and set aside 276 and 117 runs. The paper doesn't say how it chose the first parameters.
- *Why the paper's count is larger.* It divides $\beta$ by $N$. This is not needed when the goal was fixed before the runs. With its rule ddma gets its 0.018 too.
- *Splitting the runs.* The function from the first 100 runs, counted on the other 900, gives 0.013 for "reach" and "safety", close to the count. But it gives 0.108 for "partly unsafe": 100 runs show too little there.
- *The spiral.* The paper prints the step $T_d/2$ with $T_d = 0.1$. The authors' program uses 0.5 instead of 0.05. With the printed step no run of the partly unsafe example is bad, while the paper reports $1.1\,\%$; with 0.5 it is $1.5\,\%$ on our runs. So ddma uses 0.5. The horizon of this example is 50 steps in the program, and the paper prints 100.
- *Reach and avoid.* Proposition 3 of the source asks for $V > 0$ outside the state set. This is not enough to stay in it after the target was reached ([R-0323](../theory/index.md), new, proof not public). ddma checks on each run that it stays in the state set.
- *Four states.* All of our 1000 runs leave the state set $[-2, 2]^4$ within the 40 steps. They avoid the unsafe set, and this is what the paper claims. The printed first equation is used; the authors' program has one more term $0.1\, x_1$. ddma avoids a box around that curved set.

Not reproduced: see `docs/REPRODUCTION.md`.

## Limits

- The runs must be independent draws of one law. Many pieces cut from one long run are not.
- A target must be convex or made of convex sets. For other sets the box around them is used. The facts about the sets are proven on boxes: up to about 8 states for low degrees.
- A bad run is never explained and always counts. ddma puts it aside at once; the source lets it take part in the training first, which is one reason for its large number in the partly unsafe example.
- `beta` is shared when several degrees are tried in one call. Trying degrees by hand and keeping the best needs the same share.
