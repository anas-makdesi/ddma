# Gracia et al. 2023/2025: noise laws near a nominal law

**Source:** `gracia2023distributionally` (HSCC 2023) and its extended version `gracia2025efficient`
(Nonlinear Analysis: Hybrid Systems 55, 2025; read as arXiv:2212.14260v3). **Code:**
{mod}`ddma.methods.wasserstein_abstraction`; tests `tests/test_wasserstein_abstraction.py`;
reproduction `reproductions/nahs2025_gracia.py`. **Theory:** [R-0128](../theory/R-0128.md) on top of
[R-0096](../theory/R-0096.md) and [R-0095](../theory/R-0095.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (the harness has no task yet whose answer is a probability).

## System class

$x^+ = f(x, u) + \varsigma$ with finitely many inputs or input cells. The noise law is not known, only
that its Wasserstein distance from a nominal law is at most $\varepsilon$. The nominal law can be a
model (a Gaussian that may be off) or a few measured noise values. ddma also allows a worst-case
disturbance $w$.

## Idea

Build the interval model of the nominal law. Then let an adversary move probability mass between cells.
Moving mass costs the smallest distance between the two cells, to the power $s$, and the mean cost
may be at most $\varepsilon^s$. For a value per cell, the worst way to spend this budget is a small
linear program per cell and input. The source solves its dual, a problem in one number; ddma finds the
exact maximum of it in a few steps (R-0128, item 3).

```python
import numpy as np
from ddma import core
from ddma.methods.wasserstein_abstraction import WassersteinBall, wasserstein_abstraction

rng = np.random.default_rng(0)
measured = rng.normal(0, 0.01, (20, 1))  # 20 measured noise values
nominal = core.LinearSystem([[0.5]], [[1.0]], core.Box([0], [1]), core.FiniteSet([[0.1], [0.4]]))
system = core.StochasticSystem.from_nominal(nominal, WassersteinBall(measured, radius=0.02))
X = core.finite_model.rectangular.RectangularPartition.uniform([0], [1], [40])
a = wasserstein_abstraction(system, X, core.FinitePointPartition([[0.1], [0.4]]))
b = core.probability_bounds(a, 10, target=core.Box([0.7], [0.9]), safe=core.Box([0], [1]))
b.at([0.1])  # holds for every noise law within 0.02 of the measured one
```

## Guarantee

For every noise law in the ball, the controller found reaches its goal with at least the lower
probability, and no controller does better than the upper one. How to choose $\varepsilon$ so that the
true law lies in the ball with some confidence is not part of this method. If you have such a
confidence, give it to `WassersteinBall`; it is passed on to the guarantee.

## Choices of ddma

- *Upper bounds.* `probability_bounds` bounds every controller. The source reports the upper bound of
  the one controller it found; for that number call the solvers of the model with `policy=`.
- *No time limit.* The source iterates from below until the values stop changing. A value found that
  way is not a proven upper bound. `horizon=None` gives bounds that are checked afterwards (R-0095).
- *Image of a cell.* ddma uses the smallest box around $f$ of a cell.
- *Support.* `WassersteinBall(..., support=box)` keeps mass inside cells that the noise can reach
  (eq. (6.8) of the source).
- *Formulas.* The model works with the automaton solvers of ddma
  ({func}`~ddma.synthesis.random_goals.automaton_bounds`).

## Known issues

1. **Touching cells cost nothing.** Mass moves to a neighbouring cell for free, however small
   $\varepsilon$ is. An obstacle next to a cell where the system lands is hit with certainty in the
   worst case. This is in the definition of the source (eq. (5.4)) and is sound, but it means that
   a smaller $\varepsilon$ alone does not bring back the bounds of the nominal law. For goals with
   a time limit, a continuous $f$ and a nominal law with a density, smaller cells together with a
   smaller $\varepsilon$ do. For a nominal law made of measured values they need not. (a) If a
   landing point lies exactly on the border of a target, an obstacle or the grid with positive
   probability, any $\varepsilon > 0$ reaches the other side. (b) If the image of a cell, shifted
   by a sample, touches several cells, the interval model gives each of them the upper bound $1/N$,
   so the mass of one sample can be counted at another, however small the cells are. Example: $x^+
   = x + 0.013 + \varsigma$ on $[0, 1]$, noise 0 or 0.5 with probability 1/2 each, target $[0.5,
   1]$, one step from $x = 0.2013$: the true value is 0.5, the bounds are 0 and 1 for 50, 200 and
   800 cells, also for $\varepsilon = 0$.
2. **Printed data that do not fit** (Sec. 7 of arXiv:2212.14260v3):
   - The text gives the unicycle a step of length 1 on a square of side 1. The runs in the figures
     have steps of length 0.1, and 0.15 in Experiment 13.
   - Average gap: for Experiments 11 and 12 the printed 0.13 and 0.47 are averages over the cells that
     are neither target nor obstacle. Over all states, as eq. (7.2) says, the paper's own figures
     give 0.08 and 0.29. For Experiment 13 the figures give 0.05 where 0.01 is printed.
   - Experiments 9 and 10: the runs in Fig. 3(a) repeat one noise sequence that is visibly wider than
     the mixture of the text (centres $\pm 0.05$, standard deviation 0.02): among its first four values
     of $x_1$ are 0.10 and $-0.16$. The caption only says that this law lies in the ball, so it need not
     be the law of the samples. The figure's lower bounds are higher than those of all draws tried;
     the reason is not known.
   - Sec. 7.3 says that the ball with $\varepsilon = 0.0127$ contains the Gaussian with 1.7 times the
     covariance. Its distance is $\sqrt 2 \cdot 0.03\, (\sqrt{1.7} - 1) = 0.0129$, just outside.
3. **Mass outside the square.** The upper bounds of Figs. 3(b) and 5(b) are smaller than those of the
   model in the text. They fit a model in which mass that the nominal law sends outside the square
   may not be moved back (Experiment 12: cells differ by 0.001 on average, against 0.005 for the
   definition). By eq. (5.4) the outside has the cost 0 to the cells at the border, so such moves are
   allowed, and a noise law of the ball can make them. That the code differs from the text is
   inferred from the figures. We did not find a noise law that exceeds a printed bound, but did not
   search thoroughly. Lower bounds are not affected.
4. **Two proofs are short.** The proofs for goals without a time limit exchange a limit (discount
   factor to 1) with a best response of the adversary without saying why (Thm. 6.2, Prop. 6.3). The
   step can be closed: the discounted worst case of a strategy is the limit of its $k$-step values,
   which rise with $k$ and with the discount factor, so the two limits may be swapped; and an adversary
   that always picks a minimiser for the limit $V^\infty$ holds the probability down to $V^\infty$. ddma
   does not need this step, its bounds rest on R-0095.

## Results

"Figure" is read from the colours of the paper's pictures, cell by cell. For Experiments 1 to 10 and 13 the
noise samples are not published; ddma draws its own.

| experiment | mean lower bound: ddma / figure | mean upper bound: ddma / figure | time for the bounds: ddma / paper |
|---|---|---|---|
| 1, 2: unicycle, $\varepsilon = 0.005$ | 0.895 / 0.891 | 0.940 / 0.940 | 0.6 s / 76 s |
| 3, 4: $\varepsilon = 0.01$ | 0.780 / 0.766 | not shown | 0.6 s / 94 s |
| 5, 6: $\varepsilon = 0.015$ | 0.624 / 0.612 | not shown | 0.6 s / 93 s |
| 7, 8: interval model | 0.065 / 0.098 | not shown | 2.5 s / 3.9 s |
| 9, 10: four nonlinear modes | 0.298 / 0.365 | 0.871 / 0.619 | 0.3 s / 22 s |
| 11: five linear modes, no time limit | 0.666 / 0.667 | 0.745 / 0.745 | 9 s / 19.5 min |
| 12: more noise, no time limit | 0.450 / 0.449 | 0.745 / 0.740 | 97 s / 42 min |
| 13: formula, no time limit | 0.882 / 0.876 | 0.923 / 0.923 | 30 s / 2.8 min |

Experiments 11 and 12 have no random draw: the lower bounds agree cell by cell (0.001 on average). In
Experiments 9 and 10 the figure lies above all 20 draws of `--draws` (0.28 to 0.33); see point 2. For
Experiment 1 it lies just below them (0.891 against 0.892 to 0.900).
The times are from different machines, ddma on four cores with a compiled kernel, the source on one
core in Matlab.

The comparison of the source holds: with one shared budget (Experiments 1, 2) the average gap is 0.05,
with separate intervals per cell (7, 8) it is 0.87.

## Complexity

Per step: for each cell the best targets by price, at most $K$ distances each, then per pair a few
sorts of its nominal successors. Nothing of size $K^2$ is stored for goals with a time limit. Without
one, the solver lists the states that a pair can reach, up to $K$ per pair of the controller.
