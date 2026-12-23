# Finite random models from data (Lavaei, Soudjani, Frazzoli and Zamani 2023)

**Source:** `lavaei2023constructing` (Lavaei, Soudjani, Frazzoli and Zamani, "Constructing MDP abstractions using data
with formal guarantees", IEEE L-CSS 7, 2023, pp. 460-465), read in full in the arXiv version 2206.14402v1 on
2026-12-23; the journal version was not opened. Theory register: [R-0129](../theory/R-0129.md).
**Code:** {mod}`ddma.methods.sampled_random_bisimulation`; benchmark `jet_engine_random_lavaei`; reproduction
`reproductions/lcss2023_lavaei_random.py`; tests `tests/test_sampled_random_bisimulation.py`.

Catalogue entry #86 of the abstraction-methods plan, wave 9, roadmap M4.17. The version for systems without noise is
[Lavaei and Frazzoli 2023](lavaei2023datadriven.md).

```{warning}
The guarantee printed in the source's case study ("90 %") does not follow from its theorem with the printed function. ddma keeps the idea
and proves another guarantee, for noise that is **added**. The steps are elementary and wait for review.
```

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (once the rule for comparing methods whose answer is a probability is
  decided, comparison phase).

## Problem

A random system $x^+ = f(x, u, \varsigma)$ is unknown, but it can be run from chosen states. Its finite model
starts every step at the centre of a cell and rounds the next state to the centre of its cell, on the same noise. How likely is it that the system and
the model get more than $\varepsilon$ apart within $T$ steps? With an answer, a controller found on the finite model comes with a probability for the system.

## The source's method

1. A **stochastic bisimulation function** $S(x, \hat x) \ge \alpha \|x - \hat x\|^2$ grows on average by at most $\psi$ per
   step. Then the gap reaches $\varepsilon$ within $T$ steps with probability at most $(S_0 + \psi T) / (\alpha \varepsilon^2)$ (Thm. 3.4).
2. The coefficients of $S$ come from a linear program over $N$ sampled states, all cells and all inputs, with averages over
   $M$ noise values in place of the mean (4.3b). $M$ comes from Chebyshev's inequality (Lemma 4.2), $N$ from a scenario bound (5.1).
3. The transition probabilities are intervals (Sec. 6.1), or come from a Gaussian with estimated mean and standard deviation (Sec. 6.2).

## What ddma builds, and why it differs

| Source | ddma ([R-0129](../theory/R-0129.md)) |
|---|---|
| $S$ has a constant term (16 in the case study), which alone makes the bound larger than 1 | $S = d^\top P d$, no constant |
| the inequality is asked for all pairs of states and cells | only for pairs closer than $\varepsilon$, which is all the bound needs |
| $S$ grows by $\psi$ | $S$ grows by a factor $\kappa$, which may exceed 1, and by $c$ |
| any noise; $M$ noise values at every sampled state | added noise: it cancels between two runs with the same noise value, so one run per state and input is enough, and the noise is sampled at **one** state |
| confidence of one average, used for all | one confidence for all cells and inputs |
| scenario bound for the states between the samples | every state lies in the cell of a sample, no confidence needed for this |
| the controller reads the cell of $x$ | the controller reads the state of the model, which is followed with two runs of the simulator per step |

```python
import numpy as np
from ddma import benchmarks
from ddma.methods.sampled_random_bisimulation import (
    centred_jacobian,
    fit_random_model,
    repeatable_step,
)

b = benchmarks.get("jet_engine_random_lavaei")
X = b.sets["X"]
simulator = repeatable_step(b.system, np.random.default_rng(0), 20_001)
# bounds on the derivatives of f with respect to x, over X
A, L_e = centred_jacobian([[0.98125, -0.01], [0.01, 1]], [[1.01125, -0.01], [0.01, 1]])
model = fit_random_model(simulator, X, [[-0.5], [0.0], [0.5]], 40, 0.15, 5, A=A, L_e=L_e)
model.gap(model.worst_start(), 5)  # about 0.065: the gap 0.15 is reached at most this often
model.control(X, 5).probability([-0.3, 0.3])  # about 0.81: stay in X for 5 steps, confidence 0.99
```

`model.as_abstraction(b.system, 5)` gives the relation record (kind `stochastic_simulation_function`, precision
$(\varepsilon, \delta)$ for the whole run).

**What it depends on.** The noise is added and independent from step to step, and the simulator draws it from the law of the real system; the simulator can repeat a noise value; $A$ and $L_e$ are given (bounds on the
derivatives are enough). Without $A$ the constant $L_e$ is that of the whole system, and nothing useful comes out unless the system contracts strongly.
When the noise does not act on some state, next states can lie exactly on a border between cells; ddma then refuses and asks for another number of cells (or a slightly different set, if they lie on its outer faces).
At run time the simulator has to be available next to the system.

**What it costs.** The number of runs is (samples + cells) × inputs + noise samples. The number of cells grows exponentially with the dimension. Every step
adds to the probability of a gap (about $c / \ell$ for $\kappa = 1$, more and more for $\kappa > 1$), so the bound is for short runs.

## Reproduction (`reproductions/lcss2023_lavaei_random.py`)

Sec. 7: keep a jet engine compressor with noise of standard deviation 0.01 in $[-0.5, 0.5]^2$ for 5 steps from $(-0.3, 0.3)$.

| | source | recomputed |
|---|---|---|
| samples $N$ (5.1) | 553,559 | 553,559 |
| noise values $M$ | 783 | 783 with the variance bound $1.96 \cdot 10^{-4}$, which is not printed |
| Lipschitz constant $L_g$ | 9.39 | 0.116 from Lemma 9.2 |
| best value of the program | $-0.041$ | $-0.042$, reached by a **constant** function for every system; $-0.0418$ with the printed coefficients |
| gap 0.7 reached within 5 steps | at most 10 % | the theorem gives at most 393 %, for the best $\alpha$ that is allowed |
| Fig. 2 (top), 10 runs | stay in the set | stay in the set |
| Fig. 2 (bottom), runs with estimated against exact model | up to about 0.04 apart | up to 0.01 apart; no two input sequences can bring the states more than 0.05 apart in 5 steps |

ddma's guarantee for the same system, confidence 0.99, with inputs $-0.5$, $0$, $0.5$ (a gap of 0.7 would be useless, see below):

| cells | gap | runs of the system | gap reached within 5 steps | stays in the set, from $(-0.3, 0.3)$ |
|---|---|---|---|---|
| 28 × 28 | 0.2 | 22,400 | ≤ 0.104 | nothing: the start is closer than 0.2 to the border |
| 40 × 40 | 0.15 | 24,848 | ≤ 0.065 | ≥ 0.808 |
| 60 × 60 | 0.1 | 30,848 | ≤ 0.060 | ≥ 0.928 |

With the source's gap 0.7, all 21 inputs and 29 × 29 cells (diameter 0.05) the gap is reached within 5 steps with probability at most 0.008 (counted until the system or the
model leaves the set; same inputs in both, added noise, confidence 0.99). In this sense the printed "at most 10 %" holds, although the printed function does not show it.

In 300 simulated runs all stay in the set and the largest gap is 0.044. For 20 steps the bound on the gap grows to 0.29. The source would need
$553{,}559 \cdot 783$ runs per input.

Not reproduced (also in `docs/REPRODUCTION.md`): the printed function as a proof of the 90 %, the Lipschitz constant, the program at full size, and the
controllers of AMYTISS (ddma's solver is used).

## Known issues of the source

Found by ddma's own calculation; R-0129, item 6 has the details.

- **The printed function does not give 90 %.** The constant 16 in $S$ limits $\alpha$ to about 8.4, and Thm. 3.4 then bounds the
  probability by 3.9. With the printed $\psi$ and bounds on the coefficients, no function of the
  source's form gets below 3.88. The printed 10 % would need $\alpha = 331$, and $\alpha$ is not printed.
  This concerns the printed function, not the statement: without the constant 16 and with a smaller $\psi$, Thm. 3.4 gives about 0.09 for a known model (own estimate), and ddma proves
  at most 0.008 from data (same gap, steps and inputs, 29 × 29 cells, confidence 0.99; see above for what is counted).
- **The gap 0.7 is larger than the set allows.** No state of $[-0.5, 0.5]^2$ is farther than 0.5 from the border, so nothing is left of
  the safe set after shrinking it by 0.7, and (3.3) says nothing. (Read literally, the source measures the distance only to states of the state set outside
  the safe set. Here both sets are the same, so nothing is shrunk, and (3.3) says nothing about leaving the square.)
- **The function knows nothing about the system.** Its quadratic part is at most 0.02, less than the growth $\psi = 0.047$ that is allowed per step. So the condition holds for
  every system.
- **Lemma 4.2 is for one average.** It is used for all $553{,}559$ states, all cells and all inputs together, and for coefficients chosen after seeing the samples.
- **Thm. 5.1**: the proof shows that some bisimulation function exists, and asserts it for the one found from data.
- **The controller reads the cell of the real state**, as we read "state feedback (lookup table)". The theorem compares two systems under the
  same inputs, so both would have to use the state of the model.
- **Sample size.** The case study counts 4 unknowns instead of 5, and Thm. 5.1 uses the share of a square instead of a round ball: 814,237 samples
  instead of 553,559.

The follow-up for networks of systems (`lavaei2023mdp`, arXiv 2309.07941) uses the same lemma and a function with the constant term 143.
