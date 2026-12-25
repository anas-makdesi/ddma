# When will an event-triggered controller sample? (Gleizer and Mazo 2021)

**Source:** `gleizer2021computing` (HSCC 2021, read as arXiv:2103.00919) and `gleizer2021towards` (IEEE Control Systems Letters 2021, read as arXiv:2005.14504); parts of the journal version
`gleizer2023computing` (NAHS 2023, read as arXiv:2109.14391). Theory register [R-0182](../theory/R-0182.md).
**Code:** {mod}`ddma.methods.event_triggered_traffic`, {mod}`ddma.synthesis.mean_cycle`; reproduction `reproductions/hscc2021_gleizer.py`; tests `tests/test_event_triggered_traffic.py`, `tests/test_mean_cycle.py`.

Catalogue entry #76 of the [abstraction-methods plan](https://claude.ai/artifact/1pe6XfVMirekhkQQ3acG2s), wave 14.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because it computes no controller: it predicts the sampling times of a loop that is already designed, and no other method in ddma answers this question.

## Problem

An event-triggered controller measures the state only when a condition says that the last measurement is too old. That saves messages on a shared network, but nobody knows in advance when the next message comes. How long is the time between two messages on average, in the worst case over all initial states?

## Assumptions

- A linear plant $\dot\xi = A \xi + B u$ without disturbance, with $u = K \hat\xi$ held since the last sample $\hat\xi$. The full state is measured.
- The condition is quadratic in $(\xi, \hat\xi)$ and is checked every $h$ time units. After $\bar k$ checks without an event the state is sampled anyway.
- For the models with a Lyapunov function $V(x) = x^\top P x$: $V$ falls by a factor $a < 1$ from every sample to the next. ddma computes $a$.

## Abstraction and relation

The concrete system is seen from sample to sample: $x^+ = M_{\kappa(x)} x$, output $\kappa(x)$, the number of checks until the next sample. One abstract step is one sampling interval, so its length is decided by the state. The abstract states are strings of the next numbers of checks.

- `traffic_model`: strings of length $l$. The samples are simulated by the model (relation kind `simulation`, concrete system on the left).
- `mixed_traffic_model`: a controller that changes to periodic sampling once $V \le r V_0$. The model is a bisimulation (`two_sided`), if no string is undecided.
- `decay_model`: strings that end when $V$ has fallen by the factor $r$. Again a simulation.

## Guarantee

The smallest average of a cycle of the model, times $h$, bounds the average time between samples from below for every nonzero initial state. Once that cycle is found in the real system, the bound is exact. If none is found, `sampling_performance` returns bounds from both sides. Status: published; the additions of ddma are elementary (R-0182, items 4 to 7).
Not certified: rounding (angles, eigenvalues and invariant lines have error estimates, not verified ones), and that the matrices $M_k$, $N_k$ are exact.

## Use

```python
from ddma.methods.event_triggered_traffic import (
    PeriodicEventTriggering,
    relative_error_trigger,
    sampling_performance,
    traffic_model,
)

loop = PeriodicEventTriggering.from_plant(
    A=[[0, 1], [-2, 3]], B=[[0], [1]], K=[[0, -5]],
    Q=relative_error_trigger(sigma=0.4, n=2), h=0.05, max_checks=20,
)  # fmt: skip
loop.trace([1.0, 0.0], 6)  # the next six numbers of checks from this state
sampling_performance(loop).describe()  # smallest average 0.25 (cycle 5, strings of 12)
abstraction = traffic_model(loop, 3).as_abstraction()  # the record: system, model, relation
```

## Complexity

Two state variables: the number of angles that cut the circle grows with $l$, in the examples to a few hundred; no solver is needed, and the whole table of the HSCC paper takes about a second (paper: 29 to 327 s per column). Three or more: one small semidefinite program (or one question to Z3) per string not seen in simulation, and the number of strings can grow exponentially with $l$.
Karp's algorithm costs the number of states times the number of transitions.

## Known issues

- **The trigger of the L-CSS example is misprinted.** Sec. V prints $V(\zeta) > -\rho\, \zeta^\top Q_{\mathrm{Lyap}} \zeta$, which always holds since $V > 0$. With the derivative $\dot V(\zeta)$ in place of $V(\zeta)$ ddma gets the paper's 219 states, 2.3, 0.5 and 6.67.
- **One count is not reproduced:** the model behind $b^*$ and $f^*$ has 84 states in ddma, 109 in the paper. The 84 were confirmed in exact arithmetic, and $10^6$ simulated directions show no other. The numbers that the paper derives from this model agree.
- **Smaller errors in the sources** (R-0182, last section): an intersection that must be a union, the count of Lemma 1 ($8.5 \cdot 10^{32}$ should be $4.5 \cdot 10^{36}$), $b^*$ called an upper bound of the decay rate although it is a guaranteed rate, the origin, and a footnote that fails at the edge of a condition (corrected in the journal version). No result of the papers' tables changes.
- **Several cycles can share the smallest average** and only some of them may be real. For $\sigma = 0.2$ ddma stopped only at $l = 24$ when it tried the one cycle that Karp's algorithm returned; trying all of them it stops at $l = 15$, as the paper.
- The search need not end: a loop can have no periodic pattern at all (Remark 4 of the source, tested). Then the bounds never meet. If the steps push the state away from the edge of a condition (for example $M_1 = M_2 = \mathrm{diag}(2, 1)$ with $N_1$ zero on both axes), rounding leaves more and more strings undecided; the search then stops early and returns the bounds it has.
- The smallest average can belong to one unstable line of states. Runs from random states then show a larger average.
- A pattern whose product has repeated or nearly repeated eigenvalues is not verified, and only the cycle itself is tried, not its powers: for a rotation by a quarter turn the lines come back after two rounds, and ddma does not see it.
- With three or more state variables, strings can stay undecided. Bounds from below and verified cycles are still correct; `exact` of the model is then false.

## Reproduction

`reproductions/hscc2021_gleizer.py` (quick tier; three columns with three state variables in the full tier).

| | authors | ddma |
|---|---|---|
| HSCC 2021, $\sigma = 0.1$: average time between samples, $l$ | 0.0786 to 0.0798, stopped at 50 | 0.0786 to 0.0798, stopped at 50 |
| $\sigma$ = 0.2, 0.3, 0.4, 0.5: average number of checks | 2.74, 3.42, 5, 6 | 2.741, 3.429, 5, 6 |
| the same: $l$ | 15, 26, 12, 10 | 15, 26, 12, 10 |
| L-CSS 2021: $a$, largest period, states of the bisimulation | 0.952, 0.4, 219 | 0.952, 0.4, 219 and the empty string |
| $T^*$, $b^*$, $f^*$ | 2.3, 0.5, 6.67 | 2.3, 0.50, 6.67 (5.00 with item 5 of R-0182; the exact largest average frequency is 2.53) |
| states of the second model | 109 | 84 |
| NAHS 2023, linearised jet engine, $l = 100$: checks | 8.882 to 8.892 | 8.882 to 8.892 |
| NAHS 2023, three states, $\sigma$ = 0.1, 0.4, 0.5, 0.8: checks and $l$ | 1, 3, 3, 4; 1, 8, 6, 5 | the same |

Not reproduced: the count 109; the decay rate 0.23 of an older method that the letter compares with; its Fig. 3 (initial states not printed); in the journal version the other five columns of Table 2 and the simulation of the nonlinear jet engine; run times.

## Open

- Lengthen only the strings on the current best cycle, as the journal version does. This is what makes its harder columns with three states possible.
- Disturbances, output feedback, other triggering conditions; scheduling several loops on one network (the authors' tool ETCetera does this, `delimpaltadakis2022etcetera`).
- MATLAB parity.
