# PRISM as an outside model checker

**Sources:** `kwiatkowska2011prism` (PRISM 4.0, CAV 2011), the manual and source code of
PRISM 4.12 (pages "Explicit model files", "Uncertain models", "Strategies";
`explicit/UMDPModelChecker.java`, `explicit/IMDPSimple.java`, read 2026-12-22),
`baier2017ensuring` (stopping tests and interval iteration), `givan2000bounded`
(interval MDPs). **Code:** {mod}`ddma.tools.probabilistic.prism`; tests
`tests/test_prism.py`; workflow `.github/workflows/outside-tools-prism.yml` (the only place
PRISM runs in CI).

PRISM checks temporal-logic and reward properties of Markov chains and Markov decision
processes (MDPs), also when each transition probability is only known to lie in an interval.
ddma runs it as its own program on model files. PRISM is under the GPL, version 2; ddma
neither links nor ships it.

## Status

- MATLAB: Python only because PRISM is an outside program driven through files; not counted as a MATLAB gap.
- Comparison: not comparable because PRISM solves a finite model and builds no abstraction of a system.

## Use

```python
import numpy as np
from ddma.tools.probabilistic import IntervalMDPModel, prism

# state 0: go fast (goal 2 with probability in [0.7, 0.9], crash 3 otherwise) or slowly via 1
model = IntervalMDPModel(
    pair_ptr=np.array([0, 2, 3, 4, 5]),
    pair_action=np.array([0, 1, 0, 0, 0]),
    succ_ptr=np.array([0, 2, 3, 5, 6, 7]),
    succ=np.array([2, 3, 1, 2, 3, 2, 3]),
    lower=np.array([0.7, 0.1, 1, 0.8, 0.2, 1, 1]),
    upper=np.array([0.9, 0.3, 1, 0.8, 0.2, 1, 1]),
)
r = prism.check(model, 'Pmaxmin=? [ F "goal" ]', {"goal": [2]}, strategy=True)
r.value  # 0.8
r.strategy.pair_of_state(4)  # pair 1 (the slow road) in state 0
```

This is the example of PRISM's manual ("Uncertain models"), where the robust value is 0.8 by
the slow road and the best-case value 0.9 by the fast one; `test_manual_routes` checks both.
Set `DDMA_PRISM_BIN` to PRISM's `bin` folder or put `prism` on `PATH`.

On an interval MDP a query has two words: the first is for the strategy, the second for the
probabilities inside the intervals. `Pmaxmin` is the robust value, with the worst case chosen
anew at each step. PRISM reads a single `Pmax` as `Pmaxmax`, the best case, so ddma refuses
single words there. An interval Markov chain (`chain=True`) has no strategy: `Pmin` and `Pmax`
are its lowest and highest value. A bound such as `P>=0.75 [ F "goal" ]` asks whether *every*
strategy meets it: it is false in state 0 of the example (the fast road may give 0.7)
although a strategy with value 0.8 exists.

## What it covers

| Model | Next, reach, until | Step bounds | Temporal logic (LTL) | Rewards | Error of the value bounded |
| --- | --- | --- | --- | --- | --- |
| Markov chain, MDP | yes | yes | yes | yes | with `method="interval"`, for probabilities and reachability rewards |
| Interval chain, interval MDP, all lower bounds positive | yes | upper bounds only (`F<=k`) | yes | until a target (also a co-safe formula), total, discounted | no; step-bounded values are exact up to rounding |
| Interval model with a lower bound 0 below a positive upper bound | no | no | no | no | – |

- **Lower bounds equal to 0.** PRISM assumes that the graph of possible transitions does not
  depend on the choice inside the intervals and refuses other models for all probability
  queries, step-bounded ones too, and for reachability rewards. ddma refuses them for every
  query, before starting PRISM. Replacing 0 by a small positive
  number is not a safe repair: from a state that stays with probability in $[0, 1]$ and
  reaches the goal with probability in $[0, 1]$, the worst-case probability of ever reaching
  the goal is 0, but with any positive lower bound on leaving it is 1 [elementary]. For
  reachability on such models use {mod}`ddma.tools.probabilistic.intervalmdp`.
- **Stopping test.** By default PRISM stops value iteration when two iterates are close, which
  does not bound the error (`baier2017ensuring`, Sec. 1 and Sec. 3.1). On a chain with 41 states and
  true value 0.5 it stops at 0.1943, the number `baier2017ensuring` reports for PRISM on a
  41-state example (`test_stopping_test_and_interval_iteration`; the limit on iterations has
  to be raised to get there, by default PRISM gives up with an error first). Interval iteration
  (`method="interval"`) brackets the value (`baier2017ensuring`, Sec. 3.2) but PRISM has it
  for ordinary models only, not for total rewards, and ignores it for long-run properties,
  where ddma refuses it. `PrismResult.bracketed` says which case applies.
- **Strategies.** For MDPs and interval MDPs, one `P` or `R` operator at a time. Unbounded
  reachability needs no memory; for step bounds the memory is the number of steps taken; for
  other temporal-logic formulas it is the state of the automaton PRISM builds for the
  formula. `first_memory`, `pair_at` and `next_memory` run the strategy in all three cases:
  ddma reads how the memory moves from PRISM's product of model and automaton. The tests
  rebuild the closed loop from these three functions and find the value PRISM reports. With
  a bound such as `P>=0.9` the strategy returned is the worst one, not a controller.

## Noisy readings

{func}`~ddma.tools.probabilistic.prism.check_readings` asks for the largest probability of a goal within $N$ steps when the controller sees only noisy readings
({doc}`../guides/noisy-readings`), averaged over the starting probability. PRISM returns a bound on each side, from a grid on the probabilities of the state. PRISM has no step bounds for such models and
its observation depends on the state alone, so ddma writes the model out per step and reading. Models with intervals are built by PRISM but not solved when the state is hidden (manual, "Uncertain models"), so
only exactly known probabilities are possible.

## Why PRISM and not Storm

Checked on 2026-12-22 with PRISM 4.12 (source and manual) and Storm 2.0.0 (its Python package).

| | PRISM 4.12 | Storm 2.0.0 |
| --- | --- | --- |
| LTL on interval MDPs | yes | "not yet implemented" |
| Interval lower bound 0 | refused | step-bounded reachability solved; unbounded reachability refused |
| Bounds on the error, ordinary models | interval iteration | yes (changelog of 2.0.0) |
| Bounds on the error, interval models | no | one side only (upper bound 1 on the examples tried) |
| Licence | GPL 2 | GPL 3 |

Wave 6 plans temporal-logic specifications on interval MDPs, and `badings2023robust` computed
its strategies with PRISM, so its results can be redone with the same tool. Storm stays
possible later: both tools read the binary format UMB, and the model record is shared by all
adapters of this package.
