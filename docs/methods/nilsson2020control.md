# Many identical systems under counting constraints (Nilsson and Ozay 2020)

**Source:** `nilsson2020control` (IEEE TAC 65(2), 2020; read in full as arXiv:1706.07863v2, whose numbering is used
here), Prop. 1, Thms. 1 to 3, 7, 8, Secs. V to VIII. Theory register [R-0163](../theory/R-0163.md).
**Code:** {mod}`ddma.methods.counting_control` ({func}`~ddma.methods.counting_control.build_population_model`,
{func}`~ddma.methods.counting_control.solve_counting`, {func}`~ddma.methods.counting_control.prove_no_plan`); reproduction
`reproductions/tac2020_nilsson.py`; tests `tests/test_counting_control.py`.

Catalogue entry #247 of the [abstraction-methods plan](https://claude.ai/artifact/1pe6XfVMirekhkQQ3acG2s),
wave 12.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the method plans for thousands of systems from given first states under a joint count, while the shared tasks measure a controller for one system on a set of states.

## Problem

$N$ systems follow the same (or nearly the same) dynamics and do not influence each other. Each has a few inputs. The specification counts: at every step at most $b_l$ of
them may be in the set $M_l$ of states and inputs. Example: 20,000 air conditioners keep their rooms between 21.3 and 23.7 degrees ($b = 0$ outside) while at most 6,000 run at the same time.

A finite model of all systems together would have $|Q|^N$ states. Because dynamics and constraints do not ask which system is which, it is enough to know how many are in each state of one model of
a single system. The size of the problem does not depend on $N$.

## Assumptions

- Trajectories of the nominal dynamics approach each other (incremental stability), with a known bound $\beta$; the systems of a class differ little from the nominal one. Both are given by the user, not checked.
- The finite inputs are held for one period. The guarantee is about the sampling instants. (In the example with rooms the temperature is monotone within a period, so it covers all times.)
- First states are known and lie in the grid.

## Abstraction and relation

$\Delta(q, p)$ is the cell that contains the nominal successor of the centre $q$. Under Prop. 1, $\beta_p(\varepsilon) + d_p + \eta / 2 \le \varepsilon$, every real state that starts within $\varepsilon$ of $q$ stays within
$\varepsilon$ of the model's run (infinity norm), for every system of the class. In ddma this is an approximate alternating simulation with the same input on both sides
({meth}`~ddma.methods.counting_control.PopulationModel.relation`), two-sided when no transition leaves the grid. The sets $M_l$ are enlarged by $\varepsilon$ for plans, and shrunk for proofs that none exists (R-0163, item 2); for a lower bound ("at least") it is the other way round.

## What ddma does

- **Plan.** An integer program looks for `horizon` first steps that bring the systems onto cycles of the model, chosen beforehand, on which they go round for ever. `method="integer"` solves it as it is. `method="round"` is the source's
  way for large $N$: real numbers first, then rounding; ddma lowers the bounds by the possible rounding error first. `method="select"` (ddma's own heuristic) lets a linear program with random weights pick a few cycles and solves the integer program with these.
- **Check.** A plan is returned only after a check in whole numbers, over the whole infinite run.
- **Schedules.** {meth}`~ddma.methods.counting_control.CountingPlan.schedules` gives each system its own list of inputs, which it can follow without communication (source, Remark 3).
- **Proof of "no".** {func}`~ddma.methods.counting_control.prove_no_plan` uses averages over time (R-0163, item 5): weights and potentials, checked in whole numbers, that exclude every controller, not only plans of this shape.
  {func}`~ddma.methods.counting_control.least_bound` gives the smallest bound that averages do not exclude. The source instead needs an infeasible program with a very long horizon and all simple cycles.
- Several classes with different dynamics may share the constraints (Sec. VII).

## Guarantee

"yes": the counting constraints hold at every sampling instant for all real systems of the family, for ever, from the given first states. "no": no controller of any kind meets them on the finite models; for the real systems when the
sets were built with `inner=True` and the grid is large enough (R-0163, item 2). "undecided": everything else, also when the solver says "infeasible".

## Use

```python
import math

import numpy as np

from ddma.core import Box
from ddma.methods.counting_control import (
    CountingConstraint,
    CountingProblem,
    build_population_model,
    sample_cycles,
    solve_counting,
)

a, tau = 0.25, 0.05  # a room: x' = -a (x - 32) - 7 when the compressor runs


def flow(cooling):
    rest = 32 - cooling / a
    return lambda x: rest + (x - rest) * math.exp(-a * tau)


model = build_population_model(
    [flow(0), flow(7)],
    Box([21.3], [23.7]),
    eta=0.002,
    eps=0.2,
    beta=lambda r: r * math.exp(-a * tau),
)
rng = np.random.default_rng(0)
rooms = rng.uniform(21.6, 23.4, (100, 1))
too_warm_or_cold = model.counting_set(Box([21.3], [23.7]), outside=True)
running = model.counting_set(inputs=[1])
problem = CountingProblem(
    model,
    model.counts(rooms),
    [CountingConstraint(too_warm_or_cold, 0), CountingConstraint(running, 40)],
)
cycles = sample_cycles(problem, 30, rng, accept=lambda c: 60 % len(c) == 0)
result = solve_counting(problem, horizon=20, cycles=cycles, method="select")
result.answer  # "yes": at most 40 of 100 compressors run at any time
```

## Complexity

The program has at most $T |Q| |P|$ variables for the first steps and one per position on a cycle (and one per constraint and group of cycle lengths), one row per state and step, one per constraint and step, and one per constraint and phase of the cycles (one more per constraint when there are several groups of lengths); none of this grows with $N$. The number of phases is the least common multiple of the
cycle lengths; lengths without a common divisor are counted separately, and groups whose multiple exceeds `joint_limit` length by length (safe, but it can lose plans). Cycles whose lengths divide one number keep it small. $N$ can be at most $10^{12}$.

## Known issues

- **Scaling (end of Sec. V-D).** The claim that a problem and its version with all numbers divided by $S$ have the same solutions fails for whole numbers (R-0163, item 6): the small one may have no solution although the large one has. That the small integer program has no
  solution is therefore no proof for the large one; with real numbers in place of whole ones the claim is right. ddma scales only the program with real numbers (when its numbers are above $10^7$), never the one with whole numbers.
- **Proofs of Lemma 1 and Theorem 7** contain a false step each; the statements hold (R-0163, items 4 and 7).
- **Table III** lists thermal resistance and capacitance under the names $a$, $b$ of the model. With the printed values cooling does not work. With $a = 1/(RC)$, $b = 2.5 / C$ (efficiency 2.5, and $R$, $C$, power as in Table I of `sanandaji2014improved`; the paper takes its model from `hao2015aggregate`, by the same authors, which was not read) the printed limits come out exactly.
- Sec. VIII-B swaps the numbers of states of the two classes (1,200 belongs to class 1).

## Reproduction

`reproductions/tac2020_nilsson.py` (`--quick` in CI). First states and cycles are drawn at random in the paper and here, so curves differ; the claims are compared.

| | paper | ddma |
|---|---|---|
| Sec. VIII-A, states | 4,941 | 4,941 |
| Table II, $N = 10^2, \dots, 10^9$ | all solved, 7.8 to 13.2 s (Gurobi) | all solved, 6 to 26 s (HiGHS, one thread) |
| the time does not grow with $N$ | yes | yes; $N = 100$ takes longest and needs `select` |
| Sec. VIII-B, states | 1,600 and 1,200 | 1,201 (class 1) and 1,601 (class 2) |
| at most 6,000 of 20,000 run | plan found | plan found, checked with 20,000 different rooms |
| at least 6,700 of 20,000 run | plan found | plan found, checked with 20,000 different rooms |
| limits with fast switching | 5,595 and 7,045 | 5,595.1 and 7,045.8 |

New here: on these models no plan exists with at most 5,765 or at least 6,872 running, and no controller of the real rooms, sampled every 3 minutes, with at most 5,498 or at least 7,164.

## Related work

The precursor is `nilsson2016control`. `nilsson2017class` treats two modes with one-dimensional states and arbitrarily fast switching and gives the limits quoted in the example. `sahin2020multirobot` puts counting into temporal logic. `jang2024invariant` replaces
the plan by a feedback for air conditioners with lock-out times, starting from cycles of this kind.

## Open

- Feedback: plans are for given first states and are not corrected later (`jang2024invariant`).
- Costs: the smallest bound for which a plan exists (the source suggests an objective function).
- Models with several successors per input, which systems without incremental stability need.
- MATLAB parity.
