# Probabilistic formulas on interval models, with split cells (Lahijanian, Andersson and Belta 2015)

**Source:** `lahijanian2015formal` (Lahijanian, Andersson and Belta, "Formal verification and
synthesis for discrete-time stochastic systems", IEEE Transactions on Automatic Control 60(8),
2015), read in the authors' copy on 2026-12-22. Theory register: [R-0108](../theory/R-0108.md).
**Code:** {mod}`ddma.synthesis.pctl` ({func}`~ddma.synthesis.pctl.parse_pctl`,
{func}`~ddma.synthesis.pctl.formula_bounds`, {func}`~ddma.synthesis.pctl.synthesize_formula`) and
{mod}`ddma.methods.formula_refinement`
({func}`~ddma.methods.formula_refinement.refine_for_formula`); reproduction
`reproductions/tac2015_lahijanian.py`; tests `tests/test_formula_refinement.py`.

Catalogue entry #30 of the abstraction-methods plan, wave 6, roadmap M4.7.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (once the rule for comparing methods whose answer is a probability is
  decided, wave 6, core thread 5).

## What it answers

From which states of a random system does a formula such as "with probability at least 0.9 the state
reaches a destination without touching an obstacle" hold? The state space is cut into cells, the
cells become an interval Markov model ({func}`~ddma.core.interval_abstraction`), and every cell gets
a lower and an upper number. A cell satisfies the formula, violates it, or stays undecided. While
undecided cells have a gap above `gap`, cells are split and the numbers are computed again.

```python
import numpy as np
import ddma
from ddma import benchmarks, core
from ddma.methods.formula_refinement import aligned_masks, refine_for_formula

b = benchmarks.get("random_linear_lahijanian")
cells = core.AdaptiveBoxPartition(ddma.RectangularPartition.uniform([-2, -2], [2, 2], [4, 4]))
sets = aligned_masks(
    cells,
    {
        "obs": [v for k, v in b.spec.sets.items() if k.startswith("obs")],
        "des": [v for k, v in b.spec.sets.items() if k.startswith("des")],
    },
)
none = core.FinitePointPartition([[0.0]])  # an input without effect, since one is needed
f = core.LinearSystem([[0.4, 0.1], [0.0, 0.5]], np.zeros((2, 1)), b.sets["X"], none.set)
system = core.StochasticSystem.from_nominal(f, b.system.law)

r = refine_for_formula(system, cells, none, "P>=0.9 [!obs U des]", sets, per_round=10)
r.volume(r.result.yes), r.volume(r.result.no)  # areas out of 16
r.result.lower[r.cells.index_of(np.array([0.5, 1.5]))]
```

With `controller=True` it looks for a controller that makes the probability large
(Sec. VII of the source); `r.result.controller.choose(x, t)` gives its input.

Formulas use the syntax of PRISM: `!`, `&`, `|`, `=>`, `P<0.05 [X obs]`, `P>=0.9 [a U b]`,
`U<=k`, `F`. They can be nested.

## What differs from the source

| Source | ddma |
|---|---|
| cells are convex polytopes, cut along the sets that lead to a neighbour with probability 1 or 0, else triangulated | boxes, halved along the longest side |
| undecided states count as violating an inner formula | they count as undecided, with the lower number for the surely and the upper one for the possibly satisfying states (R-0108, item 1) |
| cells that violate the formula are never chosen for a split (they may be cut as neighbours) | they may be (R-0108, item 3) |
| split: the cell visited from the worst undecided cell with the widest transition interval | the same with `rule="source"`; the default `"influence"` takes the cells that contribute most to the gaps (a heuristic of ddma) |
| one cell per round | `per_round` cells |
| numbers of the last partition | when checking a formula, the better number of all rounds |
| in synthesis, the upper number of the controller found | that one (`own_upper`) and one for every controller (`upper`) |

## Reproduction

The first partition gives the published answers in all 16 cells (Figs. 4(b), 4(c) and 6(a)), and
the numbers of Examples 3, 4 and 6 are equal.

The final pictures (Figs. 5(a) to 5(c) and 6(b)) were read from the paper at 200 × 200 points
(`reproductions/data/tac2015_lahijanian_figures.npz`). Areas out of 16; "opposite" is the area
where one says satisfied and the other violated:

| | cells | satisfied | violated | undecided | opposite |
|---|---|---|---|---|---|
| Spec. 1, $P_{<0.05}[\mathcal X\, obs]$, printed | 310 | 3.24 | 12.30 | 0.30 | |
| ddma | 244 | 3.03 | 12.04 | 0.93 | 0.07 |
| Spec. 2, $P_{\ge 0.9}[\neg obs\, \mathcal U\, des]$, printed | 1163 | 3.77 | 11.86 | 0.22 | |
| ddma, rule of the source | 630 | 3.80 | 11.77 | 0.44 | 0.02 |
| ddma, own rule | 442 | 3.80 | 11.78 | 0.42 | 0.01 |
| Spec. 3, $P_{\ge 0.9}[(\neg obs \wedge P_{<0.05}[\mathcal X\, obs])\, \mathcal U\, des]$, printed | 1163 | 2.67 | 13.08 | 0.11 | |
| ddma, as in the source | 507 | 2.55 | 13.34 | 0.11 | 0.14 |
| ddma, three answers | 1516 | 2.44 | 12.58 | 0.98 | 0.03 |
| Case Study 2, best of three modes, printed | 4489 | 9.38 | 6.36 | 0.01 | |
| ddma | 1044 | 8.95 | 6.18 | 0.87 | 0.15 |

ddma stops when every undecided cell has a gap of at most 0.05, as the source does, so an area
stays undecided near the border; with fewer cells it is larger.

- **Case Study 1, specification 1.** ddma's answers were compared with the exact probability at
  40,000 points: none is wrong.
- **Specification 3, as in the source.** Undecided inner answers are read as violated. On ddma's 442
  cells for specification 2 the widest gap is 0.354; after more splits, 507 cells, it is 0.049. The source
  reports a gap below 0.05 on its 1163 cells for specification 2. This reading calls an
  area of 0.14 "violated" that the paper prints as satisfied.
- **Specification 3 with three answers.** The gap cannot close (R-0108, item 3), so the run is stopped
  after 1500 splits. No answer contradicts the paper's "satisfied".
- **Leaving the square.** The table for Case Study 2 uses `(!obs & inside) U des`, where `inside` is the
  square: a run that leaves it has failed. With `!obs U des` ddma allows that it comes back, so
  the upper numbers are larger.
- **Case Study 2.** Where the paper prints "violated" and ddma "satisfied" (0.11 of 16), 2000
  simulated runs from each of four such points reach a destination with frequencies between 0.922 and 0.982, above
  ddma's guaranteed 0.910 to 0.937.

## Known issues

- **Undecided inner formulas** (Sec. V). The source reads them as violated "to provide a guarantee of
  satisfaction", calls this conservative and leaves the full treatment for future work. For
  answers "satisfied" of $\ge$, $>$ without negation it is. For answers "violated", for $<$ and $\le$, and under a
  negation it is not: examples with numbers are in R-0108, item 1.
- **"Finite number of iterations"** (Sec. VI-A2, refinement). The rule never chooses a cell that
  violates the formula, although the gap can come from such cells alone (R-0108, item 3).
- **"Finite number of iterations"** (Sec. V-B3, value iteration for $\mathcal U$ without a limit). False
  in general: with probability 0.5 to stay and 0.5 to reach the goal the value after $k$ steps is
  $1 - 0.5^k$, never 1. An upper number from a stopped iteration can be too small. ddma uses checked
  bounds ([R-0095](../theory/R-0095.md)).
- **"The refinement algorithm monotonically decreases the transition probability intervals"**
  (Sec. VI-A2). Not in general, as Dutreix and Coogan
  note (`dutreix2021specification`, Sec. VI): after a split the upper
  bounds of the two halves can add up to more than the upper bound of the whole cell.
- **The square of Case Study 2 is not invariant.** Eq. (1) assumes that the state stays inside. Mode
  2 leads from $(2, 2)$ to $x_1 = 2.2$, mode 3 to $x_2 = 2.4$ with the largest noise. The source does not say
  how it counts a run that leaves.
- **Small wrong places in Fig. 5(a).** At $x = (0.87, 0.79)$ the picture says "violated", but the
  probability of hitting an obstacle in the next step is 0.003, far below 0.05. At 125 of the
  40,000 points it says "satisfied" where the probability is between 0.05 and 0.078. Read from the
  picture, so points at the edge of a cell may be off by one pixel (0.02).
- **Several inputs without a controller.** With `controller=False` a cell where one controller satisfies the
  bound and another does not stays undecided, however small it is (R-0108, items 1 and 3). Use
  `controller=True` to look for one.
- **Not rounded outward.** The bounds are computed in floating point. A number within $10^{-12}$ per
  step of the threshold decides nothing; in a nested formula a wrong comparison could change the
  outer number by up to 1.

## Not reproduced

- The numbers of states and splits (310/88, 1163/371, 4489/609): they belong to polytopes.
- Run times (4.8 h, 51.4 h, 115 h + 253 h on a 2015 computer).
- A cross-check with IMPaCT or IntervalMDP.jl was not run. Instead the bounds are compared with all
  corner distributions of small models, and with exact probabilities on the linear system.
