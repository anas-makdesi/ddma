# Splitting the cells that keep a temporal goal undecided (Dutreix and Coogan 2021)

**Source:** `dutreix2021specification` (Dutreix and Coogan, "Specification-guided verification and
abstraction refinement of mixed monotone stochastic systems", IEEE Transactions on Automatic
Control 66(7), 2021), read in arXiv version 2 (1903.02191v2) on 2026-12-22; the published version
was not seen. **Code:** {mod}`ddma.methods.goal_refinement`
({func}`~ddma.methods.goal_refinement.answer_goal`,
{func}`~ddma.methods.goal_refinement.split_scores`), with
{func}`~ddma.synthesis.stochastic.extreme_runs`; reproduction `reproductions/tac2021_dutreix.py`;
tests `tests/test_goal_refinement.py`.

Catalogue entry #31 of the abstraction-methods plan, wave 6, roadmap M4.8.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (once the rule for comparing methods whose answer is a probability is
  decided, wave 6, core thread 5).

## What it answers

A random system without inputs, a temporal goal given as a deterministic automaton, and a
probability $p$: from which states is the probability of the goal at least (or at most) $p$? The
answer is yes, no or undecided for every cell of a partition.

1. The cells become the states of an interval Markov chain: a lower and an upper bound on the
   probability of each move (Sec. IV; {func}`~ddma.core.interval_abstraction`).
2. Every cell gets the smallest and the largest probability of the goal over all chains inside the
   bounds (Sec. V, Thm. 2; {func}`~ddma.synthesis.random_goals.automaton_bounds`). If both are on
   the same side of $p$, the cell is answered.
3. While the undecided cells fill too much of the domain, the cells that keep the two numbers
   apart are cut in half, and the rounds go on (Sec. VI, Alg. 3).

```python
import ddma
from ddma import core
from ddma.benchmarks import bistable_switch as switch
from ddma.methods.goal_refinement import answer_goal

first = ddma.RectangularPartition.uniform([0, 0], [4, 4], [4, 4])
idle = core.FinitePointPartition([[0.0]])  # an input without effect
automaton, sets, compare, p = switch.goal(2, first)
answer = answer_goal(switch.system(idle_input=True), first, idle, automaton, sets, compare, p)
answer.finished, answer.partition.n_cells
answer.at([[0.5, 0.5], [3.5, 3.5]])  # 1 yes, 0 no, -1 undecided
```

The answers hold for the real system in every round, whatever cells were split
([R-0096](../theory/R-0096.md), items 4 and 10; [R-0103](../theory/R-0103.md) for the bounds). The
choice of the cells only decides how fast the undecided part shrinks.

## Which cells are split

Take the chain of the adversary that helps the goal most, and follow its paths from every undecided
cell. A path with probability $P$ that ends in state $z$ adds
$P\,(\overline p(z) - \underline p(z))$ to the cell of $z$. If the adversary can bring the run from
$z$ for certain into a set where it circles for ever, the amount goes to the cells of that set with a
move that can be switched off (lower bound 0), because these can break the set. Cells with more than
10 % of the highest score are halved along their longest edge.

What ddma decided where the source is silent or was changed:

| Point | Source | ddma |
|---|---|---|
| Label of the first state | the text skips it (Sec. III, Def. 7), but Fig. 7 (top) is only obtained when it is read | read |
| Probability at which a path is dropped | a threshold $p_{stop}$, value not printed | `path_stop=0.01` |
| Sets that no adversary can break | a path ends there too, and there is no cell to give the amount to | the states are treated like any other on the way |
| Cells that lie only partly in a set of the goal | do not occur | count as cells with a move that can be switched off |
| A bound equal to $p$ | for $\ge$, a cell with lower bound below $p$ and upper bound equal to $p$ counts as decided | undecided, since the probability may be $p$ or less |
| Several equally helpful adversaries | not discussed | one of them; the number of cells depends on it |
| A split that makes a bound worse | possible, each round stands alone | `keep=True` keeps the better bound of all rounds; `keep=False` is the source's rule |
| Dynamics and noise | mixed monotone, symmetric noise with one peak | any system with bounds on its landing probabilities ({class}`~ddma.core.LandingRanges`) |

`choose="undecided"` is the authors' earlier rule: split every undecided cell.

## Reproduction

The case study is the switch of eq. (17) on $[0, 4]^2$
({mod}`ddma.benchmarks.bistable_switch`), with two goals:

- goal 1: $\mathbb P[G((\neg A \wedge XA) \to (XXA \wedge XXXA))] \ge 0.8$, stop at 13 % undecided;
- goal 2: $\mathbb P[(FG\,A \to F\,B) \wedge (F\,C \to G\,\neg B)] \le 0.9$, stop at 10 % undecided.

| | Source | ddma |
|---|---|---|
| First pictures, 16 cells (Figs. 6 and 7, top) | drawn | the same in all 16 cells, both goals |
| Goal 1, rounds and cells at the stop | 12 rounds, 3531 cells | 13 rounds, 4804 cells; after 12 rounds 3067 cells and 13.2 % |
| Goal 2, rounds and cells at the stop | 13 rounds, 4845 cells | 10 rounds, 975 cells |
| Goal 1, every undecided cell split | 21.37 % after 11 rounds | 26.3 % after 9 rounds with 2561 cells (23.7 % after 11 with 8733, not in the script) |
| Final pictures (Figs. 6 and 7, bottom) | drawn | same regions; nowhere does one say yes and the other no |
| Run time | 1 h 56 min and 3 h 15 min | about 100 s and 5 s |

The source prints neither $p_{stop}$ nor how it chooses between equally helpful adversaries, and both
change the counts. For goal 1 (not in the script): with `path_stop=0.001` 2681 cells and 14.3 % after
12 rounds; with another choice between equal adversaries, tried during development, 3231 cells and
12.7 % after 15 rounds. Whether this also explains the factor of five for goal 2 is not known.

As a check that does not use the source, 2000 simulated runs from each of 150 random states per goal
never leave the bounds by more than 5 standard errors.

## Known issues

- **The undecided part need not tend to zero.** Sec. VI argues that the errors of the transition bounds
  vanish with the cell size, so that the undecided volume tends to zero. The first does not give the
  second when the goal has no time limit. Example on $D = [0, 1.2]$:
  $x^+ = F(x) + \varsigma$ with $F(x) = 0.9 - 2(x - 0.6)^2$ and Gaussian noise (standard deviation 0.05)
  cut off to $[-0.1, 0.1]$. Since $F$ lies in $[0.18, 0.9]$, the run stays in $[0, 1]$ for ever, with
  probability 1. The decomposition function of the source's Prop. 1,
  $g(x, y) = 0.18 - 2y^2 + 2.4x$ (cut off to $[0.1, 1.1]$), bounds $F$ on a cell of width $h$ around 0.6 by
  $0.9 + 2.4h - h^2/2$. This is above 0.9 for every small $h$, so the model allows a small chance of
  leaving from there. The run can come back to this cell again and again, and over infinite time the
  chance adds up to 1: the lower bound of "stay in $[0, 1]$" is 0 on 24, 96 and 384 cells, the upper
  bound is 1, and all of $[0, 1]$ stays undecided. This example is ddma's own (elementary;
  `test_the_undecided_part_need_not_vanish`). The follow-up `dutreix2022abstraction` (Sec. 4.3.3)
  says that convergence is only conjectured. The theorems and the answers are not affected, only the
  promise that the rounds end; ddma stops at `max_rounds` or `max_cells` and says so in `finished`.
  Related published results: `gracia2026optimality`, Thm. 4, shows for reach-avoid goals that the bounds
  need not become tight, already for one step, when the disturbance is cut into finitely many parts. For
  safety over finitely many steps the bounds do converge (`laurenti2026unifying`, Thm. 4).
- **More rounds can make a bound worse** (Sec. VI of the source; example on R-0096).

## Not reproduced

- The exact numbers of cells and rounds, the 21.37 % and the run times (table above).
- The [authors' code](https://github.com/gtfactslab/TACStochasticVerification) is public (link in Sec. VI
  of the source), but was not looked at.
- Choosing inputs: the source has none; its follow-up `dutreix2022abstraction` does.
