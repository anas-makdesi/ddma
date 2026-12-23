# Temporal goals met with probability 1 (Majumdar, Mallik, Schmuck and Soudjani 2024)

**Source:** `majumdar2024symbolic` (Majumdar, Mallik, Schmuck and Soudjani, "Symbolic control for stochastic
systems via finite parity games", Nonlinear Analysis: Hybrid Systems 51, 101430, 2024), read in arXiv
version 3 (2101.00834v3) and compared with the journal text on 2026-12-23 (same statements, proofs and
table). **Code:** {mod}`ddma.methods.support_games`
({func}`~ddma.methods.support_games.almost_sure_control`), with the solver
{func}`ddma.synthesis.almost_sure.almost_sure`; theory page [R-0130](../theory/R-0130.md); reproduction
`reproductions/nahs2024_majumdar.py`; tests `tests/test_support_games.py`, `tests/test_almost_sure.py`.

Catalogue entry #125 of the abstraction-methods plan, wave 9, roadmap M4.18.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (once the rule for comparing methods whose answer is a probability is
  decided).

## What it answers

A random system $x^+ = f(x, u, \varsigma)$ and a temporal goal without a time limit: from which states can
a controller meet the goal with probability 1, and how? Only the set of values that the noise can take is
used. The answer is the same for every noise with this set of values, so its probabilities need not
be known.

1. **Abstraction.** For each cell and input there are cells that *may* be next, and cells that *must* be
   possible: every state of the cell reaches them with a probability of at least some $\epsilon > 0$.
2. **Game.** An opponent picks the state in the cell, chance picks the noise. An opponent can avoid a *may*
   cell for ever, but not a *must* cell. The cells won are the **inner set**: the goal is met with
   probability 1.
3. **Outer set.** If the opponent helps, the game gives the cells where the goal may be possible with probability 1. From
   all other cells every controller fails with a positive probability (leaving the grid counts as failure). The area between the two sets is the
   *approximation error* of the source.

```python
import ddma
from ddma.benchmarks import bistable_switch as switch
from ddma.core import FinitePointPartition
from ddma.methods.support_games import almost_sure_control

system = switch.controlled()
cells = ddma.RectangularPartition.uniform([0, 0], [4, 4], [32, 32])
inputs = FinitePointPartition(system.input_space.points)
automaton, sets = switch.controlled_goal(2, cells)
result = almost_sure_control(system, cells, inputs, automaton, sets)
result.volumes(), result.error  # (4.72, 6.77), 2.05
u, memory = result.choose([0.5, 3.5])  # the memory starts at 0
```

The noise must be able to take every value of a box: independent coordinates, or a Gaussian of full rank, cut
off or not. The system needs a box around its successors without noise. For other models the solver takes the
two sets from any finite random model (`ListedSupport.of`).

## Which solver to use

{func}`~ddma.synthesis.random_goals.automaton_bounds` answers more: a lower and an upper bound on the
probability in every cell, also between 0 and 1 (the second step of the source, reaching the inner set
with the largest probability, is included). It needs the probabilities of the noise. This method needs none and computes with
sets only. On the source's example:

- *Exactly 1 or nearly 1.* For cells of size 1/4 both give the same inner set. For cells of size 1/16 and goal 2, about 60 cells
  outside the inner set have a lower bound within $10^{-6}$ of 1, some within $10^{-9}$. Numbers do not show that these are below
  1; the sets do.
- *Cost.* 4096 cells, both goals: about 5 s and 90 MB here, about 50 s and 370 MB there (one machine).
- *Outer set.* It can be larger here, because the method does not know how likely a cell is left
  ([R-0130](../theory/R-0130.md), Limits): for goal 2 and cells of size 1/4 34 cells more, for 1/8 and 1/16 none.

## Where ddma departs from the source

| Point | Source | ddma |
|---|---|---|
| *Must* cells | for noise added to the state, cells that overlap the points that all states of a cell can reach; its condition for general systems (Sec. 4.2) is wider | cells that each state can reach, with a different noise value if necessary; always at least as many ([R-0130](../theory/R-0130.md), item 1) |
| Opponent and chance | states of their own in the game (Def. 4.2) | left out, as the source suggests (Sec. 4.4); the two operators read the sets directly |
| Goal | a priority per state of the product with the automaton | any acceptance condition, automaton and product handled by ddma |
| Cells cut by a set of the goal | not allowed | allowed; the opponent picks the value |
| Noise | bounded; computed for noise added to the state | also unbounded, scaled by the state, and with a worst-case disturbance beside it |
| Outer set | stated without proof for controllers without memory | proved for every controller with the given inputs |

## Reproduction

The example is the switch of Dutreix and Coogan with nine inputs, on $[0, 4]^2$
({mod}`ddma.benchmarks.bistable_switch`, `controlled`), with two goals:

- goal 1: $G((\neg A \wedge XA) \to (XXA \wedge XXXA))$: whoever enters $A$ stays for two more steps;
- goal 2: $(GF\,B \to F\,C) \wedge (F\,D \to G\,\neg C)$.

Approximation error (Table 1, column of the authors' tool Mascot-SDS):

| Cell size | goal 1, source | goal 1, ddma | goal 2, source | goal 2, ddma |
|---|---|---|---|---|
| 1/2 | 7.0 | 7.000 | 11.0 | 11.000 |
| 1/4 | 6.6 | 6.625 | 6.8 | 6.875 |
| 1/8 | 4.0 | 4.094 | 2.0 | 2.047 |
| 1/16 | 1.7 | 1.676 | 1.1 | 1.102 |
| 1/32 | 0.8 | 0.820 | 0.6 | 0.578 |

All ten agree up to the printed digit (some are cut, some rounded). With the source's formula for the *must* cells the
errors for cells of size 1/4 are 7.0 and 10.875, which are not the printed ones. The shapes of the inner and the outer set look like those of Fig. 5
(compared by eye).

100 of 100 simulated runs from the inner set met goal 2 (200 steps each).

## Known issues

The theorems of the source are correct. Smaller points, with examples on [R-0130](../theory/R-0130.md):

- the formula for the *must* cells is called the tightest, and is not;
- step 6 of the proof of Thm. 4.7 and the ranking function of eq. (20) miss cells without a *must* successor;
- eq. (11) needs a priority for the states of the opponent and of chance, which Def. 4.3 does not give;
- Fig. 3 counts priorities from 0 and eq. (2) from 1.

Refining the grid can also make the inner set smaller, when the new cells no longer fit the sets of the goal
(`nazeri2026topological` shows an example, and works without a grid).

## Not reproduced

- The run times and memory of Table 1 and Fig. 4. ddma needs about 25 s for the finest grid and goal 2 on a cloud machine; the
  source reports 45 min 39 s on a 2015 laptop. The machines differ, and so do the data structures.
- The columns of the other tool, StochasticSynthesis (`dutreix2022abstraction`), and its rounds of splitting cells. Its errors
  are smaller on some grids (3.4 against 6.8 for goal 2 and cells of size 1/4).
