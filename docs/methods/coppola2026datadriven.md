# Abstraction from randomly explored runs (Coppola, Peruffo, Mazo 2026)

**Source:** `coppola2026datadriven` (Automatica 191, 113129), read in full as arXiv:2402.10668v2 on
2026-12-22; numbers of theorems and sections are those of that version.
**Code:** {mod}`ddma.methods.random_exploration`; reproduction
`reproductions/automatica2026_coppola.py` (roadmap M2.20, wave 7).
**Theory:** {doc}`R-0105 </theory/R-0105>`.

## Status

- MATLAB: planned (the relation kind is in the shared table; its checks and the method are
  Python only).
- Comparison: registered (`ddma.random_exploration.reach`), entries without disturbance and with few
  inputs.

## Idea

The system is deterministic and can only be simulated. Its inputs and outputs are finite: the
outputs can be the cells of a coarse grid. Draw many runs of $H$ moves with random starts and random inputs, and record the
outputs. Every piece of $\ell + 2$ outputs with the inputs between them is a *word*. The abstraction
remembers the last $\ell + 1$ outputs and $\ell$ inputs, and moves as the words it has seen.
Nothing is assumed about $f$ but that it is measurable.

## What it is worth

| question | answer |
|---|---|
| a new run with random start and random inputs | shows an unseen word with probability at most $\epsilon$ (Lemma 17) |
| a random start, **any** controller, $m \le H$ moves | leaves the abstraction with probability at most $\epsilon \lvert U \rvert^m$ (Prop. 19 for $m = H$) |
| more than $H$ moves | needs a bound on how preimages grow, or runs that settle on one output; both statements of the source needed a correction |
| one given start state | nothing |

$\epsilon$ depends on the *complexity*: how few of the runs already show every word. All of
this holds with confidence $1 - \beta$ over the runs. Unlike a relation sampled cell by cell
({doc}`devonport2021symbolic`), one draw covers a whole run, so the statement is about real runs
of several moves. The price is the factor $|U|^m$: with 27 inputs and 5 moves no realistic number of
runs gives a bound below 1.

## Two corrections

The source extends its guarantee past the sampled $H$ moves in two ways, and both
statements are false as printed (R-0105 has the counterexamples and proofs; the corrected ones are new
and unproven outside ddma).

- **Prop. 24** bounds the growth of the failure probability for maps whose preimages grow at most
  by a known factor. It counts $H + 1$ new words per run where $H - \ell$ start at different times. On a
  disc that turns by 36 degrees per step it allows 20 % of the starts to fail within 3 moves; 30 %
  do. {func}`~ddma.methods.random_exploration.longer_run_factor` uses $H - \ell$ and gives 30 %.
- **Prop. 27** says that, once every run has settled on one output after $k \le H$ moves, the guarantee
  holds for ever. For $x^+ = x / 10$ half of the starts can fail within 1 move and all of them within 2 (the
  data are two runs of 2 moves).
  {meth}`~ddma.methods.random_exploration.ExplorationAbstraction.with_settled_output` adds the few
  words that follow from settling; then the bound at $k$ holds for every length.

## Choices of ddma

- The complexity is that of a greedy cover, an upper bound (Remark 15 of the source).
- A run that leaves the state set ends in a state that is always avoided. The source sends such
  runs to an absorbing state with its own output.
- A controller that needs $m < H$ moves gets $\epsilon |U|^m$ instead of $\epsilon |U|^H$.
- {class}`~ddma.methods.random_exploration.ExplorationReachController` keeps only starts it
  wins within the moves the data can prove, and states its probability for a start drawn among those.

## Example of the source: mountain car

The entry `mountain_car` of {mod}`ddma.benchmarks`: 6 position regions as outputs, 2 inputs held for 50
steps, $H = 5$, $\ell = 2$, $N = 10^6$,
{download}`expected output <../../reproductions/expected/automatica2026_coppola.txt>`:

| | source | ddma |
|---|---|---|
| sequences | 1,283 | 1,291 without those cut off by the start, 1,694 with them |
| complexity | 633 | 680 |
| $\epsilon$ | $7.49 \cdot 10^{-4}$ | $7.99 \cdot 10^{-4}$ |
| failure bound for 5 moves | $2.40 \cdot 10^{-2}$ | $2.56 \cdot 10^{-2}$ |
| starts won within 250 steps | all | all |

The dynamics, the inputs and the random numbers are not printed, so exact equality is not expected.
None of $10^6$ new starts missed the goal.

**Not reproduced:**

- *Two-stage design* (Q-learning, then the closed loop checked with $\ell = 100$): the source has a
  bound of $1.43 \cdot 10^{-2}$ and needs 39.3 steps less than the design above on average; ddma gets
  $3.07 \cdot 10^{-2}$ and 24.7. Discount, episode length, inputs, and the outputs and horizon
  of the check are not stated. The abstraction is a detour here: the same 950,000 runs without a
  failure prove $7.3 \cdot 10^{-6}$ directly (R-0105).
- *Linear system*: 342 sequences and $\epsilon = 1.51 \cdot 10^{-4}$ for $\ell = 2$; ddma counts
  1,292 (903 without those cut off) and $3.91 \cdot 10^{-4}$. With $\ell = 1$ ddma gets 389 (301) and
  $1.42 \cdot 10^{-4}$, so the printed numbers look like those of a shorter memory. The settling
  time (5) and the factor 11.4 agree.

## Comparison on the mountain car

Full preset (2026-12-22), share of the starts won. Nobody declares derivative bounds for the held map, so
only methods that need no model run here.

| method | uses | states won | guarantee | samples |
|---|---|---|---|---|
| `ddma.random_exploration.reach` | runs of 5 moves | 100 % | a random start succeeds with probability at least 0.974 | 5,000,000 |
| `ddma.pac_abstraction.reach` | one-step samples per cell | 100 % | one move from a random state of a cell; none for real runs of several moves | 4,491,648 |
| `ddma.symbolic.bounded_derivatives.estimated.reach` | data, estimated derivative bounds | 5.5 % (the target only) | every state, if the estimated bounds hold | 100,640 |
| `ddma.symbolic.bounded_derivatives.estimated.jacobian_box.reach` | the same, another estimator | 10.7 %, but 22 % of the checked runs fail | every state, if the estimated bounds hold: here they do not | 100,640 |

The probabilities mean different things, so the table does not rank them.

