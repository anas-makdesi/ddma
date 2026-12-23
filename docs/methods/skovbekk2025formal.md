# Verification of an unknown system from noisy data (Skovbekk et al. 2025)

**Source:** `skovbekk2025formal` (Skovbekk, Laurenti, Frew and Lahijanian, "Formal Verification of Unknown Dynamical Systems
via Gaussian Process Regression", IEEE TAC 70(8), 2025, 4960-4975), read in full as arXiv:2201.00655, version 2, on 2026-12-23. Numbers
and equations below are those of version 2; the propositions, theorems and their proofs were compared with the journal version (copy of TU Delft) and are the same. Error bounds: `whitehouse2023sublinear`,
`chowdhury2017kernelized`. Theory register: [R-0124](../theory/R-0124.md).
**Code:** {mod}`ddma.numerics.gp_confidence` ({class}`~ddma.numerics.gp_confidence.ConfidentGaussianProcess`,
{func}`~ddma.numerics.gp_confidence.rkhs_approximation`), {mod}`ddma.methods.gp_verification`
({class}`~ddma.methods.gp_verification.LearnedMap`, {func}`~ddma.methods.gp_verification.learned_transitions`,
{func}`~ddma.methods.gp_verification.confidence_levels`); comparison recipe {mod}`ddma.methods.gp_verification_recipe`;
reproduction `reproductions/tac2025_skovbekk.py`; tests `tests/test_gp_confidence.py`, `tests/test_gp_verification.py`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.gp_verification.safety`).

## System class

$x^+ = f(x, a)$ with finitely many actions and $f$ unknown. The state is measured with random errors, and the actions are chosen
from the measurements by an unknown rule. The data are pairs $(x, a)$ with $f(x, a) + v$, $v$ random with mean 0 and tails no heavier than
those of a normal law with standard deviation $R$.

## Method

1. **Learn** each coordinate of $f(\cdot, a)$ by Gaussian process regression.
2. **Bound the error.** With probability $1 - \delta$ over the data, $|f - \mu| \le \beta \sigma$ at all points at once.
3. **Finite model.** The successors of a cell are the cells that contain a point of the learned range over the cell, widened by the error.
4. **Check** a formula of probabilistic computation tree logic (PCTL), such as "reach $D$ and until then avoid $O$", and sort the
   cells into yes, no and undecided.

**Example.** $x^+ = \begin{bmatrix} 0.4 & 0.1 \\ 0 & 0.5 \end{bmatrix} x$ on $[-1, 1]^2$ with errors of standard deviation 0.01 and
1024 cells. From 500 data, 351 cells are proven to satisfy "avoid $O$ until $D$", 478 to violate it, and 195 stay open. With $f$ known it is 414, 567
and 43.

## What ddma does differently

- **One confidence in place of a probability per step.** The source turns "the learning error is small with probability $p$" into "this
  transition has probability $p$" and multiplies over the steps. But $f$ is one fixed function: if it is far from the learned one at a point, it is
  so each time a run comes there. The product is no lower bound. In R-0124, item 5, a cell gets 0.96 although the answer is wrong for
  20 % of the data sets, and in a second example the bound tends to 1 for an event that never happens. (These small examples use the exact law of the
  error; they refute the theorems, not the figures of the source.) ddma uses one event of probability $1 - \delta$ on which all errors at all points are bounded. On it every
  answer holds for sure and for any number of steps. The threshold $p$ in a formula then plays no role for this noise-free system.
- **The norm bound $B$ is an assumption.** Prop. 2, which computes one, is false.
- **A misfit $\zeta$.** Linear maps and polynomials have no finite norm for the squared exponential kernel, so no $B$ is true for the source's examples.
  It is enough that $f$ is within $\zeta$ of a function with norm at most $B$.
- **A sharper error bound**, with the computed determinant in place of its largest possible value and any regulariser. The source needs
  $\sigma^2 = 1 + 2/T$, ten thousand times the variance of its measurement errors.
- **Range over a cell** from the learned function and its derivatives at the centre, in place of branch and bound.
- **Leaving the box.** From outside a run may come back. Write `inside` into the formula to forbid it. A set that reaches out of the box
  counts as possible outside, so it never gives a wrong answer.

## Guarantee

With confidence $1 - \delta$: every state of a cell in "yes" satisfies the formula and no state of a cell in "no" does, whatever chooses the
actions. It is conditional on $B$, $\zeta$ and $R$, and on a regulariser that was not fitted to the observed values. The errors of different coordinates may
depend on each other. Floating point, not outward rounded.

"No" needs that all choices of actions violate the formula, as in {func}`~ddma.synthesis.pctl.check_formula`. The two-mode example of the source counts a cell as
"no" when some choice does; the reproduction script computes that set from the same transitions.

## Complexity

Regression $O(T^3)$ per coordinate and action, $O(T^2)$ per cell; the finite model has as many transitions as cells meet the boxes. The full
nonlinear example (2000 data, 16,384 cells) takes about half a minute.

## Comparison harness

`ddma.gp_verification.safety` learns the whole map as a function of $(x, u)$ from 300 transitions and chooses inputs on the resulting grid
(the source only verifies). These entries have no measurement error, so the confidence is 1. Safe-set fraction, larger is better, quick
preset (20 cells per axis):

| method | told | data | `acc2d_l4dc` | `jet_engine_lavaei` |
|---|---|---|---|---|
| `ddma.gp_verification.safety` | norm bound and misfit | 300 | 0.854 | 0 |
| `ddma.gp_abstraction.safety` | affine part, norm bound | 300 | 0.905 | 0.144 |
| `ddma.symbolic.bounded_derivatives` | derivative bounds | 2000 | 0.895 | 0 |

Learning everything costs little on the first entry. On the jet engine one step moves the state by much less than a cell, and any error in the known
part $x_1$ is then too much.

## Reproduction (`reproductions/tac2025_skovbekk.py`)

The source prints pictures, not counts. The counts below were read off its pixels. Its values of $B$ are not printed; ddma computes true ones
from the known $f$, without a safety factor. The regulariser was set by hand per experiment: $\sigma$ is the standard deviation of the errors in Figs. 2 and 3,
twice that in Figs. 4 and 5, 0.2 times and once for the two coordinates of Fig. 7. Confidence 0.95. In Figs. 2 and 7 simulated runs from 20,000 random states contradict no answer.

| experiment | source, yes / no / undecided | ddma |
|---|---|---|
| Fig. 2, $f$ known | 422 / 583 / 19 | 414 / 567 / 43 |
| 100 data | 198 / 328 / 498 | 280 / 413 / 331 |
| 500 data | 281 / 423 / 320 | 351 / 478 / 195 |
| 2000 data | 317 / 447 / 260 | 388 / 504 / 132 |
| Fig. 3, $f$ known, 1 step | 29 / 5 / 2 | 29 / 3 / 4 |
| 500 data, 1 step | 27 / 1 / 8 | 26 / 1 / 9 |
| 500 data, 5 steps | 26 / 1 / 9 | 26 / 1 / 9 |
| Fig. 5, two modes, 1 step | 820 / 27 / 177 | 779 / 24 / 221 |
| no time limit | 720 / 27 / 277 | 0 / 24 / 1000; with 4000 data per mode in place of 400: 747 / 58 / 219 |
| Fig. 7, nonlinear, 1 step (per cent) | 35.2 / 55.9 / 8.9 | 35.8 / 54.8 / 9.4 |
| 2 steps | 37.8 / 40.4 / 21.8 | 38.6 / 39.2 / 22.2 |
| 3 steps | 38.9 / 26.6 / 34.5 | 39.9 / 26.0 / 34.1 |
| no time limit | 40.1 / 7.1 / 52.8 | 41.6 / 6.2 / 52.2 |

So the corrected method decides about as much as the source reports, and more in Fig. 2, with a guarantee. The exception is the two-mode
system without a time limit: 400 data per mode are not enough to prove any cell. ddma's error bound is about 0.11 there, nearly a whole cell of 0.125.
Fig. 4 shows the same: with 200 data nearly nothing is proven for unlimited time, on any grid (the box of that example is not printed).

**Not reproduced:** the factors 48, 24, 16 in the width of the intervals, computation times, the comparison with barrier functions, and the Dubins car (100,000
data, 309,092 states, 35 hours; its controller, speed and time step are not printed). See "Not yet reproduced" in `docs/REPRODUCTION.md`.

## Known issues in the source

Prop. 2 is false; Thms. 1 and 2 take one error for many independent ones (major); Assumption 1 fails in every example whose map is printed; the margin of Prop. 4 is 0 as printed for
cells side by side. Details and counterexamples: R-0124.

## Related work

The 69 papers that OpenAlex lists as citing the source or its conference version (abstracts read on 2026-12-23) mention none of this.
