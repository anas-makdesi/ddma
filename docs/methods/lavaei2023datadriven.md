# Bisimulation functions from sampled data (Lavaei and Frazzoli 2023)

**Source:** `lavaei2023datadriven` (Lavaei and Frazzoli, "Data-driven synthesis of symbolic
abstractions with guaranteed confidence", IEEE L-CSS 7, 2023, pp. 253-258), read in full in the
arXiv version 2206.09397 on 2026-12-22; the journal version was not opened. Theory register:
[R-0091](../theory/R-0091.md).
**Code:** {mod}`ddma.methods.sampled_bisimulation`
({func}`~ddma.methods.sampled_bisimulation.build_sampled_model`,
{func}`~ddma.methods.sampled_bisimulation.safety_controller`, and the source's own formulas
{func}`~ddma.methods.sampled_bisimulation.source_sample_size`,
{func}`~ddma.methods.sampled_bisimulation.source_program`,
{func}`~ddma.methods.sampled_bisimulation.check_source_certificate`); comparison recipes
{mod}`ddma.methods.sampled_bisimulation_recipe`; benchmarks `dc_motor_lavaei`,
`jet_engine_lavaei`; reproduction `reproductions/lcss2023_lavaei.py`; tests
`tests/test_sampled_bisimulation.py`.

Catalogue entry #40 of the abstraction-methods plan, wave 7, roadmap M2.19.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.sampled_bisimulation.grid.safety`, `ddma.sampled_bisimulation.iid.safety`).

## Problem

A deterministic system $x^+ = f(x, u)$ with finitely many inputs and unknown $f$, which can be run
from chosen states. Its symbolic model steps each cell centre once per input and rounds the
successor to the centre of its cell. How far apart can the system and the symbolic model drift
under the same inputs?

## The source's method

1. An **alternating bisimulation function** $V(x, \hat x)$ is large when $x$ and $\hat x$ are far
   apart, $\sigma \|x - \hat x\|^2 \le V$ (3.1), and stays below a level $\rho$ along both systems,
   $V(f(x, \nu), \hat f(\hat x, \nu)) \le \max\{\gamma V(x, \hat x), \rho\}$ (3.2). Then $\{V \le
   \rho\}$ is an approximate alternating bisimulation relation with precision $\sqrt{\rho / \sigma}$
   (Thm. 3.3).
2. The coefficients of $V$ are found by a linear program with the constraints at $N$ random states
   and a slack $\mu$ (4.3).
3. If $\mu \le -\varepsilon$ and $N$ is at least the bound (5.1), the conditions hold at every state
   with confidence $1 - \beta$ (Thm. 5.1). The bound needs a Lipschitz constant of the constraints
   (Lemmas 5.4, 5.6).

## What ddma builds, and why it differs

The source's two printed certificates do not satisfy its own conditions (next section), so ddma
does not copy its set-up. It keeps the idea and changes four things (all in
[R-0091](../theory/R-0091.md)):

- $V = (x - c_q)^\top P (x - c_q)$ with $P \succeq I$ and **no constant term**. A constant term lifts
  $V$ everywhere, and with it the smallest level that any pair can reach. The condition (3.1)
  then holds by construction and needs no samples.
- The **margin is part of the program**: the inequality is asked at the samples with room
  $L_\varphi r$, where $r$ is the distance the samples leave open. Fewer samples only make the
  relation coarser, never invalid (with very few random samples ddma refuses).
- The program minimises the level $\rho$ and requires that **every state is related to its own
  cell**, so the relation is never empty.
- Samples can lie on a **grid**. Then no confidence is needed. With random samples the confidence is
  shared between all values of $(\gamma, \bar p)$ that are tried, and the probability of a ball at a
  corner of the state set is used (`lavaei2023symbolic`, Lemma 5.2).

Limits: no disturbance; the Lipschitz constant $L_f$ of $f$ is given, not estimated; the
inequality is asked for all pairs of states and cells, so a small precision needs a system whose
trajectories approach each other (incremental stability; `ajeleye2024compositional` makes the same
remark about the source). For precision $\varepsilon$ the number of samples grows as
$\varepsilon^{-2 n_x}$, since the margin has the size of $\varepsilon^2$.

## Reproduction (`reproductions/lcss2023_lavaei.py`)

Both case studies of Sec. 6: keep a DC motor and a jet engine compressor in $[-0.5, 0.5]^2$.

| | source | recomputed |
|---|---|---|
| DC motor, $N$ | 156,052 | 156,052 with **two** values of $\tilde\gamma$ in (5.1); 163,652 with the three the source uses |
| jet engine, $N$ | 1,100,794 | 1,100,794 with two values and constant 1.9 twice; 1,197,941 with the three printed constants |
| DC motor, optimal $\mu$ | $-0.014$ | at least $-0.0088$ for every $V$ of the source's form |
| jet engine, optimal $\mu$ | $-0.007$ | at least $-0.0059$ |
| DC motor, precision | 0.37 | empty relation; ddma's relation: 0.056 with 6,400 grid samples per input (certain), 0.10 with 6,400 random ones (99 %) |
| jet engine, precision | 0.35 | empty relation; ddma's relation: 1.39, about the diameter of the state set |
| Fig. 1, DC motor | stays in the set | ddma's controller stays in the set |
| Fig. 3, $N$ over $\varepsilon$, $\beta$ | decreasing in both | same |

Not reproduced (also in `docs/REPRODUCTION.md`): the printed coefficients and values of $\mu$, which
cannot occur; the Lipschitz constants 1.55 and 1.8 to 2.02 (the source does not print all the bounds
it used; with $\lambda_{\min}(P) = 0$ and tight bounds on $f$, Lemmas 5.4 and 5.6 give the smaller
1.13 and 1.52 at $\tilde\gamma = 0.3$); Fig. 2, for which no useful relation exists.

## Known issues in the source

- **The printed relations are empty.** Both printed functions have the constant term 0.2, so $V \ge
  0.2$ for every pair, while the relation is $\{V \le 0.021\}$ (DC motor) and $\{V \le 0.012\}$ (jet
  engine). No state is related to any cell.
- **They violate the condition they were fitted for** ((4.2), $\varphi_2 \le 0$). For a pair with $x$
  near $\hat x$ the DC motor at $\tilde\gamma = 0.3$ reads $0.2 - 0.3 \cdot 0.2 - 0.015 = 0.125 \le 0$.
  It fails at every sampled triple of state, cell and input, for all three values of
  $\tilde\gamma$ and both systems. The definition itself, (3.2) with the printed $\gamma$ and $\rho$,
  fails too: at about half of the triples for the DC motor and at all of them for the jet engine.
- **The printed optimal values are impossible.** Take one sampled state near the centre of its own
  cell. $V$ is almost the same before and after the step, so $\mu \ge -\tilde\rho / (2 -
  \tilde\gamma)$ up to the fifth digit, for every $V$ of the source's form with its coefficients in
  $[-0.2, 0.2]$ (R-0091, item 6): $-0.0088$ and $-0.0059$ at best, while Thm. 5.1 needs $-0.013$ and
  $-0.006$. A larger $\tilde\rho$ would make the condition possible.
- **The jet engine's symbolic model never moves.** With cells of side 0.05
  one step moves the state by less than half a cell, so every cell is its own successor under every input, and the symbolic model calls every
  controller safe. From $(-0.499, 0.499)$ every input leaves the set in one step.
- **(5.1) uses the wrong ball.** It takes $(\varepsilon / L)^n$ as the smallest probability of a
  ball of radius $\varepsilon / L$. That is right for a square ball (maximum norm), but the Lipschitz
  constants are Euclidean; a round ball at a corner of the unit square has $\pi / 4$ of it. The first author's later
  paper has the right factor (`lavaei2023symbolic`, Lemma 5.2). With this factor alone the DC motor
  needs 208,369 samples.
- **(5.1) leaves out one unknown.** The slack $\mu$ is a variable of the program too
  (`mohajerinesfahani2015performance`, (3); `samari2026datadriven`, Thm. 2 has $v + 1$), so there are 5
  unknowns, not 4: 187,075 and 1,372,845 samples, or 238,193 and 1,747,961 with the ball factor.
- **The same emptiness in the follow-up** (`lavaei2023symbolic`): $V = 0.2 d^4 + 0.17 d^2 + 18$ with
  the relation $\{V \le 0.4051\}$.

The first four points concern the case studies only; the points about (5.1) change the number of
samples in Thm. 5.1. ddma's version uses the corrected count.

## Comparison harness

Task invariant_set, entries without disturbance, with a bounded state set of up to three
dimensions and Jacobian bounds (they give $L_f$). Both entries run the step from chosen states
(access: simulator). Safe-set fraction, quick preset:

| entry | grid samples | random samples | `ddma.symbolic.bounded_derivatives` (data) | `ddma.jacobian_image.safety` (model) |
|---|---|---|---|---|
| `dc_motor_lavaei` | 96.6 % | 84.7 % | 100 % | 100 % |
| `jet_engine_lavaei` | 0 % | 0 % | 0 % (18.7 % with 10,000 transitions) | 18.7 % |
| `acc2d_l4dc`, `dcdc_boost`, `lotka_volterra_2d`, `lotka_volterra_2d_euler` | 0 % | 0 % | see the comparison | see the comparison |

The bounded-derivative methods use the same knowledge (bounds on the derivatives) entry by entry
and per cell, not as one number, and they need no contraction. What the bisimulation function
gives in return is a two-sided relation: when no controller exists for the symbolic model with
the safe set widened by the precision, none exists for the system (when the symbolic inputs are
all inputs).
