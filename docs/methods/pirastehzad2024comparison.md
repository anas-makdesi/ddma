# Comparing linear systems by the energy of their inputs (Pirastehzad, van der Schaft and Besselink 2024)

**Source:** `pirastehzad2024comparison` (IEEE Trans. Autom. Control 69(12), 8617-8632, 2024; read in full as
arXiv:2303.11015v2, whose numbering is used here; the printed version was not compared), Def. 1, Props. 1 and 3, Thms. 2 and 3,
Sec. VI. Theory register [R-0164](../theory/R-0164.md).
**Code:** {mod}`ddma.methods.energy_similarity` ({func}`~ddma.methods.energy_similarity.energy_similarity`,
{func}`~ddma.methods.energy_similarity.check_energy_similarity`); the relation itself is in the core
({class}`~ddma.core.EnergyBound`); reproduction `reproductions/tac2024_pirastehzad.py`; tests
`tests/test_energy_similarity.py`, `tests/test_core_energy.py`.

Catalogue entry #158 of the [abstraction-methods plan](https://claude.ai/artifact/1pe6XfVMirekhkQQ3acG2s),
wave 13.

## Status

- MATLAB: planned (full parity, later stage; needs a Riccati solver, `icare` or an own one for Octave).
- Comparison: not comparable because the method compares two given linear systems and gives no controller, safe set or finite abstraction, which the shared tasks measure.

## Problem

Can one component of a system be replaced by another, for example a circuit by a cheaper one? Both are linear and stable,

$$\dot x_i = A_i x_i + B_i u_i + E_i d_i, \qquad y_i = C_i x_i, \qquad i = c, a,$$

their inputs are close but not equal, and each has its own disturbance. No bound on the inputs is known.

## Assumptions

- Linear systems in continuous time, known exactly, without constant terms and feedthrough.
- $A_c$ and $A_a$ are Hurwitz.
- The disturbance $d_a$ of the abstraction may take any value.

## Abstraction and relation

$\Sigma_c \preceq_{\gamma, \delta} \Sigma_a$: for all inputs and every $d_c$ there is an answer $d_a$ with

$$\|y_c - y_a\|^2 \le \gamma \|u_c - u_a\|^2 + \delta (\|u_c\|^2 + \|u_a\|^2) + \mu \|d_c\|^2 - \eta \|d_a\|^2$$

in energies, from zero first states (relation kind `energy_similarity`; the source has a small $\varepsilon$ that makes the inequality
strict). ddma always finds a storage $V(x) = x^\top P x$ with it, so that the bound also holds up to every time and from other
first states, at the cost $V(x(0))$, and {meth}`EnergyBound.peak <ddma.core.EnergyBound.peak>` bounds the gap at single times.

## What ddma does

- **One equation instead of a semidefinite program** [elementary]. Thm. 2 of the source: the relation holds if and only if a linear matrix
  inequality in $X = P^{-1}$ and $\Pi = F X$ has a solution; the answer is then $d_a = F x$, $x = (x_c, x_a)$. For a fixed $P$ the
  inequality reads, after a Schur complement,
  $A^\top P + P A + C^\top C + P G P + (P B F + F^\top B^\top P + \eta F^\top F) \prec 0$ with
  $G = \bar E \bar Q^{-1} \bar E^\top + \mu^{-1} E E^\top$, where $\bar E$, $E$, $B$ carry the inputs, $d_c$ and $d_a$ into the joint system. The last bracket is
  $\eta (F + \eta^{-1} B^\top P)^\top (F + \eta^{-1} B^\top P) - \eta^{-1} P B B^\top P$, smallest at $F = -\eta^{-1} B^\top P$. What remains
  is a Riccati inequality in $P$. ddma solves the equation with a small negative right-hand side.
- **Best numbers.** Lower $\delta$, $\mu$ and higher $\eta$ make the inequality harder, so each number that the user leaves open is found by
  bisection: first $\delta$, then $\eta$, then $\mu$. The source fixes $\gamma, \delta$ and minimises $\mu$. A $\delta$ or $\eta$ without a best value (two
  equal systems with $\gamma$ at least their squared gain: $\delta$ as small as wanted), or with one too small to resolve, is reported as such in `info["unbounded"]`; a $\mu$ that
  ends at the level of rounding, because $d_c$ never reaches the output, may not be.
- **Check.** The inequality is decided for the stored numbers in exact arithmetic (fractions), so neither the equation solver nor the
  bisection is trusted.

## Guarantee

The published theorem with an exactly checked certificate. The inequality also proves that the joint system with the answer, and so $A_c$, is Hurwitz. For $A_a$,
which the definition asks for, a Lyapunov matrix is checked exactly; only if that check fails does the guarantee list it as an uncertified assumption. A failure of the search is no proof that no similarity exists.

**How to read the numbers.** $\gamma$ and $\delta$ do not count what the answer spends. When the abstraction has a disturbance they may be tiny for a poor
model (R-0164, item 5). Compare models at the same `answer_weight` $\eta$, with $d_a$ in the same units. This differs from the source: its Remark 1 leaves $\mu$ and $\eta$ free on purpose, so that an
answer such as $d_a = 2 d_c$ costs nothing. That is right for the question whether a similarity exists; to rank models the price of the answer has to be seen. In the source's example (smallest $\delta$ for $\gamma = 0.01$):

| $\eta$ | $M' \preceq M$ | $M \preceq M'$ |
|---|---|---|
| 1 | $6.1 \cdot 10^{-4}$ | $6.8 \cdot 10^{-4}$ |
| 0.1 | $1.9 \cdot 10^{-4}$ | $8.7 \cdot 10^{-5}$ |
| 0.01 | $6.2 \cdot 10^{-5}$ | $1.1 \cdot 10^{-5}$ |
| 0.001 | $2.0 \cdot 10^{-5}$ | $1.2 \cdot 10^{-6}$ |
| no disturbances | 2.0 | 2.0 |

Without its disturbance the small circuit is a poor copy: the similarity rests almost wholly on the answer.

## Complexity

One or two Riccati equations, $O((n_c + n_a)^3)$, and an exact elimination per trial, about 25 trials per open number: a tenth of a second for the example. The exact check grows
faster, since the fractions get longer.

## Known issues

- **The example's figures do not fit its printed data** (minor). With (41), (42) and the printed signals the largest output is 38.8, not 20, and no answer keeps the gap near $3.3 \cdot 10^{-3}$ with
  a current like that of Fig. 6. Two changes make the output and the whole curve of $d_1$ fit (table below). First, the output of $M$ is the voltage of $C_3$, which is what the text says ($M$ "feeds $D$" with it), where
  (41) prints $C_1 = [0\ 1\ 0\ 0]$, the voltage of $C_2$. Second, the surge moves $M'$ half as much as printed. The figures cannot tell why: $R_4$ and $R_5$ swapped in Table I, an amplitude of 30 without the factor
  $1/(0.2\sqrt{2\pi})$, or 15 in place of 30 all give the same curves. This is ddma's reading, not confirmed by the authors. The claim
  $M' \preceq_{0.01, 0.001} M$ is true for the printed data too.
- **$\gamma$ and $\delta$ alone do not measure a model with a free disturbance** (R-0164, item 5). The source asks only that some $\eta > 0$ exists, and defends that in Remark 1.

## Reproduction

`reproductions/tac2024_pirastehzad.py` (quick tier): the claim of Sec. VI and Figs. 5 and 6.

| | from the curves in the PDF | printed data | output $C_3$, half surge |
|---|---|---|---|
| $M' \preceq_{0.01, 0.001} M$ | claimed | yes | yes |
| largest output | 19.6 | 38.8 | 19.5 |
| $y_1 - y_2$, peak | $+3.2 \cdot 10^{-3}$ | $-1.4$ | $-3.9 \cdot 10^{-3}$ |
| $d_1$, peak | 4.94 | 89 | 4.93 |
| $d_1$, waves before the surge | 0.139 | 2.4 | 0.140 |
| $d_1$ at $t = 21$ | -0.149 | -0.32 | -0.149 |

The gap is no evidence: its size depends on $\eta$, which the source does not print (the runs use $\eta = 10^{-6}$; $6.7 \cdot 10^{-7}$ would give 3.2), and its sign is opposite to the figure, which may show $y_2 - y_1$. The other rows hardly depend on $\eta$ for the output $C_3$.

## Open

- Series and feedback connections (Props. 5 and 6 of the source), and the conditions for one step in a network.
- The version for control, $(\gamma, \delta, \rho)$-abstraction (`pirastehzad2026hierarchical`), whose relation is in the core.
- Later work, seen by title and abstract only: reduction of the order by this measure, nonlinear systems over a finite time, discrete against continuous time.
- MATLAB parity.
