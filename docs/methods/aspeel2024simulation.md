# Lifted affine models and a way to compare them (Aspeel and Ozay 2024)

**Source:** `aspeel2024simulation` (IFAC-PapersOnLine 58(11), 25-30, 2024; read in full as arXiv:2401.14909v2, whose
numbering is used here), Defs. 5 to 9, Thms. 2, 3, 4, 6, 7, Cor. 5, Secs. 4 and 5. Theory register
[R-0156](../theory/R-0156.md).
**Code:** {mod}`ddma.methods.lifted_systems` ({func}`~ddma.methods.lifted_systems.fit_lifted_system`,
{func}`~ddma.methods.lifted_systems.compare_lifted_systems`), {mod}`ddma.numerics.polynomials`; reproduction
`reproductions/ifac2024_aspeel.py`; tests `tests/test_lifted_systems.py`, `tests/test_polynomials.py`.

Catalogue entry #122 of the [abstraction-methods plan](https://claude.ai/artifact/1pe6XfVMirekhkQQ3acG2s),
wave 11.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the method gives an affine model with continuous states, not a controller, a safe set or a finite abstraction, which the shared tasks measure.

## Problem

$x^+ = f(x, u)$ is nonlinear. Instead of cutting $X$ into cells, the state is extended by functions of itself, $\psi(x) = (x,
\bar\psi(x))$, for example $(x, x^2)$, and the extended state gets an affine model with an error box,

$$y^+ \in A y + B u \oplus W, \qquad y(0) = \psi(x(0)), \qquad x = [I\ 0]\, y.$$

Two such models may use different functions and have different dimensions. Which one describes the system better?

## Assumptions

- $f$ and $\bar\psi$ are polynomials, known exactly (for building a model). Comparing two given models needs no $f$.
- $X$, $U$ and $W$ are boxes, also flat ones. The source allows polytopes, and semialgebraic $X \times U$; its Assumption 2 asks for sets of full dimension, which its proofs do
  not use where ddma relies on them.
- Runs count while the output stays in $X$; a controller has to keep it there.

## Abstraction and relation

$Z$ simulates $Y$, $Y \preceq Z$, when a set-valued map $\rho$ takes every state $z$ to states of $Y$ with the same output, contains the start
$\psi_Y(x) \in \rho(\psi_Z(x))$, and keeps up with every move, $f_Y(\rho(z), u) \subseteq \rho(f_Z(z, u))$. In ddma it is recorded as the
`alternating_simulation` that follows from it (R-0156, item 3), with $Z$ on the left, equal outputs and the same input on both sides
({func}`~ddma.methods.lifted_systems.lifted_abstraction`, {func}`~ddma.methods.lifted_systems.refinement_abstraction`).

- $\preceq$ is a preorder; $Y \preceq Z$ implies that every behaviour of $Y$ is one of $Z$, and that a controller which reads
  $x(0), \dots, x(t)$ and works for $Z$ works for $Y$ (Thms. 2 to 4, Cor. 5).
- The nonlinear system is itself a lifted system (without extra states). It is simulated by a lifted model when
  $\psi(f(x, u)) - A \psi(x) - B u \in W$ on $X \times U$ (Thm. 6; the condition of `balim2023koopman`, Def. 2).
- Between affine models, the source looks for affine maps $\rho(z) = R' z \oplus W'$ (Thm. 7).

## What ddma does

- **Models.** `method="sos"` is the source's program (sums of squares, needs cvxpy); `method="cutting"` finds the same optimum by linear
  programs on a growing set of points. In both cases $W$ is then the range of the error polynomials, bounded in exact arithmetic
  ({func}`~ddma.numerics.polynomials.polynomial_range`), so the solver is not trusted.
- **Yes.** {func}`~ddma.methods.lifted_systems.find_refinement` first drops coordinates that influence no output (R-0156, item 5), then looks for an affine map, then
  for the map of Thm. 6. The source enumerates vertices of $W$; ddma solves a sufficient linear program (item 4), which does not grow exponentially.
- **No.** {func}`~ddma.methods.lifted_systems.find_counterexample` looks for a run of $Y$ that $Z$ does not have (item 9). The source has no way to say no.
- Both answers carry a certificate, checked in fractions. "Undecided" remains possible.

## Guarantee

A "yes" is the published theorem with a checked certificate. `W` is the proven range of the error (rounded outwards), which can cost more in the source's measure $\sum |h_i|$ when 0 lies outside of it, but is a smaller set.
The steps that ddma adds (items 3 to 9 of R-0156) are elementary
and have no published proof.

## Use

```python
from ddma.core import Box
from ddma.methods.lifted_systems import (
    PolynomialSystem, compare_lifted_systems, fit_lifted_system)

def step(x, u):  # Duffing's equation, Euler step 0.1
    return [x[0] + 0.1 * x[1], x[1] + 0.1 * (2 * x[0] - 2 * x[0] ** 3 - 0.5 * x[1] + u[0])]

duffing = PolynomialSystem(step, Box([-2, -3], [2, 3]), Box([-50], [50]))
small = fit_lifted_system(duffing, method="cutting").model
large = fit_lifted_system(duffing, lambda x: [x[0] ** 2, x[0] ** 3], method="cutting").model
compare_lifted_systems(small, large).answer                # "no": a run with 1 step
compare_lifted_systems(small, large.inflate(10)).answer    # "yes"
```

## Complexity

One polynomial range per added function (subdivision of $X \times U$; the number of coefficients grows exponentially with the number of variables). A comparison solves up to `max_programs` linear programs of a size
polynomial in the dimensions and simulates `runs` runs of `steps` steps.

## Known issues

- **Theorem 7, "only if", needs a bounded set $W_Z$.** The source allows unbounded sets; then an affine map can exist although (8d)
  fails (R-0156, item 6: $W_Z = \mathbb R \times [-1, 1]$). No effect on the "if" part, on the example, or on ddma, whose sets are bounded.
- **Affine maps cannot show that a system without extra states is simulated by a model whose extra states reach the outputs** (R-0156, item 8).
  That covers the basic case "the nonlinear system and its lifted model", where the map of Thm. 6 is not affine. ddma tries both.
- **The best model is not unique** (R-0156, item 7): for the coordinate $x^2$ of the example every coefficient of $x^2$ between 0.85 and 1.15 has the smallest cost,
  so the source's models cannot be recovered from its text.
- Minor: Sec. 5 says that the three models satisfy Assumption 2 (error sets of full dimension). The first row of Duffing's equation is linear, so the smallest
  error set of that row is $\{0\}$, which is flat.

## Reproduction

`reproductions/ifac2024_aspeel.py` (quick tier): Sec. 5, Duffing's equation with $\psi_1 = (x, x')$, $\psi_2 = (x, x', x^2)$, $\psi_3 = (x, x', x^2, x^3)$.
"Enlarged" means that every bound of $W$ of the simulating model moves out by 10.

| | authors | ddma |
|---|---|---|
| $\Sigma_i \preceq \Sigma_j$, $i \ne j$ | inconclusive for all | $1 \preceq 2$ and $2 \preceq 1$; no for the four pairs with $\Sigma_3$ |
| $\Sigma_i \preceq$ enlarged $\Sigma_j$, $i \in \{2, 3\}$, $j \le i$ | verified | yes, by Thm. 7 |
| $\Sigma_1$, $\Sigma_2 \preceq$ enlarged $\Sigma_3$ | not reported as verified | yes, by Thm. 6 |
| $\Sigma_1 \preceq$ enlarged $\Sigma_1$, $\Sigma_2$ | not reported as verified | yes, by Thm. 7 |

ddma's models are its own (equal cost, see "Known issues"), so its answers are about them. With the raw numbers of the semidefinite solver, without rounding, errors of $10^{-7}$ and less (for model 2 one entry of $10^{-12}$) change
the answers: without enlargement all six become no, with it four of six become undecided, among them the three pairs of different models that the authors verified.

For Duffing's system the added $x^2$ brings nothing: it influences no output in the fitted model, and models 1 and 2 have the same behaviours. The added $x^3$ makes the output rows
exact, but its own error is large, so models 1 and 3 have behaviours that the other lacks.

Not in the paper: $u = -6 x - 10.5 x'$, found on model 1, keeps $|x| \le 2$ for ever for every start with $|x| \le 2$, $|x + 0.1 x'| \le 2$, $|x'| \le 3$, hence also for Duffing's system.

## Open

- Polytopes for $X$, $U$, $W$; functions that are not polynomials.
- Refinement maps beyond the two families; piecewise affine lifted systems (Remark 8 of the source).
- Models from data: the source and ddma need $f$.
- Controller synthesis on lifted models inside ddma.
- MATLAB parity.
