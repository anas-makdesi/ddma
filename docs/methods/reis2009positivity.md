# Reduction that keeps a system positive (Reis and Virnik 2009)

**Source:** `reis2009positivity` (SIAM J. Control Optim. 48(4), 2600-2619, 2009), read in full as Matheon preprint 517 on 2026-12-24. The journal
version was not compared with the preprint.
**Code:** {mod}`ddma.methods.positive_reduction` ({func}`~ddma.methods.positive_reduction.positive_balanced_truncation`,
{func}`~ddma.methods.positive_reduction.positive_form`, {func}`~ddma.methods.positive_reduction.diagonal_gramian`); reproduction
`reproductions/sicon2009_reis.py`; tests `tests/test_positive_reduction.py`; theory {doc}`R-0168 </theory/R-0168>`.

Water levels, concentrations and numbers of animals are never negative. A linear system with this property is called *positive*. Ordinary balanced
truncation ({doc}`tran2017order`) mixes the states, and the smaller model is in general no longer positive. This method removes states
without mixing them. It is less accurate, and the smaller model is again a positive system. For an ordinary system its states are states of the original; for a descriptor system they can be sums of them with
non-negative weights.

## Status

- MATLAB: planned (needs a semidefinite solver there; the bound from the gains needs only linear equations).
- Comparison: not comparable because the systems of the shared output task are not positive; compared with ordinary balanced truncation in the reproduction.

## System class

$$\dot x = A x + B u \quad (\text{or } x^+ = A x + B u), \qquad y = C x + D u,$$

asymptotically stable, $B, C, D \ge 0$, and $A \ge 0$ (discrete time) or $A$ non-negative outside its diagonal (continuous time, a Metzler matrix; the source
calls it a $-Z$-matrix) (Thm. 2.2). Also descriptor systems $M \dot x = A x + B u$ or $M x^+ = A x + B u$ with a regular pair $(M, A)$ that satisfy
Thm. 2.3; the source writes $E$ for $M$. Inputs may take negative values: the bounds below hold for them as well.

## Reduced model

1. A descriptor system is split into an ordinary positive system (its finite part) and a polynomial part, which is kept (R-0168, item 3).
2. Two semidefinite programs give diagonal $P, Q$ with $AP + PA^\top + BB^\top \preceq 0$ and $A^\top Q + QA + C^\top C \preceq 0$ (eq. (3.1); (3.14) in discrete time), and
   $\sigma_i = \sqrt{p_i q_i}$. The states with the largest $\sigma_i$ stay.
3. `variant="truncation"` drops the others (eq. (3.8)); `"singular_perturbation"` puts them at their equilibrium (eqs. (3.9), (3.17)), so the
   gain for constant inputs is exact.

Following the source, the trace of $P$ and $Q$ is minimised first, then only the part of the removed states. `keep=[...]` lets the user choose the states.

## Relation and guarantees

- $\|G - G_r\|_\infty \le 2 \sum_{\text{removed}} \sigma_i$ (Thms. 3.2, 3.3), for any removed set (R-0168, item 1): `lyapunov_bound`.
- With $\Delta \ge 0$ the gap of the gains of the full and the truncated model for constant inputs: the error of truncation is
  at most $\Delta \bar u$ at every time for $0 \le u \le \bar u$, and the reduced output is never above the true one. For singular perturbation the error is between
  $-\Delta \bar u$ and $\Delta \bar u$ (R-0168, item 2): `error_interval`, `peak_error_bound`, `gain_bound`.
- `as_abstraction` gives the relation of {doc}`tran2017order`: an approximate bisimulation with the same input on both sides and the precision above, on
  the pairs reachable from zero first states (R-0030, new, reviewed). It is refused when the polynomial part has degree 1 or more, because the output then depends on
  derivatives of the input, when the system declares first states other than 0, and when it limits its states.

The gain bound is exact for truncation, so the semidefinite programs are only needed to rank the states. Rounding is not bounded.
Splitting a descriptor system needs decisions about which numbers are zero. ddma makes them in balanced units and raises an error when it cannot tell a
state from rounding, for example when it is more than about $10^{10}$ times faster than the others. Entries of the result below about $10^{-12}$ of the largest
ones for the same input or output count as rounding and become 0. An ordinary system ($M$ diagonal and positive) is taken as it is, without such decisions.

## Complexity

Two semidefinite programs with $n$ unknowns and one $n \times n$ matrix inequality each, solved twice; everything else is $O(n^3)$.

## Reproduction (`reproductions/sicon2009_reis.py`)

| what | paper | ddma |
|---|---|---|
| Ex. 5.1, ten reservoirs to five: error bound | 0.0162 | 0.0161 |
| Ex. 5.1: reduced matrices | printed with 2 to 3 digits | the same within 1 % |
| Ex. 5.2, ten age classes to five: reduced matrices | printed with 2 to 4 digits | the same within 4 % |
| Figs. 5.2 and 5.3: values of the curves at the ends | about 2 and 1.96 on the left | 2.00 to 1.14 and 1.96 to 0.72 |

True largest errors: 0.0019 and 0.0024 (singular perturbation), 0.0033 and 0.0075 (truncation). Both examples needed a guess of the data, see issues 3 and 4.
The first example has only four different kinds of reservoirs, so ordinary balanced truncation needs only three
states for an error below $10^{-5}$; in the second it reaches that with five. In
both cases the smaller model is not positive, whatever signs its states get.

## Known issues in the source

1. **Theorem 4.1 is false** (major for Sec. 4 in continuous time). For $\dot x_1 = -x_1 + u$, $0 = 2x_1 - x_2$, $y = x_2$ the inequality (4.1a) has no diagonal
   solution (R-0168, item 4 (a)). The error bound for descriptor systems is still true, by the route that ddma takes.
2. **The reduced descriptor system (4.16) can be wrong in discrete time** when a removed state is copied by a kept algebraic one: a state becomes negative and
   the transfer function changes (R-0168, item 4 (b)).
3. **Example 5.1, data.** With the printed pipe diameter 0.01 between the two groups the bound would be 0.0003. The printed bound and matrix entry $-5.01$ fit a
   conductance $d^2 = 0.01$, a diameter of 0.1.
4. **Both examples, output.** The text describes the output without the inflow (Ex. 5.1) or prints a last entry 0 in $C$ (Ex. 5.2); the reduced $C$ and the figures need a 1 there.
5. **Scaling.** The printed reduced matrices match the inverse of the scaling (3.2), computed from the solutions with the smallest trace, and not the scaling itself. The transfer function is the same, so this does no harm.

## Gaps

- First states other than zero.
- Combination with the controllers for monotone systems: a positive system is monotone, and so is the reduced one.
