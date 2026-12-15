# Unknown constants

A car's mass is fixed during a drive but may only be known to lie in a range; the leader's
acceleration changes at every step. ddma keeps the two apart (core requirement 8, CR-4):

- an **unknown constant** $\lambda \in \Lambda$ takes one value for the whole run and for the
  whole data set;
- a **disturbance** $w \in W$ takes a new value at every step.

A system with unknown constants is one unknown member of a family $\Sigma_\lambda$,
$\lambda \in \Lambda$: $x^+ = f(x, u, w, \lambda)$ (or $\dot x = f(x, u, w, \lambda)$). The
record is {class}`~ddma.core.ParametricSystem`; $\Lambda$ and an optional prior are held by
{class}`~ddma.core.UnknownConstants`, the record the data contract already had.

## Three uses

Each use records, on the guarantee, for which values of $\lambda$ the claim holds
({class}`~ddma.core.ConstantScope`, {attr}`ddma.core.Guarantee.constant_scope`).

| use | how | what the guarantee says |
|---|---|---|
| (a) as a disturbance | {meth}`~ddma.core.ParametricSystem.as_disturbance`: the ordinary system with disturbance $(w, \lambda) \in W \times \Lambda'$ | for every $\lambda \in \Lambda'$, even if it changed at every step (scope `varying`) |
| (b) for every value, known at the start | {func}`~ddma.core.for_each_piece`: use (a) on each piece $\Lambda_i$ of a split of $\Lambda$; {meth}`~ddma.core.ConstantPieces.for_value` picks the result for a value known before the run | for every fixed $\lambda \in \Lambda_i$ (scope `every_value`), one result per piece |
| (c) shrink from data | {func}`~ddma.core.consistent_constants`: the values for which the data could have been produced | the true $\lambda$ lies in the set, if the model and the residual bound hold ({class}`~ddma.core.ConstantsContained`) |

**Why (a) is sound.** Every run of a member $\Sigma_\lambda$ with $\lambda \in \Lambda'$ is a
run of the system with $(w, \lambda)$ as disturbance: take the constant sequence
$\lambda_k = \lambda$. So anything that holds for all runs of that system (staying safe,
reaching a target, an over-approximating abstraction) holds for every member **[elementary]**.
It can be conservative, because the adversary may also move $\lambda$ from step to step.

**What (b) means.** Anas decided on 14 Dec 2026 that "a result for every value" means, in
CR-4: the value is known when the run starts (the truck is weighed), and one result is kept
per range of values. One controller that works for every value *without knowing it* is the
problem of controllers that see only part of the state (requirement 1, CR-6). For that,
{meth}`~ddma.core.ParametricSystem.augmented` already gives the family as one ordinary system
on $(x, \lambda)$ with $\lambda^+ = \lambda$ (or $\dot\lambda = 0$) and the output map on $x$
alone, so $\lambda$ is a state coordinate the controller does not measure; a method whose
guarantee is about the full state refuses it.

**What (c) computes.** For a family affine in the constants,
$x^+ = a(x, u) + G(x, u)\lambda + e$ with every residual $e$ in a box $E$, the values
consistent with data $(x_i, u_i, x_i^+)$ are

$$
\Lambda_D = \{\lambda \in \Lambda : \underline e \le x_i^+ - a(x_i, u_i) - G(x_i, u_i)\lambda
\le \overline e,\ i = 1, \dots, N\},
$$

a polytope computed exactly from these linear inequalities. It is the analogue, for the
affine family $\{f_\lambda\}$ and a box on the residual vector, of the *feasible systems
set* of set-membership identification (Milanese and Novara 2004, `milanese2004set`, Sec. 2,
Def. 1, stated there for a nonparametric class with a gradient bound and scalar outputs), and the set of models consistent with the data and the
noise bound of Alanwar et al. 2023 (`alanwar2023datadriven`; Sec. II, eq. (12); their
Lemma 2 treats coefficients that enter linearly, with an outer matrix zonotope instead of the
exact set, when the regressor matrix has full row rank). If the prior assumptions hold, the
true system lies in it (Milanese and Novara 2004, after Def. 1); if it is empty, the model, the residual bound or the data are wrong
(their text around Def. 2). A disturbance that enters as $E w$ may be replaced by the box hull of $E W$:
a larger residual set keeps the true value **[elementary]**. All rows must come from one run
of one member, which is what makes them constrain one value. The shrunk range can be given
to (b) with `basis=`, which adds the set-membership guarantee to the result's chain.

## What a guarantee about a constant is not

A guarantee about $\lambda$ is never a probability over the data. A Bayesian posterior over
$\lambda$ is another kind of statement and is never stored as
{attr}`~ddma.core.Guarantee.confidence` (which stays $1 - \beta$ over the draw of the data);
the prior has its slot on {class}`~ddma.core.UnknownConstants`, and wave 6 adds the Bayesian
and conformal kinds of statement. Learning $\lambda$ while the system runs belongs to data
that keeps arriving (requirement 12, CR-11).

Methods refuse a {class}`~ddma.core.ParametricSystem` itself unless their
{class}`~ddma.core.Scope` says `constants="any"`; give them its `as_disturbance`, `at` (one
member) or `augmented` form.

## Example: cruise control with an unknown mass

`examples/unknown_mass_cruise.py` (ddma's own illustration, not a published example). The
follower car of the TAC 2024 cruise-control example (Makdesi, Girard, Fribourg 2024,
`makdesi2024datadriven`, Sec. V-B, eq. (38) and the values after it: its drag and step
$T_0 = 0.7$ s) driven by a
force $F$ (as in `makdesi2026synthesis`, eq. (14)), so the mass $m$ matters:
$v^+ = v + T_0 (F - f_0 - f_1 v - f_2 v^2)/m$. State box of Sec. V-B, leader acceleration
$w \in [-2, 2]$ m/s² every step, leader speed held in $[5, 25]$ by saturation (the
assumption of contract (39)), 7 force levels $F = 1370\,a$, $a \in \{-3, \dots, 3\}$ m/s², mass
$m \in [1000, 1400]$ kg. Safety of the state box on a $90 \times 90 \times 30$ grid; winning
cells out of 243,000:

| how the mass is handled | winning cells |
|---|---|
| (a) as a disturbance on [1000, 1400] kg | 62,518 |
| (b) known to lie in [1000, 1100] kg | 96,489 |
| (b) [1100, 1200] kg | 82,924 |
| (b) [1200, 1300] kg | 74,891 |
| (b) [1300, 1400] kg | 63,110 |
| (c) range from 200 exact transitions of a 1250 kg car, residual margin 0.01: [1244.9, 1255.1] kg | 80,271 |
| mass known exactly, 1250 kg | 80,271 |

Heavier cars accelerate and brake less with the same forces, so they win from fewer cells;
treating the mass as a disturbance does about as well as the heaviest range here. The numbers
depend on the grid: on $60 \times 60 \times 20$ cells, (a) and the heaviest range win nowhere,
and the exact mass 1370 kg wins nowhere either, while on $90 \times 90 \times 40$ it wins from
114,514 cells. `tests/test_constants.py` runs the example on the coarser grid.
