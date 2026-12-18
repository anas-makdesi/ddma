# Compatible models for safe learning-based MPC, learnt online (Makdesi, Girard and Fribourg 2023, 2024)

**Sources:** `makdesi2023safe` (EJC 2023: Def. 2 safety controller, Def. 3 compatible
estimate, Thm. 1 and its proof, Prop. 4 continuity) and `makdesi2024online` (ADHS 2024, read in
full on 2026-12-18: Defs. 1-5, Props. 1-6, Thm. 1, Alg. 1, eqs. (7)-(16), Sec. 5).
Multi-affine functions: `belta2006controlling` (Prop. 1, Lemma 2), as restated in ADHS
Prop. 4 and Lemma 1 (the original paper was not read; the two facts ddma uses are proved
below as [elementary]).
**Code:** {mod}`ddma.methods.compatible_mpc`
({func}`~ddma.methods.compatible_mpc.multiaffine_weights`,
{class}`~ddma.methods.compatible_mpc.CompatibleEstimate`,
{class}`~ddma.methods.compatible_mpc.CompatibleModel`,
{class}`~ddma.methods.compatible_mpc.IncrementSafety`,
{class}`~ddma.methods.compatible_mpc.CompatibleMPC`); the over-approximation is
{class}`ddma.BoundedDerivativeModel` (method `"growth"`); reproduction
`reproductions/adhs2024_online_mpc.py`; tests `tests/test_compatible_mpc.py`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.compatible_mpc`, `ddma.compatible_mpc.frozen`), task online_control.

## Problem

A discrete-time system $x^+ = g(x, u) + f(x, u) + w$, $w \in W = [\underline w, \overline w]$,
with $g$ known and $f$ unknown with bounded partial derivatives
$\partial f_i / \partial z_j \in [\underline J_{ij}, \overline J_{ij}]$, $z = (x, u)$, and
transitions $(x_k, u_k, x_k^+)$ (independent draws or a recorded run, ADHS Sec. 2). Keep the
state in a safe set $X_s$ for ever while minimising a receding-horizon cost, and keep
learning from the data the closed loop produces.

## Two models

1. **Over-approximation** $F \supseteq f + W$ (ADHS Def. 1), piecewise interval-valued on a
   rectangular partition of $z$. ADHS eqs. (7)-(8) intersect, per cell, the growth cones of
   the data points evaluated at the cell's vertices; eqs. (9)-(10) do it on a window of
   cells around each new point (online). ddma's `BoundedDerivativeModel(method="growth",
   local="slab")` gives bounds at least as tight as eqs. (7)-(8) (thesis eqs. (3.10)-(3.11)
   and (3.20)-(3.27); see {doc}`makdesi2023bounded`), and `update_local` is the windowed
   update (thesis Sec. 3.2, Prop. 13). The finite-state model of ADHS eq. (11) is
   alternatingly simulated by the system (ADHS Prop. 3, from TAC 2024 Thm. 3), so a safety
   controller $C_F$ of it (Def. 2: domain in $X_s$, $F(x, u) \subseteq \operatorname{dom} C_F$
   for every allowed $u$) refines to the system.
2. **Compatible estimate** $\hat f$ with $\hat f(z) + W \subseteq F(z)$ for all $z$ (Def. 3),
   piecewise multi-affine: on each cell the multi-affine function with given values at
   the cell's vertices (ADHS Def. 5, eq. (14)); continuous on the whole grid (EJC Prop. 4,
   ADHS Prop. 5).

## Theorem 1 (EJC Thm. 1, restated as ADHS Thm. 1)

From $x(0) \in \operatorname{dom} C_F$, apply $u(t) = u(0|t)$, the first input of any
feasible solution of

$$
\min_{u(0|t), \dots, u(N-1|t)} \sum_{i=0}^{N-1} J_i(x(i|t), u(i|t)) + J_N(x(N|t))
\quad\text{s.t.}\quad x(i+1|t) = \hat f(x(i|t), u(i|t)),\; x(i|t) \in X_s,\;
u(0|t) \in C_F(x(t)),\; x(0|t) = x(t).
$$

Then $x(t) \in X_s$ for all $t$ and the problem stays feasible. The proof (EJC p. 3)
builds a feasible solution with $u(i|t) \in C_F(x(i|t))$ (the predicted state stays in
$\operatorname{dom} C_F$ because $\hat f(x, u) \in F(x, u)$), and safety uses only
$u(0|t) \in C_F(x(t))$. So any feasible solution keeps the guarantee, not only the
optimal one: ddma's sampling solver relies on this.

## The online estimate (ADHS Sec. 4.2)

For a data point $(z_k, y_k)$ in cell $r_k$ and each cell $r'$ of the window
$R_w(r_k)$, eq. (15) asks $y_k = \hat f_{r'}(z_k) + e$, with $\hat f_{r'}$ the multi-affine
function of cell $r'$ evaluated at $z_k$ (outside $r'$ when $r' \ne r_k$; Belta-Habets
Prop. 1 extends to any $z$, as ADHS notes after Prop. 4). With the vertex values of the
window in $\Psi$, one gradient step on
$S(\Psi) = (\chi - A\Psi)^\top H (\chi - A\Psi)$, then the projection (16) of each vertex
value onto the compatible interval. The paper prints the rate $\eta(k) = \text{step}/k$
with step $= 10^{-3}$; the authors' MATLAB code uses $\text{step}/\sqrt{1 + k}$ (paper
erratum 21, below). ddma offers both (`schedule="1/k"`, the default, or
`schedule="1/sqrt(1+k)"`) and the reproduction follows the code (Anas's choice,
2026-12-18).

**Compatibility (ADHS Prop. 6) [elementary].** Let $I_v = \bigcap_{r \ni v}
[\underline F(r) - \underline w, \overline F(r) - \overline w]$ over the cells $r$ that have
$v$ as a vertex. If every vertex value lies in $I_v$, then on a closed cell $r$ the
estimate is $\sum_v \beta_v(z) \hat y_v$ with $\beta_v \ge 0$, $\sum_v \beta_v = 1$
(product form of eq. (14) with $t_i \in [0, 1]$), a convex combination of numbers in
$[\underline F(r) - \underline w, \overline F(r) - \overline w]$, so
$\hat f(z) + W \subseteq F(r)$. $I_v$ is never empty for a sound model: Def. 1 gives $f(z) + W \subseteq F(r)$ on the
half-open cell $Z_r$; $f$ is continuous (bounded derivatives) and $F(r)$ is a closed
interval, so it extends to the closed cell, and $f(v) \in I_v$. ddma raises an error if it is
empty (data inconsistent with the assumed bounds). The same convex-combination argument is
ADHS Lemma 1 for the case used here.

## ddma's implementation

- **Projection (16).** The vertex interval $I_v$ is the one EJC defines just before its
  Prop. 5 (max over the cells sharing the vertex of the lower bound minus $\underline w$,
  min of the upper bound minus $\overline w$). ADHS eq. (16) writes it as
  $F_w(r) \ominus D$ "for $r \in R_{v_i}$", which alone is ambiguous; ddma follows EJC.
- **Choices the source leaves open** (ddma's, flagged here): a vertex gets the midpoint of
  $I_v$ the first time $I_v$ is bounded; vertices with an unbounded $I_v$ have no value and
  the estimate is undefined (NaN) on their cells, so the MPC treats such predictions as
  infeasible; Gaussian weights $h_{r'} = \exp(-|r' - r_k|^2 / (2\sigma^2))$ in cell units,
  $\sigma$ = 2.5 cells in the reproduction (default half the window); $k$ counts every point
  the estimate has learnt, offline and online, unless `update(..., count=name)` names a
  separate count (a fresh name starts at 1).
- **Learning rule of the reproduction** (Anas's choice, 2026-12-18, from the authors' 2023
  MATLAB code): rate $0.121/\sqrt{1 + k}$; the count restarts at 1 for online data with speed
  above 1 (outside the offline data), as in the code; other points use the main count $k$,
  which counts every point learnt (the code leaves the fast points out of it; over the ten
  laps this changes their rate by less than 3 %). The step 0.121 is $10^{-3} \times 121$, the size of the factor $(2w + 1)^2$ that the
  code's update line puts on the $A^\top H A \Psi$ term (a slip in the code, erratum 21);
  ddma takes the plain least-squares gradient with this larger step, not the code's
  unbalanced one. The code also starts each vertex near the first data point that reaches
  it, close to ddma's midpoint start.
- **Safety controller.** {class}`~ddma.methods.compatible_mpc.IncrementSafety` computes
  the maximal controlled invariant subset of the safe cells of the abstraction of ADHS
  eq. (11) (closed cells, as {class}`ddma.SymbolicAbstraction`; pairs whose box leaves $X$
  on a non-periodic axis disabled; the angle periodic as in Reissig et al. 2017,
  Thm. VIII.7) for systems $x^+ \in x + F(x_D, u)$ whose increment does not depend on the
  "free" state axes (the position of a vehicle). It needs no stored transitions: a pair
  is good when a box sum of the cells outside the current set over its successor box is
  zero. The tests check it against {func}`ddma.safety` on a {class}`ddma.SymbolicAbstraction`
  (same domain, same allowed inputs) and against a brute-force fixed point with a periodic
  axis. The controller returns, at a domain cell, every input whose successors lie in the
  domain (the largest controller with that domain; Alg. 1's controller is a subset of it,
  and Def. 2 holds for both).
- **Alg. 1 (online growth).** {meth}`~ddma.methods.compatible_mpc.IncrementSafety.grow`
  adds, for the dependent cells and inputs in the model's changed window, every safe cell
  (the printed Alg. 1 does not ask for $q \in X_s$; Def. 2 needs it)
  outside the domain with an input whose successors lie in the domain; passes repeat while
  cells are added (the source makes one pass; more passes only add cells with a witness, so
  the domain stays controlled invariant). Old cells keep their inputs because the model only
  tightens (the over-approximation of the data union is the intersection, TAC 2024 Prop. 3;
  see the {doc}`growing data guide </guides/growing-data>`).
- **MPC solver.** The sources name none. {class}`~ddma.methods.compatible_mpc.CompatibleMPC`
  draws sequences whose first input lies in a uniformly chosen allowed input cell, refines
  them by two cross-entropy rounds, and always also evaluates the feasible fallback of the
  proof of Thm. 1 (an allowed input at every predicted state). The best feasible sequence
  wins; by Thm. 1 any of them is safe. The result is not the optimum of the MPC problem.

## Guarantee

Online, the induction of Thm. 1 still holds: the domain of $C_F$ only grows, every old
input keeps its successors in it, and increment boxes not yet refreshed are older, looser
bounds, so still sound [elementary].

Sound under the assumptions of ADHS Sec. 2 (the derivative bounds and $W$ are known and
true; data are true transitions): the closed loop stays in $\operatorname{dom} C_F
\subseteq X_s$ for ever (Thm. 1 with ADHS Prop. 3). With estimated bounds (TAC 2024
Prop. 9) the guarantee holds with the stated confidence only for independent draws; the
online data of the closed loop are not independent, see the
{doc}`growing data guide </guides/growing-data>`. At sampling instants only (the case study's
system is one Euler step, no claim about the continuous model).

## Complexity

Model update per point: $O((2w+1)^n)$ cells per output (window $w$), plus $O((2w+2)^n 2^n)$
for the estimate's gradient step. Safety controller: memory $O(|Q| + |Q_D| |P|)$ (cells,
plus one successor offset box per dependent cell and input); each round of the fixed point
costs $O(2^n)$ table reads per examined pair, and each state's pointer only moves forward,
so the work is $O(|Q| |P| + \text{rounds} \cdot |Q| \cdot b)$ pair checks ($b$ = 64, the
batch of inputs examined at once).

## Case study (ADHS Sec. 5)

Unicycle (17), Euler $dT = 0.2$ s, $L = 0.1$ m, 40 cells for $\theta$, $v$, $\delta$, 50 x 50
workspace cells, $10^4$ offline transitions with $v \le 1$, window 11 x 11, ten laps of the
four regions. Read off Fig. 4 (only drawn there; the figure's walls sit one cell outside
$[0, 5]^2$, an offset of 0.1 m removed here): red $[0,1] \times [1,2]$, yellow $[4,5] \times
[3,4]$, green $[0,1] \times [3,4]$, blue $[4,5] \times [1,2]$, obstacles $[0,1.5] \times [2,3]$
and $[3.5,5] \times [2,3]$. Not printed, chosen here: the true global derivative bounds
($|\partial/\partial\theta| \le 2$, $|\partial/\partial v| \le 1$ for $\dot x, \dot y$;
$\partial \dot\theta/\partial v \in [-10, 10]$, $\partial \dot\theta/\partial\delta \in [0,
40]$), uniform data and disturbances, horizon $N = 5$, start at the centre of red heading
east, the offline model from all data at once (ADHS Prop. 1), online updates windowed.

| | ADHS 2024 | ddma (`reproductions/adhs2024_online_mpc.py`) |
|---|---|---|
| over-approximation from $v \le 1$ data, bounded but wider for $v > 1$ (Fig. 2) | figure | bounded on every cell; mean width for $v > 1$: 1.58, 1.58 m/s ($\dot x$, $\dot y$), 11.5 rad/s ($\dot\theta$) offline |
| safety controller (424 s) | 424 s | 10 s; 76,535 of 88,000 safe cells invariant |
| model update per component | 1.7 ms | 0.9 ms |
| estimate update per component | 80 ms | 0.5 ms |
| Fig. 3: estimate learns $\dot\theta$ at higher speed | figure | RMS error for $v > 1$ against the true field: 0.42, 0.43, 3.08 before the run, 0.085, 0.11, 0.42 after ($\dot x$, $\dot y$ in m/s, $\dot\theta$ in rad/s); for $v \le 1$ 0.023, 0.026, 0.041 throughout; mean width of the over-approximation for $v > 1$: 1.58, 1.58, 11.5 before, 0.71, 0.72, 2.84 after |
| Fig. 4: ten visits of the four regions, safe | figure | 40 visits in 506 steps, 0 unsafe states; mean speed 1.72 to 1.82 m/s per lap (1.77 in lap 1); invariant set grows from 76,535 to 77,323 cells (Alg. 1) |

Figure (Figs. 2-4 analogues: offline over-approximation of $\dot x$, $\dot y$, $\dot\theta$; the
$\dot\theta$ estimate before and after the online data; the trajectory):
`reproductions/results/adhs2024_online_mpc.png`.

## Comparison (task `online_control`)

Agreed with Anas on 2026-12-18 ("for now"; to be revised in the comparison phase): an online
scheme is compared only with other online schemes and with the same MPC frozen at the start
data, on a closed-loop run of the unicycle entry (`unicycle_mpc_online`, layout of the
reproduction, same start and disturbance stream for every method). Scores: unsafe steps
(any refutes the run), compute time per step against the period 0.2 s, steps per lap (first
and last), and the one-step prediction error at the visited states with the model at the
end of the run. The size of the certified safe set is not scored (the scheme gives up
volume for a small update window), and nothing is ranked against offline methods. Task and
scores: {doc}`the comparison guide </guides/comparison>`.

- `ddma.compatible_mpc` (recipe `ddma.methods.compatible_mpc_recipe`): the offline stage of
  the reproduction from the harness's shared data (10,000 transitions with $v \le 1$ in the
  full preset, drawn by the entry's `sample_data`, so not the reproduction's draw), then
  {class}`~ddma.methods.compatible_mpc.LearningMPC`: the MPC of Thm. 1 at each step, the
  windowed updates and Alg. 1 after it. The derivative bounds and $W$ come from the entry's
  declared knowledge (the reproduction's bounds; the learnt part is the increment
  $f = x^+ - x$, its features where its bounds are not 0); the heading is periodic.
- `ddma.compatible_mpc.frozen`: the same MPC, both models and the safety controller kept as
  they are after the offline stage.
- Budgets: quick (CI) 3,000 transitions, 20 x 20 x 40 state cells, 40 x 40 input cells, one
  lap; full: the paper's grid (50 x 50 x 40, 40 x 40) and data size, ten laps
  (`reproductions/online_control_compare.py`).

Full preset (paper grid, ten laps, 2026-12-18; `reproductions/results/online_control_compare.png`).
A lap is a full cycle red, yellow, green, blue, back to red; the start lies in red.

| score | `ddma.compatible_mpc` | `ddma.compatible_mpc.frozen` |
|---|---|---|
| unsafe steps | 0 | 0 |
| steps (ten laps) | 525 | 665 |
| steps per lap, first and last | 65, 54 (range 48-65) | 66, 72 (range 61-72) |
| prediction error at the visited states, scaled by the width of X | 0.0049 | 0.041 |
| per coordinate (x, y in m; theta in rad) | 0.018, 0.012, 0.046 | 0.099, 0.065, 0.42 |
| time per step (cloud container, other jobs running) | 0.39 s, 99 % of steps above 0.2 s | 0.023 s, none above 0.2 s |

Both are safe. The online scheme gets faster after the first lap (65 to about 50 steps,
lap improvement 1.20) while the frozen baseline does not (0.92). The prediction error is
in-sample: the online scheme has learnt from exactly these transitions. Most of the online
step time is the growth of the safety controller (Alg. 1; about 0.5 s per step in the
reproduction), so ddma's implementation does not run in real time at the paper's grid; the
source reports update times of the two models only.

## Known issues

- ADHS eq. (10) prints "max max" where eq. (8) has "max min" (paper erratum 20, also thesis
  (3.29)); ddma follows eq. (8).
- ADHS eq. (16): the set onto which a vertex is projected is ambiguous (above).
- ADHS Thm. 1 sums $J_i$ from $i = 0$ while its statement gives stage costs for
  $k \in \{1, \dots, N-1\}$; the case-study cost sums from $i = 1$ to $N$ with $1/v(i|t)$,
  where $u(N|t)$ is not a decision variable. ddma's cost: $\sum_{i=1}^{N} \|x(i|t) - x_f\| +
  1/v(i-1|t)$.
- The learning rate printed in ADHS Sec. 5, $\eta(k) = 10^{-3}/k$, is not the one in the
  authors' code, $\text{step}/\sqrt{1 + k}$ with the count restarted for speeds above 1, and
  the code's update line has an extra factor $(2w+1)^2$ on one term (paper erratum 21, read
  2026-12-18). With the printed rule the gradient steps hardly move the estimate (the steps
  over $10^4$ offline points total about $10^{-3} \ln 10^4 \approx 0.009$; the estimate stays
  within $3 \cdot 10^{-5}$ of the midpoint of $I_v$ in median), so its improvement would come
  only from the tightening over-approximation: turn-rate RMS error for $v > 1$ 0.88 after ten
  laps, against 0.42 with the code's schedule and step 0.121. Safety does not depend on the
  rule (0 unsafe states in every run). With the larger step the offline estimate is noisier
  where data are dense ($v \le 1$: 0.023 against 0.0098 m/s for $\dot x$).
