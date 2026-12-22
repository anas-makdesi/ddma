# Symbolic optimal control: proven upper bounds on cost (Reissig, Rungger 2019)

Source: Reissig and Rungger, *Symbolic Optimal Control*, IEEE TAC 64(6):2224-2239, 2019
(`reissig2019symbolic`, arXiv:1709.07333). Core change CR-5 (requirement 4, costs). Theory
register: [R-0067](../theory/R-0067.md) (published), R-0068 (new, reviewed).

Decided with Anas (2026-12-14): upper bounds first (lower bounds, from the two-sided relations
of Mazo and Tabuada 2011, come later); the source's general cost form; time to target as the
default cost when methods are compared.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the method computes cost bounds on growth-bound abstractions that are already registered (`ddma.symbolic.flow_bound`); time to target is a harness metric (`time_to_target`), other costs are not.

## System class and problem

Any system $x^+ \in F(x, u)$ (set-valued, so disturbances are inside $F$), with a running cost
$\ell(x, x^+, u) \in [0, \infty]$ and a terminal cost $\ell_f(x) \in [0, \infty]$
(Def. III.3; the source writes $g$, $G$). The controller decides when to stop; a run stopped
at step $T$ costs $J = \ell_f(x_T) + \sum_{k<T} \ell(x_k, x_{k+1}, u_k)$ and a run that never
stops costs $+\infty$ (eq. (6)). $J_C(x)$ is the worst case of $J$ over the closed-loop runs
of controller $C$ from $x$ (eq. (8), the source's $L$) and $J^*(x) = \inf_C J_C(x)$ the value
function (eq. (9), $V$).

Special cases: a target $X_T$ is $\ell_f = 0$ on $X_T$ and $+\infty$ elsewhere; an obstacle is
$\ell = +\infty$ from it; time to target is $\ell = \tau$ per step (in ddma
{meth}`CostProblem.minimum_time <ddma.core.CostProblem.minimum_time>`); with $\ell = 1$,
$J^*$ is the worst-case number of steps, the value of {func}`ddma.reach_avoid` (tested).
Costs are worst case over disturbances; for the expected cost of a finite stochastic model see
{doc}`../guides/stochastic`.

## Abstraction and relation

A *valuated feedback refinement* (Def. V.3) is a feedback refinement relation whose abstract
costs are at least the concrete ones on related pairs. For an abstraction built on a cover
$\{X_q\}$ (Def. VI.1, Prop. VI.2) this reads

$$\ell_{f,a}(q) \ge \sup_{x \in X_q} \ell_f(x), \qquad
\ell_a(q, u, q') \ge \sup\{\ell(x, x', u) : x \in X_q,\ x' \in X_{q'}\},$$

together with the transition condition of a feedback refinement. ddma needs only the weaker
$\ell_a(q, p, q(x^+)) \ge \ell(x, x^+, u)$ for actual successors $x^+ \in F(x, u)$ and every
$u$ in the input cell (R-0068, (H3)). ddma's
{func}`ddma.cell_costs` builds such costs for: target cells (cells inside the target get
$\ell_f = 0$), obstacle cells (cells that meet an obstacle get $\ell = \infty$), a constant
per step, an input cost bounded over each input cell ({func}`ddma.quadratic_input_cost`:
$\sum_i r_i \max(\underline u_i^2, \overline u_i^2)$, exact), and bounds the user vouches for
(recorded as given, so the guarantee is conditional). {class}`ddma.core.FiniteCosts` also takes
costs that depend on the successor.

## Main results

- **Value function as a fixed point** (eq. (11), Thm. IV.1): $J^*$ is the maximal fixed
  point of $P(W)(x) = \min\{\ell_f(x), \inf_u \sup_{x^+} [\ell(x, x^+, u) + W(x^+)]\}$.
  {func}`ddma.core.value_iteration` iterates it; its limit is $J^*$ (Cor. IV.2), and with a
  horizon $k$ it gives the best cost when the controller must stop within $k$ steps
  [elementary].
- **Algorithm 1** (Thm. VII.3): a Dijkstra-like algorithm returns $J^*$ of a finite system
  and an optimal controller (an input per state, or stop). {func}`ddma.core.optimal_stopping`
  runs it in counter form (see R-0067, Proof), with a binary heap.
- **Upper bound** (Thm. V.6, Cor. V.8, Thm. VI.4): the refined controller (the abstract
  controller applied to the cell of the state) has $J_{C \circ Q}(x) \le J^*_a(q(x))$.
  {func}`ddma.optimal_control` returns a {class}`ddma.CostController` whose
  {meth}`~ddma.CostController.cost_bound` is that bound and whose guarantee is a
  {class}`ddma.core.CostBound` (side `"upper"`).
- **Convergence** (Thm. VI.8, Cor. VI.9; assumptions (A2), (A3)): as the conservatism of the
  abstraction goes to 0, the closed-loop values converge to $J^*$. Not used by ddma's code;
  the logistic reproduction below shows the trend.

## Guarantee type

`CostBound(problem, "upper")`: every closed-loop run from a state of the controller's domain
stops, and its cost is at most the abstract value of the state's cell. It depends on the
abstraction's own guarantee (feedback refinement for the grids of Reissig et al. 2017; the
data-driven chain of thesis Thm. 3 for {class}`ddma.SymbolicAbstraction`) and on the
assumptions `cost_bounds` (the abstract costs bound the concrete ones; certified only when
{func}`ddma.cell_costs` built them without user arrays) and `target_and_obstacle_cells` (the
masks mark cells inside the target and every cell meeting an obstacle). Results: R-0067 and
R-0068 (new, reviewed), so the guarantee is `new_unproven`: the source asks for a strict
relation on a cover of the whole state space, while ddma's cells cover a domain and disable
pairs that leave it, and its inputs are input cells.

**New (R-0068).** The source's abstract inputs are concrete inputs ($U_a \subseteq U_c$).
ddma's abstract inputs are input *cells* $U_p$, and its controller may apply any point of the
chosen cell. ddma then bounds the running cost over the whole input cell,
$\ell_a(q, p, q') \ge \sup\{\ell(x, x^+, u) : x \in X_q, u \in U_p, x^+ \in X_{q'}\}$, and uses
that every $u \in U_p$ sends $X_q$ into cells of $\Delta(q, p)$. The bound then follows as in
Thm. V.6 by an induction along the order in which Algorithm 1 settles the cells. The data-driven
chain is an alternating simulation, not a feedback refinement; the same induction uses only
the cell property above. The proof is in ddma's private notes (independent review 2026-12-15: correct).

## Complexity

Algorithm 1: $O((n + m) \log n)$ with ddma's binary heap ($n$ states, $m$ transitions); the
source's Fibonacci heap gives $O(m + n \log n)$. It lists the transitions once, so on-demand
forms work but pay for listing. Abstract costs: one evaluation per pair.

## Reproduction of the reported results

`reproductions/tac2019_reissig_optimal.py` (in `check_numbers.py`, quick tier), Sec. VIII-A:
the logistic map $x^+ = 4x(1 - x)$ on $[0, 1]$, target $[0.415, 0.69]$, cost 1 per step, on the
source's covers by $N + 1$ cells $(i/N + [-\frac{1}{2N}, \frac{1}{2N}]) \cap [0, 1]$, with
exact interval images. The source reports no numbers, only Fig. 4 (hypographs of $V$ and
$V_N$). ddma computes $V$ exactly through its sublevel sets (as the source suggests) and
checks on 20,001 points of $[0, 1]$:

| N | cells | finite bound on | largest bound | points with $V_N < V$ | $V_N = V$ on |
|---|---|---|---|---|---|
| 40 | 41 | 45.0 % | 2 | 0 | 44.8 % |
| 60 | 61 | 48.3 % | 2 | 0 | 48.4 % |
| 85 | 86 | 65.9 % | 5 | 0 | 60.2 % |
| 400 | 401 | 86.0 % | 8 | 0 | 79.9 % |

(exact $V$: finite on 99.95 % of $[0, 1]$ within 14 steps, largest value 13). The bound holds
everywhere and tightens with $N$, as in Fig. 4, redrawn in
`docs/figures/tac2019_reissig_logistic.png`:

![Logistic map: exact V and the abstract bounds V_N](../figures/tac2019_reissig_logistic.png)

## Not implemented yet

- The source's own abstraction of sampled continuous-time systems (Sec. VII-A, after
  Rungger and Reissig 2017, `rungger2017arbitrarily`: assumption (A5) with constants
  $A_0, \dots, A_3$, inter-sample subdivision $k$, splitting factor $\theta$, numerical
  error $\gamma$ of a validated Taylor integrator). ddma's growth-bound grids (Reissig et
  al. 2017) satisfy the transition condition and are used in its place; for costs that
  depend on the state, the conditions (29c)-(29d) (Lipschitz-type cost bounds $A_2$, $A_3$)
  are not built (the source's examples need none: their costs depend on the input only).
- Lower bounds (Mazo and Tabuada 2011). Time to target is in the
  comparison harness (metrics `time_to_target`, `time_to_target_common`, guide
  {doc}`/guides/comparison`); other costs are not.
- Algorithm 1 lists the transitions, so memory grows with them (about 4 GB for the
  pendulum's third grid, 81 million transitions). For time to target,
  {func}`ddma.reach_avoid` gives the same values from the grid's successor boxes without
  listing them; a form of Algorithm 1 that does the same for other costs would let the
  pendulum's fourth grid run.

### Secs. VIII-B and VIII-C: inverted pendulum and homicidal chauffeur

`reproductions/tac2019_reissig_examples.py` (quick tier `--quick`; full tier `--full`,
which adds the pendulum's third grid; the figure comes from a `--full` run). The source's
problems, read in arXiv 1709.07333:

- **Pendulum** (eq. (34)): $\dot x_1 = x_2$,
  $\dot x_2 \in \sin x_1 + u\cos x_1 - 2\kappa x_2 + [-w, w]$, $\kappa = 0.01$,
  $w = 0.1$, $u \in [-2, 2]$, $\tau = 0.2$, $K = ]-2\pi, 2\pi[ \times ]-3, 3[$ (its
  complement an obstacle), target $D = \{63x_1^2 + 12x_1x_2 + 56x_2^2 < 42\}$, running
  cost $u^2$ per step, (A5) with $A_1 = \begin{pmatrix} 0 & 1 \\ 2.25 & -0.02 \end{pmatrix}$.
- **Homicidal chauffeur** (Isaacs 1965, `isaacs1965differential`): $\dot x = -yu + v_1$,
  $\dot y = xu - 1 + v_2$, $|u| \le 1$, pedestrian velocity $\|v\| \le 0.3$ (the source's
  balls use the infinity norm, Sec. VII-A, so $v \in [-0.3, 0.3]^2$), $\tau = 0.1$,
  $K = ]-5, 5[^2$, target $D = \{x^2 + y^2 < 0.9\}$, minimum time,
  $A_1 = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}$.

ddma uses the source's grids ($\eta$, $\mu$ of its four abstractions; cells of width at
most $\eta$ covering $K$, input points spaced by $\mu$) with its own abstraction: the
growth-bound grid of Reissig et al. 2017 (Thm. VIII.5) with the source's $A_1$ as the
Lipschitz matrix ($|\cos x_1 - u\sin x_1| \le \sqrt 5 \le 2.25$, and $|u| \le 1$
[elementary]), the pedestrian's box $[-0.3, 0.3]^2$ as the disturbance set, the chauffeur's
nominal step solved exactly ($z = x + iy$, $\dot z = iuz - i$) and the pendulum's by
classical Runge-Kutta (20 sub-steps, error not bounded, estimated at $6 \cdot 10^{-10}$; the
source bounds its own by $\gamma \le 6.3 \cdot 10^{-7}$; ddma's growth bound is therefore
marked uncertified and the pendulum's cost guarantee is conditional). Cells inside $D$ are targets,
cells that meet the complement of $K$ have running cost $\infty$. The pendulum's values
come from Algorithm 1; the chauffeur's from {func}`ddma.reach_avoid` times $\tau$ (equal
to Algorithm 1 with cost $\tau$ per step: checked on the first grid).

The initial states are not printed; they were read off the vector drawings of Figs. 5-6 in
the published PDF (the drawing commands of the green markers against the axis ticks, error
below $10^{-4}$, 2026-12-18): the pendulum starts at $(x_1, x_2) = (-\pi, 0)$, hanging down
at rest; in the chauffeur's right panel (world coordinates) the car starts at $(0, 0)$
heading along $+x$ and the pedestrian at $(1, 3)$. In the source's car-fixed frame ($y$ along
the car's velocity, since $\dot y = -1$ at $u = v = 0$) that is $(x, y) = (-3, 1)$; its
mirror image $(3, 1)$ has the same value by the symmetry
$(x, u, v_1) \mapsto (-x, -u, -v_1)$ [elementary], and ddma's bounds there differ by at most one step
(0.1 s).

Pendulum, bound on $\sum u^2$ at the source's initial state $(-\pi, 0)$:

| grid ($\eta$, $\mu$) | cells x inputs | transitions | won | ddma at $(-\pi, 0)$ | source at $(-\pi, 0)$ |
|---|---|---|---|---|---|
| 1 (0.08, 0.2) | 11,850 x 21 | 1.6 M | 84.7 % | 37.80 | 47.68 ($C_1$) |
| 2 (0.04, 0.15) | 47,250 x 27 | 9.8 M | 88.8 % | 20.63 | |
| 3 (0.02, 0.1) | 188,700 x 41 | 80.6 M | 91.0 % | 15.26 | |
| 4 (0.01, 0.05) | 754,000 x 81 | not run (memory) | | | 17.65 ($C_4$) |

ddma's first grid bounds the cost 21 % below the source's $C_1$, and its third grid already
below the source's $C_4$. Closed loops from $(-\pi, 0)$ (20 per grid, disturbance held per
step, random or at $\pm w$, finer integrator) cost at most 17.32, 9.52 and 7.19.

Homicidal chauffeur, capture-time bound at the source's initial state $(-3, 1)$, for both
readings of the target:

| grid ($\eta$, $\mu$) | cells x inputs | won | ddma, $x^2 + y^2 < 0.09$ | ddma, $x^2 + y^2 < 0.9$ | source |
|---|---|---|---|---|---|
| 1 (0.03, 0.2) | 111,556 x 11 | 73.8 % | 16.7 s | 5.0 s | 17.0 s ($C_1$) |
| 2 (0.02, 0.1) | 250,000 x 21 | 75.1 % | 5.8 s | 4.7 s | |
| 3 (0.015, 0.1) | 444,889 x 21 | 75.7 % | 5.6 s | 4.5 s | |
| 4 (0.01, 0.05) | 1,000,000 x 41 | 76.4 % | 5.4 s | 4.4 s | 5.3 s ($C_4$) |

With the capture radius 0.3 of Fig. 6's caption, ddma's bounds agree with the source's to
within 0.3 s on both grids it reports (16.7 vs 17.0 s, 5.4 vs 5.3 s); with the printed
target they are three times lower on the first grid. So the source most likely ran
$x^2 + y^2 < 0.09$ and the printed 0.9 is a misprint (Known issues); ddma's bounds come from
its own abstraction, so this is consistency, not proof (grid 1 separates the two readings
clearly, grid 4 by 0.9 s only). The largest bounds over the won region are
21.7, 17.1, 16.1 and 15.1 s (radius 0.3). Fig. 6's left panel is the cross-section $y = 0$,
$x \in [-4.5, 4.5]$ (it does not contain the initial state); ddma's figure below draws the
same line. On the first grid, 100 closed loops per target from won states (pedestrian
velocity drawn from the box per step, at a random corner in every other run) all arrive
within their bound. Run times: about 2.5 min for all of it on 4 cores (the source: 0.5-4715
s per pendulum grid, 3.5-1851 s per chauffeur grid).

![Pendulum and chauffeur: ddma's bounds against the source's](../figures/tac2019_reissig_examples.png)

**Reading.** On the chauffeur, with capture radius 0.3, ddma and the source agree closely,
so the two constructions are about equally tight there. On the pendulum, ddma's growth-bound grid at equal $\eta$
and $\mu$ gives lower bounds than the source's abstraction (37.80 vs 47.68 on the first
grid), even without the source's inter-sample subdivision $k$, though with an integrator
whose error is estimated, not validated (the source's is validated); the CDC 2017
construction was not available to see why (finding F-152).

## Known issues

- Sec. VIII-C prints the target $x^2 + y^2 < 0.9$ (radius about 0.95), while Fig. 6's
  caption names the capture radius 0.3 ($x^2 + y^2 < 0.09$). ddma runs both; only radius
  0.3 reproduces the printed capture times (16.7 and 5.4 s against 17.0 and 5.3 s; with 0.9:
  5.0 and 4.4 s), so the printed 0.9 is most likely a misprint for 0.09 (literature erratum
  119, minor).
- The initial states of Figs. 5-6 are only drawn, not printed (read off the PDF's drawing
  commands, see above).

## Not yet reproduced

Listed in {doc}`/guides/reproduction` ("Not yet reproduced"): the source's own abstraction
(Rungger and Reissig 2017, `rungger2017arbitrarily`), whose exact bounds (47.68 and 17.65
for the pendulum) ddma's grids do not regenerate, and the pendulum's fourth grid
(Algorithm 1 as listed transitions needs about 60 GB).
