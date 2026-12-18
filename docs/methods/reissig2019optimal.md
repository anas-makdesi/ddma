# Symbolic optimal control: proven upper bounds on cost (Reissig, Rungger 2019)

Source: Reissig and Rungger, *Symbolic Optimal Control*, IEEE TAC 64(6):2224-2239, 2019
(`reissig2019symbolic`, arXiv:1709.07333). Core change CR-5 (requirement 4, costs). Theory
register: [R-0067](../theory/R-0067.md) (published), R-0068 (new, reviewed).

Decided with Anas (2026-12-14): upper bounds first (lower bounds, from the two-sided relations
of Mazo and Tabuada 2011, come later); the source's general cost form; time to target as the
default cost when methods are compared.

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
Costs are worst case over disturbances; expected costs of stochastic systems are wave 6.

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

- The source's own abstraction of sampled continuous-time systems (Sec. VI-B: assumption
  (A5) with constants $A_0, \dots, A_3$, inter-sample subdivision $k$, numerical error $\gamma$
  of a Taylor integrator). ddma's growth-bound grids (Reissig et al. 2017) satisfy the
  transition condition; the cost conditions (29c)-(29d) on Lipschitz-type cost bounds are not
  built.
- Lower bounds (Mazo and Tabuada 2011), expected costs (wave 6). Time to target is in the
  comparison harness (metrics `time_to_target`, `time_to_target_common`, guide
  {doc}`/guides/comparison`); other costs are not.

## Not yet reproduced

Listed in {doc}`/guides/reproduction` ("Not yet reproduced"): Sec. VIII-B inverted pendulum (bounds
47.68 and 17.65 at the initial state) and Sec. VIII-C homicidal chauffeur (capture-time
bounds 17.0 s and 5.3 s). Both need the source's Sec. VI-B abstraction, and the initial states
are only marked in the figures, not given as numbers.
