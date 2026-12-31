# Successors from samples, right for most states (Devonport, Saoud, Arcak 2021)

**Source:** `devonport2021symbolic` (CDC 2021), read in full in arXiv:2104.13901 on 2026-12-22;
numbers of theorems and sections are those of that version.
**Code:** {mod}`ddma.methods.pac_abstraction`, relation and guarantees {mod}`ddma.core.relation.coverage`;
reproduction `reproductions/cdc2021_devonport.py` (roadmap M2.18, wave 7).
**Theory:** {doc}`R-0097 </theory/R-0097>`.

## Status

- MATLAB: planned (the relation kind is in the shared table; its checks and the method are
  Python only).
- Comparison: registered (`ddma.pac_abstraction.reach`), entries without disturbance.

## Idea

The system $x^+ = f(x, u)$ is deterministic and can only be simulated. The state set is cut into
cells, the input set into points. For every cell $X_q$ and input $u_p$, draw $M$ states uniformly
from the cell, simulate one step from each, and take the cells that were hit as the successors
$\Delta_a(q, p)$ (Alg. 1). Nothing else is assumed about $f$ but that it is measurable: no Lipschitz constant, no growth
bound, no continuity.

## What the abstraction means

With confidence $1 - \beta$ over the samples, for every cell and input **at once**: a state drawn
uniformly from the cell has its successor in one of the recorded cells with probability at least
$1 - \zeta$ (Def. 4 and Thm. 2; the source writes $\mu$ for $\zeta$ and $\delta$ for $\beta$). The
states where this fails are few, but they exist, and nobody knows where they are.

| question | answer |
|---|---|
| one move, from a state drawn uniformly in its cell | succeeds with probability at least $1 - \zeta$ |
| $m$ moves, if the state were drawn again in its cell before every move (Thm. 1) | at least $(1 - \zeta)^m$ |
| $m \ge 2$ moves of the real system | no positive bound in general (R-0097, item 3) |
| the same, if the state's density in its later cells is at most $\bar k$ times uniform | at least $(1 - \zeta)(1 - \bar k \zeta)^{m-1}$ (elementary, ddma's own) |
| one given start state | nothing |

So {func}`ddma.core.refine` refuses this abstraction.
{class}`~ddma.methods.pac_abstraction.PacReachController` gives the inputs and a guarantee that
names its reading, and proves no number of steps. In the comparison the method answers "yes" at no
state, although it has a winning set.

In the source's example the goal takes up to 24 moves and $\zeta = 0.1$. Theorem 1 then gives
$0.9^{24} \approx 0.08$, also for the redrawn state. A useful number needs a much smaller $\zeta$:
0.95 over 24 moves needs $\zeta \le 0.0021$.

## Sample size

{func}`~ddma.methods.pac_abstraction.pac_sample_size` has two rules:

- `bound="paper"` (Thm. 2): $M \ge \frac1\zeta (n_x \ln 2 + \ln \frac{n_x n_u}{\beta})$. It grows
  with the number of cells $n_x$ of the whole grid.
- `bound="visited"` (Campi, Garatti and Ramponi 2018, Thm. 1, applied to one pair at a time; R-0097 item 5): pairs that hit more than
  $D$ cells are disabled, and $M$ grows with $D$ and with the logarithm of the number of pairs,
  not with $n_x$ itself. For the source's example
  1,541 samples per pair instead of 23,655.

## Choices of ddma

- A pair with a sample that leaves the state set is disabled; the source assumes that successors
  stay inside.
- The precision is half the diagonal of a cell. The source gives $\varepsilon = 1$ for cells whose
  half diagonal is 0.45, which is also true.
- `translation` samples one cell along axes on which the system moves the same way everywhere (the
  position of a vehicle), and `periodic` wraps an angle.
- Target cells lie inside the target and avoid cells contain every cell that meets an obstacle.

## Example of the source

The marine vessel of Sec. IV (`marine_vessel` in {mod}`ddma.benchmarks`), 3,375 cells, 64 inputs,
{download}`expected output <../../reproductions/expected/cdc2021_devonport.txt>`:

| | source | ddma |
|---|---|---|
| samples per pair | 23,655 | 23,655 |
| two runs of Fig. 2 reach the target in under 2 minutes | yes | yes (95 s and 65 s) |
| states controllable in 2 minutes | more than 92 % of the state space | 82.9 % of all cells, 91.5 % of the cells free of obstacles |

The last line is **not reproduced**. Obstacle cells are 9.3 % of the grid when every cell that
meets an obstacle counts, so at most 90.7 % of the state space can be won. The source does not say
which cells it counts or whether the heading wraps. Over all readings we tried, only the one where
no cell counts as an obstacle (none lies fully inside one) passes 92 % of the state space: 94.7 %,
or 98.7 % with the heading wrapped.

"In 2 minutes" is counted as at most 24 periods; strictly less than 2 minutes is one period less and
wins about 1 point less.

In simulation the result is far better than its guarantee: with 20,000 new states per pair, the
largest share of a cell that a pair missed was 0.04 % (10 % is allowed), and all 20,000 simulated
runs reached the target. All this is at the sampling instants. Between two of them the vessel moves
up to 0.93 m and the obstacles are 0.5 m thick; about one run in a thousand crossed one.

## Comparison on the vessel

Full preset: the source's grid and inputs, heading not wrapped (2026-12-22). The share is that of
the states outside the obstacles; the methods with a guarantee "every state" won no state whose
simulated run failed.

| method | uses | states won | guarantee | samples | time |
|---|---|---|---|---|---|
| `ddma.symbolic.flow_bound` | model (growth bound) | 81.4 % | every state | 216,000 | under 1 s |
| `ddma.multilayer.lazy_reach` | model | 81.4 % | every state | 189,120 | under 1 s |
| `ddma.cell_shape.flow_bound` | model, own cell shape | 52.6 % | every state | 215,040 | under 1 s |
| `ddma.durations.reach` | model, longer steps too | 89.6 % | every state | 1,512,000 | 6 s |
| `ddma.forward_complete.reach` | model | 3.6 % | every state | 216,000 | under 1 s |
| `ddma.jacobian_image.reach` | derivative bounds | 45.5 % | every state | 1,906,624 | under 1 s |
| `ddma.symbolic.bounded_derivatives.reach` | data, derivative bounds | 45.5 % | every state | 6,048,000 | 168 s |
| `ddma.symbolic.bounded_derivatives.estimated.reach` | data, estimated derivative bounds | 7.8 % | every state, if the estimated bounds hold | 6,068,000 | 156 s |
| `ddma.pac_abstraction.reach` | samples only | 82.5 % | most states of a cell, for one move | 310,176,000 | 196 s |

The growth bound of the known model wins about as much as the samples, and its guarantee holds
for every state. The samples win more than the bounded-derivative models, which know bounds on
the derivatives, but they need about 50 times more simulations and prove much less. So the sampled
abstraction is an option when nothing is known about the system, not a stronger one.

The winning share is sensitive to the edge of the target: with $\pi/3$ typed as the target's lower
heading, the grid edge falls one rounding step below it, one of the two heading layers of target cells is
lost and
every one-step method wins 1.8 to 4 % (cell shapes: 52 %). The entry moves the two edges outward
by one rounding step.

## Misprints in the source

- Sec. IV, second equation: $u_2 \sin x_3$ should be $u_1 \sin x_3$ (as Meyer et al. 2021,
  eq. (10.4)). The equations also contain disturbances $d_1, d_2, d_3$ with no set given; the method
  is for deterministic systems, so ddma takes them as 0.
- Prop. 1 is false as printed (two-sided); Thm. 2, which uses it, is right (R-0097, item 5).
- Proof of Thm. 1: "$\le (1 - \mu)^m$" should be "$\ge$".
- The remark after Def. 4 says that $\mu, \delta \to 0$ gives the usual relation; states of
  probability 0 are still left out (R-0097, item 3).
