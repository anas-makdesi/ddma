# Calbert et al. 2024: control without memory of the abstract state

**Source:** `calbert2024memoryless` (HSCC 2024; read as the preprint arXiv:2403.09556v1). Follow-up:
`calbert2026characterizing`. **Code:** {mod}`ddma.methods.memoryless_concretization`; tests
`tests/test_memoryless_concretization.py`; reproduction `reproductions/hscc2024_calbert.py`. **Theory:**
[R-0147](../theory/R-0147.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.memoryless_concretization.safety`, `ddma.memoryless_concretization.reach`).

## Idea

A controller is found on a finite abstraction and must then run on the real system. The simplest way: measure the state, take a
cell that contains it, and apply what the abstract controller says there. When cells overlap this can go wrong. After a step the
state may lie in two cells, only one of which the abstraction expected. The controller would have to remember where the abstraction
is.

The source asks more of the abstraction instead: a step must lead to **all** cells that contain the new state. This is the
*memoryless concretization relation*, written $T_c \preceq_{MCR} T_a$ in ddma. Then no memory is needed. It lies between two known relations:

| relation | input for a cell | new state in several cells | controller |
|---|---|---|---|
| feedback refinement (Reissig et al. 2017) | one constant input | all must be expected | the cell is enough |
| **memoryless concretization** | may depend on the state | all must be expected | the state is enough |
| alternating simulation (Tabuada 2009) | may depend on the state | one must be expected | needs memory |

When every state lies in exactly one cell the last two agree. What is left is the first difference: an abstract input may stand for a **local
feedback** $\kappa(x)$, which can pull the states of a cell together.

## System class and what ddma builds

The source defines the relation for any transition systems and shows two small examples. It does not say how to build an
abstraction. ddma adds one for

$$x^+ \in f(x, u) + [w^-, w^+], \qquad x \in X, \quad u \in U \text{ (boxes)},$$

with $f$ known and bounds on its derivatives. The cells are those of a grid, made wider by a chosen share so that they overlap (default 0).
An abstract input is an input point $u_i$ and a gain $K$: in cell $q$ with centre $c_q$

$$\kappa(x) = v + K (x - c_q),$$

where $v$ is $u_i$, moved just enough for $\kappa(x) \in U$ on the whole cell. The gain 0 is one of the default gains. The box around the next
states comes from the growth cones of Anas Makdesi's thesis (`makdesi2023thesis`, Sec. 3.1.2), applied to $f(x, \kappa(x))$.

```python
import numpy as np
from ddma.core import Box
from ddma.methods.memoryless_concretization import feedback_abstraction

A, B = np.array([[1.2, 0.3], [-0.2, 1.1]]), np.array([[0.0, 0.4], [1.0, 0.2]])
X = U = Box([-1, -1], [1, 1])
axis = np.linspace(-1, 1, 5)
abstraction = feedback_abstraction(
    lambda x, u: x @ A.T + u @ B.T,  # rows of states and inputs
    (A, A, B, B),  # lower and upper bounds of the derivatives
    X,
    U,
    cells=12,
    inputs=[[a, b] for a in axis for b in axis],
    w_lo=-0.01,
    w_hi=0.01,
)
controller = abstraction.reach_avoid(Box([-0.2, -0.2], [0.2, 0.2]))
x = [0.5, 0.5]
controller.contains([x]), controller.steps_bound([x]), controller(x)
```

The finite tools of the source are there too: {func}`~ddma.methods.memoryless_concretization.extended_relation` and
{func}`~ddma.methods.memoryless_concretization.relation_counterexample` (which relation holds),
{func}`~ddma.methods.memoryless_concretization.memoryless_inputs` (the controller) and
{func}`~ddma.methods.memoryless_concretization.memoryless_extension` (transitions to add). The relation is a kind of ddma's
registry, `memoryless_concretization`: {func}`ddma.core.refine`, {func}`ddma.core.compose` and {func}`ddma.core.check_relation` work with it.

## Guarantee

If the bounds on the derivatives hold, the controller keeps the state in the safe set for ever, or reaches the target without entering the
sets to avoid, from every state it claims, for every disturbance. A step that could leave the grid by the last digit is refused (as long as $f$ itself is computed to a relative $10^{-12}$). The number of steps to the target is bounded. A state counts as won as soon as
**one** of its cells wins [elementary, R-0147].

## What ddma found

1. **Theorem 4 of the source is wrong as printed.** It says that, however one names the cells along a run, the result is a run of the
   abstraction. In the source's own Fig. 5, state 2 lies in the cells $b$ and $c$. The controller takes the input of $b$ and
   goes to state 5. Whoever reads state 2 as $c$ expects $d$, which is another state. The statement is true for the cells that the controller itself used, and that is
   enough: the controller still works. In random small examples the printed version fails for 47 of 580 relations, the
   corrected one for none.
2. **The target.** The source lets the abstract target contain cells that only touch the real target. Then the abstraction can report success where the
   system never arrives. ddma takes cells inside the target.
3. Smaller points, also about the follow-up paper, are in R-0147.

## Results

**The source's examples.** Everything it states about Fig. 5 is confirmed except Theorem 4: the relation, the interface, the two abstract solutions, one of
which fails on the system without memory, and the extension $S_2'$. For Fig. 9 ($x^+ = x + u$, reach 0): with constant
inputs only the target itself wins, with feedback every state does.

**Constant inputs against feedbacks**, same grid and input points, share of the states won:

| system | goal | constant inputs (`ddma.jacobian_image`) | with feedbacks (this page) |
|---|---|---|---|
| unstable, two states, 12 x 12 cells (script) | reach $[-0.2, 0.2]^2$ | 7.2 % | 95.9 % |
| same | reach $[-0.4, 0.4]^2$ | 95.9 % | 95.9 % |
| `marine_vessel`, 40 cells per axis, 27 input points | reach | 92.2 %, one of the two given starts | 92.6 %, both given starts |
| `lorenz_tac`, quick grid | stay safe | 56.0 % | 57.2 % |
| `jet_engine_lavaei`, quick grid | stay safe | 18.7 % | 19.0 % |
| `acc2d_l4dc`, quick grid | stay safe | 90.5 % | 88.7 % |
| other entries for safety, quick grid | stay safe | | same |

The loss on `acc2d_l4dc` comes from the border of the grid, not from the feedbacks: some steps may end exactly on it, within rounding.
This method refuses them, since a state outside every cell gets no input; `ddma.jacobian_image` accepts a step that is computed to end exactly on the border.

So feedbacks matter when the target is about as small as a cell and little time is left for a natural contraction. For the benchmark
entries, which are sampled quickly, the gain is small and costs two to three times the transitions. With a gain for all cells computed from
the middle of the derivative bounds, nothing is gained when these bounds are symmetric around 0 (the vehicle entries).

**Overlap rarely pays on a grid.** On `acc2d_l4dc` (20 cells per axis) cells wider by 25 % and 50 % on each side win 89.2 % and 80.0 %, against 88.7 %
without overlap; on `jet_engine_lavaei` they win nothing, against 19.0 %. Each step must expect more cells. Overlap can win slightly more when the goal does not fit the grid lines.

## Complexity

With $G$ gains (default 3), $|P|$ input points and $|Q|$ cells: $G |P| |Q|$ box images, the fixed point on $G |P|$ inputs, and for each
measured state a lookup of its cells.
