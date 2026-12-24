# Safety control with overlapping subsystems (Meyer, Girard and Witrant 2018)

**Source:** `meyer2018compositional` (IEEE TAC 63(6), 1835-1841, 2018; read in full as arXiv:1704.07124v2, whose numbering is used here; the
journal version was not read), Defs. (3) to (7), (10), Thms. 3, 5, 7, Props. 2, 6, Lemma 4, Cor. 8, Sec. VI. Theory register
[R-0158](../theory/R-0158.md).
**Code:** {mod}`ddma.methods.overlapping` ({class}`~ddma.methods.overlapping.Decomposition`,
{func}`~ddma.methods.overlapping.overlapping_abstraction`); comparison method `ddma.overlapping.safety`; reproduction
`reproductions/tac2018_meyer.py`; tests `tests/test_overlapping.py`.

Catalogue entry #71 of the [abstraction-methods plan](https://claude.ai/artifact/1pe6XfVMirekhkQQ3acG2s), wave 12.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.overlapping.safety`), task `invariant_set`, on entries with at least two inputs and Jacobian bounds.

## Problem

Keep $x^+ \in f(x, u) + W$ in a box $X$ for ever. A grid on all of $X$ has $k^{n_x}$ cells: with 10 cells per axis, 20 states give $10^{20}$.
In many systems each state depends on a few others only. For example, the temperature of a room depends on its own heater and on the rooms next to it.

The system is split into subsystems. Subsystem $\sigma$ **controls** the states $I^c_\sigma$ with the inputs $J_\sigma$ and
**models** the states $I_\sigma \supseteq I^c_\sigma$. Every state is controlled once, but may be modelled several times. In a ring of rooms, subsystem $i$ controls room $i$ and
models rooms $i - 1$, $i$, $i + 1$.

## Assumptions

- The safe set is the box $X$ on which the abstraction is built, and $U$ is a box (a special case of Assumption 1 of the source, which allows products of other sets).
- A box $\overline F$ around the next states is known for boxes of states and inputs. ddma's
  {class}`~ddma.methods.overlapping.MixedMonotoneImage` gets it from two evaluations per output and bounds on the derivatives
  (`meyer2021interval`, Prop. 4.2); other box images can be used.
- Theorem 7 and Corollary 8 also need that $\overline F$ grows with its arguments (Assumption 3), which this box image does.

## Abstraction and relation

For a cell $q_\sigma$ of the modelled states and an input point $p_\sigma$, everything that the subsystem does not model may be anywhere in $X$ and $U$:

$$\Phi_\sigma(q_\sigma, p_\sigma) = \overline F\big(X \cap \pi_{I_\sigma}^{-1}(q_\sigma),\ U \cap \pi_{J_\sigma}^{-1}(\{p_\sigma\})\big). \tag{3}$$

The successors are the cells of the modelled states that meet $\Phi_\sigma$ (4). The pair may leave $X$ when a *controlled* state may leave it, or when no
cell is met (5). If only a state that another subsystem controls may leave, nothing is recorded: the other subsystem takes care of it.

The composition $S_c$ allows a transition when every subsystem allows its part of it ((6), (7)). The system is related to $S_c$ by a feedback
refinement relation, "the state lies in the cell" (Thm. 3).

## Main results (R-0158)

- The controller $C_c(x) = \{u : u_{J_\sigma} \in C^*_\sigma(q_\sigma(x))\ \forall \sigma\}$, made of the largest safety controllers $C^*_\sigma$ of the
  subsystems, keeps $S_c$ and the system in $X$ (Thm. 5). $S_c$ is never built.
- It is the largest safety controller of $S_c$ when nothing overlaps (Prop. 6). In general it can be smaller (Sec. IV-A), and even empty when every subsystem has a controller (Remark 5).
- A decomposition that models and controls more gives a more precise $S_c$ (Thm. 7), and a larger controller when it has no overlap itself (Cor. 8).
  For example, the controller with overlaps is never larger than the one of the whole grid.

## What ddma adds

All of it is elementary, see R-0158: a subsystem may have no input; the number of winning cells is counted exactly without listing them, also for $10^{20}$ cells;
$S_c$ is written down for small systems, as index boxes.
{func}`~ddma.methods.overlapping.decompose_by_influence` proposes a decomposition from derivative bounds: each state goes to the input that moves it most,
and each subsystem also models the states that act on its own. Every decomposition is sound; this one is a guess.

## Guarantee

`published`: from every state in the domain, with any allowed inputs, the system stays in $X$ for ever, given the derivative bounds and the disturbance box.

This is up to rounding: a step that ends exactly on the edge of $X$ can be computed as slightly outside (by about $4 \cdot 10^{-15}$ on the rooms), and the controller then gives no input. A simulation that starts on cell edges can meet this.

## Use

```python
import numpy as np
from ddma import RectangularPartition
from ddma.benchmarks import circular_rooms
from ddma.methods.overlapping import (
    MixedMonotoneImage,
    decompose_by_influence,
    overlapping_abstraction,
)

rooms = circular_rooms.rooms(20)  # 20 temperatures, to be kept in [19, 21]
X, U = rooms.state_space, rooms.input_space
J_lo, J_hi = circular_rooms.jacobian_bounds(X)
image = MixedMonotoneImage(lambda x, u: rooms.step(x, u, np.zeros((1, 0))), J_lo, J_hi)
split = decompose_by_influence(J_lo, J_hi, X, U)  # room i with its two neighbours
grid = RectangularPartition.uniform(X.lo, X.hi, [10] * 20)
values = [np.linspace(0, 0.6, 5)] * 20
controller = overlapping_abstraction(image, grid, U, values, split).safety()
controller.n_winning()  # 10^20: all cells
controller.safe_input(np.full(20, 19.5))
```

## Complexity

One box image per pair of cell and input point of a subsystem: $\sum_\sigma \prod_{i \in I_\sigma} |P_i| \prod_{j \in J_\sigma} |V_j|$ pairs, and at most one round of the
fixed point per cell (the source counts $|P_i|^2$ and $|P_i|^3$, Sec. V-C, because it lists successors). The cost is exponential only in the number of states and inputs of one
subsystem, and polynomial in $n_x$.

## Known issues

- One number of Table I differs, see below.
- The joined controller can be much smaller than the largest one (Sec. IV-A). In the paper's own example with 5 cells per room it is empty, because the subsystem of room 4 alone has no controller, although the largest safety controller of $S_c$ has 525 cells.

## Reproduction

`reproductions/tac2018_meyer.py` (quick tier; `--full` adds the whole grid with 20 cells per room). Four rooms, $X = [17, 22] \times [19, 22] \times [20, 23]
\times [20, 22]$, number of winning cells, the same for 3 and 4 input values per room:

| cells per room | all cells | whole grid: paper, ddma | overlapping: paper, ddma | without overlap: paper, ddma |
|---|---|---|---|---|
| 5 | 625 | 525, 525 | 0, 0 | 0, 0 |
| 10 | 10 000 | 8 900, 8 900 | 8 710, 8 710 | 0, 0 |
| 20 | 160 000 | **145 180, 145 200** | 143 480, 143 480 | 0, 0 |

The entry in bold is not reproduced. Exact integer arithmetic, written without the module and for 3 input values, also gives 145 200. When steps that reach exactly the edge of $X$ count as
leaving, it gives 145 140. The printed number lies between the two, so rounding at the edge in the authors' program may explain it; this
was not confirmed.

Case 2, 20 rooms with $X = [19, 21]^{20}$: the overlapping subsystems keep all $10^{20}$ cells safe, those without overlap none, as in the paper.
Not reproduced: the times of Table II (another computer and program) and Fig. 2 as a picture (its grid is not stated).

On the four rooms with 10 cells and 3 input values, in the comparison harness (share of random states of $X$ from which safety is certified): 87 % in 0.02 s, against 89 % in 0.6 s for
`ddma.mixed_monotone.sign_stable` and 89 % in 5.4 s for `ddma.jacobian_image.safety`, which use the whole grid. On the chains with 10 states and 10 inputs
(`nonlinear_chain_10d`, `nonlinear_chain_10d_open`) the whole-grid methods cannot run, and this one certifies all of $X$ in about 3 s.

## Open

- Other goals than safety, and continuous time.
- Refining only some cells of some subsystems.
- A search for a good decomposition.
- MATLAB parity.
