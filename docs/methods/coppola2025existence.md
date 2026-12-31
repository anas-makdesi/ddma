# Coppola et al. 2025: finite models with an error bound per state

**Source:** `coppola2025existence` (Coppola, Schnitzer, Giacobbe, Abate and Mazo, *Existence and synthesis of
multi-resolution approximate bisimulations for continuous-state dynamical systems*, arXiv:2509.17739v1).
**Code:** {mod}`ddma.methods.multiresolution_bisimulation`; tests `tests/test_multiresolution_bisimulation.py`;
reproduction `reproductions/arxiv2025_coppola.py`. **Theory:** [R-0152](../theory/R-0152.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the systems have no inputs, while every task of the harness asks for a controller.
  The page compares with a plain grid below.

## System class

$x^+ = f(x)$ on a box $X$, without inputs and disturbances. $f$ is known: linear, polynomial, or polynomial in pieces.

## Idea

Most finite models have one error bound for all states. Here the user says how large the error may be at each
place, for example small near the origin and large far away. The model gets few states where much error is
allowed. State $q$ has a point $\xi_q$, one next state $\delta(q)$, and a set $R_q$ of states of the system that it stands
for. The sets are cells of a Voronoi diagram, made larger until $f$ maps each set into the set of the next state. They overlap.

1. Sample pairs $(x, f(x))$ and cluster them; the centres are the points $\xi_q$.
2. Follow the graph of the model and enlarge each cell as little as possible.
3. Where a set is larger than the error allows, cut this cell and all cells that lead to it (only this cell if it is too large before it grows), and start again.
4. The solver Z3 looks for a state that breaks the claim. If there is none, the claim is proven. Otherwise the state joins
   the samples.

```python
import numpy as np
from ddma.core import Box
from ddma.core.system.statespace import LinearSystem
from ddma.methods.multiresolution_bisimulation import multiresolution_bisimulation

system = LinearSystem(
    A=[[0.4, -0.4], [0.4, 0.4]],
    B=np.zeros((2, 0)),
    state_space=Box([-1, -1], [1, 1]),
    input_space=Box(np.zeros(0), np.zeros(0)),
)
m = multiresolution_bisimulation(system, lambda p: 0.3 * np.linalg.norm(p, axis=1) + 0.5, 30)
m.describe()  # bisimulation, 30 states, bounds 0.25 to 0.457, meshes tried [30]
m.run([0.9, -0.7], 5)  # the states of the model along the run from (0.9, -0.7)
m.avoids(Box([0.7, 0.7], [1, 1]), start=Box([-0.3, -0.3], [0.3, 0.3]))  # True: proven
```

Write the step map of a {class}`~ddma.core.system.statespace.DiscreteTimeSystem` with `+`, `-`, `*`, whole powers and
{func}`~ddma.methods.multiresolution_bisimulation.piecewise`, so that the solver can read it.

## Guarantee

Take any $x_0 \in X$ and the run of the model from the cell of $x_0$. At every step $k$ the state $x_k$ is within
`bounds[q_k]` of `points[q_k]`, and this bound is at most the one asked for. If no step leaves $X$ (Z3 proves it), the relation is a
bisimulation. If steps can leave $X$, the statement holds until the run leaves, and only in this
direction. Then `as_abstraction()` and `finite_transitions()` refuse, because the finite model does not show where runs leave; `run` and `avoids` work. The proof trusts Z3 and takes the constants of $f$ as written.

## Choices of ddma

- *One factor per side of a cell.* The source scales a cell with one factor (its (17)) and allows more general shapes in
  Remark 3. With one factor per cell our search finds no model from the source's numbers of states (30 and 200): more than
  1,400 cells were tried from three random starts each. With one factor per side the
  first mesh works. The paper does not say which form its experiments use. `template="cell"` gives the printed form.
- *New mesh after a cut.* ddma takes the Voronoi cells of the old and new points (`refine="voronoi"`). The source keeps the
  halves (`refine="cut"`).
- *Slow cycles.* A cycle of cells that still grows after `max_passes` = 300 rounds counts as failed. Raise the number for systems that shrink
  distances slowly.
- *Cycles.* The least factors exist on every graph (R-0152, item 2), so cycles are repeated until nothing changes. The source
  solves each cycle as one problem.
- *Points near small bounds.* The clustering weights a sample with one over the error allowed there.

## Known issues

1. **Thm. 2 is too general as printed.** It is stated for every positive function $\varepsilon(x, \xi)$. For $\varepsilon(x, \xi) = |x - \xi| / 2$ ($x \ne \xi$),
   $\varepsilon(x, x) = 1$, no finite model exists. The proof uses a function of $\xi$ only, which the paper assumes from Sec. V-C on "for notational simplicity".
   In that case the theorem is true, also with continuity of $f$ in place of its assumption that runs stay close to each other (R-0152, items 3 and 4). So the
   examples and the algorithm are not affected.
2. **Thm. 2 covers no system beyond the known class.** The systems whose runs stay close to each other (δ-UB) are more than the
   incrementally stable ones (δ-GAS). But Thm. 2 also asks for a compact set and an attracting stable equilibrium, and then every
   continuous system is δ-GAS (R-0152, item 5). The same holds for
   Cor. 4 when the system stops at the edge of the domain: all runs are then finite. Compared with Cor. 1, Thm. 2 adds only errors without a positive lower bound.
3. **The example "Non δ-GAS System" (Sec. VII-C) is δ-GAS on its domain.** For first differences $a$ and $b$ of two runs, the differences after $k$ steps are at most
   $2^{-k} |a|$ and $2^{-k} (|b| + 12 |a|)$. The distance can grow at first, which the definition allows. On the whole plane the system is not δ-GAS.
4. **Domains that steps leave.** The definitions need $f : X \to X$. In Sec. VII-C $f(3, 5) = (1.5, 7)$ lies outside $X = [-0.5, 3] \times [-0.5, 5]$, and in
   Example 1 $f(16) = 32 \notin [1, 16]$. No relation can then meet the printed definition. Cor. 4 asks for a domain that every run
   leaves, so with $f : X \to X$ it speaks about no system. ddma reads the system as one that stops, and then all this makes sense.
5. **Prop. 1, first item.** The minimum of $\varepsilon$ has to be taken over all pairs, not only over those with $d(x, \xi) \le \varepsilon(x, \xi)$. Take $\varepsilon = 1$ for
   $|x - \xi| \le 1/2$ and $0.1$ otherwise. The printed minimum is 1, but a pair at distance 0.8 is within 1 and not within $\varepsilon$. This needs an $\varepsilon$ that
   jumps in $x$ or a domain that is not convex, so the examples are not affected.
6. That 16 states are the fewest in Example 1 is stated without a proof; ddma did not check it.

## Results

The clusters are random and the authors' code is not published, so the numbers of states agree only roughly.

| experiment | source | ddma |
|---|---|---|
| Examples 1 to 3 | 16, 32, 8 states; one state per power of 2 | the same models, proven (Example 3 on $[1, 1024]$) |
| VII-A, $0.3 \lVert \xi \rVert + 0.5$ | 30 states | 30 |
| VII-A, $0.3 \lVert \xi \rVert + 0.3$ | 200 | 200 |
| VII-B, error 0.5 | 150, then 171; largest bound about 0.4 | 150, then 162; largest bound 0.46 |
| VII-C, from 400 states | 400 | 400 |
| VII-C, from 300 states | 300, then 358 | 300 |
| VII-D | 300 | 300, on $[-1, 1]^2$ (the source gives no domain) |
| Table I, error 0.3 / 0.2 / 0.1 | 152 / 203 / 1431 | 78 / 236 / 2977 |

**A plain grid needs no more states than the source reports in all but one case.** Take the centres of equal squares as points and keep the rest of the method. In the order of the rows from
VII-A on, 25, 81, 49, 121 and 81 cells are enough (VII-C once), and 81, 289 and 1089 for Table I. Only for the error 0.2 is this more than the source's
number. So in these examples the few states come from the sets that fit the dynamics, not from the clusters.

Bounds are proven upper bounds on the distance; `margin` makes them a little larger than necessary.

**Not reproduced** (`docs/REPRODUCTION.md`): the column of Tazaki and Imura in Table I (their method is not in ddma), the
curves of Figs. 5 to 8, which depend on the random clusters, and the run times.

## Complexity

One question to Z3 per side of a cell and one per cell for its radius, each with $n$ real variables. In two
dimensions this is about 10 s for 200 cells. In three dimensions the questions about the radius are slow (27 cells: 50 s), so
the method is for two or three states.
