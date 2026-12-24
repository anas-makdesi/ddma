# Smaller models of monotone systems from their steady states (Kawano et al. 2020)

**Source:** `kawano2020datadriven` (Kawano, Besselink, Scherpen and Cao, *Data-driven model reduction of monotone systems by nonlinear DC gains*,
IEEE TAC 65(5), 2094-2106, 2020; the published version, read in full), Defs. 3.1, 3.4, Thms. 3.5, 4.1, 4.5, Prop. 4.3, Secs. III-C, IV, V.
Theory register [R-0169](../theory/R-0169.md).
**Code:** {mod}`ddma.methods.dc_gain_reduction`; for control {func}`~ddma.methods.reduced_control.projected_reduction`; reproduction
`reproductions/tac2020_kawano.py`; tests `tests/test_dc_gain_reduction.py`.

Catalogue entry #266 of the [abstraction-methods plan](https://claude.ai/artifact/1pe6XfVMirekhkQQ3acG2s), wave 13.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.dc_gain_reduction.truncate.k2`, `ddma.dc_gain_reduction.truncate.k3`, `ddma.dc_gain_reduction.truncate.k2.least_error`, `ddma.dc_gain_reduction.truncate.k3.least_error`).

## Problem

$\dot x = f(x, u)$, $y = h(x)$ (or $x^+ = f(x, u)$) has many states, for example the genes of a network. Find a small system with almost the same output,
whose states still mean something and which is still monotone. Balanced truncation mixes all states and loses both.

## Assumptions

- $x \ge 0$, $u \ge 0$, $f(0, 0) = 0$, $h(0) = 0$, and the system is monotone: larger initial states and inputs give larger states and outputs. ddma checks this for
  linear systems (signs of $A$, $B$, $C$) and assumes it for others.
- Runs exist for all times (recorded as an assumption that is not checked, for nonlinear systems in continuous time).
- With the constant input $a \mathbf 1$ the run from 0 converges to a steady state $w(a)$.
- $f$ is known. "Data-driven" in the title concerns the choice of the states and of $\Pi$ (below), which need runs only; both small models evaluate $f$.

## Idea

$w_i(a) / a$, the **nonlinear dc gain**, says how strongly the inputs reach state $i$. It comes from simulated or measured runs.

- **Truncation.** Delete the states with a small gain and put 0 in their place, $\dot x_r = f_1(x_r, 0, u)$.
- **Clustering.** Join states with similar gains. The state of the small model is the sum of each cluster, $x_c = \Gamma x$, and $\dot x_c = \Gamma f(\Pi(x_c), u)$, where the map $\Pi$ goes
  back from sums to states with $\Pi(\Gamma w(a)) = w(a)$. Then $\Gamma w(a)$ is a steady state of the small model.

## Guarantee

- **Truncation:** for the same input $y_r(t) \le y(t)$ at all times (Thm. 4.1), from every initial state (R-0169, item 3). For linear systems from 0, the largest error over all inputs $0 \le u \le \bar u$ and all times is known exactly (item 4). For
  nonlinear ones there is no upper bound on the error. {meth}`~ddma.methods.dc_gain_reduction.TruncatedModel.as_abstraction` gives the relation with the assumption "monotone" marked as checked or not.
- **Clustering:** the small model is monotone, and its runs stay below $\Gamma w(a)$ if $\Pi$ is exact there (Thm. 4.5). There is no bound on the error, and the run from 0 can stop at a steady state below $\Gamma w(a)$ (see "Known issues").

## What ddma does differently

- **$\Pi$ without a neural network.** The source trains one and calls finding $\Pi$ the main difficulty. A trained network meets neither $\Pi(0) = 0$ nor the sign conditions of Thm. 4.5 by itself. {class}`~ddma.methods.dc_gain_reduction.SteadyStateInterpolation`
  joins the points $(\Gamma w(a_k), w(a_k))$ by straight lines. With exact points it meets the conditions that the proof uses at these amplitudes (item 5).
- **Bounds from above.** End points of finite runs lie below $w(a)$, and then the proof that the small model stays bounded fails (item 6).
  {func}`~ddma.methods.dc_gain_reduction.steady_upper_bounds` finds points $z$ with $f(z, a \mathbf 1) \le 0$, which no run with inputs up to $a$ exceeds. The search can fail although such a point exists, and with several steady states it can end far above $w(a)$, so compare the two.
- **Choice of states.** The gain $w$ sees only how the input reaches a state, not whether the state matters for the output. For linear systems
  {func}`~ddma.methods.dc_gain_reduction.output_weighted_gain` uses both (`sarkar2024cooperative`), and `truncation_error` gives the exact error of any choice.

## Use

```python
import numpy as np
from ddma.core import Box, ContinuousTimeSystem
from ddma.methods.dc_gain_reduction import (
    cluster_model,
    cluster_states,
    nonlinear_dc_gain,
    select_states,
    steady_upper_bounds,
    truncate,
)

W = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]])  # gene 1 acts on 2 and 3, gene 2 on 3


def f(x, u, w=None):
    z = x @ W.T + u @ np.array([[1.0, 0, 0]])
    return z / (1 + z) - x


genes = ContinuousTimeSystem(f, Box([0] * 3, [np.inf] * 3), Box([0], [np.inf]))
gains = nonlinear_dc_gain(genes, [0.5, 1.0, 1.5], horizon=50)
small = truncate(genes, select_states(gains.average, 2))
bounds = steady_upper_bounds(genes, gains, horizon=50)
joined = cluster_model(genes, bounds, cluster_states(gains, clusters=2))
joined.bounded_by(1.5, bounds.states[-1])  # True: no run with u <= 1.5 exceeds it
```

## Complexity

One run of the system per amplitude, together in one batch. Clustering: $O(K n^2)$ for $K$ amplitudes and $n$ states. Bounds from above: for linear systems one linear solve and one run per amplitude; otherwise two runs, and more (also longer ones) when the first try fails.

## Known issues

- **Thm. 3.5, "only if", is false.** The source says that every output level can be reached only if $h_i(w(a))$ takes every value. But $w$ can jump: for $\dot x = -x + 1.8\, x^2 / (1 + x^2) + u$ it jumps from 0.35 to 1.25,
  and still a varying input leads to every level in between and holds it there. The remark after the theorem on the largest reachable set fails in the same way. The "if" part, the only one that the reduction uses, is right (R-0169, item 2).
- **The clustered model can settle far below the system**, also with an exact $\Pi$: in a system of two states with a steep switch the sum of the states is 5.5 and the clustered model stops at 0.81 (R-0169, item 6 (c)). The source
  claims only that it does not exceed the system. The small errors of the gene network below are no general rule. Compare the gains after the reduction.
- **The rule for truncation does not give 26 genes.** The source says that it deletes the genes whose mean gain is below the mean of all, 0.8567, and keeps 26. In its Fig. 3 only 16 genes reach 0.8567. Its Fig. 4 fits the 26 genes with the largest gains, down to 0.57: 24 curves are above zero, and in
  the recovered network the other two genes lose all their regulators.
- **"For a 38-dimensional model the lower bound does not change"** does not hold when the 38 genes with the largest gains are kept: it falls from 0.96 to 0.59 at $a = 0.5$, and the error (0.75) stays above it.
- **13 or 10 clusters.** The text says that the dashed line of Fig. 8 gives 13 clusters. The figure shows 10 branches at that height. The printed distance is a sum over 100 amplitudes; the axis of the figure fits the mean.
- Example 4.7 refers to Thm. 4.1, but Thm. 4.5 is meant, and its $\Pi$ has a zero derivative at 0, against (39).

## Reproduction

`reproductions/tac2020_kawano.py` (quick tier, 5 s): the network of 50 genes of Sec. V. The source prints neither its edges nor its constants. ddma recovered them from the figures, which are vector graphics: for each
gene, the two or more regulators and the two constants for which its equation agrees with the curves of Figs. 2 to 4. This is ddma's reconstruction, not the authors' data. It has 107 edges (the source counts 100), and for some genes with little influence other regulators fit almost as well.
The rows on Figs. 3 to 5 and the mean gain rest on the same fitted curves (the error of Fig. 5 is the largest difference of the curves of Figs. 3 and 4), so these rows check the reading
of the figures. Only the warm start tests more.

The agreement needs one reading that differs from the text: Figs. 3 and 4 show the amplitudes 0.50, ..., 1.49, stretched over the axis from 0.5 to 1.5. With these the gene equations agree with the curves; read literally, Fig. 3 differs by up to 0.022 and the mean gain for the
printed amplitudes 0.51, ..., 1.50 is 0.847.

| | authors | ddma |
|---|---|---|
| gains of all genes, Fig. 3; mean | curves; 0.8567 | within 0.005; 0.8566 |
| gains after truncation to 26 genes, Fig. 4 | curves | within 0.004 |
| error of the warm start (Remark 3.7) | 0.0022 | 0.0021 |
| truncation error at $a = 0.51$ and 1.50, Fig. 5 | 1.764, 0.607 | 1.755, 0.606 |
| its lower bound | 0.943, 0.334 | 0.939, 0.334 |

With 13 clusters the interpolation has the error 0.0016 or less, also from 5 amplitudes instead of 100. The source's trained network has up to 0.235 (Fig. 7).
Of the 100 points from finite runs none bounds the runs of the clustered model; of the 100 points from above all do, and they exceed the first by at most 0.3 % of the amplitude.

Not reproduced: the neural network and with it Figs. 6 and 7, and the heights and branches of Fig. 8 (single linkage gives 12 clusters at the dashed line).

## Comparison with ddma's methods

Task `output_safety_control`: a building with 7 temperatures (`bas7_control`), one output, 6 steps. All methods below use the same synthesis, a grid of the small model with
Makdesi's bounded-derivative cones (`makdesi2023thesis`, [control through a reduced model](reduced-control.md)); only the small model differs. Share of the initial states with a controller that is proven safe, full preset:

| small model | states | largest error (K) | `bas7_control` | `bas7_control_2std` |
|---|---|---|---|---|
| balanced truncation | 2 | 0.228 | 77.1 % | 77.1 % |
| largest gains (source) | 2 | 0.326 | 99.0 % | 95.8 % |
| smallest error (ddma) | 2 | 0.173 | 99.2 % | 98.0 % |
| balanced truncation | 3 | 0.030 | 91.6 % | 90.1 % |
| largest gains (source) | 3 | 0.282 | 90.9 % | 87.4 % |
| smallest error (ddma) | 3 | 0.074 | 92.8 % | 90.8 % |

The errors are those of the first entry. Keeping two temperatures proves more than balanced truncation with two or three states, even where the error is larger. A likely reason, not tested: the output is one axis of the grid, so the safe range is a union of cells.
On `bas7_control_12h_3std` none of the methods of this table proves anything (methods that measure the plant at every step do, see [reduced control](reduced-control.md)). The clustered model with two or three clusters has errors of 1.7 K and more there, because it joins temperatures that start at different values, and is not registered.

The order $y_r \le y$ is not used here: the disturbance and the deviations from the reference have both signs.

## Open

- An upper bound on the error for nonlinear systems.
- Measured runs with noise: the points then need a margin.
- MATLAB parity.
