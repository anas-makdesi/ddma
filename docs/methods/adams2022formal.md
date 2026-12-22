# Networks with noise as dynamics, for goals on finite runs (Adams, Lahijanian and Laurenti 2022)

**Source:** `adams2022formal` (Adams, Lahijanian and Laurenti, "Formal control synthesis for
stochastic neural network dynamic models", IEEE Control Systems Letters 6, 2022), read in arXiv
2203.05903v3 on 2026-12-22. Theory register: [R-0113](../theory/R-0113.md).
**Code:** {mod}`ddma.methods.stochastic_network`
({func}`~ddma.methods.stochastic_network.network_system`,
{func}`~ddma.methods.stochastic_network.trace_bounds`,
{func}`~ddma.methods.stochastic_network.refine_for_trace`), {mod}`ddma.synthesis.finite_traces`
(LTLf); reproduction `reproductions/lcss2022_adams.py`; tests
`tests/test_stochastic_network.py`, `tests/test_finite_traces.py`.

Wave 8 of the abstraction-methods plan, roadmap M2.24.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (once the rule for comparing methods whose answer is a probability is
  decided, comparison phase).

## What it answers

A model learned from data is a network for the mean of the next state plus Gaussian noise:
$x^+ = f_a(x) + \varsigma$. The controller switches between networks $a$. Which switching rule makes the probability
large that the state visits some regions and avoids others, and how large is it?

The network *is* the system here. Nothing is claimed about the process that produced the data;
for a proven distance to known dynamics see {doc}`mathiesen2025certified`.

```python
import numpy as np
import ddma
from ddma import core
from ddma.methods.formula_refinement import aligned_masks
from ddma.methods.neural_network import fit_network
from ddma.methods.stochastic_network import network_system, refine_for_trace

X, rng = core.Box([-1, -1], [1, 1]), np.random.default_rng(0)
right = fit_network(lambda x: x * [1, 0.5] + [0.3, 0], X.lo, X.hi, (16, 16), rng=rng)
left = fit_network(lambda x: x * [1, 0.5] - [0.3, 0], X.lo, X.hi, (16, 16), rng=rng)
system = network_system([right, left], X, core.GaussianNoise(0.0, std=[0.1, 0.1]))

cells = core.AdaptiveBoxPartition(ddma.RectangularPartition.uniform(X.lo, X.hi, [8, 8]))
sets = aligned_masks(
    cells,
    {"o": core.Box([-0.25, 0.5], [0.25, 1]), "d": core.Box([0.5, -1], [1, 1])},
)
r = refine_for_trace(system, cells, "G !o & F d", sets, rounds=2, per_round=16)
q = r.cells.index_of(np.array([[-0.5, 0.0]]))
r.result.lower[q], r.result.own_upper[q]  # with the controller found
r.result.upper[q]  # no controller does better
r.result.controller.closed_loop([-0.5, 0.0], rng, 50)
```

**Goals.** LTLf reads a formula on a finite run, and a run succeeds when *one of its prefixes*
satisfies the formula while the state stays in $X_{safe}$. `G !o & F d` means "reach `d`, avoid `o` until then". There is no
time limit.
{func}`~ddma.synthesis.finite_traces.prefix_automaton` turns any such formula into a deterministic automaton.

**Noise with a full covariance matrix.** {func}`~ddma.methods.stochastic_network.whiten` changes
the coordinates so that the noise coordinates are independent (Sec. IV of the source). Cells and sets are
then boxes in the new coordinates.

**Other maps.** {class}`~ddma.methods.stochastic_network.AffineBoundSystem` takes any map with
affine bounds on boxes, not only a network.

## What differs from the source

| Source | ddma |
|---|---|
| linear bounds of the network from auto_LiRPA (Xu et al. 2020) | CROWN bounds (Zhang et al. 2018), as for {doc}`mathiesen2025certified`, now also for tanh and sigmoid layers |
| lower bound over the convex hull: check all its corners | one product per corner of the cell (R-0113, item 2), same value |
| hull only for targets that meet the box around it | the same (`hull="overlap"`), or for all (`"all"`), or none |
| cells grouped by their position to save evaluations | each side of the grid is evaluated once per coordinate |
| LTLf to an automaton with a tool | built in |
| value iteration to a tolerance | two iterations that are valid wherever they stop (R-0113, item 3) |
| $\hat p$: upper bound for the controller found | that one (`own_upper`) and one for every controller (`upper`) |
| score $\theta(q)$ from the moves into $q$ | the same (`score="into"`), or the moves out of it |
| halve the side that is stretched most | halve the side whose image is longest (R-0113, item 4); `axis="source"` is the printed rule |

## Reproduction

The source shows its results only as pictures. The networks, the systems of Experiments 1 and 3 and the
code are not published.

**Experiment 2** (Fig. 4(a), four networks, "visit D1 and D2, avoid O"). The underlying system is
printed in `jackson2021strategy`, so four networks of the stated size were trained on it here (largest
error 0.06). The lower bounds of the picture were read at 32 × 32 points.

| noise | mean lower | mean upper, controller found | mean upper, every controller | printed value above the bound for every controller |
|---|---|---|---|---|
| printed picture | 0.571 | | | |
| covariance $0.2 I$ (as printed) | 0.329 | 0.597 | 0.601 | on 50 % of the square |
| standard deviation 0.2 | 0.544 | 0.764 | 0.769 | nowhere |

With standard deviation 0.2 the mean difference to the printed lower bounds is 0.058, with networks of our own.

**Split cells.** From 256 cells, 64 halved per round: with 512 cells the mean lower bound is 0.444
with ddma's axis and 0.414 with the source's (0.276 at the start).

**Experiment 3** (Fig. 4(b), five states). The system is not given, but one step is enough to test the
picture. A state outside D needs at least one step, and in it $x_3$, $x_4$ and $x_5$ have to stay in
$[-0.4, 0.4]$. With variance 0.05 each does so with probability at most 0.926, whatever the
network is, and all three with at most 0.795. The picture prints more than 0.95 on 45 % of the area
outside D. With standard deviation 0.05 there is no contradiction.

**Runs of the same size with systems of our own** (`--own`, not a reproduction): a car with
seven steering goals (seven networks, four layers of 50) and a five-state system (three networks, five layers of 100).

| | cells | mean lower | mean upper, controller found | time |
|---|---|---|---|---|
| car | 640, then 1,240 | 0.108, then 0.122 | 0.837, then 0.821 | 77 s |
| five states | 256, then 852 | 0.094, then 0.094 | 0.859, then 0.859 | 46 s |

At these sizes the method runs, but the answers are weak. For the five states nothing is guaranteed outside D: on a cell
as deep as $X_{safe}$ in $x_3$ to $x_5$ the linear bounds of a five-layer network are up to 32 wide,
and with four cells per coordinate there still 0.8. That already means about 16,000 cells, which is the size
the source reports (15,000). Such a run was not made.

## Known issues

- **Table I (arXiv).** The column "Cov" holds standard deviations, by the two arguments above
  (for Experiment 2 with our own networks, and a test does the same with the printed system itself). For Experiment 1 neither reading was tested.
- **The split axis (App. I-B).** On a part of the state space where the network is affine, the rule always halves the same side
  (R-0113, item 4). The printed ratio also has the corners $\check v, \hat v$ of the
  whole cell where the ends $v, v'$ of an edge are meant, and $M_\xi$ names the coordinates in which the
  ends agree instead of the one in which they differ.
- **Score $\theta$ (Sec. V-A).** Printed with $\check p - \hat p$, which is never positive. "Highest" then picks the
  cells without any gap. $\hat p - \check p$ is meant.
- **Leaving $X_{safe}$ (Sec. IV, arXiv version).** The bounds for $q_u$ are printed as
  $1 - \max T^a(q_u | x)$; it has to be $T^a(X_{safe} | x)$. The published version has it right (read through the copy of TU Delft's repository).
- **Algorithm 1, line 7, and eq. (14).** "$\cup$" should be "$\cap$".
- **"This error monotonically decreases"** (after Thm. 2). Not in general: a split can make a bound worse
  (`dutreix2021specification`, Sec. VI).
- **Sizes.** The text gives 1,500 cells for Experiment 2; the cells visible in Fig. 4(a) are 0.125
  or 0.25 wide, which is at most 1,024. In Table I the first two rows are swapped against the text, except for the
  column of the formula, and row 3 names $\varphi_2$ where the text has $\varphi_1$.
- **A cell with no guarantee.** When the lower bound is 0, the controller of ddma takes the input with the largest upper bound.

## Not reproduced

- Experiments 1 and 3 themselves (Figs. 3 and 4(b)): dynamics, controllers and networks are not published.
- The numbers of states (1,500 and 15,000; for Experiment 1 the text leaves open whether 10,000 is the final
  number or that of the uniform grid) and run times (36 min, 65 s, 2 h).
