# Gracia et al. 2025/2026: clusters of cells and pieces of the noise

**Source:** `gracia2025temporal` (L4DC 2025; read as arXiv:2412.11343v3) for models with bounds on clusters,
`gracia2025beyond` (arXiv:2507.02213v1) for set-valued models, `gracia2026optimality`
(arXiv:2604.13377v1) for what finer grids can give. **Code:**
{mod}`ddma.methods.polytopic_abstraction`; tests `tests/test_polytopic_abstraction.py`; reproduction
`reproductions/l4dc2025_gracia.py`. **Theory:** [R-0138](../theory/R-0138.md) on top of
[R-0096](../theory/R-0096.md) and [R-0095](../theory/R-0095.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (the harness has no task yet whose answer is a probability).

## System class

$x^+ = f(x, u, \varsigma)$ with finitely many inputs or input cells. The noise may enter in any way. Its law is
known, or independent samples of it are given. ddma also allows a worst-case disturbance $w$. The user gives
`image`, a box around $f$ for boxes of states, inputs and noise values; for noise that is added to a
nominal system ddma makes it.

## Idea

Cut the noise into small boxes, the *pieces*. From a cell, a piece can land only in the cells that its image
meets. An interval model turns this into one lower and one upper probability per cell. When the image of a
piece is wider than a cell, every lower bound is 0, and an adversary may send almost all mass to the worst cells.

- **Clusters** ({func}`~ddma.methods.polytopic_abstraction.polytopic_abstraction`). The same two bounds for
  blocks of neighbouring cells, and for the target and the obstacles as a whole (`apart=`). They hold for noise samples,
  too, with a chosen confidence.
- **Set-valued** ({func}`~ddma.methods.polytopic_abstraction.set_valued_abstraction`). Every piece keeps its
  probability; only the cell is open. The tightest of the three, and fast. It needs a known law.

The worst case over a cluster model is found by sorting, without a linear program.

```python
import numpy as np
from ddma import core
from ddma.methods.polytopic_abstraction import NoisePieces, polytopic_abstraction

nominal = core.LinearSystem([[0.5]], [[1.0]], core.Box([0], [1]), core.FiniteSet([[0.1], [0.4]]))
law = core.GaussianNoise(0.0, std=[0.05], support=core.Box([-0.2], [0.2]))
system = core.StochasticSystem.from_nominal(nominal, law)
X = core.finite_model.rectangular.RectangularPartition.uniform([0], [1], [40])
measured = law.sample(np.random.default_rng(0), 5000)  # only these values are used
pieces = NoisePieces.from_samples(measured, 50)
c = X.cell_centers(X.all_indices())[:, 0]
a = polytopic_abstraction(
    system,
    X,
    core.FinitePointPartition([[0.1], [0.4]]),
    pieces,
    block=4,
    apart=[(c > 0.7) & (c < 0.9)],
    alpha=1e-6,
)
b = core.probability_bounds(a, 10, target=core.Box([0.7], [0.9]), safe=core.Box([0], [1]))
b.at([0.1])  # holds with confidence 1 - 1e-6 over the samples
```

## Guarantee

For a known law, the controller found reaches its goal with at least the lower probability, and no controller does better
than the upper one. For samples, both hold together with confidence $1 - \alpha$ over the samples, for all cells,
inputs and steps at once. The confidence is paid once, not at every step. The noise must be independent over time
and always have the same law.

## Choices of ddma

- *Which bounds are counted.* All that any samples could ask for, not only those of the cells that these samples reach (point 1
  below).
- *Clopper-Pearson.* The default bounds for samples. The source uses Hoeffding's inequality; `bounds="hoeffding"` gives it.
- *Reach of the noise.* A box instead of a ball, with the smallest escaping mass that `alpha` allows.
- *Escaping mass* goes to the worst state for lower bounds and to the best one for upper bounds.
- *No time limit.* `horizon=None` gives bounds that are checked afterwards (R-0095).
- *Overlapping clusters.* The multi-interval model of `gracia2025beyond` with one cluster per piece is not built. By Thm. 2
  there the set-valued model is tighter, and in its Table 1 it is faster in every case.

## Known issues

1. **The confidence argument has a gap** (`gracia2025temporal`, Thm. 4.6). The bounds that are counted belong to the cells that the
   samples reach, so the list depends on the samples. The source estimates the number of these bounds beforehand and checks it
   afterwards; a known number alone does not make a union bound valid. The gap can be closed (R-0138, item 1), and the
   cost is small: on the 100 × 100 pendulum the Hoeffding width grows from about 0.0137 to 0.0145.
2. **The changed model of Lemma 5.6 is for lower bounds only.** It sends the escaping mass to the unsafe state. The lemma claims no more
   than a lower bound. The source does not say which model gives the upper bounds in Table 1. If it is this one, they are not
   proven.
3. **Sample size** (Cor. 4.7). With the two-sided bound of Prop. 4.2, $\epsilon = \sqrt{\log(2/\beta) / (2N)}$, the
   two terms have to be $\log(2 n_{learn} / \alpha) / (2 \epsilon^2)$ and $\log(n_{learn} / \alpha) / \log(1 / (1 - \epsilon_c))$. In print both
   divisions stand inside the logarithm, which gives a far too small $N$, and the factor 2 is missing.
4. **Table 1, pendulum.** With $\epsilon_c = 0.001$ and $\beta_c = \alpha / 2 = 5 \cdot 10^{-10}$, Prop. 4.4 needs $N \ge 21{,}406$. The rows
   with $N = 5000$ and $10^4$ have fewer. The smallest $\epsilon_c$ there is 0.0043 and 0.0021.
   The average gap 0.003 for $N = 10^5$ is not possible with $\epsilon_c = 0.001$ in the setting of the
   text: from an average cell the target is at least 6.2 steps away (with the pendulum's length 1, which is not printed), and in the worst case 0.1 % of the mass is lost at each step, so
   the mean lower bound is at most 0.994, while the mean upper bound is 1.000 in ddma. How the numbers came about is not known.
5. **Tighter model, higher upper bound** (`gracia2025beyond`, Thm. 4). The theorem compares the bounds of two models, each for the
   controller that it finds best. It is right for lower bounds, and for upper bounds over all controllers. It is false for the upper bounds
   of the two controllers found, because these can differ (example in R-0138, item 5). Its conclusion that the set-valued
   model is the better one stands.
6. **Interval models and finer grids** (`gracia2026optimality`, Thm. 4). As worded, the theorem
   covers every system that stretches cells: its interval models do not converge. The proof gives one such system.
7. **Table 1 of `gracia2025beyond`, rows 1 and 2.** The average bounds of 100 random states (0.645 and 1.000 for intervals, 0.715 and 1.000 for
   clusters) leave gaps of 0.355 and 0.285, but the printed $e_{avg}$ are 0.156 and 0.129. For all other rows of this case the two fit. ddma
   gets 0.138 and 0.118 when target and obstacles are clusters of their own, and 0.366 and 0.295 when they are not. So the two
   columns may come from two versions of the models (a guess).

## Results

"Gap" is the average difference between the upper and the lower probability, for the controller found, over the cells
that are neither target nor unsafe. The samples are drawn by ddma. "Source" is the printed $e_{avg}$, which is defined
as the average over all states; for case 5 that average is 0.16 in ddma where the source has 0.37.

| case (Table 1 of `gracia2025temporal`) | $N$ | source | ddma | ddma, Clopper-Pearson |
|---|---|---|---|---|
| pendulum, $100^2$ cells | 5000 / $10^4$ / $10^5$ | 0.552 / 0.007 / 0.003 | 0.120 / 0.050 / 0.019 | 0.078 / / |
| pendulum with less torque, $200^2$ | $5 \cdot 10^4$ / $10^6$ / $10^7$ | 0.440 / 0.048 / 0.033 | 0.101 / 0.029 / 0.026 | |
| the same without clusters | $10^7$ | 0.164 | 0.087 | |
| 3-D unicycle, $39^3$ | $10^4$ / $10^5$ / $10^6$ | 0.579 / 0.267 / 0.156 | 0.120 / 0.105 / 0.101 | 0.102 / / |
| 3-D unicycle, difficult, $39^3$ | $10^6$ | 0.241 | 0.116 (0.116 without clusters) | |
| noise that multiplies, $60^2$ | 4705 / 47,250 / 472,200 | 0.369 / 0.296 / 0.258 | 0.257 / 0.206 / 0.185 | 0.222 / / |
| the same without clusters | 4371 | 0.377 | 0.283 | |
| the same, $96^2$, with / without clusters | 472,200 | 0.243 / 0.256 | 0.155 / 0.186 | |
| 2-D unicycle, temporal goal, $60^2$ | 5000 / $10^4$ | 0.087 / 0.038 | 0.000 / 0.000 | |

| case (Table 1 of `gracia2025beyond`): 2-D unicycle | source | ddma |
|---|---|---|
| $30^2$ cells: intervals / clusters / set-valued | 0.156 / 0.129 / 0.083 | 0.138 / 0.118 / 0.063 |
| $60^2$ cells: intervals / clusters / set-valued | 0.064 / 0.044 / 0.027 | 0.070 / 0.046 / 0.022 |

- *What agrees.* More samples and clusters close the gap; clusters help little in the difficult unicycle (source: 0.165 with, 0.166
  without, on a slightly finer grid). The order interval, cluster, set-valued holds everywhere. For the room in Fig. 3 of
  `gracia2026optimality` the largest gap of the set-valued model falls from 1 to 0.015 in eight rounds (figure: 0.02),
  and that of the interval model stays 1.
- *What does not.* With few samples ddma's bounds are much closer together than the printed ones (pendulum with $N = 5000$, both 3-D cases).
  The reason is not known. As a check, simulated steps from 150 random cells lay in the model, and simulated runs of the controller within
  its bounds, for the pendulum ($N = 5000$) and the 3-D unicycle ($N = 10^4$). For the pendulum with $N \ge 10^4$ the printed gap is smaller than ddma's; see point 4.
- *2-D unicycle with a temporal goal.* Every step moves the robot by at least 0.01, so from every cell where the goal can be met it is
  met with probability 1, and ddma proves it: the gap is 0.000 within 60 steps, and 0.063 within 30. The printed gap may come from
  an iteration that was stopped early (a guess).
- *Target and obstacles.* Both papers take the unsafe set as one state. The first one seems to do so with the target as well (Sec. 4.2 calls it
  bigger than the other regions); the second one defines the target as a set of states and does not say how many it used. Without `apart=` the gap of the interval model on $30^2$ cells is
  0.37 instead of 0.14.

## Complexity

Building: per cell and input, every piece visits the cells of its image. Solving: one sort of all states per step, then per
pair a few passes over its row. The set-valued model stores one entry per piece and cell of its image.
