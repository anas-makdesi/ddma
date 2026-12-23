# Trading output error against probability (van Huijgevoort and Haesaert)

**Source:** `vanhuijgevoort2020similarity` (Automatica 144, 2022), read in arXiv v2; v1 for the horizon and the
inputs of the examples.
**Code:** {mod}`ddma.methods.coupling_compensator`; theory register [R-0127](../theory/R-0127.md),
[R-0100](../theory/R-0100.md); reproduction `reproductions/automatica2022_vanhuijgevoort.py`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (the harness has no measure yet for answers that are probabilities; that is
  core thread 5 of wave 6). The reproduction script compares with the interval abstraction on the same grid.

## System class

$x^+ = A x + B u + G w$, $y = C x$, $w \sim N(0, I)$, with a box or a finite set of inputs.

## Idea

The system and its abstraction are run on two noises $w$ and $w_a$. If they are equal, the distance of the two states shrinks only as fast
as the system is stable. The *compensator* asks for $w - w_a = F (x - P x_a)$, which pulls the two together like a second input. The two noises can only differ by $\gamma$
with probability $2 \Phi(-|\gamma| / 2)$, so a strong pull gives a small output error $\varepsilon$ and a large failure probability $\delta$ per step, and no pull gives the opposite.

For the parked car $x^+ = 0.9 x + 0.5 u + w$ on cells of width 0.1:

| $\delta$ per step | 0 | 0.012 | 0.018 |
|---|---|---|---|
| $\varepsilon$ | 0.5 | 0.2 | 0.05 |

```python
import ddma
from ddma import benchmarks
from ddma.methods.coupling_compensator import compensated_relation, robust_bounds
from ddma.methods.linear_gaussian_reduction import LinearGaussianSystem

b = benchmarks.get("car_parking_1d")
car = LinearGaussianSystem(b.setup["nominal"], b.setup["noise_matrix"])
cells = ddma.RectangularPartition.uniform([-10], [10], [200])
r = compensated_relation(car, cells=cells, delta=0.012)
r.epsilon  # 0.199
bounds = robust_bounds(
    r.as_abstraction([-1, 0, 1]), 40, target=b.spec.sets["target"], avoid=b.spec.sets["avoid"]
)
bounds.at([-0.5])  # at least 0.62
```

`bounds.controller` is the controller; it remembers the cell of the abstraction ({class}`~ddma.core.RememberingPolicy`).

## Abstraction and relation

- *Relation* (kind `stochastic_simulation`): $(x - P x_a)^\top M (x - P x_a) \le \varepsilon^2$ with $M \succeq C^\top C$; *interface* $u = R_u u_a + Q x_a + K (x - P x_a)$.
- *Abstraction:* `cells=` puts the system itself on a grid; `abstract=` compares with a smaller system; both together give a grid on the
  smaller system in one relation. Every cell stands for its centre, and there is one distribution of the next cell per cell and input.
- *Choice of $\varepsilon$ and $\delta$:* the user gives $\delta$; $M$, $F$, $K$ and $R_u$ come from one semidefinite program per value of one number $\lambda$ (Alg. 1).
- *Smaller system:* given by the user, as in {doc}`haesaert2017verification`. If the noise enters the two systems
  differently, it is bounded by a ball that it leaves with probability `delta_noise`, which is added to $\delta$. `feedback_limit` keeps $K (x - P x_a)$ small enough for a bounded input set.

## Guarantee

From a related start the controller meets the goal within $N$ steps with at least the probability that
{func}`~ddma.methods.coupling_compensator.robust_bounds` gives. $\delta$ is subtracted once per step until the goal is decided (`haesaert2018robust`, eq. (29)). Subtracting
$1 - (1 - \delta)^N$ at the end instead would give 0.40 in place of 0.75 at $x = 3.5$ for $\delta = 0.018$, $N = 40$. For staying in a set, where nothing is decided early, the later subtraction is slightly better
(0.907 against 0.903 for the building below).

The guarantee needs independent Gaussian noise, exactly known matrices and an exact measurement of the state, and holds up to rounding in double precision.

## Complexity

One semidefinite program per value of $\lambda$, about 60 values, with one matrix condition per pair of opposite corners of a cell. The finite model has one row per cell and input; entries below `drop` can be moved to the state for the
outside, which keeps the lower bound valid.

## Results in ddma

| Quantity | Source | ddma |
|---|---|---|
| car, 1 state: $(\varepsilon, \delta)$ | (0.05, 0.018), (0.2, 0.012), (0.5, 0) | the same |
| Fig. 1, from $x = -10$ (read off) | 0.34, 0.43, 0.49 | 0.34, 0.43, 0.49 |
| car, 2 states: $(\varepsilon, \delta)$ | (0.141, 0.051), (1.005, 0.016), (1.414, 0) | the same |
| Fig. 2, three points per plot (positions read off) | 0.43 0.55 0.95; 0.50 0.67 0.91; 0.56 0.72 0.84 | 0.38 0.56 0.90; 0.48 0.68 0.89; 0.54 0.73 0.83 |
| building, 7 states through 2, 6 steps | at least 0.9035 with $(0.35, 0.0161)$ | at least 0.9034 with $(0.36, 0.0161)$ on 40 x 40 cells |
| the same with $\delta = 0.001$ | | at least 0.994 with $\varepsilon = 0.29$ on 60 x 40 cells |

**On a plain grid, intervals do better here.** The interval abstraction ({func}`~ddma.core.interval_abstraction`) on the same cells, inputs and steps guarantees 0.70 to 0.89 for the car with
one state, where the three relations give between 0.34 and 0.79, and 0.87 to 1.00 for the car with two. The interval model loses at most part of a cell at the edges of the sets, while a relation shrinks the target and grows the forbidden set by $\varepsilon$ and also pays $\delta$ in every step.
What a grid relation offers instead is one distribution per cell, and a relation with a smaller system, which intervals do not give.

**The building's number is the failure probability.** $1 - 6 \cdot 0.0161 = 0.9034$, the printed 0.9035 up to the rounding of $\delta$: inside the safe range the finite model succeeds almost surely, so the choice of $\delta$ sets the result. With $\delta = 0.001$ the error $\varepsilon$ grows by about a third on the same cells (0.22 to 0.29 on 60 x 40).
The source's formula has the time steps 0 to 5, and ddma asks for one more, which fits the printed number.

## Differences from the source

- Grid and smaller system in one relation instead of two whose errors are added [elementary] (R-0127, item 2).
- The noise is cut off to a ball instead of a set with corners, and the abstract input is bounded by a ball.
- $\varepsilon$ and $\delta$ are computed again from the matrices the solver returns.
- An input that $K (x - P x_a)$ could push out of the input set is left out of the finite model.

Not reproduced (`docs/REPRODUCTION.md`): 0.95 in Fig. 2(a), the source's smaller model of the building with its $(0.2413, 0.0161)$ and $(0.1087, 0)$, times and memory.
The journal version was not at hand.

## Later work

Relations with several layers of $(\varepsilon, \delta)$ (`vanhuijgevoort2021multilayered`) are not in ddma. The authors' toolbox is SySCoRe (`vanhuijgevoort2025syscore`).
