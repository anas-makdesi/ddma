# Random systems

A random system is $x^+ = f(x, u, w, \varsigma)$: the **noise** $\varsigma$ is drawn at every step
from a law, and the **disturbance** $w \in W$ is only known to lie in a set. ddma keeps the two
apart. With noise the question is how likely something is; with a disturbance the answer has to
hold for every $w$.

This page covers the systems themselves: their laws, simulation, and the probability of landing
in a set after one step. Finite random models are in
{doc}`stochastic`, and what such a model proves about the system is in {doc}`random-guarantees`.
Random systems in continuous time have their own page, {doc}`random-continuous-time`. The
method pages before them are about worst-case systems, and those methods refuse a random system
instead of ignoring its noise.

## Laws of noise

| Law | What ddma can compute |
|---|---|
| {class}`~ddma.core.GaussianNoise`, independent coordinates, optionally cut off to a box | probability of a box, and its range over a cell |
| {class}`~ddma.core.UniformNoise` on a box | the same |
| {class}`~ddma.core.IndependentNoise`, one law per coordinate | the same; the density of each coordinate has to be log-concave |
| {class}`~ddma.core.GaussianNoise`, correlated, or cut off to another set | samples only; estimates by simulation |
| {class}`~ddma.core.SampledNoise`, known only from samples | a range with a confidence $1 - \beta$ |

For a correlated Gaussian, change the coordinates of the state so that the covariance becomes
diagonal (Cauchi et al. 2019, `cauchi2019efficiency`, Prop. 1).

## A random system

```python
import numpy as np
from ddma.core import Box, GaussianNoise, LinearSystem, StochasticSystem, Uncertainty

plant = LinearSystem(
    [[0.8, 0.2], [-0.1, 0.6]],
    [[0.5], [1.0]],
    Box([-2, -2], [2, 2]),
    Box([-1], [1]),
    E=[[1.0], [0.5]],
    disturbance=Uncertainty(Box([-0.1], [0.1])),
)
system = StochasticSystem.from_nominal(plant, GaussianNoise(0.0, std=[0.3, 0.2]))

A = Box([0.0, 0.0], [1.0, 1.0])
system.landing_probability([0.5, 0.2], [0.3], A, w=[0.0])  # one state, input, disturbance
r = system.landing_range([0.4, 0.1], [0.6, 0.3], [0.2], [0.4], A)
r.lo, r.hi  # for every state and input of the cell and every disturbance
```

- Noise whose size depends on the state: `scale=s`, a function $s(x, u, w) \ge 0$, and
  `scale_box=`, its bounds over a cell.
- A state that stays on the boundary of a box instead of leaving it: `clip_to=`.
- One noise source that moves several states: `noise_matrix=G`.
- Any other $f$: `StochasticSystem(f, X, U, noise=law)`. It can be simulated and produces data;
  {meth}`~ddma.core.StochasticSystem.estimate_landing` estimates landing probabilities, with a
  confidence interval (Clopper and Pearson 1934).

## The range over a cell

The noise-free successor and the noise size are enclosed in boxes, by the box model the system
offers or any other one (`nominal_box=`: reachability oracles, learnt models). Over those boxes
the smallest and largest probability are computed exactly
([R-0090](../theory/R-0090.md)). The range is sound; it is wider than the true one when the
successors of a cell do not fill their box.

These bounds are what an interval Markov model of the system needs. For the example of
Lahijanian et al. 2015 (`lahijanian2015formal`, Sec. VIII-A) they give the published answer for
all 16 cells of the first partition (their Fig. 4(b)).

## Three probabilities that stay apart

The landing probability is about the system. The confidence $1 - \beta$ of a law known from
samples is about the data. The violation level $\zeta$ of a learned assumption is a third one.
ddma reports them side by side and never multiplies them. The confidence of
{class}`~ddma.core.SampledNoise` holds for each table entry on its own; for $M$ entries together
use $\beta / M$.

## Benchmarks

`random_linear_lahijanian`, `random_switched_lahijanian`, `random_switched_jackson`, `bistable_switch_dutreix`, `gene_regulation_soudjani`,
`office_building_haesaert` and `two_zone_heating_haesaert`
({doc}`benchmarks`).
