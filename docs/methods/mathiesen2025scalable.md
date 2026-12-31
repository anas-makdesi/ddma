# Mathiesen et al. 2025: one probability interval per coordinate

**Source:** `mathiesen2025scalable` (HSCC 2025; read as arXiv:2411.11803v2). **Code:** {mod}`ddma.methods.product_form`; tests
`tests/test_product_form.py`; reproduction `reproductions/hscc2025_mathiesen.py`. **Theory:** [R-0144](../theory/R-0144.md) on top of
[R-0096](../theory/R-0096.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (the harness has no task yet whose answer is a probability).

## System class

A random system whose noise acts independently on the coordinates of the next state, given the state and the input: for example
$x^+ = f(x, u) + \varsigma$ with Gaussian noise and a diagonal covariance. $f$ may be nonlinear, if the box of its values over a cell can be
bounded. The noise may also be a random mixture of such laws, for example a system that switches at random between two modes that the
controller does not see.

## Idea

An interval model stores one interval for the probability of each cell. For a grid with $m$ slices in each of $n$ coordinates that is
up to $m^n$ intervals per state and input. But the probability to land in a cell is a product of one probability per coordinate. The method stores
one interval for each *slice*, $m\,n$ in all.

- **Smaller:** $m n$ instead of $m^n$ numbers.
- **Sharper:** when intervals are multiplied, the information that the probabilities of one coordinate add up to 1 is lost.
  The model keeps it, so its bounds are never worse.

The mean of a function on the cells is found one coordinate at a time: the worst distribution of the last coordinate for each value of the others, then the one before
it, and so on. Which coordinate is last can be chosen (`order`) and changes the bounds slightly. All choices are correct.

```python
import numpy as np
from ddma import core
from ddma.methods.product_form import product_abstraction

inputs = core.FiniteSet([[a, b] for a in (-1, 0, 1) for b in (-1, 0, 1)])
car = core.LinearSystem(0.9 * np.eye(2), 0.7 * np.eye(2), core.Box([-10, -10], [10, 10]), inputs)
system = core.StochasticSystem.from_nominal(car, core.GaussianNoise(std=[1.0, 1.0]))
X = core.finite_model.rectangular.RectangularPartition.uniform([-10, -10], [10, 10], [40, 40])
U = core.FinitePointPartition(inputs.points)

a = product_abstraction(system, X, U)
goal = dict(target=core.Box([4, -4], [10, 0]), avoid=core.Box([4, 0], [10, 4]))
core.probability_bounds(a, 10, **goal).at([2.25, -2.25])  # (0.625, 0.983)
# core.interval_abstraction(system, X, U) gives (0.503, 0.994)
```

The model is a {class}`~ddma.core.StochasticTransitions`, so all solvers of ddma work with it, also without a time limit and for formulas and automata.

## What ddma adds

- **Fewer computations.** If the next value of a coordinate depends on few states, many cells have the same row for it. ddma finds these groups and
  computes each inner minimum once (as in factored decision processes, `boutilier2000stochastic`). The 6D example, with 262,144 cells, takes seconds this way.
- **The set behind the numbers.** The source defines the model by products of distributions but computes with a larger set. ddma states this set, which is convex
  and depends on the order (R-0144, item 1). Its lowest mean is known in statistics as the forward irrelevant product (`decooman2009forward`).
- **An optional C++ kernel**, with the same results as NumPy.

## What ddma found when checking the source

1. **The upper bound of a slice, eq. (8), can be too small when the size of the noise varies over a cell.** The paper tries only the smallest and the largest
   variance. Example: slice $[1, 2]$, mean 0, standard deviation between 0.1 and 10. The two ends give 0 and 0.039, but 1.471 gives 0.161. ddma uses the exact
   maximum. Noise of constant size is not affected.
2. **Table 3 uses the opposite order of coordinates** from eq. (15). Both are correct. For car parking the numbers are 0.269 (printed) and 0.272.
3. **The building model needs a constant term that the paper does not print.** Without it no controller stays in the safe set. With the constant of the case study
   it cites (`wooding2024impact`) all numbers match.

## Reproduction

`reproductions/hscc2025_mathiesen.py`, printed values in brackets. $V$ is the guaranteed probability and "gap" the difference to the upper bound, both averaged over the
cells.

| Benchmark | $V$ | Gap | Interval model: $V$ | Gap |
|---|---|---|---|---|
| car parking | 0.269 (0.269) | 0.3885 (0.3885) | 0.213 (0.213) | 0.5315 (0.5315) |
| robot, reach | 0.889 (0.889) | 0.1108 (0.1108) | 0.881 (0.881) | 0.1186 (0.1186) |
| robot, reach-avoid | 0.980 (0.980) | 0.0199 (0.0199) | not run, too large | |
| building, 4D | 0.263 (0.263) | 0.7336 (0.7336) | 0.090 (0.090) | 0.9076 (0.9076) |
| Van der Pol | 0.113 (0.069) | 0.2704 (0.3367) | see the script | |
| linear, 6D | 0.971 (0.958) | 0.0291 (0.0419) | the paper has none | |
| linear, 7D | 0.967 (0.952) | 0.0332 (0.0483) | the paper has none | |
| switched system | 0.120 (0.411) | 0.1742 (0.2828) | see the script | |

- **Figs. 2 and 6:** 2.16 and 2.06, as printed. **Table 4:** mean gap after 100 steps 0.0204 (0.0204) for 2,500 cells, 0.0088 (0.0107) for 10,000,
  0.0057 (0.0070) for 22,500 and 0.0028 (0.0028) for 90,000.
- **Linear systems:** "N(0, 0.1 I)" is read as standard deviation 0.1. As a variance it gives 0.027 instead of 0.958.
- **Van der Pol:** the paper does not say how it bounds the dynamics over a cell. ddma's bound is exact.
- **Switched system:** the region of the grid is not given. No region we tried gives the printed numbers.
- **Not run:** the cart-pole with a neural network and the Dubins car with a Gaussian process (they need the authors' trained models), run times and memory.

## Complexity

Building: (cells) x (inputs) x (sum of the slices), less when rows repeat. One step of the solver: at most (cells) x (inputs) x (cells) in the worst case, as
for the interval model, but with much less memory, and much less when a coordinate depends on few states. The number of cells still grows
exponentially with the dimension.

## When to use it

- Independent noise coordinates on a full grid: prefer it to {func}`~ddma.core.interval_abstraction`. It is never worse and smaller.
- Noise with dependent coordinates, or cells of different sizes (splitting single cells): use the interval model.
- Unknown dynamics with recorded transitions: [the same model from data](nazeri2026factored.md).
- An error known before anything is computed: [dynamic Bayesian networks](soudjani2015dynamic.md).
