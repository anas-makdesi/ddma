# Delimpaltadakis et al. 2023: interval models with inputs from a continuous set

**Source:** `delimpaltadakis2023interval` (Delimpaltadakis, Lahijanian, Mazo and Laurenti, "Interval
Markov decision processes with continuous action-spaces", HSCC 2023), read in arXiv:2211.01231v2 on
2026-12-23. **Theory:** [R-0136](../theory/R-0136.md).
**Code:** {mod}`ddma.methods.continuous_inputs`; tests `tests/test_continuous_inputs.py`; reproduction
`reproductions/hscc2023_delimpaltadakis.py`. Wave 9 of the abstraction-methods plan, roadmap M4.23.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (the harness has no task yet whose answer is a probability or an expected
  reward).

## What it answers

The states are finite, but the input is a vector $a$ from a compact convex set $\mathcal A$, and the
lower and upper bound on the probability of each next state are functions of $a$. Which input is best in
each state and step, if the true probabilities are the worst ones the bounds allow? Usually $\mathcal A$ is
replaced by a few numbered inputs, which loses something and needs many inputs in higher dimensions.

## Idea

For one input, the worst distribution puts as much mass as it can on states with a low value. The source shows that the
best input is found by one maximisation per state $j$, with an objective that uses lower bounds for the states
better than $j$ and upper bounds for the worse ones. The shape of the bounds decides how hard this is:

| bounds in $a$ | input set | what to solve |
|---|---|---|
| both affine | polytope | only the vertices |
| lower convex, upper concave | polytope | only the vertices |
| lower concave, upper convex | convex | one concave maximisation per state $j$ |

```python
import numpy as np
from ddma.core import Box
from ddma.methods.continuous_inputs import QuadraticBounds, safety_probability

# two states; staying in state 0 has probability at least 0.9 - (a - 0.3)^2
c0 = np.array([[0.81, 0.0], [0.0, 1.0]])
c1, c2 = np.zeros((2, 2, 1)), np.zeros((2, 2, 1))
c1[0, 0], c2[0, 0] = 0.6, -2.0
bounds = QuadraticBounds(Box([0], [1]), (c0, c1, c2), (np.ones((2, 2)), np.zeros((2, 2, 1))))
r = safety_probability(bounds, np.array([True, False]), 5)
r.lower[0], r.limit[0], r.policy[0, 0]  # 0.9**5 twice, input 0.3
```

The source treats a fixed number of steps. With `horizon=None` ddma also answers "safe for ever" and "reached at any time",
with one input per state and numbers that are checked after the computation ([R-0142](../theory/R-0142.md)):

```python
r = safety_probability(bounds, np.array([True, False]), None)
r.lower[0], r.policy.shape  # 0.0, (2, 1): a leak of at least 0.1 per step fails some day
```

## Guarantee

For the finite model: the controller found guarantees `lower`, no controller guarantees more than
`limit`, and no controller gets more than `upper` even with the most favourable distributions. `lower` and
`limit` do not rely on the numerical optimiser being right. The source does not say what an
inaccurate optimiser does to its numbers (its tolerance is $10^{-4}$).

Nothing is claimed about a real system with a continuous input: ddma's abstraction records number their
inputs. For real systems, a partition of the input set into cells
({func}`~ddma.core.interval_abstraction` with a grid of inputs) already covers all inputs, with some loss.

## What ddma found when checking the source

1. **Most of the maximisations are not needed.** A tangent plane bounds each objective from above, and a
   $j$ whose bound is below the best value found can be skipped. In the example below less than 10 % of the
   programs are solved. Nothing is proven about how many remain in the worst case, so the question of the source's Remark 3
(is there a criterion to stop early?) is answered only in part.
2. **The vertices are not enough for the upper value.** The source uses vertices only for the guaranteed value, and
   rightly so; for the upper value it states a joint program over inputs and distributions (Sec. 5.2, (10)). Taking the vertices there
as well would be wrong. Take two states and $a \in [0, 1]$: the good state has probability at most $a$, the bad one at least $a$. At
   both ends the good state cannot be reached, at $a = 1/2$ with probability up to $1/2$. A solver that is given the
   two vertices reports "impossible".
3. **The objective is not concave in the input**, so one convex program per state is not enough. A later paper
   (`jafarpour2023contracting`, Thm. 4.2 (ii)) says it is; R-0136, item 3, has a counterexample with
   two states and affine bounds. The error bound of its projected gradient method, Thm. 4.5 (ii), rests on it and fails too.
4. **Switching at random** (Sec. 5.1): the input is the probability of each mode. One way to get
   affine bounds in these probabilities is to average the bounds of the modes. Keeping one set of distributions per mode is sharper, needs only the
   vertices for both values, and is an ordinary finite model
   ({class}`~ddma.methods.continuous_inputs.MixedInputs`).
5. **Time.** The source reports that the whole set costs as much as 27 sampled inputs. This depends on its
   implementation. Both use the same sorting algorithm for sampled inputs, but ddma needs a few milliseconds for 27 inputs and
   half a second for the whole set. The whole set still wins: 10,000 sampled inputs take longer and lose 0.2 %.
6. A printed index: in Cor. 2.5 the input for $V_k$ belongs to step $k - 1$, not $N - k - 1$.

## Results

**Sec. 4 (Fig. 1, Table 1).** 25 states, inputs from a cylinder in $\mathbb R^3$, 10 steps. The source does not say
how its random model was made, so ddma uses its own, with the strength of the dependence on the input chosen such that one random input
loses about as much as in the source. The table shows $100 \max_q (R_\star - R_s) / R_\star$ for $s$ random inputs.

| $s$ | paper | ddma, mean of 3 models |
|---|---|---|
| 1 | 16.51 % | 14.5 % |
| 8 | 7.86 % | 5.5 % |
| 27 | 5.17 % | 3.0 % |
| 64 | 4.59 % | 2.1 % |
| 125 | 4.32 % | 1.4 % |
| 1000 | - | 0.6 % |
| 10000 | - | 0.2 % |

The order is that of the paper, but the loss falls faster with $s$ in ddma's models.

**Sec. 5.1, own example.** $x^+ = 1.1 x + u + \varsigma$ with $u \in \{-0.4, 0, 0.4\}$, noise of standard deviation 0.2, 5 steps in
$[-1, 1]$, each input keeps at least probability 0.1. Average guaranteed probability: 0.8327 with one set per mode, 0.8302 with
averaged bounds; 0.9913 if the input can be chosen for sure.

What is not regenerated is listed in `docs/REPRODUCTION.md`.

## Complexity

With $n$ states, one step costs $n$ times: a sort, and per maximisation some evaluations of $2n$ bounds and gradients; at most $n$
maximisations. The vertices cost one interval model with $n \, |\mathrm{ver}(\mathcal A)|$ rows. Coefficients are stored densely, $n^2 m$ numbers.
