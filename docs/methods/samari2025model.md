# Samari et al. 2025, 2026: reduced models from data with a proven error bound

**Source:** `samari2025model` (CDC 2025, read as arXiv:2502.01094v1), `samari2026noisy` (IEEE TAC 2026, read as arXiv:2507.18131v2),
`samari2026hierarchical` (read as arXiv:2603.25057v2). **Code:** {mod}`ddma.methods.data_reduced_models`; tests
`tests/test_data_reduced_models.py`; reproduction `reproductions/cdc2025_samari.py`. **Theory:** [R-0155](../theory/R-0155.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.data_reduced_models.free_run`).

## System class

$\dot x = A_1 x + A_2 N(x) + B u + d + M(x)$ or the same with $x^+$, all matrices unknown. The terms $N$ (for example $\tanh x_1$) are known
functions, $M$ is anything smaller than a given bound. The recorded derivatives may have errors of bounded size. In discrete time the
system may have a bounded disturbance.

## Idea

To control a system with 20 states, one plans with a small model and lets the large system follow it. That needs a feedback
which keeps the large system close to the small one, and a number that says how close. If the large system is known, Girard and
Pappas show how ({doc}`girard2009hierarchical`). Here it is not known. The feedback, the map $R$ from small to large states and the bound
are computed from recorded data, and hold for every system that could have produced the data.

```python
import numpy as np
from ddma.methods.data_reduced_models import certified_reduced_model

rng = np.random.default_rng(0)
A, B = np.array([[-1.0, 0.5], [0.2, -2.0]]), np.array([[0.0], [1.0]])  # unknown to the method
X, U = rng.uniform(-1, 1, (20, 2)), rng.uniform(-1, 1, (20, 1))
model = certified_reduced_model(
    X,
    U,
    X @ A.T + U @ B.T,  # states, inputs, derivatives
    [[-0.1]],
    [[1.0]],  # the reduced model: z' = -0.1 z + v
    anchor=([[1.0, 0.0]], [[1.0]]),  # z predicts the first state
    x_hat_max=2.0,
    u_hat_max=0.5,
    noise=1e-3,
    feedback_max=5.0,
)
model.output_bound()  # distance to the real state, at all times
x = model.predicted_state([0.3]) + 0.01
model.interface.concrete_inputs(x, [0.3], [0.1])  # the input for the real system
```

## Guarantee

If the real run starts at $x_s + R \hat x(0)$, then $|x(t) - x_s - R \hat x(t)| \le$ `output_bound()` for all $t$, as long as the reduced
model respects the bounds of $\hat x$ and $\hat u$. The noise bound, the form of the system and the basis bound are assumed.
{meth}`~ddma.methods.data_reduced_models.DataReducedModel.stays_inside` checks the last one,
{meth}`~ddma.methods.data_reduced_models.DataReducedModel.input_box` gives the inputs that can occur.

## What ddma changes or found

1. **The error bound of the first paper is false as printed.** A square root is missing in Theorem 2.5. For the motor the
   printed bound is 0.7282, with the root it is 2.70. The safe set is 0.5 wide, so neither number proves the example. The later papers have the
   right formula. ddma uses it.
2. **The free weights have a best value.** The papers fix them by hand (six in the discrete-time paper, one in the first) or let the solver
   choose them below a cap (TAC). ddma computes the best ones, and searches only the decay rate. With the paper's rate the motor's bound becomes 0.22, with a better rate 0.027. That is small enough to prove the
   example's safety as long as the reduced state stays in a certain interval.
3. **Bounds for chosen outputs.** For the chain of 20 inverters the paper proves 2.51 for all states together, but the
   specification (the first state in $[-1, 2]$) allows at most 1.5. A design for the first state alone gives 0.52 (and 2.65 for all). So
   safety follows from the data if the reduced state stays in $[-0.48, 1.48]$.
4. **Rich data matter more than tuning.** In the example with 12 states the bound falls from 2.5 to 0.79 when the recording inputs are six
   times larger, with the same noise. In the example with six states, eight data sets recorded in the same way give
   bounds from 0.038 to 0.31. The paper prints one, 0.0436.
5. **Two checks the papers leave out:** the size of the real input, and whether the state stays where the basis terms are
   bounded. In the example with 12 states the second one fails for the data with small inputs.
6. **A constant term** $d$ is allowed. The operating point is then found from the data.
7. **High gains.** The best bound often belongs to a very large gain $K$. `feedback_max` limits the feedback part of the input (checked), not the
   gain itself: a stiff closed loop is possible, and needs a fast implementation.

## Results

Bounds of $|x - R \hat x|$. For the 2025 paper "the paper's rate" means its $\hat \kappa$, with the best split $\varepsilon = \hat \kappa / 2$. The authors' data are not published, so ddma records its own.

| example | states | printed | corrected | ddma, the paper's rate |
|---|---|---|---|---|
| motor (2025) | 5 to 1 | 0.7282 | 2.70 | 0.221 (best rate 0.027) |
| spacecraft (2025) | 4 to 2 | 0.3603 | 2.08 | 0.906 |
| blood glucose (2025) | 7 to 1 | not printed | | 0.525 |
| cart (2025) | 6 to 1 | not printed | | 0.072 |
| inverter chain (TAC 2026) | 20 to 1 | 2.5084 | | 2.39 |
| academic system (TAC 2026) | 12 to 2 | 1.6314 | | 2.52; 0.79 with larger recording inputs |
| six states, discrete time (2026) | 6 to 2 | 0.0436 | | 0.038 to 0.31 over eight data sets (rate 0.81 for $\sqrt V$, the paper's 0.81 is for $V$) |

The matrices $R$ and $\Xi$ agree with the printed ones, to 0.002 for paper A and 0.02 for the six states (the paper prints none for the 12 states).
The CDC paper also has a system with 25 states (bound 0.8609) without its matrices, so it is not reproduced. The printed norms put into the printed formulas give the printed bounds of the
last three rows up to rounding.

**Shared benchmark** `six_state_samari` (the 2026 system, keep the position near (1, 1) for 20 steps; the specification is ddma's
choice), quick preset, 500 initial states and 50 simulated runs:

| method | needs | certified | violations | time |
|---|---|---|---|---|
| this method | 400 recorded transitions, bound and direction of the disturbance | 89 % | 0 | 1.0 s |
| `reduced_control.bt.k1`, `k2`, `k3` (measured) | the model | 0 % | 0 | 0.1 s |
| `reduced_control.measured_plan` | the model | 100 % | 0 | below 0.1 s |
| `reduced_control.open_loop_exact` | the model | 100 % | 0 | below 0.1 s |

On `bas7_control` it certifies nothing: the disturbance of that building model leaves too many systems possible after 400 transitions.

## Limits

- The number of inputs must allow the reduced dynamics that are asked for: $A R - R \hat A = -B \Xi$ needs a solution. With exact data
  the function refuses otherwise. With noisy data it can return a model with a bound that is right but useless; `parts["reduction"]` is then large.
- The units of the states and inputs hardly matter within a factor of about 1,000. Beyond that, rounding makes the bounds larger or stops
  the function.
- Data given as exact must fit a linear model up to rounding, state by state. A state whose recorded images are only rounding
  (about 1e-17 instead of 0) is refused: set these images to 0 or give a small noise bound.
- States and derivatives must be measured. The basis must be known.
- Semidefinite programs (CVXPY): about six seconds for 20 states and one rate.
- The controllers of the papers, made with SCOTS, are not rebuilt (see {doc}`../REPRODUCTION`).
