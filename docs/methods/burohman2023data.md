# Burohman et al. 2023: balanced truncation from noisy data

**Source:** `burohman2023data` (IEEE TAC 68(10), 2023, read as arXiv:2109.11685v2). **Code:** {mod}`ddma.methods.data_balanced_truncation`; tests
`tests/test_data_balanced_truncation.py`; reproduction `reproductions/tac2023_burohman.py`. **Theory:** [R-0170](../theory/R-0170.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.data_balanced_truncation.plan.k2`, `ddma.data_balanced_truncation.plan.k3`, `ddma.data_balanced_truncation.plan.k4`).

## System class

$x^+ = A x + B u + w$, $y = C x + D u + z$ in discrete time, all matrices unknown. States, inputs and outputs are recorded. The noise of the recording has a known bound, for the
whole recording together. The real system must be stable.

## Idea

Balanced truncation removes the states that are hard to reach and hardly seen in the output. It needs two matrices, the Gramians, which are computed from $A, B, C, D$. Here only
noisy data are known, so many systems are possible. The method looks for one pair of Gramians that is valid for all of them, and truncates with it. Every possible system becomes a small one,
and bounds on the distance between small and large hold for the real system too, whichever it is.

```python
import numpy as np
from ddma.core import Box
from ddma.methods.data_balanced_truncation import (
    consistent_linear_systems,
    data_balanced_truncation,
)

rng = np.random.default_rng(0)
A = np.array([[0.8, 0.2, 0.0], [0.0, 0.5, 0.3], [0.1, 0.0, -0.3]])  # unknown to the method
B, C = np.array([[1.0], [0.5], [0.0]]), np.array([[1.0, 0.0, 0.2]])
X, U = rng.uniform(-1, 1, (100, 3)), rng.uniform(-1, 1, (100, 1))
noise = 0.005 * rng.uniform(-1, 1, (100, 3))
data = consistent_linear_systems(
    X, U, X @ A.T + U @ B.T + noise, X @ C.T, noise_energy=100 * 3 * 0.005**2
)
model = data_balanced_truncation(data, order=2)
model.reduced  # a LinearSystem with two states
model.error_bound()  # H-infinity distance to the real system
start, inputs = Box([-1] * 3, [1] * 3), Box([-1], [1])
model.output_error_range(start, inputs, steps=10)  # the output error at each step
model.peak_error_bound(start, inputs).epsilon  # the output error at all times
```

## Guarantee

If the real system is linear and the recording obeys the noise bound, the real system is stable and all bounds hold for it. The semidefinite programs only propose matrices. ddma then checks the
inequalities by eigenvalues, for all possible systems at once. Rounding is not certified. Without a disturbance after the recording,
{meth}`~ddma.methods.data_balanced_truncation.DataBalancedTruncation.as_abstraction` records the reduced model as an approximate bisimulation of the real system, with equal inputs.

## What ddma changes or found

1. **The error bounds are not always the smallest ones.** The paper says that the bound $\gamma$ holds "if and only if" its inequalities have a solution (Theorem 3, Proposition 3). Only "if" is
   true. In an example with two states the inequalities give 11.4, while no possible system is further away than 0.95 (R-0170, item 5). The bounds stay valid.
2. **The noise bound of the example is misprinted.** Read literally, $\Phi_{11} = 1.35 \sigma^2 I$ for all 200 samples together excludes every system for our recordings (the noise energy
   of 200 samples is about 200 $\sigma^2$, so practically surely also for theirs). $1.35 \sigma^2$ per sample fits. Even so, the
   true system lies outside the set in two of our eight recordings.
3. **The input of Fig. 3 is in seconds.** The noise-free output shown belongs to $u(k) = 2 \sin(k/2) + \cos(k/4)$, not to the printed formula with $k$ as the step.
4. **Errors at single times.** The $H_\infty$ norm compares energies, from the zero state. ddma adds bounds of the output error at each step and at all times, from given initial states
   and also with a disturbance. With them the reduced model can be used to plan. Two ways to bound all times are computed, and the smaller is returned. In the paper's example the one from
   a common storage matrix is 4 to 31 times smaller than the other in the four recordings tried ($|u| \le 3$, $|x_i(0)| \le 1$, noise 0.002 to 0.01). It is still large there, 11 to 194,
   while the output itself is about 2. For the paper's example these bounds say little, for `six_state_samari` they are small enough to plan with.

## Results

Cart with a double pendulum, 6 to 3 states, 200 samples. The authors' recordings are not published. ddma: median and range over eight recordings, only those with common Gramians.
All recordings use the input in seconds, as in Fig. 3. The paper does not say which input its 200 samples have. With the printed formula in steps
the medians of the a priori bound are 0.37, 0.96 and 2.15 for the first three noise levels, 58.7 (2 of 8) for the fourth, and no recording has Gramians for the fifth. For the first level that is a little closer to the printed numbers, for the others further away.

| noise $\sigma$ | a priori bound (printed) | ddma | a posteriori bound (printed) | ddma | error (printed) | ddma | recordings with Gramians |
|---|---|---|---|---|---|---|---|
| 0.002 | 0.32 | 0.40 [0.16, 0.99] | 0.16 | 0.22 [0.11, 0.67] | 0.04 | 0.05 | 8 of 8 |
| 0.005 | 0.75 | 0.91 [0.39, 5.43] | 0.37 | 0.52 [0.27, 4.20] | 0.05 | 0.06 | 8 of 8 |
| 0.01 | 1.13 | 1.34 [0.80, 3.98] | 0.56 | 0.73 [0.55, 2.02] | 0.05 | 0.06 | 6 of 8 |
| 0.03 | 2.44 | 3.27 [2.43, 4.15] | 1.30 | 2.27 [1.53, 3.45] | 0.05 | 0.56 | 4 of 8 |
| 0.05 | 4.47 | 3.53 (one) | 4.02 | 3.03 (one) | 1.23 | 0.28 (one) | 1 of 8 |

The Hankel singular values of the true system and the error of ordinary balanced truncation (0.0314) agree with the paper exactly.

**Shared benchmark** `six_state_samari` (keep the position near (1, 1) for 20 steps), quick preset:

| method | needs | certified | violations |
|---|---|---|---|
| this method, 2 states | 400 recorded transitions, bound and direction of the disturbance | 0 % | 0 |
| this method, 3 or 4 states | the same | 100 % | 0 |
| `data_reduced_models.free_run` ({doc}`samari2025model`) | the same | 90 % | 0 |
| `reduced_control.measured_plan`, `open_loop_exact` | the model | 100 % | 0 |

On the building entries (`bas7_control` and its variants) it certifies nothing: no common Gramians exist for these noisy data (checked by a condition that is necessary, R-0170, item 3). Methods that know the model certify up to 100 % there.

## Limits

- The real system must be stable, and all states must be measured.
- The noise must be small. With $\sigma = 0.05$ in the paper's example only one recording in eight gives Gramians. More samples do not always help, because the bound counts the noise of all of them.
- Slow systems (spectral radius above about 0.99): `error_bound` and `uniform_error_bound` often find no bound and say so, although one exists. The bounds of the output error at single times and at all times still work there.
- Two states that are almost equal (up to about 1/30 of their size) in the real system: often no Gramians are found, even for exact data.
- Exact data, and single outputs or states with the noise bound 0, must be exact up to rounding (relative 1e-12, next to noisy rows about 1e-10). Data rounded to fewer digits need a small noise bound.
- The controller reads the state once and then runs open loop. {doc}`samari2025model` has feedback.
- Semidefinite programs (CVXPY). The bound for all times takes a few seconds for six states.
