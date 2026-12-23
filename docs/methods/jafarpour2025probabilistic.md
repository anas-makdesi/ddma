# How far noise pushes a system off its noise-free run (Jafarpour, Liu and Chen 2025)

**Source:** `jafarpour2025probabilistic` (Jafarpour, Liu and Chen, "Probabilistic reachability analysis of stochastic
control systems", IEEE Transactions on Automatic Control 70(11), 2025), read in arXiv:2407.12225v2 on 2026-12-23; the journal
text was not available to us. The bound for whole runs is from `liu2026safety` (Liu, Jafarpour and Chen, "Safety verification of nonlinear stochastic systems via
probabilistic tube", IEEE Transactions on Automatic Control, 2026; read in arXiv:2503.03328). Theory register: [R-0141](../theory/R-0141.md).
**Code:** {mod}`ddma.methods.stochastic_deviation`
({func}`~ddma.methods.stochastic_deviation.contraction_bound`,
{class}`~ddma.methods.stochastic_deviation.DeviationBound`,
{func}`~ddma.methods.stochastic_deviation.plan_probability`); reproduction
`reproductions/tac2025_jafarpour.py`; tests `tests/test_stochastic_deviation.py`.

Methods catalogue #267, wave 9, roadmap M4.28.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (once the rule for comparing methods whose answer is a probability is decided). Compared by hand with
  Zamani et al. 2014 below.

## What it answers

A system $dX = f(X, u, w)\,dt + g\,dB$ is pushed by noise. Take a copy without noise, with the same start and inputs. How far
apart are the two, except with a small probability $\delta$? With such a bound any reachable set of the copy, enlarged by it,
holds the random state.

Two numbers go in: the **contraction rate** $c$ (how fast two noise-free runs approach each other, or part if $c > 0$) and the **noise
size** $\sigma$, both in a norm $\|e\|_M = \sqrt{e^\top M e}$. The bound grows with $\sqrt{\log(1/\delta)}$ only, so a very small $\delta$
costs little. The usual bound from the average squared gap grows with $\sqrt{1/\delta}$.

```python
import numpy as np
from ddma.core import Box, JumpDiffusionSystem
from ddma.methods.stochastic_deviation import contraction_bound

plane = Box([-np.inf] * 2, [np.inf] * 2)
pendulum = JumpDiffusionSystem(
    lambda x, u, w: np.column_stack([x[:, 1], 10 * np.sin(x[:, 0]) - 20 * x[:, 0] - 20 * x[:, 1]]),
    state_space=plane,
    input_space=Box([], []),
    diffusion=lambda x, u, w: np.tile([[0.0], [0.1]], (len(x), 1, 1)),
    n_brownian=1,
)
# the entries of the Jacobian lie between these two matrices
bound = contraction_bound(pendulum, jacobian=([[0, 1], [-30, -20]], [[0, 1], [-10, -20]]))

bound.radius(2.0, 1e-3) * bound.half_widths  # largest gap per state at time 2, prob. 0.999
tube = bound.tube(10.0, 1e-3)  # for all times up to 10 together
tube.largest * bound.half_widths
bound.whole_run(0.6, 10.0)  # a guarantee: the gap stays below 0.6 in the norm of M
```

**One time or the whole run.** {meth}`~ddma.methods.stochastic_deviation.DeviationBound.radius` holds for one time that is fixed in advance.
It does not say that a run stays within the bound all the time. For that use
{meth}`~ddma.methods.stochastic_deviation.DeviationBound.tube` or
{meth}`~ddma.methods.stochastic_deviation.DeviationBound.run_probability`. In a small example ($dX = -X\,dt + \sqrt 2\,dB$,
$\delta = 0.1$) 73 % of the runs pass the printed one-time bound 3.63 at some time up to 500; the bound for the whole run is 5.37.

**Plans.** {func}`~ddma.methods.stochastic_deviation.plan_probability` takes a plan of
{doc}`zamani2014symbolic` and bounds the probability that the random state stays near it at all instants:

| lower bound on the probability | 2014 method | this method |
|---|---|---|
| motor, within 0.5 for 1 s | **1.4 %** | 0 % |
| motor, within 0.8 for 1 s | 27.6 % | **97.5 %** |
| motor, within 1 for 1 s | 46.7 % | **over 99.9 %** |
| pendulum, within 0.31 for 27 s | **53.1 %** | 29.7 % |
| pendulum, within 0.4 for 27 s | 71.9 % | **97.7 %** |
| pendulum, within 0.5 for 27 s | 82.0 % | **over 99.9 %** |

This method is much better when the wanted probability is high, and the 2014 method when the level is tight.

## What it does not cover

- **Random jumps.** The noise is Brownian and its size $\sigma$ must be bounded.
- **Noise that grows with the state** needs a region: give `region=` (worst noise on the whole region), or use
  {func}`~ddma.methods.stochastic_deviation.bound_along`, which bounds the noise near one noise-free run. Then only the bounds for
  whole runs hold, up to the level {meth}`~ddma.methods.stochastic_deviation.DeviationBound.room`.
- **Jacobian bounds are yours.** For a nonlinear system you give matrices whose hull holds every Jacobian; ddma does not check them.
- The random state and its copy get the same inputs. If the controller measures the random state, so does the signal of the copy: the copy is then
  random too.

## Changes to the source

- **A smaller factor.** For $\delta = 10^{-3}$ and 10 states the source has 9.76, the 2026 paper 6.07 and ddma 5.99; no bound can go below 5.44.
- **Bounds for whole runs** (2026 paper), with a sharper way to cut the run into pieces: 1.60 instead of 1.96 in the example of the
  reproduction (R-0141, item 4). We did not find it in the literature; it is a short step from the published theorem.
- **A search for $M$** that gives the smallest gap in the usual norm, instead of the best rate only.

## Reproduction

| | printed or read off the figure | ddma |
|---|---|---|
| Fig. 3: bound at time 1.5, 2 states | 7.45 | 7.43 |
| Fig. 4 (a): squared bound, 3, 5, 10 states, $1/\delta = 10$ | 64, 98, 184 | 62.9, 97.3, 183.3 |
| Fig. 4 (b): squared bound, 40 states, three settings | 295, 339, 216 | 293.3, 336.9, 214.9 |
| Sec. VIII-B: rate and noise size for the printed matrix | -0.5, 0.1130 | -0.5075, 0.1127 |
| Fig. 5 left: half widths (angle, speed) at time 1 | 0.302, 1.60 | 0.300, 1.591 |
| Fig. 5 left: at time 4 | 0.162, 0.86 | 0.158, 0.839 |
| Fig. 5 right: at time 1 | 0.288, 2.35 | 0.289, 2.367 |
| Fig. 5 right: at time 4 | 0.156, 1.00 | 0.154, 0.995 |

These use the source's factor. Fig. 4 does not say its time, and part (b) not its $\delta$; the curves fit time 2.5 and $\delta = 10^{-4}$.

**Not reproduced:** Fig. 6 (a vehicle among obstacles). Its reference trajectory is not printed.

## Known issues

- **The conclusion of Fig. 6 does not follow** (R-0141, item 8). "Safe for all $t \in [0, 5]$ with 99.9 %" is drawn from a bound at each
  single time, and the tracking law has no finite contraction rate near its reference, where the vehicle starts.
- **The start set in Fig. 5 (right)** does not hold the set it should hold: 1.04 has to be at least 1.127.
