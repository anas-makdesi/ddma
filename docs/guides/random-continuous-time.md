# Random systems in continuous time

A random system in continuous time moves by a drift, is shaken by Brownian noise, and may jump at
random times:

$$dx = f(x, u, w)\,dt + g(x, u, w)\,dB + \sum_j r_j(x)\,dp_j .$$

Jumps of kind $j$ arrive at rate $\lambda_j(x)$ and move the state from $x$ to $x + r_j(x)$. As in
{doc}`random-systems`, the disturbance $w \in W$ stays worst case. This page is about the system,
about comparing two of them, and about the two kinds of guarantee they allow. The proofs are on the
theory page [R-0107](../theory/R-0107.md).

## A system

```python
import numpy as np
from ddma import core

plant = core.LinearJumpDiffusion(
    A=[[-1.0, 0.1], [0.0, -5.0]],
    F=[0.3 * np.eye(2)],  # noise (F x) dB
    C=[[1.0, 0.1]],
    jumps=[core.LinearJump(0.5, -0.3 * np.eye(2))],  # x -> 0.7 x, every 2 time units on average
    state_space=core.Box([-2, -2], [2, 2]),
    input_space=core.Box([], []),  # no input
)
mean, cov = plant.moments([1.0, 1.0], 2.0)  # exact
times, runs = plant.simulate(np.random.default_rng(0), [1.0, 1.0], 2.0, 400, runs=1000)
```

- {class}`~ddma.core.LinearJumpDiffusion` has exact means and covariances. Constant noise is
  `G=`, input and disturbance matrices are `B=` and `E=`.
- {class}`~ddma.core.JumpDiffusionSystem` takes any functions $f$, $g$, $r_j$, $\lambda_j$.
- `simulate` is an approximation (Euler-Maruyama steps). No guarantee rests on it.
- `discretize(tau)` gives a discrete-time {class}`~ddma.core.StochasticSystem`, which the methods
  for random systems in discrete time take. For a linear system whose noise does not depend on
  the state it is exact at the sampling instants. Otherwise it is an approximation and says so,
  and systems with jumps are refused.

Methods for systems without noise refuse these records instead of ignoring the noise.

## Two systems on the same noise

To say how far a simpler system is from the original one, run both on the same Brownian motions and
the same jump times (Julius and Pappas 2009):

```python
reduced = core.LinearJumpDiffusion(
    A=[[-1.0]],
    F=[[[0.3]]],
    jumps=[core.LinearJump(0.5, [[-0.3]])],
    state_space=core.Box([-2], [2]),
    input_space=core.Box([], []),
)
both = core.joint_system(plant, reduced)  # its output is the gap between the two outputs
```

A system with fewer noise sources than the other gets zeros: leaving out the noise, or the jumps,
is one more way to simplify. Inputs can be separate, the same for both, or tied by an interface.

For linear systems without inputs, {func}`~ddma.methods.stochastic_bisimulation.stochastic_bisimulation`
finds the best function for the next section by itself and returns the abstraction with its relation
({doc}`../methods/julius2009approximations`). It also takes systems that switch at random between linear
modes.

## Two kinds of guarantee

Both come from one function $V \ge 0$ with $\mathcal L V \le -\kappa V + c$, where $\mathcal L V$ is
the average rate of change of $V$. Here $V = x^\top M x$:

```python
H = both.C  # the gap is H x
M = H.T @ H + np.diag([0.0, 0.05, 0.0]) + 1e-4 * np.eye(3)
condition = core.quadratic_condition(both, M)  # finds kappa and c, or says that M fails
v0 = condition.start([1.0, 1.0, 1.0])

largest = condition.largest_output(v0, 0.6)  # the gap ever reaches 0.6
largest.claim.probability  # with at most this probability, over all times
average = condition.average_output(v0, 2.0)
average.claim.value  # root mean square gap at time 2
```

| | says | does not say |
|---|---|---|
| {class}`~ddma.core.LargestOutput` | the gap stays below a level **during the whole run**, with a probability | anything for all times when $c > 0$: noise that never dies out may pass every level at some time, so give a horizon |
| {class}`~ddma.core.OutputMoment` | the **average** gap at each single time | how large the gap gets along a run |

For example, with $\kappa = 2$, $c = 0.02$ and $V$ the squared gap: from equal starts the average
squared gap is at most 0.01 at every time. The gap reaches 1 within 10 time units with probability
at most 0.182.

When the system has inputs or a disturbance, pass a value or a set for `u` and `w`: with a set the
condition holds for every signal with values in it. The disturbance set of the system is the
default.

For a system that is not linear, find a condition by hand, state it as a
{class}`~ddma.core.DriftCondition`, and let {func}`~ddma.core.check_drift` look for a
counterexample. Finding none is not a proof. The condition has to hold at every state the system
can reach.

## A published constant that is too small

Zamani et al. 2014 (`zamani2014symbolic`, eq. (IX.1)) bound the average of $V$ with $c / (e\kappa)$
where the right constant is $c / \kappa$. Two copies of $\dot x = -x + u$ with inputs that differ by
1 drift a distance of almost 1 apart, while the printed constant allows $1/\sqrt e \approx 0.61$.
Their Theorem 5.1 is therefore false as printed, and their bound on the distance to the noise-free
system has the same fault (R-0107, item 4). ddma uses $c / \kappa$.

## Finding inputs for such a system

{doc}`../methods/zamani2014symbolic` replaces the random system by a grid without noise, finds a list of
inputs on it, and bounds how far the random state is from the plan: on average at each instant, or
with a probability at all instants.

## Staying near the noise-free run

{doc}`../methods/jafarpour2025probabilistic` bounds the gap between a random system and its noise-free copy with a
high probability, at one time or for a whole run. It needs noise of bounded size. For very small probabilities of failure
this is much sharper than a bound from the average.
