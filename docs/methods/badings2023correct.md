# Control through the estimate of a Kalman filter (Badings, Poonawala, Stoelinga, Jansen 2023)

**Source:** `badings2023correct` (arXiv:2103.02398v4), Secs. III to VII. Theory page [R-0235](../theory/R-0235.md) (the method of the paper); ddma's other way to count the error is new, reviewed (`R-0281`), and the version without a time limit is new (`R-0283`).
**Code:** {mod}`ddma.methods.kalman_abstraction` ({func}`~ddma.methods.kalman_abstraction.kalman_bounds`), {class}`ddma.core.GaussianFilter`;
reproduction `reproductions/arxiv2023_badings_filter.py`; tests `tests/test_kalman_abstraction.py`.

How to use it is explained in {doc}`../guides/noisy-readings`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the shared tasks give the controller the exact state.

## Problem

$$x_{k+1} = A x_k + B u_k + q + w_k, \qquad y_{k+1} = C x_{k+1} + v_{k+1},$$

with Gaussian noise and a Gaussian start. The controller sees only $y$. It has to bring the state into a target within $N$ steps and keep it out of some sets until then. How often does it succeed, for certain at least?

## Idea

A Kalman filter turns the readings into an estimate $\mu_k$ and says how far off it may be: the state is $N(\mu_k, \Sigma_k)$, and $\Sigma_k$ is known before the first reading. The estimate itself moves like a linear system with noise, and the controller knows it. So the grid goes on the estimate, and there are as many coordinates as the state has. Each cell offers points to which the estimate can be steered in one step.

The state is near the estimate, not at it. The paper picks a distance that is kept with probability 0.999, makes the target smaller and the obstacles larger by it, and subtracts 0.001 per step. ddma can do this (`account="margins"`). By default it does without a distance (`account="risk"`; new, reviewed: `R-0281`).

## Guarantee

A lower bound on the probability that the real system reaches the target, avoids the other sets until then, and that the controller names the right moment ("reached and known", which includes "reached"). The bound is for the first state drawn from the start law of the filter.

## Without a time limit

The paper lumps the late steps of a finite horizon into one (Sec. VI), because the filter settles after a few steps. `horizon=None` goes further (new, `R-0283`): one table for *all* late steps, and a proven probability to report the target at some time. The package delivery with 16 × 16 cells then has 0.9997 instead of 0.434, because the controller can wait for a good estimate. It waits long: after 300 steps about 15 % of the simulated runs are still going.

## Reproduction

Table I. "Before" is the number before $(1 - \beta)(N + 1)$ is subtracted. The paper says that it prints the number after it (42), but its values agree with the one before, and the public code has no subtraction. Simulated: 4000 runs (2000 for the drone in space).

| example | paper | ddma, margins, before | ddma, margins, proven | ddma, risk, proven | simulated (margins / risk) |
|---|---|---|---|---|---|
| package, 12 × 12 cells | 0.000 | 0.000 | 0.000 | **0.000** | 0.000 / 0.000 |
| package, 16 × 16 cells | 0.028 | 0.034 | 0.009 | **0.434** | 0.034 / 0.589 |
| package, 20 × 20 cells | 0.952 | 0.995 | 0.970 | **0.999** | 0.996 / 1.000 |
| package, 24 × 24 cells | 0.952 | 0.995 | 0.970 | **1.000** | 0.995 / 1.000 |
| package, 48 × 48 cells | 0.961 | 0.998 | 0.973 | **1.000** | 0.997 / 1.000 |
| flat drone, little noise | 0.983 | 0.992 | 0.979 | **0.992** | 0.994 / 0.995 |
| flat drone, much noise | 0.782 | 0.795 | 0.782 | **0.969** | 0.786 / 0.986 |
| drone in space, noise 0.1; 0.1, 0.1, 0.1 | 0.982 | 1.000 | 0.987 | **1.000** | 0.999 / 0.999 |
| drone in space, noise 1; 0.1, 0.1, 0.1 | 0.731 | 0.896 | 0.883 | **0.868** | 0.905 / 0.888 |
| drone in space, noise 0.1; 1, 1, 1 | 0.972 | 0.904 | 0.891 | **0.986** | 0.897 / 0.995 |
| drone in space, noise 1; 1, 1, 1 | 0.518 | 0.312 | 0.299 | **0.778** | 0.323 / 0.839 |
| drone in space, noise 1; 0.1, 0.1, 1 | 0.628 | 0.445 | 0.432 | **0.823** | 0.440 / 0.849 |
| drone in space, noise 1; 0.1, 1, 0.1 | 0.653 | 0.471 | 0.458 | **0.843** | 0.470 / 0.884 |

**Settings that are printed differently in the paper and in the authors' code.** With the printed ones the numbers cannot be reached; ddma uses those of the code (commit 959ed82).

- Package delivery: the target is $[-5, -2]^2$ in the code and $[-4, -2]^2$ in the paper. The cells are 1, 0.8, 0.6, 0.5 and 0.25 wide around $(0, -0.5)$; the paper prints the box $[-6, 6]^2$ for all.
- The probabilities are cut to four digits and widened by 0.001 in the code (0.01 in the paper). When ddma imitates this, the first four rows become 0.000, 0.029, 0.952 and 0.950.
- Drone in space: first covariance 0.5 in the code, 2 in the paper. Five of the six rows come close with the distance for $\beta = 0.99$, the present setting of the code (0.988, 0.521, 0.657, 0.683 before the subtraction, and 1.000 for the first), and not the printed 0.999.

## Known issues

- **Not reproduced:** the spacecraft (two rows of Table I, all of Table II), because its estimate jumps in four coordinates that depend on each other and ddma has exact box probabilities for two; the $48 \times 48$ grid (paper 0.961, imitation 0.922, exact 0.998); the drone in space with much noise in the system and little in the sensors (paper 0.731, ddma 0.896); model sizes and run times; the comparison with the tree planner (Sec. VII-B).
- **In the paper:** Sec. VII-B names 0.929 and 0.723 as the bounds of the flat drone; Table I has them in the rows of the spacecraft. Def. 8 and the proof of Thm. 1 mix two ways to measure the error ([R-0235](../theory/R-0235.md)).
- The input matrix needs full row rank. {func}`~ddma.methods.target_point_abstraction.group_steps` puts steps together; the reading then comes at the end of a group, and obstacles are checked only there, as in the paper.
- `account="risk"` can prove less when a danger lasts several steps. Where `account="margins"` proves more, as in one row above (0.883 against 0.868), raise `pieces` (6 instead of 4 gives 0.916).
