# Finished controllers: from which starts is a PID or H-infinity controller safe?

A controller is often designed elsewhere: a PID tuned by hand, or a small state-space controller from an H-infinity design. Such a design speaks about the linear system near its working point. ddma takes the finished controller with the limits of the motor, puts it on the *nonlinear* system, and proves from which starts the safe set is never left. Beside it stands the best controller found on the same grid. ddma tunes nothing ({mod}`ddma.methods.given_controller`; proof on [R-0352](../theory/R-0352.md)). The system may be an equation, or [measurements only](#from-measurements).

## Status

- MATLAB: planned (later stage).
- Comparison: registered (`ddma.given_controller.safety`, and `ddma.given_controller.measured_safety` from measurements), as a yardstick: an ordinary linear feedback with limits on the grid of the other methods.

## An example by hand

$x^+ = 1.2\, x + u$, the motor allows $|u| \le 1$, safe means $|x| \le 6$. The controller $u = -x$, cut off at 1, looks perfect near 0: $x^+ = 0.2\, x$. But at $x = 5.5$ the motor is at its limit, $x^+ = 6.6 - 1 = 5.6$, and the state grows until it is lost. The controller is safe from $[-5, 5]$, 83 % of the safe set. With 600 cells ddma proves $[-4.98, 4.98]$, and no controller of the grid does better, because at $x > 5$ even the full input is too weak.

## Use

```python
import numpy as np
from ddma.core import Box, LinearSystem
from ddma.methods.given_controller import check_controller, pid_controller

# position and speed of a cart, one action every 0.1 s, force up to 2, push up to 0.1
safe = Box([-1, -1], [1, 1])
cart = LinearSystem(
    [[1, 0.1], [0, 1]],
    [[0], [0.1]],
    safe,
    Box([-2], [2]),
    E=[[0], [0.1]],
    disturbance=Box([-0.1], [0.1]),
)
pd = pid_controller(4, 0, 3, tau=0.1, limits=2, rate=True)  # reads position and speed

found = check_controller(cart, pd, safe, [60, 60])
found.share  # share of the starts proven safe
found.best_share  # the same for the best controller found on these cells
found.contains([[0.5, 0.0]])
found.guarantee  # what is proven, and under which assumptions
```

- **PID.** {func}`~ddma.methods.given_controller.pid_controller`. The derivative comes from a measured speed (`rate=True`) or from the differences of the readings behind a filter (`filter_time`). The integral needs limits, or a rule that holds it back while the motor is at its limit (`tracking_time`).
- **State-space controller.** {func}`~ddma.methods.given_controller.controller_from_control` reads one from python-control, for example the result of `control.hinfsyn`. One in continuous time is turned into its exact copy for readings held over `tau`.
- **Anything of the form (1) of R-0352:** {class}`~ddma.methods.given_controller.FinishedController`.
- **Nonlinear system:** a {class}`~ddma.core.DiscreteTimeSystem` and `slopes`, limits of its partial derivatives, as in `examples/finished_controllers.py`.

## Numbers

A pendulum held upright, $\theta^+ = \theta + \tau \omega$, $\omega^+ = \omega + \tau (9 \sin\theta - 0.5\, \omega + u + w)$, $|u| \le 6$, safe if $|\theta| \le 0.5$ and $|\omega| \le 1.5$ (`examples/finished_controllers.py`, half a minute). Share of starts:

| controller | push up to | proven | survives in simulation | best on the grid |
|---|---|---|---|---|
| PD, gains 20 and 6 | 0.2 | 83.9 % | 84.3 % | 83.9 % |
| PID, gains 20, 5 and 6 | 0.2 | 83.0 % | 84.3 % | 83.0 % |
| H-infinity, reads the angle only | 0.2 | 60.5 % | 72.6 % | 83.3 % |
| PD, gains 20 and 6 | 1 | 80.2 % | 81.0 % | 80.2 % |
| PD, gains 40 and 5 | 1 | 60.9 % | 67.9 % | 80.2 % |

"Survives" is what is left after 300 steps with some chosen and random pushes, from 4,000 random starts. The true share is at most about that. The best controller reads angle and speed; the H-infinity one reads the angle only, so its lower number is in part the price of the missing reading. System and numbers are ddma's own illustration.

**In the comparison.** On the quick grids (at most 24 cells per axis) an ordinary linear feedback with limits is proven safe from as many starts as the best controller of the grid (`ddma.interval_reachability.dt_mixed_monotone`) on 8 of the 10 entries where it runs. These entries, on these grids, do not tell grid methods apart. The other two are the Lorenz system (40 % against 49 %) and the jet engine (0 % against 19 %). The jet engine moves by less than a cell in one step, so the grid cannot see that the feedback brings it back; in simulation about 91 % of the starts stay safe.

(from-measurements)=
## From measurements

The equation is not needed. ddma can work with recorded steps (state, input, next state) of the real system, taken with any inputs. The controller itself never has to run. Needed are also a limit of the disturbance and limits of the slopes.

```python
from ddma import BoundedDerivativeModel, RectangularPartition

rng = np.random.default_rng(0)
x, u = rng.uniform(-1, 1, (5000, 2)), rng.uniform(-2, 2, (5000, 1))
push = rng.uniform(-0.1, 0.1, (5000, 1))
x_next = cart.step(x, u, push)  # on a real cart: what was recorded

A, B = np.array([[1, 0.1], [0, 1]]), np.array([[0], [0.1]])  # slopes, here exact
grid = RectangularPartition.uniform([-1, -1, -2], [1, 1, 2], [60, 60, 20])
w = np.array([0, 0.01])  # what the push can change in one step
model = BoundedDerivativeModel.from_data(x, u, x_next, grid, A, A, B, B, -w, w, method="growth")
measured = check_controller(model, pd, safe)
measured.share
```

ddma bounds the next state of a cell twice and keeps the smaller box ([R-0260](../theory/R-0260.md), with an example by hand). *Joined cells:* all inputs the controller can send in the cell are looked up, and the answers are joined. *From a corner:* the model is asked at a corner of the cell, for the command sent there, and the slopes of the loop say how much can change on the way to the other states. The second one remembers which command belongs to which state. Models without slopes, such as a {class}`~ddma.PartitionedSimulatingMap`, use the first one only, or `slopes=`.

The pendulum of above, push up to 0.2, from random states and random inputs (`examples/measured_controllers.py`). "Loose" limits of the slopes allow 20 % more on both sides for the speed. In simulation 84.3 % of the starts survive, for both controllers.

| controller | slopes | measurements | cells per axis | proven | proven with the equation, same cells |
|---|---|---|---|---|---|
| PD, gains 20 and 6 | exact | 20,000 | 201 | 83.4 % | 83.4 % |
| the same | loose | 20,000 | 201 | 82.6 % | 83.4 % |
| the same, joined cells only | loose | 20,000 | 201 | 82.4 % | 83.4 % |
| the same | loose | 2,000 | 201 | 82.0 % | 83.4 % |
| the same | loose | 2,000 | 21 | 70.1 % | 71.4 % |
| the same, joined cells only | loose | 2,000 | 21 | 60.5 % | 71.4 % |
| PID, gains 20, 5 and 6 | exact | 20,000 | 81 | 81.5 % | 81.5 % |
| the same | loose | 20,000 | 81 | 80.7 % | 81.5 % |

Exact limits of the slopes say a lot about this system: apart from the sine and the push they are its equation. The rows with loose limits are the fairer ones.

**An odd number of cells helps.** A run that only touches the edge of the safe set is not called safe, because a rounding error could put it outside, and such an error can grow. With an even number of cells the speed 0 is an edge between two cells, so for many cells the angle can only just stay within its limit. With 20 cells per axis 67.0 % are proven, with 21 cells 70.1 %.

**In the comparison.** On the quick grids a linear feedback found and checked from the shared measurements is proven safe from at least as many starts as the controller that `ddma.symbolic.bounded_derivatives` finds from the same measurements on 7 of 10 entries. Among them are two species (Lotka-Volterra, 48.7 % against 43.7 %). The feedback proves less on the car that follows another one (88.7 % against 89.5 %), the polynomial system (90.5 % against 91.4 %) and the Lorenz system (39.6 % against 41.0 %). The other method bounds the next state per cell only and chooses among whole input cells.

## Limits

- Safe at the instants at which the controller acts, not between them, and for exact readings.
- The equation, or the limit of the disturbance for measurements, and the limits of the slopes are taken as true. Measurements can contradict them, never confirm them.
- Recorded states may have an error (`v_error` of the model); the controller must read the exact state while it runs.
- The number of cells grows with the states of system *and* controller: two states and one memory with 100 cells each are already a million. Four in total is about the practical end.
- "Not proven" does not mean unsafe. {meth}`~ddma.methods.given_controller.ControlledLoop.leaves` looks for runs that leave the safe set.
- The best controller on the grid holds one input per cell and chooses among finitely many, so it is not an upper limit (R-0352, item 5).

## Related work

Proving something about a given controller is not new. Closest are Shmarov et al. (`shmarov2017smt`, 2017, [arXiv:1707.05229](https://arxiv.org/abs/1707.05229); `shmarov2020automated`, 2020, [arXiv:1901.03315](https://arxiv.org/abs/1901.03315)): they search for PID and other digital controllers of nonlinear systems with random parameters and noise, and bound the *probability* of leaving the safe set within a *limited time*. ddma's question here is different (hard limits of the push, for ever, from which starts), so their tables cannot be regenerated with it; see {doc}`the reproduction page </guides/reproduction>`. Abate et al. (`abate2019automated`, 2019, [doi:10.1007/s00236-019-00359-1](https://doi.org/10.1007/s00236-019-00359-1)) construct safe digital controllers for linear systems with limited number formats. Ordóñez et al. (`ordonez2017formal`, 2017, [doi:10.1109/MED.2017.7984128](https://doi.org/10.1109/MED.2017.7984128)) verify a gain-scheduled controller. Yin, Seiler and Arcak (`yin2021backward`, 2021, [arXiv:2003.05617](https://arxiv.org/abs/2003.05617)) compute starts that reach a target although the actuator is uncertain, together with a controller. Of the last three only the abstracts were read.

**From measurements.** Also not new, and nothing is claimed as new here. Strong and Bridgeman (`strong2024data`, 2024, [PMLR 242](https://proceedings.mlr.press/v242/strong24a.html)) check that a given set is never left, from steps of the *closed loop* and one limit of its slope, without a disturbance. Strong, Kashani, Danielson and Bridgeman (`strong2025tree`, `strong2025synthesis`, [arXiv:2511.19231](https://arxiv.org/abs/2511.19231), [arXiv:2511.19421](https://arxiv.org/abs/2511.19421)) find such a set on a grid or tree, also from steps of the closed loop. Here the steps may come from other inputs, so one record serves for many controllers. Wang, Xiong, Zhao and Papachristodoulou (`wang2023modelfree`, [arXiv:2312.08293](https://arxiv.org/abs/2312.08293)) check a given neural controller for an unknown *linear* system. Putting the range of the controller over a cell into a bound of the plant is how Xiang and Johnson (`xiang2018reachability`, [arXiv:1805.09944](https://arxiv.org/abs/1805.09944)) and others check neural controllers of known systems; Jafarpour, Harapanahalli and Coogan (`jafarpour2023interaction`, [arXiv:2307.14938](https://arxiv.org/abs/2307.14938)) keep the link between state and command by the slopes of the loop, for known systems.
