# Nazeri et al. 2026: finite models around a learned controller

**Source:** `nazeri2026learning` (ICLR 2027; read as arXiv:2612.29810v1). **Code:**
{mod}`ddma.methods.guided_abstraction`, {mod}`ddma.methods.policy_training`; tests
`tests/test_guided_abstraction.py`, `tests/test_policy_training.py`, `tests/test_iclr2027_nazeri.py`; reproduction
`reproductions/iclr2027_nazeri.py`. **Theory:** [R-0139](../theory/R-0139.md) on top of [R-0096](../theory/R-0096.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (the harness has no task yet whose answer is a probability).

## System class

$x^+ = f(x, u) + s \odot \varsigma$ with known $f$ (and a function that puts a box around its values on a cell), a constant
scale $s$ and noise of a known law with independent coordinates. Axes without noise are allowed, and so are angles that
wrap around. Goal: reach a target set while avoiding an unsafe set, with or without a time limit.

## Idea

A grid on all states with all inputs grows exponentially with their number. A learned controller visits few cells. So:

1. Train a controller (the *guide*) in any way, without a guarantee.
2. Simulate it, collect the visited cells, add their neighbours, and keep in each cell only the few grid inputs nearest to
   what the guide does there. This is the *tube*.
3. Build the finite model on the tube only. Leaving it counts as failure. Compute the best controller of this model.

The result is proven whatever the guide is. A bad guide costs probability, never correctness.

```python
import numpy as np
from ddma import core
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.methods import guided_abstraction as ga


def f(x, u):  # position and speed; the speed stays in [-1, 1]
    v = np.minimum(np.maximum(x[:, 1] + u[:, 0], -1), 1)
    return np.stack([x[:, 0] + v, v], axis=1)


def box(a, b, c, d):  # f grows with x and u, so its corners bound it
    return f(a, c), f(b, d)


X, U = core.Box([0, -1], [10, 1]), core.Box([-0.5], [0.5])
system = core.StochasticSystem.from_nominal(
    core.DiscreteTimeSystem(lambda x, u, w: f(x, u), X, U),
    core.GaussianNoise(std=[0.1, 0]),
    nominal_box=box,
)
grid = RectangularPartition.uniform([0, -1], [10, 1], [50, 8])
points = np.linspace(-0.5, 0.5, 5)[:, None]


def guide(x):  # any controller, for example a trained network: be fast on the way, brake at 8.5
    return np.clip(np.clip(8.5 - x[:, :1], -0.8, 0.8) - x[:, 1:], -0.5, 0.5)


target, start = core.Box([8, -1], [9, 1]), [[1.0, 0.0]] * 1000
tube = ga.guided_tube(
    system,
    grid,
    points,
    guide,
    start,
    margin=(2, 1),
    n_inputs=3,
    steps=30,
    rng=np.random.default_rng(0),
)
model = ga.guided_abstraction(system, tube, noise_cells=[10, 1], open_axes=1)
result = ga.guided_reach_avoid(model, target)
tube.n_pairs, grid.n_cells * len(points)  # 468 of 2000
result.at([1.0, 0.0])  # 0.9994, as with all 2000 pairs
result.controller.closed_loop([1.0, 0.0], np.random.default_rng(1), steps=30)
```

The probabilities are *set-valued*: the noise is cut into boxes with known probabilities, and for each of them the next
state is somewhere in the cells that a box can reach. ddma stores one box per pair of cell and input and finds the
cells when it needs them, so a model with ten million pairs fits into a few GB.

A controller to start from can be trained with {func}`~ddma.methods.policy_training.train_policy`, a small version of
proximal policy optimisation (`schulman2017proximal`) in NumPy.

## Guarantee

From every state of a cell, the controller found reaches the target before the unsafe set with at least the lower number
of this cell. The number holds also if the computation is stopped early. With `upper=True` a second number says what
the finite model can prove at most. It does not limit what other controllers of the system can do.

A box that ends exactly on the edge of the next cell counts as meeting that cell. If inputs move a state by whole
cells, this can cost almost everything, although the state never gets there. `open_axes` names the axes where the
end is never taken, for example when $x_i^+ = x_i + g(x, u)$ (R-0139, item 5). In the example of the 4-D quadcopter
below the guarantee is 0.951 with it and 0.708 without. (Axes with noise need no such claim.)

## What ddma found when checking the source

1. **Boxes made smaller.** The authors' code moves every side of every box around the noise-free next states inwards by
   0.0001, in the units of the state (option `shrink_frs`; not in the paper). The reason is probably the one above: boxes
   that end on edges. But the amount is the same for all systems, and for MountainCar it is 20 % of a cell on every side.
   Then the boxes no longer contain all next states, and the printed numbers are not proven
   (R-0139, item 4). With boxes that contain all next states the number falls from 0.977
   to 0.969 on the full grid and from 0.964 to 0.898 for our trained controller. In all other systems the step changes nothing
   in the third decimal once open ends are treated as above.
2. **The final controller.** The code returns the input with the best final value in each cell. When two inputs tie, that
   controller can miss the goal for ever. The paper says so in footnote 2; the code does nothing about it. ddma keeps
   the input that last raised the value (`chatterjee2013strategy`, Sec. 4.2; R-0139, item 3). In the two systems where
   we compared both choices (CollisionAvoidance, PlanarRobot) they have the same value in every cell.
3. **Differences between text and code** (from reading the public code):
   - goal boxes are widened by 0.0005 and unsafe boxes made smaller by 0.001;
   - numbers are rounded to 32 bits without a safe direction;
   - the guide acts at the centre of the cell and with the nearest grid input, not at the state itself;
   - simulated runs start in the cell of the first state, widened by 10 % of a cell, not in the set $X_0$ as printed;
     MountainCar uses 100 runs, not 25,000;
   - in CollisionAvoidance the code applies twice the input that is printed in `badings2025policy`, to which the text refers; ddma follows the print;
   - the widening of the tube goes round on angles, which the text does not say.
4. **Benchmarks.** MountainCar and Pendulum are said to have the original dynamics of Gymnasium. But MountainCar has no wall and
   no reset of the speed at the left end, and in Pendulum the speed is not cut off at 8, so a faster swing counts as a failure.
   The four systems of Table 2 are said to be taken from `badings2025policy`. There the noise is triangular, and the authors use
   its half-width as the standard deviation of a Gaussian.

5. **A full battery.** With the 20 battery cells of the paper a full battery (100) falls to 95 in one step, which still lies
   in the top cell $[95, 100]$. So the model must allow that it stays full while the quadcopter flies away from the pad. On
   the full grid this does no harm. On a tube it does: such states were never visited, so they count as failure. With each of
   our four trained controllers nothing was proven for the first state. The smaller boxes of the authors' code leave this
   step out. ddma uses one more cell, which holds only the full battery.

## Results

One trained controller per system (ours, seed 0). "ddma" uses boxes that contain all next states, "as code" the smaller
boxes of the authors' code. The paper's column for PPO is the median of 5 controllers, with the smallest and the
largest value. "Simulated" is the share of 1000 runs of ddma's controller that reach the target. As in the authors' code, a cell
that an unsafe set or the set of first states only touches does not belong to it.

**Table 1**, guaranteed probability of the first state:

| system | model | cells x inputs | ddma | as code | simulated | paper |
|---|---|---|---|---|---|---|
| MountainCar | full grid | 50,400 x 3 | 0.969 | 0.977 | 1.000 | 0.977 |
| | PPO | 36,052 x 3 | 0.898 | 0.964 | 1.000 | 0.963 [0.962, 0.964] |
| Pendulum | full grid | 90,000 x 11 | 0.991 | 0.991 | 1.000 | 0.991 |
| | PPO | 66,510 x 5 | 0.983 | 0.983 | 1.000 | 0.979 [0.968, 0.986] |
| Dubins3D | full grid | 1,000,000 x 25 | 0.994 | 0.994 | 1.000 | 0.994 |
| | PPO | 297,182 x 9 | 0.993 | 0.993 | 1.000 | 0.993 [0.992, 0.993] |
| Dubins4D | PPO | 792,201 x 9 | 0.990 | 0.990 | 1.000 | 0.987 [0.904, 0.992] |
| Quadcopter4D | full grid | 640,000 x 25 | 0.994 | 0.994 | 1.000 | 0.993 |
| | PPO | 82,699 x 9 | 0.951 | 0.951 | 1.000 | 0.990 [0.963, 0.991] |
| Quadcopter4D with battery | PPO | 590,500 x 25 | 0.812 | 0.812 | 1.000 | 0.987 [0.977, 0.987] |

The full grids agree with the paper for every system ("as code"). With the trained controllers there are two exceptions:
Quadcopter4D is a little below the range of the paper, and Quadcopter4D with battery clearly. Our controllers are trained
with ddma's own small PPO, so their tubes differ from those of the paper. For Quadcopter4D a slightly larger tube around the
same controller closes the gap: 0.993 with 16 inputs per cell instead of 9 (Table 5). The number with battery comes from a run that
ignores rises below 0.001, so it is a proven number but not the largest one for this tube.

**Table 2**, smallest guaranteed probability over all first states (the paper stops once it passes 0.99):

| system | cells x inputs | ddma | as code | simulated | paper |
|---|---|---|---|---|---|
| CollisionAvoidance | 1,268 x 9 | 0.999 | 0.999 | 1.000 | 0.999 |
| TripleIntegrator | 34,836 x 5 | 0.995 | 0.995 | 1.000 | 0.996 |
| PlanarRobot | 7,530 x 9 | 0.997 | 0.997 | 1.000 | 0.994 |
| Drone4D | 153,421 x 9 | 0.999 | 0.999 | 1.000 | 0.999 |

CollisionAvoidance, PlanarRobot and Drone4D are trained without the paper's penalty near unsafe sets, because with it our
controller for PlanarRobot is poor.

**Table 4**, a coarser full grid with as many pairs as the tube (as code; paper in brackets):

| system | all inputs | as many inputs per cell as the tube |
|---|---|---|
| MountainCar | 152 x 237: 0.964 (0.964) | the same grid |
| Pendulum | 174 x 174: 0.988 (0.987) | 258 x 258: 0.990 (0.990) |
| Dubins3D | 47 x 47 x 47: 0.979 (0.978) | 67 x 67 x 67: 0.991 (0.991) |
| Quadcopter4D | 37 x 5 x 37 x 5: 0.000 (0.000) | 48 x 6 x 48 x 6: 0.033 (0.001) |

**Table 5**, the size of the tube (as code; paper, average of 5 controllers, in brackets):

| system | margin in cells | 1 input | 4 inputs | 9 inputs | 16 inputs | 25 inputs |
|---|---|---|---|---|---|---|
| Dubins3D | 1 | 0.000 (0.000) | 0.002 (0.002) | 0.967 (0.965) | 0.973 (0.972) | 0.974 (0.974) |
|  | 3 | 0.000 (0.000) | 0.253 (0.174) | 0.990 (0.990) | 0.992 (0.991) | 0.992 (0.991) |
|  | 5 | 0.002 (0.000) | 0.461 (0.231) | 0.992 (0.993) | 0.993 (0.993) | 0.994 (0.993) |
|  | 7 | 0.002 (0.000) | 0.491 (0.246) | 0.993 (0.993) | 0.994 (0.993) | 0.994 (0.993) |
| Quadcopter4D | 1, 1, 1, 1 | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.006) | 0.000 (0.012) | 0.000 (0.012) |
|  | 2, 1, 2, 1 | 0.000 (0.000) | 0.000 (0.000) | 0.020 (0.334) | 0.043 (0.476) | 0.043 (0.477) |
|  | 4, 2, 4, 2 | 0.000 (0.000) | 0.000 (0.000) | 0.951 (0.985) | 0.993 (0.993) | 0.993 (0.993) |
|  | 6, 3, 6, 3 | 0.000 (0.000) | 0.000 (0.000) | 0.986 (0.992) | 0.994 (0.993) | 0.994 (0.993) |

The picture is that of the paper: a margin of a few cells and 9 to 16 inputs give the number of the full grid. The numbers for
small tubes depend on the controller, so they differ.

What is not regenerated is listed in `docs/REPRODUCTION.md`.

## Complexity

Memory: one box (two numbers per axis) per pair of an active cell and an input. Time: one pass over all pairs per sweep,
about 3 microseconds per pair on one core for the examples; sweeps look only at cells whose possible next values changed.
