# Swikir and Zamani 2019: one small abstraction per part of a network

**Source:** `swikir2019compositional` (Automatica 107, 2019; read as arXiv:1805.06271v2). **Code:**
{mod}`ddma.methods.small_gain`; tests `tests/test_small_gain.py`; reproduction
`reproductions/automatica2019_swikir.py`. **Theory:** [R-0157](../theory/R-0157.md). For parts that are abstracted in different ways see
[Saoud et al. 2021](saoud2021compositional.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.small_gain.safety`).

## Idea

A grid over 1000 rooms is impossible. A grid for each room is easy, but the rooms influence each other, so the errors of their abstractions
feed each other. The source bounds this with a **small-gain condition**: along every cycle of influences the product of the gains must be below 1. Then the network of abstractions is an
abstraction of the network, and its error is a maximum over the parts. It does not grow with their number.

## System class and what ddma builds

$x^+ \in f(x, u) + [w^-, w^+]$ in discrete time with bounds on the derivatives of $f$. The parts come from a {class}`~ddma.core.Network`: wired by {func}`~ddma.core.interconnect`, or one system taken apart by {func}`~ddma.core.split_system` (by default into the smallest groups of states that share no input). No input may move two parts.

- {func}`~ddma.methods.small_gain.compose` is the source's theorem for any gains $c\, s^p$, with the smallest possible scaling of the parts.
- {func}`~ddma.methods.small_gain.network_error` computes the error from the derivative bounds. By default it solves $e = \Gamma e + s/2$ ($s$: grid step, $\Gamma$: sizes of the derivatives). This is never larger than the source's bound [elementary, R-0157].
- {func}`~ddma.methods.small_gain.network_safety` makes one grid and one safety controller per part. Each assumes only that the others stay in their part of the safe box.
- {func}`~ddma.methods.small_gain.linear_function` and {func}`~ddma.methods.small_gain.stabilizing_feedback` are the source's constants for linear parts.

```python
import numpy as np

from ddma.benchmarks import circular_rooms
from ddma.core import split_system
from ddma.methods.small_gain import network_safety

ring = circular_rooms.rooms(1000)
J_lo, J_hi = circular_rooms.jacobian_bounds(ring.state_space)
network = split_system(ring, depends=np.maximum(abs(J_lo), abs(J_hi)))  # one part per room
controller = network_safety(
    network,
    J_lo,
    J_hi,
    ring.state_space,  # 19 to 21 degrees in every room
    ring.input_space,
    step=0.01,
    inputs=61,
    symmetric=True,  # all rooms are alike: solve one game
)
```

## Guarantee

If the derivative bounds hold, the controller keeps every part in the safe box for ever, from every state it claims. Each part reads only its own state. The record of the
abstraction (an approximate alternating simulation) is built when the product of the grids can be listed.

## What ddma found

1. **The error of the rooms is derived with a wrong gain.** The source counts the influence of one neighbour, each room has two. With the right number its small-gain
   condition fails for the constants it chose. If every rounding is allowed, as the source's proof says, the error is $22.2\, \eta$ and not $2.14\, \eta$. The printed number is still true in one
   direction, where the abstract state may be picked to suit the real one. ddma needs the larger error, and with it 1000 rooms can still be controlled.
2. **The feedback of the second example does not contract** near $x = \pi$, so its error formula has no basis. Another feedback works.
3. **The matrix inequality of Remark 3.7 has a factor in the wrong place** and accepts an unstable system. ddma uses the corrected one.
4. The example of Remark 2.6 is empty, because its assumption makes the function $g$ constant.

## Results

| | source | ddma |
|---|---|---|
| error, rooms, rounding by at most $\eta = 0.01$ | 0.0214 (as printed) | 0.222 for every rounding (grid step 0.02) |
| 1000 rooms, $[19, 21]$ degrees, grid step 0.01 | safe (Fig. 3) | error 0.111; safe from every temperature in $[19, 20.992]$; under one second to compute |
| the same, grid step 0.02 | | error 0.222; safe from every temperature in $[19, 20.984]$ |

Quick comparison (`ddma.small_gain.safety`): on the entries where it applies it wins the whole safe set with 20 grid points per state, except `traffic_ring_saoud`.

| entry | states | grid points | share of the safe set |
|---|---|---|---|
| `rooms3_swikir` | 3 | 60 | 100 % |
| `nonlinear_chain_10d` | 10 | 200 | 100 % |
| `thermal_two_zone` | 2 | 40 | 100 % |
| `dc_motor_lavaei` | 2 | 40 | 100 % |
| `traffic_ring_saoud` | 4 | 40 | 0 % (methods with a grid of all states: 58 %) |

On the traffic network the parts depend on each other too much: no section is safe for all possible loads of its neighbours. The result is always a box, never a set that couples the parts.

## Complexity

One linear system with $n_x$ unknowns for the error, then the sum over the parts of grid points times input points. Nothing grows with the product of the grids.
