# Zamani et al. 2018: control over a network with delays and lost packets

**Source:** `zamani2018symbolic` (Zamani, Mazo, Khaled and Abate, IEEE Transactions on Control of
Network Systems 5(4), 2018; read as arXiv:1401.6396v4, the printed journal version was not
compared). **Code:** {mod}`ddma.methods.networked_control`; tests `tests/test_networked_control.py`;
reproduction `reproductions/tcns2018_zamani_network.py`. **Theory:** [R-0149](../theory/R-0149.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.networked.reach`), for reach-avoid tasks on systems without a disturbance.

## System class

A sampled plant $x^+ = f(x, u)$ with a finite model on a grid, from any method of ddma whose relation
is a feedback refinement relation. The sensor sends the state at every period, the controller
answers with an input, and both packets cross a network. A packet takes between a least and a largest known number of
periods. An old packet that arrives after a newer one is thrown away. A bounded number of packets in a row may be lost.

## Idea

The model of the whole loop is built from the plant's finite model alone: its state holds the last
states, the inputs on their way and the delays of all these packets. For the controller, every packet
is held until its largest delay, so all delays are constant. The controller then knows an old state and all inputs applied since. It
computes the present state from them and looks up an input. What remains is a game in which each
input acts $a$ periods after it is chosen.

```python
import numpy as np
from ddma.core import Box
from ddma.methods.networked_control import NetworkDelays, network_reach_avoid, simulate_network
from ddma.methods.symbolic import build_abstraction


def step(x, u):  # a cart: position and speed, one period of 0.5 s
    return np.array([x[0] + 0.5 * x[1] + 0.125 * u[0], x[1] + 0.5 * u[0]])


A = np.array([[1, 0.5], [0, 1]])
cart = build_abstraction(
    lambda x, u, w: np.stack([step(a, b) for a, b in zip(x, u)]),
    Box([-3, -2], [3, 2]),
    [[-1.0], [0.0], [1.0]],
    [150, 100],
    lambda r, u: A @ r,
)
lo, hi = cart.X.cell_boxes(np.arange(cart.n_states))
goal = np.all((lo >= -1) & (hi <= 1), axis=1)

delays = NetworkDelays(sensor=(0, 1), actuator=(1, 2), actuator_losses=1)
c = network_reach_avoid(cart, delays, goal, step=step, initial_input=1)  # holds u = 0 first
c.start_cells.mean(), c.steps_bound([2.0, 0.0])
run = simulate_network(c, step, [2.0, 0.0], 60, rng=np.random.default_rng(0))
run["reached"]
```

`network_safety` keeps the state in a set, `network_recurrence` visits several sets again and again.
`simulate_network` runs the loop with explicit packets, random delays and losses. `network_model`
builds the source's model with delays that vary; it is small enough only for tiny examples.

## Guarantee

From every cell of `start_cells` the goal is met at the sampling instants, for all delays and losses
within the bounds. `steps_bound` counts the periods from the first instant, including those in which
nothing has arrived yet. The guarantee rests on three assumptions, which `c.guarantee` lists: the
bounds of the network hold and clocks agree; the plant follows the step used to compute the present state, and
state packets carry the exact state; the plant's finite model is right. A disturbance or a measurement error is not
allowed, because the present state could not be computed; {mod}`ddma.methods.late_readings` allows both
([Yang and Ozay 2021](yang2021missing.md)). The source leaves synthesis with partial information to later work
(its Remark 6.2).

## What the delays cost

The pendulum of `pendulum_janssens`, 301 × 301 cells, 5 inputs, period 0.05 s, all packets with the
largest delay:

| delay of states, inputs | share of 300 random states won | mean number of periods to the target |
|---|---|---|
| no network | 0.663 | 30.1 |
| 1, 1 | 0.570 | 32.9 |
| 2, 1 | 0.543 | 33.9 |
| 1, 2 | 0.543 | 34.5 |

The mean is over the starts that each row wins. In all cases no simulated run fails. A delay of inputs costs more memory than one of states: the
game has $M$ times as many states for each period, $M$ the number of inputs.

## Known issues

1. **State packets are used one period too early.** In the source's (4.6) a state sent at instant $j$
   with a delay of $N$ periods can be used at $j + N - 1$; by its own (4.4) it arrives at $j + N$. Take
   $x^+ = 2x + u$ with $u \in \{-1, 0, 1\}$, to be kept in $[-1, 1]$, all delays one period, and $u = 0$ held at first. From
   $x = 1/2$ the first input sent must be $-1$, from $x = -1/2$ it must be $1$, but the controller has
   seen nothing yet. The source's model says that both starts are fine. ddma uses the arrival
   time; `timing="source"` gives the printed model.
2. **Thm. 5.1 is false when the plant's input may depend on its state,** and Cor. 5.2 with it. Let the model's input be "go to
   cell 1" and the plant's answer a speed that fits the present position. If the next packet is late, this
   speed is applied twice and the plant overshoots. The same happens with constant delays when the first input is held for
   two periods. With the same input on both sides, in both relations that the theorem assumes, it holds. The
   source makes this change itself in Sec. 5.1, but for another reason (the map from model inputs to plant inputs sits at the actuator),
   and says that the theorem holds with and without it. Its examples all use the same input, so
   they are not affected.
3. **Lost inputs.** The source treats a lost packet as one with a longer delay and holds packets until
   their largest delay. A lost input can not be held. In ddma each input packet repeats the last
   inputs, as many as may be lost in a row.
4. **Table 1 counts input codes, not inputs.** The robot has 9 inputs, stored with 4 bits, and the printed sizes
   are those for 16 inputs. With 9 inputs the model for the delays (2, 2) has $2.1 \cdot 10^7$ transitions, not
   $6.4 \cdot 10^7$.
5. **Misprints.** Table 1, Robot, delays (3, 4): $3.4 \cdot 10^{11}$ should be $1.4 \cdot 10^{11}$ (its neighbours differ by
   the factor 16). In Sec. 8.2 both targets are called "Target1". The robot's
   dynamics are printed with $\upsilon_1$ in both coordinates; the second is $\upsilon_2$.

## Differences from the source

- The past states are left out of the game (R-0149, item 4). For the robot with both delays 2 the game
  has $3440 \cdot 81 = 278{,}640$ states outside the obstacles. The source's model has about 2.4 million, stored as a decision diagram. A game with
  the pending inputs as part of the state is known for delayed control of games on graphs
  (`chen2018unsure`).
- The first periods, before any packet arrives, are part of `start_cells` and `steps_bound`.
- Only feedback refinement relations are used, as in the tool SENSE (`khaled2018sense`).

## Results

Table 1: nine of the ten sizes for the robot are equal in the printed digits (the source cuts off, it does not round), the tenth is the misprint
above. For the small system SM the printed sizes are larger by 6, 14 or 30, depending on the state delay
only; ddma does not count the start states in which no packet has been sent, which may be the reason. Fig. 7: from
(10, 10) the robot visits both targets again and again (12 changes of target in 600 periods) without touching an obstacle,
also with one lost packet in a row. The corners of Fig. 6 agree by eye.

**Not reproduced** (`docs/REPRODUCTION.md`): the rows DI and Vehicle1 to Vehicle3 of Table 1, all times and
memory sizes, the comparison with Borri et al. 2012, the vehicle's controller, and the run in OMNeT++.

## Related work

`borri2019design` builds a model of plant and network together, for plants with a Lyapunov-like function, and sends a new state only after the
last input has been applied. Borri's method is not built in ddma.
`liu2016finite` allows readings with errors that come late by less than a period; that is built
([Liu and Ozay 2016](liu2016finite.md)).

## Complexity

One round of the fixed point costs $M^a$ rounds of the game without a network, $a$ the largest input delay
plus losses. The state delay costs nothing in the game and $s$ more passes over the table for the first periods.
