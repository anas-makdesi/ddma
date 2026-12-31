# One certificate per part of a network (Jagtap, Swikir and Zamani 2020)

**Source:** `jagtap2020compositional` (HSCC 2020; read as arXiv:2002.00257v1), Secs. 5 and 6, for the task and the examples. The proof rule is another one: `saoud2018composition`, Thm. 2, and `chen2021safety`, Thm. 2.
Theory register [R-0331](../theory/R-0331.md).
**Code:** {mod}`ddma.methods.network_certificates`; reproduction `reproductions/hscc2020_jagtap.py`; tests `tests/test_network_certificates.py`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.network_certificates.safety`: one ellipsoid per part, on linear entries that declare their parts, with 0 inside the sets).

## Problem

A network has many parts, for example 10,000 rooms with a heater each. Prove that every room stays between 20 and 23 degrees for ever. One function for all 10,000 temperatures at once is too much for any solver.

## Idea

Each part gets its own function $V_i$ and its own level $\ell_i$ and promises: "I stay in $\{V_i \le \ell_i\}$". The others turn this promise into a box of what they can receive. Each part is then checked alone, with this box as its disturbance. If all checks succeed, no part is ever the first to break its promise, so no promise is ever broken.

By hand: $x_1^+ = 0.5\,x_1 + 0.25\,x_2 + d_1$, $|d_1| \le 1$, and the same for $x_2$. Promise $|x_i| \le 4$: part 1 reaches at most $2 + 1 + 1 = 4$, kept. Promise $|x_i| \le 3$: $1.5 + 0.75 + 1 = 3.25$, not kept.

## Guarantee

No part ever leaves its set, for every outside signal in the given box (R-0331, item 1). The certificates are proven by {func}`ddma.core.check_certificate`, and {func}`ddma.core.check_contracts` puts them together.

## Use

```python
import numpy as np
from ddma.core import Box, LinearCoupling, LinearSystem, Quadratic, interconnect
from ddma.methods.network_certificates import PartFunction, certify_network, find_certificates

part = LinearSystem(  # x+ = 0.5 x + 0.25 w1 + w2: w1 from the neighbour, w2 from outside
    [[0.5]],
    None,
    Box([-10], [10]),
    Box([], []),
    E=[[0.25, 1.0]],
    disturbance=Box([-10, -1], [10, 1]),
)
wires = LinearCoupling([[0, 1], [0, 0], [1, 0], [0, 0]], [[0, 0], [1, 0], [0, 0], [0, 1]])
net = interconnect(
    [part, part], reads="state", disturbance_coupling=wires, disturbance=Box([-1, -1], [1, 1])
)
proof = certify_network(net, [PartFunction(Quadratic([[1.0]]), 16.0)] * 2)
proof.promises[0]  # [-4, 4]
find_certificates(net).promises[0]  # [-10, 10], the whole state set (needs CVXPY)
```

{func}`ddma.core.split_system` takes one large system apart into such a network. A part with an input needs its controller in {class}`~ddma.methods.network_certificates.PartFunction`; `find_certificates` finds a linear feedback $u_i = K_i x_i$ per part itself. The parts may use different kinds of functions: an ellipsoid, a set of boxes, a polynomial.

## Reproduction

| | printed | ddma |
|---|---|---|
| 10,000 rooms in a ring, $B(T) = 0.07456\,T^2 - 3.18\,T + 73.79$, level 40 | no room configuration reaches the unsafe set | every room stays inside $[20.0703, 22.5781]$ for ever: proven with the printed $B$, level and controller |
| 10,000 oscillators, first region | the same | every phase stays in $[1.0481, 2.0935]$ inside $(\pi/3, 2\pi/3)$: proven with the printed $B$, level 4.99 instead of 5 |
| 10,000 oscillators, second region | the same | $[4.1901, 5.2347]$ inside $(4\pi/3, 5\pi/3)$: proven, level 14.99 instead of 15 |

The controller of the oscillators is ddma's own ($u = -0.2 - 0.55\,e$ rounded to the printed inputs $-0.6, -0.5, \dots, 0.6$, with $e$ the distance to the lowest point of $B$), see the third point below. For the oscillators nothing has to be promised: the mean of the sines lies in $[-1, 1]$ whatever the others do.

## Comparison

A chain of carts, each with position and speed, a push and its own motor. Share of the box of all states that is proven safe:

| states | one ellipsoid per cart | one ellipsoid for all |
|---|---|---|
| 2 | 78.0 % | 78.0 % |
| 4 | 60.8 % | 30.3 % |
| 10 | 28.8 % | 0.23 % |
| 20 | 8.3 % | not run |

An ellipse fills at most $\pi/4 = 78.5\,\%$ of a rectangle, so $N$ carts can't pass $0.785^N$ this way: 61.7, 29.9 and 8.9 % for 2, 5 and 10 carts. The promises between the carts cost almost nothing here. In the harness, on `double_integrators_ghasemi` (4 states): 35 % with one ellipsoid per part, 28 % with one for all, 1.5 % with the contract search over zonotopes (quick settings).

## Known issues

- **The condition of the paper can't hold in its own examples** (R-0331, item 4). Along infinite runs it forces every output to 0 in the long run: 0 degrees for the rooms. The printed functions stay above 39.88 (rooms), 1.999 and 12.999 (oscillators) and do not satisfy the printed inequalities. The conclusion for the rooms is true with the printed controller, but it follows from another proof, the one used here. For the oscillators it is true with another controller; with the printed rule it depends on a value that the paper leaves open (third point). Counting the state from the middle of the safe band would remove the contradiction. Only the arXiv version was read, not the published one.
- The unsafe set of the paper is a product: "all rooms too cold at the same time" or "all too hot". ddma proves more, that no single room gets too cold or too hot.
- The paper's rule for the input of the oscillators uses "an arbitrarily chosen" value for the neighbours. With all of them at $2\pi$ and all phases at $5\pi/12 = 1.3090$ it picks $u = -0.6$, and one step later all phases are at 0.9090, below $\pi/3 = 1.0472$: unsafe.
- Not reproduced: the search for the functions (sums of squares, satisfiability solver) and its run times. From `chen2021safety` only the theorem is used, not its power network.
- Only linear couplings, known dynamics and discrete time. Random parts need a probability, see {doc}`lavaei2023compositional`.
