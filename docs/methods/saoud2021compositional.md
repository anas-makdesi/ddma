# Saoud et al. 2021: networks whose parts are abstracted in different ways

**Source:** `saoud2021compositional` (IEEE Transactions on Control of Network Systems 8(2), 2021; read as arXiv:2002.02014v2). **Code:**
{mod}`ddma.methods.approximate_composition`; tests `tests/test_approximate_composition.py`; reproduction
`reproductions/tcns2021_saoud.py`. **Theory:** [R-0157](../theory/R-0157.md). See also [Swikir and Zamani 2019](swikir2019compositional.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.approximate_composition.safety`).

## Idea

One part of a network may be abstracted best by cells, another by sequences of inputs. Their finite outputs do not fit together exactly. The source lets each part read its neighbours with a
**tolerance**: it must be ready for every value close to what the neighbour shows. The parts then stay separate objects that can be made by different methods.

Safety is solved **bottom-up**: first each part alone, helped by its neighbours, which removes hopeless states. Then the network on what is left.

## System class and what ddma builds

Discrete time. {class}`~ddma.methods.approximate_composition.CellComponent` cuts one state into cells, from the map and bounds on its derivatives.
{func}`~ddma.methods.approximate_composition.sequence_component` abstracts a contracting part without neighbours by its last inputs.
{class}`~ddma.methods.approximate_composition.TableComponent` takes any finite part. {class}`~ddma.methods.approximate_composition.Composition` puts them together, and
its `safety` plays the games. {func}`~ddma.methods.approximate_composition.from_bounds` cuts every part of a {class}`~ddma.core.Network` whose parts have one state each.

```python
import numpy as np
from ddma.core import Box, LinearSystem, split_system
from ddma.methods.approximate_composition import from_bounds

A = np.array([[0.6, -0.3], [0.2, 0.5]])
J = np.hstack([A, np.eye(2)])
levels = np.array([[-0.5], [0.0], [0.5]])
X, U = Box([-1, -1], [1, 1]), Box([-0.5, -0.5], [0.5, 0.5])
parts = split_system(LinearSystem(A, np.eye(2), state_space=X, input_space=U))
network = from_bounds(parts, J, J, X, cells=12, U=[levels, levels])
game = network.safety([np.ones(12, bool)] * 2)
game.contains([[0.2, -0.3]]), game.safe_input([0.2, -0.3])
```

## Guarantee

For cells and sequences: if the derivative bounds hold, the controller keeps the network safe for ever, from every state it claims. For a table the relation to the real part is the user's claim. The
guarantee lists all of this. It also lists a tolerance that is smaller than the neighbours' errors as an open assumption: such a controller can fail.

## What ddma found

1. **Theorem 4.1 of the source is wrong as printed.** It lets a real part choose what it receives from its neighbours. In a network the neighbours decide. Example: a part that copies its neighbour is "abstracted" by one that always goes to 0. The
   printed condition accepts this, but the networks behave differently. ddma asks that one input works for every value the neighbours may send, as in `mallik2019compositional`.
2. **Theorem 5.6 (bottom-up gives the same result) fails for a positive tolerance** under the source's rule for enabled inputs, and holds for every tolerance under ddma's rule (proof in R-0157).
3. The precision 0.0016 printed for section 1 of the traffic network is not possible with the printed data; ddma gets 0.0486. The last line of (6.4) has a wrong sign.

## Results

The toy example (Figs. 3 and 4) is reproduced: 6 states and 6 transitions at once, 2 states and 1 transition bottom-up, the same controller.

The traffic network, 20 cells for each of sections 2 to 4 (the source has 100):

| section 1 by | states | safe states | start of Fig. 8 |
|---|---|---|---|
| sequences of 5 lights | 256,000 | 192,060 | not covered: no sequence from 10 reaches 14 vehicles |
| 20 cells | 160,000 | 100,739 | covered, 50 steps stay safe |

Bottom-up and at once give the same controller. **On this example bottom-up saves nothing with these grids**: every cell survives the local games. The source reports a factor of four for its finer one. In the quick comparison the result equals that of
`ddma.jacobian_image.safety` (58 % on `traffic_ring_saoud`), at a small part of its run time (0.01 s against 0.7 s).

## Complexity

For each part one image per cell, input and combination of the neighbours' cells. The network's game still runs on the product of the remaining cells, so this method does not remove the exponential growth; [small gains](swikir2019compositional.md) do.
