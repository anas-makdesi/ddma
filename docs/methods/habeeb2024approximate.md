# Comparing two neural controllers in closed loop (Habeeb, Gupta and Prabhakar 2024)

**Source:** `habeeb2024approximate` (Habeeb, Gupta and Prabhakar, "Approximate Conformance Checking for Closed-Loop Systems With Neural Network Controllers", IEEE TCAD 43(11), 2024, pp. 4322-4333), read in full on 2026-12-25.
Theory register: [R-0222](../theory/R-0222.md), [R-0223](../theory/R-0223.md). **Code:** {mod}`ddma.methods.controller_conformance`; reproduction `reproductions/tcad2024_habeeb.py`; tests `tests/test_controller_conformance.py`. Methods catalogue #199, wave 8, roadmap M2.67.

## Status

- MATLAB: planned (full parity, later stage); needs no outside tool.
- Comparison: not comparable because the method compares two given controllers of one plant and computes neither a model nor a controller.

## What it does

A neural controller was checked, and then it is trained further or made smaller. Must everything be checked again? The method bounds how far the plant can end up from where the old controller would have brought it. Two steps:

1. Find $L$ and $\varepsilon$ with $\|K_1(x_1) - K_2(x_2)\| \le L \|x_1 - x_2\| + \varepsilon$ on a box of states ("$(L, \varepsilon)$-conformant", one-norm). Two inputs are needed because the two loops soon are in different states.
2. For $x^+ = A x + B u$, the runs from one start state are after $k$ steps at most $\|B\| \varepsilon (1 + h + \dots + h^{k-1})$ apart, $h = \|A\| + \|B\| L$.

```python
import numpy as np
from ddma.core import Box
from ddma.methods.controller_conformance import compare_closed_loops
from ddma.methods.neural_network import NeuralNetwork

old = NeuralNetwork([[[1, 0], [0, 1]], [[-0.5, -0.4]]], [[2, 2], [1.8]])  # -0.5 x1 - 0.4 x2
new = NeuralNetwork([[[1, 0], [0, 1]], [[-0.49, -0.41]]], [[2, 2], [1.8]])  # retrained
A, B = np.array([[0.9, 0.1], [0.0, 0.8]]), np.array([[0.0], [0.2]])

r = compare_closed_loops(
    A, B, old, new, Box([-0.5, -0.5], [0.5, 0.5]), Box([-2, -2], [2, 2]), 20, cells=4
)
print(r.valid, r.delta[-1])  # proven for all 20 steps
low, high = r.second_loop()  # boxes around every run with the new controller
```

If an unsafe set lies outside the boxes `low, high`, the new controller avoids it too, without a new analysis of the new loop. This is the use that the source proposes in its conclusion.

## What ddma adds

- **The condition for step 2 is checked.** The inequality of step 1 holds on a box, so both runs must stay in that box. The source does not say this. ddma checks it from the first loop alone and gives the bound only as far as it is proven ([R-0222](../theory/R-0222.md), item 2).
- **The smallest $\varepsilon$ is computed**, between two proven bounds, for a given $L$. The source asks an outside tool, nnenum, about given pairs $(L, \varepsilon)$. {func}`~ddma.methods.controller_conformance.conformance_gap` splits boxes and bounds each network on boxes of its own inputs, never on pairs of inputs. No outside tool is needed.
- **The best $L$ is searched** ({func}`~ddma.methods.controller_conformance.best_bound`), because the smallest one is not always best ([R-0223](../theory/R-0223.md), item 3).
- Besides ReLU also leaky ReLU, tanh and sigmoid networks and affine controllers; start states that differ.

The source's merged network is there as well ({func}`~ddma.methods.controller_conformance.merge_networks`), for use with an outside tool. {meth}`~ddma.methods.controller_conformance.LoopComparison.as_abstraction` gives the result as a relation between the two loops, with a precision per step.

## Reproduction (`reproductions/tcad2024_habeeb.py`)

The networks of the source are not published, so its measured values cannot be recomputed. All 62 printed theoretical bounds can.

| Result | Source | ddma |
|---|---|---|
| Table III, bounds after 100 steps | 12 values | 8 equal; the rows $L = 1$ and $L = 2$ repeat the bound of $L = 0.1$ |
| Tables VI and VII, bounds after 10 to 600 steps | 10 values, such as $3.20$ and $2.34 \cdot 10^{25}$ | equal |
| Table VIII, bounds | 40 values | 38 equal; the row $L = 1000$ was computed with $L = 100$ |
| Table IV, nodes of the merged networks | such as 4, 19, 16, 16, 16, 16, 3, 3, 2 | all 8 equal |
| Fig. 2, output of the example network for $(1, -1)$ | 8 and 24 | 6 and 19 with the printed weights |
| Table I, do the five controllers conform? | $\varepsilon = 0.5$ no, $\varepsilon = 2$ yes, the same for $L = 1$ and $10$ | own networks of these sizes: the smallest $\varepsilon$ is at most 0.3, the same for $L = 1$ and $10$, and above 4 for $L = 0$ |
| Table V, effect of changed weights at $L = 1$ | $\varepsilon$ between 1000 and 1100 for a change of 0.0001 | own network: 1940; above the slope of the network 0.14 |

Own networks of the source's rocket sizes (up to six hidden layers, 1600 nodes) take seconds per pair. The source reports 3 to 10 hours for a proof with nnenum on its networks; the two are not the same networks, so this is no measured speed-up.

## Remarks on the source

- **Theorem 1 needs runs that stay where its assumption was checked, and the source does not check this.** $\varepsilon$ was found for heights in $[0, 60]$ and speeds in $[0, 40]$. After 600 steps two runs from the same start are 69.46 apart (Table VI). Runs that stay in the box can be at most 64 apart by then, so one of them has left it ([R-0222](../theory/R-0222.md) says what this proves and what not). The theorem itself is right on a set that both runs stay in.
- **Table III**, rows $L = 1$ and $L = 2$: with the printed $\varepsilon = 2.80$ the formula gives $4.2 \cdot 10^4$ and $1.3 \cdot 10^8$ for plant (4), not 50.557, and 2.83 and 29.4 for plant (5), not 1.481.
- **Table VIII**, row $L = 1000$, $\varepsilon = 400$: $4.81 \cdot 10^{16}$ and $2.25 \cdot 10^{161}$ belong to $L = 100$; $L = 1000$ gives $4.3 \cdot 10^{25}$ and $7.3 \cdot 10^{259}$.
- **Fig. 2**: no order of the printed weights at each node gives 8 and 24.
- **Which $L$ is best**, **linear outputs in the merged network** and **strict or weak inequality**: see [R-0223](../theory/R-0223.md).

The conclusion of the source that the bound is far above the measured distance stays true, more strongly so for the corrected row of Table VIII.

## Limits

- The bound grows like $h^k$. For the rocket $\|A\| > 1$, so it is of use for some tens of steps only.
- The plant is linear. A disturbance is allowed when it is the same for both loops.
- Splitting boxes suits controllers with few inputs (2 to 4). The gap is found quickly to about a tenth of the output range; when the controllers are nearly equal, very small gaps take long, because the two networks are bounded separately. Differential tools (`paulsen2020reludiff`, `teuber2025revisiting`) are made for that case, for equal inputs.
- Rounding errors are not bounded.

## Related work

Later work of the same authors makes a network smaller with a guarantee in the closed loop (`gupta2025bisimulation`, read by abstract only). `madrigal2026when` reviews what a neural controller inherits from the controller that it imitates.
