# Control through a smaller nonlinear model (Niu, Girard and Scarciotti 2026)

**Source:** `niu2026approximate` (arXiv:2604.20509v1, April 2026, a preprint; no journal version found on 2026-12-24) and, for the link with
moment matching in the linear case, `niu2025bridging` (CDC 2025, 5192-5199; read as arXiv:2512.06875v1). Theory register [R-0172](../theory/R-0172.md).
**Code:** {mod}`ddma.methods.nonlinear_hierarchical_control`; reproduction `reproductions/arxiv2026_niu.py`; tests
`tests/test_nonlinear_hierarchical_control.py`.

Catalogue entry #160 of the [abstraction-methods plan](https://claude.ai/artifact/1pe6XfVMirekhkQQ3acG2s), wave 13. It extends
[Girard and Pappas 2009](girard2009hierarchical.md) to nonlinear systems.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the harness has no task in which an output follows a reference in continuous time. For linear systems the bound is the one of the 2009 method with $R = 0$ (tested); the 2009 method with its best $R$ can be better, because the bound here does not use the correction $s$.

## Problem

A controller is designed for a small system (one state for a power converter with four). An interface turns its input into one for the real system. How far apart can the two outputs be?

## Assumptions

- $\dot x = f(x, u)$, $y = C x$ known, no disturbance, full state measured. The source also allows nonlinear outputs with a Lipschitz constant; ddma does not.
- Maps $p$, $l$ that solve the invariance equation $Dp\, \bar\phi = f(p, l)$. For systems $\dot x = (A + \sum u_i N_i) x + B u + c$ ddma has them in closed form: $p(\hat x)$ is the state at rest under the constant input
  $\hat x$. For linear systems they are the matrices of the 2009 method. For other systems the user gives them.
- One quadratic function that decreases for all state matrices that can occur (R-0172, item 2). The source allows other functions.

## Abstraction and relation

$\dot{\hat x} = \bar\phi(\hat x) + \delta(\hat x) \hat u$, $\hat y = C p(\hat x)$, interface $u = l(\hat x) + K (x - p(\hat x)) + s$. ddma records it as the relation kind `simulation_function`, abstract system on the left, as for the 2009 method.
The free function $\delta$ sets how fast the small system moves per unit of $\hat u$. ddma's default is $\delta = 1/G$ with $G(\hat x) = \|Dp(\hat x)\|_M$: then the error is at most
$\nu / \lambda$ everywhere (R-0172, item 5).

## Guarantee

$\|\hat y(t) - y(t)\| \le \max\{w_0, \tfrac{\nu}{\lambda} \sup G \delta\}$ for all inputs with $\|\hat u\| \le \nu$, and a smaller bound for one planned motion (`plan_error`). Status: published, additions elementary (items 2 to 7 of R-0172). Not certified: rounding, and that the
controller keeps $\hat x$ in its box and $\|\hat u\| \le \nu$. For systems and maps given by the user, some mistakes are found and refused, the rest is listed as assumptions. Behaviour between sampling instants is covered, because everything is in continuous time; a sampled interface is not.

## Use

```python
import numpy as np

from ddma.core import Box
from ddma.methods.nonlinear_hierarchical_control import (
    BilinearSystem,
    design_interface,
    equilibrium_abstraction,
)

plant = BilinearSystem(  # x1' = -x1 + u, x2' = -2 x2 + u x1
    A=[[-1, 0], [0, -2]], N=[[[0, 0], [1, 0]]], B=[[1], [0]], c=[0, 0], C=[[0, 1]],
    input_space=Box([0], [1]),
)  # fmt: skip
design = design_interface(plant, equilibrium_abstraction(plant), rate=0.5)
design.output_bound(nu=0.1)  # 0.2: |y_hat - y| for every |u_hat| <= 0.1
design.travel_time(0.0, 1.0, error=0.2)  # time from u = 0 to u = 1 with that error
design.plan_error([0, 5, 10], [[0.0], [1.0], [1.0]]).largest  # one planned motion
abstraction = design.as_abstraction(nu=0.1)
```

## Complexity

One eigenvalue problem of size $n$ per vertex matrix ($2^k$ of them, $k$ inputs that change the state matrix), or one semidefinite program with $n(n+1)/2$ unknowns. One $n \times n$ solve per value of $G$. The grid for $G$ grows exponentially with
the number of abstract states, but not with $n$.

## Known issues

- **(40) of the source is misprinted.** The square root of $\chi$ is missing: $\chi$ should be $\sqrt{E^2 - 4 G_L R_i x_4^2}$. At the start state of the example the printed formula gives $b(x_0) = 1.14$, the right value is 88.50. The corrected
  formula makes the two outputs equal, as in Fig. 10.
- **Figs. 9 and 10 do not start at the printed start state.** From the printed $x_0$ the output starts at $-6.97$ V and $v$ reaches 696 in the first second. From the steady state of Figs. 7 and 8 ($-19.1$ V) $v$ stays between $-108$
  and 112 in the first second, as drawn in Fig. 9.
- **Remark 10 names the wrong place.** With $\delta$ of (39) the largest value 12.35 of Fig. 6 (right) is at $\xi = 0$, not at $\xi = 0.95$, where it is 0.036. The bound itself is valid.
- **The bound of the source is $\sqrt 2$ times larger than needed** for quadratic functions (R-0172, item 2), and it covers all inputs: 1453 V for an output between $-120$ and 0 V. For the motion of Fig. 7 (joined from 3600 straight pieces) ddma proves 44.4 V; the simulated error is 3 V.
- **The $\delta$ of (39) makes the small system slow** near $\xi = 0.95$. Going from $-19.1$ to $-80.9$ V with a proven error of 5 V and one bound on $|v|$ takes 617 s with (39) and 18.4 s
  with $\delta = 1/G$. If the bound on $|v|$ is chosen for this motion only, (39) needs 91 s.
- With more than one input, the source's saturation (44), applied to each entry, can make the error larger; ddma shortens the whole vector (R-0172, item 6).
- `niu2025bridging`: the entry $(1, 1)$ of $N$ in Sec. IV has the wrong sign ($-1850$, should be 1850). It is multiplied by a zero column of $G$, so nothing else changes.
- The correction $s$ may jump where $g(x)$ loses rank; existence of solutions is then an assumption.

## Reproduction

`reproductions/arxiv2026_niu.py` (quick tier).

| | authors | ddma |
|---|---|---|
| (29): decay in (28), factor in $M \succeq c\, C^\top C$ | 2, 0.52 | holds up to 2.0037, 0.5298 |
| (31), steady states | formula | equal |
| Fig. 6, bound on the curve for $\delta = 1$ and for (39) (ddma: largest value) | 1760, 12.35 | 1753.2, 12.353 |
| Remark 10, error bound for $\lvert v \rvert \le 60$ | 1453.22 V | 1453.5 V (1027.8 V without $\sqrt 2$) |
| Fig. 7, levels of $\psi$ | -19.11, -80.90, -44.27, -4.31, -12.48, -32.91 | the same within 0.01, and -56.18 between the second and the third |
| Fig. 8, error with the correction | curve | between -2.90 and 1.92 V (without it, not in the paper: -2.96 and 1.84 V) |
| Figs. 9, 10: $m(x_0)$, error | 0.3677, zero | 0.3677, below 0.001 V from both start states |
| 2025, Sec. IV: conditions, eigenvalues, equal moments, Figs. 9, 11, 12 | hold, error goes to zero | hold, error below 0.001 after 4 s |

The input $v$ of Fig. 7 is not printed: six pulses, with times read off the figure and heights from the printed levels. Not reproduced: the gains $K$, $\hat K$ of the 2025 paper (not printed, only eigenvalues), hence its Fig. 10 beyond "bounded".

## Open

- Maps $p$ for nonlinear systems without a closed form (series or numerical solutions of the invariance equation), with a bound for their error.
- Disturbances, output feedback, sampled inputs.
- Planning on the small system with ddma's grid methods, with $\varepsilon = \nu / \lambda$ as the margin.
- A continuous-time tracking task in the comparison; MATLAB parity.
