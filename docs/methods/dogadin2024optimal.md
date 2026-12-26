# Ellipsoids that are never left, with a linear feedback (Dogadin et al. 2024)

**Source:** `dogadin2024optimal` (ACC 2024, pp. 1940-1945; read as arXiv:2409.12252v1), Thms. 1, 4 and 6; `fochesato2025synthesis`, (8); `dinh2026globally`, Sec. II and V-A.
Theory register [R-0307](../theory/R-0307.md) (the check) and [R-0308](../theory/R-0308.md) (the search).
**Code:** {mod}`ddma.methods.invariant_ellipsoids`; reproductions `reproductions/acc2024_dogadin.py` and `reproductions/arxiv2026_dinh.py`; tests `tests/test_invariant_ellipsoids.py`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.invariant_ellipsoids.safety`: the largest ellipsoid, on linear entries with 0 inside the sets).

## Problem

A linear system is pushed by a bounded disturbance: $x^+ = A x + B u + E w$. Find a feedback $u = K x$ and a set that the state never leaves. No grid, so that 50 states are no problem.

## Idea

Take an ellipsoid $\{x : x^\top P x \le 1\}$. "Never left" is then one matrix inequality in $P$ and $K$. Two wishes are possible:

- *Smallest* ellipsoid: the disturbance should move the output as little as possible. For a fixed number $\alpha$ the best gain comes from a Riccati equation, as for the well-known linear-quadratic regulator.
- *Largest* ellipsoid: start from as many states as possible, inside the state set and with inputs inside the input set. This is a semidefinite program.

The same works for two systems. The gap between a plant and a smaller model is a linear system too, and its ellipsoid says how far they can drift apart.

## Guarantee

What a search finds is rounded and then proven in exact arithmetic ({func}`ddma.core.check_certificate`, rule `"matrix"`). The result is a {class}`~ddma.core.Certificate`: `safety`, `settles`, `as_abstraction` and `precision` work as on the page {doc}`../guides/certificates`.

## Use

```python
import numpy as np
from ddma.core import Box, LinearSystem
from ddma.methods.invariant_ellipsoids import largest_ellipsoid

system = LinearSystem(  # x+ = 2x + u + w, |u| <= 5, |w| <= 1
    [[2.0]], [[1.0]], Box([-10], [10]), Box([-5], [5]), E=[[1.0]], disturbance=Box([-1], [1])
)
found = largest_ellipsoid(system, design=True)
found.K  # -1.25
found.P[0, 0] ** -0.5  # 4.0: the interval [-4, 4], the best that any controller can do
found.certificate.safety(Box([-5], [5]), level=1.0)
```

`settling_certificate` is for systems without a disturbance, `smallest_ellipsoid` for small sets, `output_feedback` for a sensor with an error, and `tracking_certificate` for a plant and a model.

## Reproduction

Dogadin et al., Table I (size of the ellipsoid in the coordinates of $z$: the root of the sum of the squared half axes; `found.size` is the sum without the root):

| | printed | ddma |
|---|---|---|
| best observer and gain | 241.2 | 241.2 |
| $K$ | $(0.0928, -0.0643)$ | $(0.0928, -0.0643)$ |
| $L$ | $(0.626, 0.281; 0.5, 0)$ | $(0.627, 0.281; 0.5, 0)$ |
| older method, its printed $K$ and $L$ | 299.0 | 299.6 (297.5 to 301.9 over the rounding of the printed numbers) |

Fig. 1 at $\alpha = 0.2, 0.4, 0.6, 0.8$: 294.7, 241.9, 256.7, 335.2 (read off: 295, 243, 257, 337). Fig. 2, largest $|z_1|$ and $|z_2|$: 156.9 and 182.9 (read off: 157 and 184).

Dinh et al., (27) and (28): with the printed gain at $\alpha = 0.5572$ the size is 0.305644 (printed 0.30564354), $P^{-1}$ has the entries 0.0388, $-0.0587$, 0.2504 and the margin is 0.5146, all as printed. The best size is 0.305644 at $\alpha = 0.5574$ (reference value 0.30564346).

## Comparison

Quick settings of the harness, share of the safe set:

| entry | largest ellipsoid | monotone grid | overlapping grids |
|---|---|---|---|
| `thermal_two_zone` (2 states) | 78 % | 78 % | 100 % |
| `dc_motor_lavaei` (2 states) | 78 % | 81 % | 100 % |
| `double_integrators_ghasemi` (4 states) | 26 % | does not apply | 12 % |

An ellipse in a rectangle fills at most $\pi / 4 = 78.5\,\%$ of it, and in four dimensions at most $\pi^2 / 32 = 30.8\,\%$. The first two entries are at this limit. So the share says little about the method in high dimension; one matrix instead of a grid is the gain.

## Known issues

- Not reproduced: the older method itself (its controller is taken as printed) and the sample runs of Fig. 2; from Dinh et al. the learning from data, the lower bound 0.30464773 and Table I with the run times.
- $\alpha$ is searched for on a list of values, without a proof that it is the best one.
- The origin must be the resting point: shift the coordinates first.
