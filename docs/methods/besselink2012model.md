# Reduction of a large linear system with a small nonlinear part (Besselink, van de Wouw and Nijmeijer 2012)

**Source:** `besselink2012model` (IEEE Trans. Autom. Control 57(4):1071-1076, 2012) and `besselink2009error` (CDC 2009), read in the first author's thesis
`besselink2012thesis`, Ch. 3, Ch. 4 and Sec. 5.7, on 2026-12-24. The papers themselves could not be opened.
**Code:** {mod}`ddma.methods.lure_reduction`; examples {mod}`ddma.benchmarks.flexible_beam`; reproduction `reproductions/tac2012_besselink.py`; tests `tests/test_lure_reduction.py`.
**Theory:** [R-0171](../theory/R-0171.md).

A machine is often a large linear structure with one nonlinear element, for example a beam of 60 states on a nonlinear support. The method makes the linear part small and leaves the nonlinear
element as it is. It then bounds how far the output of the small system can be from that of the large one. It is the catalogue's method #280 (wave 13).

## Status

- MATLAB: planned (the linear part, `ddma.balanced_truncation`, is ported).
- Comparison: not comparable because the benchmark task for reduced models compares with the exact range of the output, which ddma can compute for linear systems only. On a linear entry this method is the balanced truncation that is already registered.

## System class

$$\dot x = A x + B_u u + B_v v, \quad y = C_y x, \quad w = C_w x, \qquad \dot z = g(z, w), \quad v = h(z, w),$$

$A$ stable, both systems at rest at the start, no direct term from $(u, v)$ to $(y, w)$. Discrete time is ddma's addition. The nonlinear part is one of:

- $v_i = \varphi_i(w_i)$ with known smallest and largest slope ({func}`~ddma.methods.lure_reduction.slope_restricted`), on all of $\mathbb R$ or on a range of $w$;
- a system with states and a known bound on how much $v$ changes when $w$ changes ({func}`~ddma.methods.lure_reduction.dynamic_block`).

ddma does not check these bounds.

## What is computed

1. {func}`~ddma.methods.lure_reduction.reduce_lure`: balanced truncation of the linear part with the inputs $(u, v)$ and outputs $(y, w)$. `v_weight`, `w_weight` make the loop channels more accurate.
2. {meth}`~ddma.methods.lure_reduction.LureReduction.peak_error_bound`: a bound of $|y_i(t) - \hat y_i(t)|$ at all times, for $|u_j| \le \bar u_j$.
3. {meth}`~ddma.methods.lure_reduction.LureReduction.energy_error_bound`: a number $\varepsilon$ with $\|y - \hat y\|_2 \le \varepsilon \|u\|_2$.
4. {meth}`~ddma.methods.lure_reduction.LureReduction.as_abstraction`: the relation between the two systems (an approximate bisimulation with the peak bound as precision).

Both bounds need a loop gain below 1, in the full and in the reduced system. Otherwise ddma raises {class}`~ddma.methods.lure_reduction.SmallGainError`, which does not mean that the system is unstable. For slopes in $[0, b]$,
{meth}`~ddma.methods.lure_reduction.LureSystem.centred` moves the middle slope into the linear part, which often helps.

```python
import numpy as np
from ddma.methods.lure_reduction import lure_system, reduce_lure, slope_restricted

n = 20
A = -2 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)       # heat along a rod
first, last = np.eye(n)[0], np.eye(n)[-1]
loss = slope_restricted(lambda w: -0.3 * np.tanh(w), [-0.3], [0.0])  # nonlinear loss at the far end
rod = lure_system(A, first, last, last, last, loss)
red = reduce_lure(rod, 6)
print(red.peak_error_bound(1.0).epsilon)                    # bound of |y - y_r| for |u| <= 1
```

## Differences from the source

- Bounds per output and per channel, computed from the loop inequality itself. The free functions $\rho_i$ of Thm. 3.6 are not needed (R-0171, items 1 and 2).
- The peak gains of the linear parts are bounded from both sides without sampling error (item 4). The thesis does not say how it computed its gains.
- Slopes that hold on a range of $w$ only (item 3); discrete time.

## Mistakes in the source

Details and proofs are in R-0171, item 6. Whether the papers have them too is not known, because ddma could not open them.

- Table 4.1 prints error bounds that are too small, by a factor of up to 3.2 (0.1214 should be 0.1666; 6.449e-4 should be 2.075e-3).
- Theorem 4.9, the error bound for passive systems, is false. For $1 + 1/(s+1)$ it allows an error of 0.515, and the true one is 1. For linear systems this kind of mistake was known (`guiver2011counterexample`).
- Eq. (3.34) lacks a factor 2.
- Fig. 4.8 (input 10 in its caption) contradicts the printed gains. The beam that ddma inferred gives the figure with an input of 100.

## Reproduction

The thesis prints neither beam. ddma inferred mass, first frequency, damping and positions from the frequency response in the figures and from the printed gains. So the agreement of the gains is partly by
construction; the errors, the bounds and the simulations are the test.

| | printed | ddma |
|---|---|---|
| peak gains of the supported beam | 3.741e-4, 1.623e-3, 4.096e-2, 0.1454 | 3.730e-4, 1.619e-3, 4.068e-2, 0.1455 |
| their errors, order 4 | 4.322e-6, 1.057e-5, 5.596e-3, 9.161e-3 | 4.305e-6, 1.055e-5, 5.349e-3, 9.732e-3 |
| bound for $\lvert u\rvert \le 10^3$ | 0.0324 (from the printed gains) | 0.0315 |
| largest error in Figs. 3.7, 3.8, 3.9 | 2.7e-4, 3.1, 0.33 | 2.7e-4, 3.1, 0.32 |
| energy gains of the damped beam | 4.195e-4, 8.590e-4, 8.319e-2, 0.1718 | 4.204e-4, 8.633e-4, 8.362e-2, 0.1735 |
| their errors, order 4 | 1.748e-4, 3.800e-5, 5.447e-3, 1.027e-2 | 1.744e-4, 1.653e-5, 5.498e-3, 1.036e-2 |

The second error of the damped beam differs by a factor of 2.3 (unexplained). The bound is far above the simulated error: 0.0315 against 2.7e-4 in Fig. 3.7, because it holds for every input.

## Limits

- Rounding is not bounded. The bounds of the nonlinear part are assumptions.
- The start is at rest. The bound does not cover other initial states.
- Balancing that keeps passivity or contractivity (Thms. 4.6 and 4.9) and the reduction of controllers (Sec. 4.5) are not built.
