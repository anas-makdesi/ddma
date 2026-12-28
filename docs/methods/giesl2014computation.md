# From where do runs settle at a point? (Giesl and Hafstein 2014, Li, Hafstein and Kellett 2015, Serry et al. 2025)

**Source:** `giesl2014computation` (J. Difference Equ. Appl. 20(4), 610–640), Defs. 2.5, 2.8, Thm. 2.10, Sec. 5; `li2015computation` (same journal, 21(6), 486–511), Thm. 2.8, Secs. 3, 4; `serry2025safe` (arXiv:2506.13961v1), Props. 12 to 14, Sec. XI. The two journal papers were read in the authors' versions.
Theory register [R-0328](../theory/R-0328.md).
**Code:** {mod}`ddma.methods.lyapunov_functions`, the rule `"slopes"` of {func}`ddma.core.check_certificate`, {meth}`ddma.core.Certificate.settles_at`, {class}`ddma.core.SystemWithSlopes`; reproductions `reproductions/jdea2014_giesl.py`, `reproductions/arxiv2025_serry.py`; tests `tests/test_lyapunov_functions.py`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the shared tasks ask for staying safe or reaching a set; none asks from where runs settle at a point.

## Problem

$x^+ = f(x)$ with $f(0) = 0$, or $x^+ = f(x, u)$ with a feedback $u = K x$. Find a set, as large as possible, from which every run settles at 0, and prove it.

## Idea

1. *Near 0* the system is almost linear. The function $V = x^\top P x$ of the linear part also works for the nonlinear system, up to some level ({func}`~ddma.methods.lyapunov_functions.find_lyapunov`).
2. *Farther away* an ellipsoid is a bad shape. A function that is affine on each triangle of a mesh can have any shape ({class}`~ddma.methods.lyapunov_functions.MeshFunction`). Its values at the corners come
   - from short runs: add up $\kappa^{-k} V(x_k)^{1/2}$ along the run from each corner (Massera's sum, `li2015computation`, Sec. 3), or
   - from one linear program (`giesl2014computation`, Def. 2.8), in the form that leaves out a set around 0 (`li2015computation`, Thm. 2.8).
3. *One after the other:* the second function brings runs into the ellipsoid of the first, and there the first takes over (`serry2025safe`, Prop. 14, with a neural network as the second function).

Both journal papers prove their function by inequalities at the corners with an error term that grows with the triangles. ddma checks the finished function with its own rules, which cut boxes only where the margin is small. So the search may be wrong; the proof does not depend on it.

## Guarantee

A {class}`~ddma.core.SettlesAt`: every run from the set goes to 0, and runs that start near 0 stay near it. For a {class}`~ddma.core.PolynomialSystem` it rests on nothing else (conditions other than the inequality, such as "the next state stays in the state set", may miss by a rounding error, and then the guarantee names it); for a {class}`~ddma.core.SystemWithSlopes` it rests on the slope limits you give.

## Use

```python
from ddma.core import Box, PolynomialSystem
from ddma.methods.lyapunov_functions import find_lyapunov, settling_region

system = PolynomialSystem.of(
    lambda x, u, w: [x[0] / 2 + x[0] * x[0] - x[1] * x[1], -x[1] / 2 + x[0] * x[0]],
    Box([-0.6, -0.6], [0.6, 0.6]),
)
near = find_lyapunov(system)
near.settles_at()  # every run from this ellipsoid settles at 0
region = settling_region(system, near)
region.contains([0.3, 0.4])  # True; this point is outside of the ellipsoid
region.guarantee
```

`find_lyapunov(system, design=True)` also looks for a gain $K$.

## Reproduction

| example | printed | ddma |
|---|---|---|
| Giesl and Hafstein, $x^+ = 0.5x + x^2 - y^2$, $y^+ = -0.5y + x^2$ | ball of radius $\sqrt5/10 = 0.224$ from a quadratic function | radius 0.386 |
| the same, function on a mesh for $[-0.33, 0.33]^2$ and $[-0.4, 0.4]^2$ | figures, no share printed | runs settle from 89 % and 84 % of these boxes, with our form of the linear program |
| Li et al., Example 2, $x^+ = 0.7 x^2$ on $[-1.375, 1.375]$ | a function on this interval | runs settle from $\lvert x\rvert \le 1.373$; the other equilibrium is at 1.429 |
| Serry et al., oscillator | $P$; levels $c_1 = 1.78$, $c_2 = 11.14$ | the same $P$; $V \le 11.14$ proven in one go |
| Serry et al., two machines | $P$; levels $0.21$, $0.86$ | the same $P$; $V \le 0.86$ proven in one go |

"Proven" here means that runs settle; the forbidden sets are not part of the check. In both examples $c_2$ is the value of $V$ where the forbidden set begins: 11.1402 and 0.8592 by our calculation. So the printed 0.86 is rounded up and its ellipse just touches the second forbidden ball (at $(0.1764, -0.1489)$, $V = 0.8592$); 0.859 avoids it. No quadratic function with this $P$ can do much better there; more is the job of the second function.

Two things in Li et al. 2015 are not right as printed (read through a web reader):

- *Example 1.* $A = \begin{pmatrix} 0.25 & 0.25 \\ -0.125 & -0.25 \end{pmatrix}$, and $P = \begin{pmatrix} 0.2815 & -0.0235 \\ -0.0235 & 0.2698 \end{pmatrix}$ is said to solve $A^\top P A - P = -0.25\, I$. It misses this by 0.0517 in one entry, and solves $A P A^\top - P = -0.25\, I$ to four digits: $A$ and its transpose were exchanged. $x^\top P x$ is a Lyapunov function all the same, with $V^+ \le 0.3\, V$.
- *Example 3.* One step from $O = [-0.65, 0.575] \times [-0.65, 0.6]$ has to stay in $D = [-0.675, 0.6] \times [-0.675, 0.625]$ (their Def. 2.5). But $(-0.65, -0.65)$ goes to $(-0.325 + 0.4225 - 0.4225,\ 0.325 + 0.4225) = (-0.325, 0.7475)$, and $0.7475 > 0.625$. Moreover, the run from $(0.575, 0.0325)$, a point of $O$, runs away: after 26 steps its distance to 0 is above 4, and from there it grows by at least 28 % in every step. So $O$ is not a set from which runs settle, although a function that falls inside $O$ says nothing about runs that leave it and may still exist there. With the printed $D$ the condition of their Def. 2.6 cannot even be written down at such points, because $V$ is only given on $D$. ddma proves on their mesh that runs settle from 44 % of $O$.

Not reproduced: see `docs/REPRODUCTION.md`.

## Limits

- Few states: the mesh is for two, at most three; the ellipsoid alone for a few more.
- Only systems that settle at a rate $\kappa^k$; no disturbance; 0 has to be an equilibrium exactly.
- With a tight input limit the feedback $u = K x$ holds only in a small ellipsoid, and the mesh adds little.
- Not finding a function proves nothing about the system.
