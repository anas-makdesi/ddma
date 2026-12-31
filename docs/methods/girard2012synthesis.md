# Control from simplex to simplex (Girard and Martin 2012)

**Source:** `girard2012synthesis` (Girard and Martin, "Synthesis for constrained nonlinear systems using hybridization and robust controllers on simplices", IEEE TAC 57(4), 2012, pp. 1046-1051), read in full as arXiv:1103.2612v3 on 2026-12-25. (`girard2012controller` is another paper.)
Theory register: [R-0183](../theory/R-0183.md). **Code:** {mod}`ddma.methods.simplex_control`; reproduction `reproductions/tac2012_girard.py`; tests `tests/test_simplex_control.py`. Methods catalogue #66, wave 14, roadmap M2.63.

## Status

- MATLAB: planned (full parity, later stage); needs small linear programs only.
- Comparison: planned (the harness holds an input over a sampling period; this controller is a continuous state feedback that changes at cell borders, so a fair check needs a closed loop in continuous time, as for Kloetzer and Belta 2008).

## What it does

For $\dot x = f(x) + g(x) u$ with limits on state and input, it finds a controller that brings the state into a target in finite time, keeps it there for ever, and never leaves the allowed set. There is no sampling: the state set is cut into triangles (simplices), each has its own affine feedback, and the controller changes when
the state reaches a border.

1. **Simplify.** On each simplex the system is replaced by an affine one plus a bounded disturbance that covers the error (Sec. 3).
2. **One simplex.** An affine feedback is given by its values at the corners. Two conditions on these values decide whether the state is kept from crossing a facet (*blocked*) and whether it must leave in finite time (Sec. 4).
3. **Grow from the target.** The target is made invariant first. Then simplices are added whose feedback leads only into simplices already there (Alg. 5.4). The set reached at the end is the controller's domain (Thm. 5.5).

```python
import numpy as np
from ddma.core import Box, ContinuousTimeSystem
from ddma.methods.simplex_control import grid_triangulation, synthesize

# x1' = x2, x2' = u: come to rest near the origin
S = ContinuousTimeSystem(
    vector_field=lambda x, u, w=None: np.hstack([x[:, 1:], u]),
    state_space=Box([-1, -1], [1, 1]),
    input_space=Box([-2], [2]),
)


def no_error(V, A, B, a, U_vertices):  # the system is affine: nothing to cover
    return [0, 0], [0, 0]


edges = np.linspace(-1, 1, 9)
T = grid_triangulation([edges, edges], free=True)
d = edges[5]  # the target: a hexagon with corners at the neighbours of 0
from ddma.core.geometry.polytope import Polytope

target = Polytope([[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1]], [d] * 6)
C = synthesize(S, T, target, no_error)
t, x, cells = C.simulate([-0.8, 0.3], t_end=20)
print(target.contains(x[-1], tol=1e-9))  # True
```

`bounds` (here `no_error`) must return a box that contains the error of the affine model on a simplex, for all inputs. Work it out by hand as in the reproduction script, or use {class}`~ddma.methods.simplex_control.DerivativeBounds` with bounds on second derivatives (Prop. 3.3).
{meth}`~ddma.methods.simplex_control.Hybridization.violation` tests a box at random points.

## Where it sits in ddma

The closed loop is a hybrid system of the core whose steps end when something happens: `C.closed_loop()` gives a {class}`~ddma.core.HybridStep` with the rule `"until_event"`, one mode per simplex and one for the target ({doc}`../guides/hybrid`). The state is kept at a mode change. The guarantee holds at all times, not only at samples.

It differs from {doc}`kloetzer2008fully` (control to facets for affine systems and temporal logic) in the nonlinear dynamics, the disturbance, and the simplices, whose feedback is one affine map.

## Reproduction (`reproductions/tac2012_girard.py`)

A pendulum on a cart, $\dot x_1 = x_2$, $\dot x_2 = -\sin x_1 - u \cos x_1$, $|u| \le \alpha$, is to be swung from hanging to upright and held there. The square $[0, 2\pi] \times [-\pi, \pi]$ has $(2N)^2$ squares of two triangles each. Table 1 of the source says whether the hanging position is in the domain:

| | $N = 10$ | $N = 20$ | $N = 30$ | $N = 40$ |
|---|---|---|---|---|
| $\alpha = 2$, source | No | Yes | Yes | Yes |
| ddma | No | Yes | Yes | Yes |
| ddma with the printed $B_p$ | No | **No** | Yes | Yes |
| $\alpha = 3$, source | No | Yes | Yes | Yes |
| ddma | No | Yes | Yes | Yes |
| ddma with the printed $B_p$ | No | Yes | Yes | Yes |
| $\alpha = 4$, source | Yes | Yes | Yes | Yes |
| ddma | Yes | Yes | Yes | Yes |
| ddma with the printed $B_p$ | **No** | Yes | Yes | Yes |

Fig. 1 ($\alpha = 4$, $N = 10$): the pendulum first swings to 1.77 rad one way (about 1.8 in the figure), then back and up the other way into the target; the two regions without a controller, at the top and the bottom of the picture, are the same by eye.

![Controller and trajectory of the pendulum on a cart](../figures/tac2012_girard.png)

*Inputs (gray), triangles and the trajectory from the hanging position, for comparison with Fig. 1 of the source. White: no controller.*

Not compared: the run times (6 to 1263 s on a Pentium 4), and the inputs and the trajectory point by point, because the source does not say which of several valid inputs and diagonals it takes.

## Remarks on the source

- **The printed $B_p$ does not give Table 1.** Sec. 3 takes the mean of $g$ over the vertices. A triangle has two corners on one side, so the mean lies off the middle and the error box is up to a third larger than with the middle. With the mean, two of the twelve entries come out as "No" where the table says "Yes"
  ($\alpha = 4$, $N = 10$ and $\alpha = 2$, $N = 20$). With the middle between the smallest and the largest value, which the method allows as well (Def. 3.2), all twelve agree. The open choice of diagonals does not explain it: an independent program that may use both diagonals of a square at once still finds "No" for these two entries. That the authors used the middle is a guess. The theorems are not affected.
- In Sec. 4 the disturbance set is called $W$ in the text and $D$ in some inequalities (a slip).

## Limits

- Few dimensions: a grid box has $n!$ simplices, and the number of boxes grows exponentially.
- Conservative: "not in the domain" does not mean that no controller exists. The error box covers all inputs of $U$, so a larger $U$ can even make the domain smaller.
- The target must be a convex polytope made of whole simplices, it may not go all round a glued axis, and all of it must be made invariant (the source mentions that a part would do).
- No outside disturbance, although adding one to $W_p$ would be a small step.
- Not built: temporal logic goals and general $f(x, u)$, both named as extensions in Sec. 7.
