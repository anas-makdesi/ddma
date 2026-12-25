# Hybridization on a mesh (Asarin, Dang and Girard 2007)

**Source:** `asarin2007hybridization` (Asarin, Dang and Girard, "Hybridization methods for the analysis of nonlinear systems", Acta Informatica 43(7), 2007, pp. 451-476), read in full on 2026-12-25 in the copy on Thao Dang's page.
Theory register: [R-0218](../theory/R-0218.md). **Code:** {mod}`ddma.methods.hybridization`; comparison recipe `ddma.methods.hybridization_recipe`; reproduction `reproductions/acta2007_asarin.py`; tests `tests/test_hybridization.py`. Methods catalogue #50, wave 14, roadmap M2.65.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.hybridization.map`, `ddma.hybridization.safety`): the interpolation on a mesh, for update maps. The reachable sets for all times have no benchmark in the harness.

## What it does

It answers: where can the state of $\dot x = f(x)$ go, for all times? The state set is cut into small cells. On each cell $f$ is replaced by a simple function that agrees with it at the corners, plus a small bounded input that covers the error. The state changes from one simple system to the next when it crosses a border, so the result is a hybrid system, the *hybridization*.
Every trajectory of the true system that crosses cell borders finitely often in finite time is one of the hybridization, so what holds for all trajectories of the hybridization holds for the system.

| shape of cell | function on it | error bound |
|---|---|---|
| `"simplices"` ($n!$ per box) | affine | $\frac{n^2}{2(n+1)^2} \sum_{p,q} \lvert \partial_p \partial_q f \rvert h_p h_q$ (Prop. 2) |
| `"boxes"` | affine in each coordinate | $\frac18 \sum_p \lvert \partial_p^2 f \rvert h_p^2$ (Prop. 3, corrected) |

Halving the cells divides the error by four. {doc}`girard2012synthesis` uses the same replacement to *control* a system; here there is no control input. {doc}`abate2022neural` takes the pieces from a trained network instead of a mesh.

```python
import numpy as np
from ddma.core import Box
from ddma.methods.hybridization import MeshHybridization, reachable_cells


def f(x):  # a damped pendulum
    return np.stack([x[:, 1], -np.sin(x[:, 0]) - x[:, 1]], axis=1)


H = np.zeros((2, 2, 2))
H[1, 0, 0] = 1.0  # |second derivative of -sin| <= 1, all others are 0
M = MeshHybridization(f, [-2, -2], [2, 2], 20, H)
R = reachable_cells(M, Box([0.9, -0.1], [1.0, 0.1]), 40, period=1.0, step=0.1)
print(R.closed, R.inside)  # True True: the set holds for all times
print(R.contains([[0.0, 0.0], [1.5, 0.0]]))  # [ True False]
```

`hessian` (here `H`) bounds the absolute second derivatives, on the whole domain or, as a function, box by box. ddma does not check it, so the guarantee is conditional; {meth}`~ddma.methods.hybridization.MeshHybridization.violation` tests it at random points.

## How the reachable set is computed

The source uses polyhedra in the tool d/dt. ddma follows the trajectories from each cell of a second grid for a short time, with zonotopes on affine bounds of the hybridization ({mod}`ddma.methods.inclusion_tube`), and continues from the cells that the end set meets until there is no new one. Mesh cells are computed only when a set reaches them, as in the source.
{meth}`~ddma.methods.hybridization.MeshHybridization.hybrid_system` gives a small mesh as a {class}`~ddma.core.HybridSystem` ({doc}`../guides/hybrid`).

## Errors in the source

Three statements need a correction ([R-0218](../theory/R-0218.md), with counterexamples):

- **Prop. 3** squares the norms of the second derivatives. For $f(x) = x^2/20$ the printed bound is ten times smaller than the true error. If the 2 is meant as the index of a norm and not as a square, the bound is right.
- **Thm. 4** (the hybridization has an attractor near the one of the system) needs that all trajectories approach the attractor within a common time. That each one approaches it is not enough.
- **Cor. 1** (the reachable set converges for all times) needs that the start set leads to every part of the attractor. The hybridization can drift inside an attractor in which the system stands still.

Also: the factor 7 in eq. (11) is the number "(7)" that the same equation has in Dang, Donzé and Maler 2004 (FMCAD, LNCS 3312, Sec. on the lowpass filter), from which the example is taken.

## Reproduction (`reproductions/acta2007_asarin.py`)

The source shows two pictures and no numbers. The ranges below were read from the pictures.

| | source | ddma (`--full`) |
|---|---|---|
| Fig. 1, Van der Pol, $h = 0.05$: $x$ | $-2.10$ to $2.76$ | $-2.10$ to $2.75$ |
| $y$ | $-2.85$ to $2.85$ | $-2.85$ to $2.83$ |
| contains the limit cycle | yes | yes (a simulated cycle) |
| Fig. 3, lowpass filter, $h = 0.1$: $u_{C1}$ | about $-0.40$ to $0.50$ | $-0.44$ to $0.40$ |
| $u_{C2}$ | about $-0.29$ to $0.35$ | $-0.34$ to $0.32$ |
| $u_{C1}$ stays in $[-2, 2]$ | yes | yes, for all times |

![Reachable sets of the oscillator and the filter](../figures/acta2007_asarin.png)

*Blue: cells that a trajectory may visit, for comparison with Figs. 1 and 3 of the source.*

The initial set of the oscillator is only drawn in the source; its equation $(x-2)^2 + (y-2)^2 \le 0.25$ is in Asarin, Dang and Girard 2003 (HSCC, LNCS 2623, Sec. 5). **Fig. 3 is not reproduced as printed:** the source does not give the input voltage $U_i$ (ddma takes 0, and gets a set that is symmetric up to the grid, which the one in the figure is not), and it works in three variables on
the manifold of the circuit's algebraic equations, where ddma solves these for $u_o$ and covers the rest (at most $10^{-6}$ V) by an input.

## Limits

- Few dimensions: the mesh, and even more the grid of start cells, grow exponentially.
- The reachable set closes only if the system contracts faster than the rounding to cells adds. Longer periods or smaller cells help.
- Bounds on second derivatives must be worked out by hand ({func}`~ddma.methods.hybridization.affine_pieces` does without, for a whole mesh of moderate size).
- Not built: exact crossing of borders with polyhedra, a mesh refined where needed, systems that are hybrid from the start (all named in the source).
