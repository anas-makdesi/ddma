# Control of reaction-diffusion equations (Le Coënt and Fribourg 2020)

**Source:** `lecoent2020guaranteed` (CyPhy 2019, LNCS 11971, 181-202, 2020; read in full as arXiv:1907.12155v3, whose numbering is used here), Secs. 2.1 to 2.5.
Theory register [R-0165](../theory/R-0165.md).
**Code:** {mod}`ddma.methods.reaction_diffusion` ({func}`~ddma.methods.reaction_diffusion.reaction_diffusion`,
{class}`~ddma.methods.reaction_diffusion.HorizonPlanner`, {func}`~ddma.methods.reaction_diffusion.certify_plan`,
{class}`~ddma.methods.reaction_diffusion.SpaceReduction`); reproduction `reproductions/cyphy2019_lecoent.py`; tests
`tests/test_reaction_diffusion.py`.

Catalogue entry #268 of the [abstraction-methods plan](https://claude.ai/artifact/1pe6XfVMirekhkQQ3acG2s), wave 13.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the method plans from one initial state towards a final distance, without measuring the state, while the shared tasks ask for a set of states and a feedback. The reproduction compares it with the symbolic model of [Girard, Pola and Tabuada 2010](girard2010approximately.md) on the same equation.

## Problem

Heat (or a chemical) spreads along a rod and reacts, $\partial_t y = \sigma \partial_{xx} y + f(y)$ on $[0, L]$. The controller switches the values at the two ends
between a few levels. Which sequence of levels brings the profile close to a goal at time $T$?

The profile is a function, so the state space has infinitely many dimensions. The source first replaces the equation by its values at $M$ inner points,
$\dot y = A y + B u + f(y)$ with $y \in [0, 1]^M$, and controls that. With 15 intervals per point a grid of the state space has $16^M$ points: possible for $M = 5$, not for $M = 10$.
So the plan is made for a coarse space grid and applied to a finer one.

## Assumptions

- $f$ acts at each point alone; bounds on $f'$ and $f''$ are given. The interval of values, here $[0, 1]$, is never left (checked).
- Enough diffusion: $\lambda = \lambda_{\max}(A) + \sup f' < 0$. All profiles then approach each other at the rate $|\lambda|$. The planner and the certificate also work for
  $\lambda \ge 0$, with errors that grow.
- The input is constant on periods of length $\tau$; no disturbance.

## Method

1. **Plan** ({class}`~ddma.methods.reaction_diffusion.HorizonPlanner`). From a grid point, apply every mode with the explicit Euler scheme and round the result to the
   grid; dynamic programming finds the best sequence of $k$ modes. Rounding only after every $p$-th mode costs more time and loses less (Remark 5). ddma visits only the grid points
   that a plan can meet.
2. **Error of the plan.** After $j$ words the equation and the grid model are at most $e_j$ apart, $e_{j+1} = e^{\lambda p \tau} e_j + \rho + \varepsilon$ ($\rho$: Euler scheme, $\varepsilon$:
   rounding).
3. **Finer space grid** ({func}`~ddma.methods.reaction_diffusion.certify_plan`). Simulate the plan once on the fine grid. A proven radius around the simulation covers the error of
   the scheme and all initial profiles in a ball, as long as their values lie in $[0, 1]$.

The source does step 3 with an error bound between the two space grids, known before any simulation. That bound is false (below). ddma has a corrected one
({class}`~ddma.methods.reaction_diffusion.SpaceReduction`), an approximate bisimulation between the two systems, but it is far too large to be useful in the source's example.

## Guarantee

`new_unproven`: elementary proofs in R-0165, reviewed only by ddma. The guarantee is about the equation **on the space grid**. How far this is from the partial differential equation is
not bounded, here or in the source. No change to ddma's core was needed: the systems that are abstracted have finitely many state variables.

## Use

```python
import numpy as np
from ddma.methods.reaction_diffusion import (
    HorizonPlanner,
    bistable_reaction,
    certify_plan,
    reaction_diffusion,
)

f = bistable_reaction(0.3)  # y (1 - y) (y - 0.3)
levels = [0, 0.2, 0.4, 0.6, 0.8, 1]
rod = reaction_diffusion(5, f, levels, length=4)  # 5 space points
planner = HorizonPlanner(rod, tau=0.1, cells=15, substeps=200, word=2)
plan = planner.plan(np.linspace(0.2, 0.7, 5), periods=20, goal=0.3)
print(plan.modes, plan.upper)  # proven final distance to the goal

fine = reaction_diffusion(20, f, levels, length=4)
start = np.interp(np.arange(1, 21) / 21, np.arange(1, 6) / 6, np.linspace(0.2, 0.7, 5))
print(certify_plan(fine, start, plan.modes, 0.3, tau=0.1, substeps=4000, radius=0.1).upper)
```

A rod is only the simplest case: {class}`~ddma.methods.reaction_diffusion.DiffusionSystem` takes any symmetric $A$ with non-negative entries off the diagonal, for example a grid on a
plate.

## Complexity

Planning: $k\, m^p$ Euler runs per grid point met, at most $(K + 1)^M$ points per stage for $K$ intervals per axis (in the example at most 700, of about a million). Certificate: one simulation.
The Euler step must shrink like $h^2$ for the scheme to be stable.

## Known issues

- **Theorem 3 is false as stated** (MAJOR). It bounds the error between $2 M_1$ and $M_1$ space points, compared through $\tfrac{1}{\sqrt 2}$ times the sum of neighbouring pairs. This map does not keep a
  constant profile: 0.3 everywhere becomes 0.42, while the coarse equation stays at 0.3. Counterexample with 2 and 1 points: error 0.124, bound 0.083. The proof also drops the
  mismatch of the boundary terms. With true averages a bound holds that has the missing terms.
  True averages alone do not repair the theorem: for $f(y) = 1 - \tfrac12 y - \tfrac12 y^2$ and weak diffusion ($\sigma = 0.01$) the error reaches 0.028 and the bound is 0.002. Only for true averages, equal values at both ends
  and affine $f$ is the source's bound right.
- The printed bound of Example 2, 17.9, is not what the paper's formula gives (33.1, from the corners of the cube with $\lambda = -0.340$; 34.9 with the printed $\lambda$). Both are larger than any possible distance ($\sqrt{10}$ with the source's map), so the theorem gives no information there.
- $\lambda$ is printed as $-0.322$; $\lambda_{\max}(A) + \sup f' = -0.340$. The printed value is on the safe side.
- Table 2 measures the projected profile against 0.3, but the projected goal is 0.42 in every entry. A perfect profile would get 0.278 in this table.
- The constant $C$ of Example 1 is printed as 10.33 to 11.85. Its definition, $\sup L \|F\|$, gives 91.5; $\sup \|F\|$ alone is 10.06. With 91.5 the condition of Theorem 1 asks for steps below
  0.00048, and the paper uses 0.001. With 200 steps per period ddma proves the same conclusion.
- Minor: two gaps in the proof of Prop. 3; the statement is true here (R-0165, item 3).

## Reproduction

`reproductions/cyphy2019_lecoent.py` (quick tier). $\sigma = 1$, $L = 4$, $f(y) = y (1 - y)(y - 0.3)$, goal 0.3 at $T = 2$. Final distances:

| $\sigma$, word length | 5 points, printed | ddma | proven by ddma | 10 points, printed | ddma |
|---|---|---|---|---|---|
| 1, 1 | 0.276 | 0.333 | 0.335 | 0.399 | 0.466 |
| 1, 2 | 0.445 | 0.166 | 0.168 | 0.501 | 0.233 |
| 1, 4 | 0.153 | 0.106 | 0.108 | 0.167 | 0.176 |
| 0.5, 1 | 0.339 | 0.143 | 0.144 | 0.503 | 0.229 |
| 0.5, 2 | 0.391 | 0.130 | 0.130 | 0.585 | 0.187 |
| 0.5, 4 | 0.220 | 0.106 | 0.107 | 0.314 | 0.164 |

The strategies differ, because many plans tie on such a coarse grid and the paper does not say how it breaks ties or prints its strategies. Example 1 gives 0.164 in the text and 0.153 in the table for the
same run. The step lengths 0.00155 to 0.00178 follow from the printed constants within 2 %, with the initial error $1/30$, not $\sqrt 5 / 30$ as the text says.

Not in the paper: the plan for $\sigma = 1$ and words of 4 modes, made on 5 points, certified on finer grids for all starts in $[0, 1]^M$ within 0.05 (all distances divided by $\sqrt M$):

| points | 5 | 10 | 20 | 40 |
|---|---|---|---|---|
| simulated | 0.047 | 0.056 | 0.071 | 0.081 |
| proven for all these starts | 0.074 | 0.082 | 0.097 | 0.107 |

On the 5-point grid the symbolic model of Girard, Pola and Tabuada 2010 has the precision 2.30 for all times, more than the cube is wide ($\sqrt 5$). The error after 20 periods is at most 1.17, and the certificate
of the plan found is 0.002 above its simulated distance.

## Open

- A bound on the distance to the partial differential equation, whose boundary values jump.
- A useful error bound between two space grids before the simulation. It would need sets of smooth profiles in place of the whole cube.
- Feedback: the plan is fixed in advance. Planning again from each measured profile is possible with the same code.
- MATLAB parity.
