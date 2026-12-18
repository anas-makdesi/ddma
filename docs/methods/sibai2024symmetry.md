# Symmetries: one reachability computation per orbit (Sibai, Huriot, Martin and Arcak)

**Source:** `sibai2024symmetry` (NFM 2024, LNCS 14627, pp. 166-185), read on arXiv
2403.11816v2 (HTML) on 2026-12-14, Secs. 2-5 and Apps. A-C; the authors' code
(github.com/HusseinSibai/symmetric_control_synthesis) was read, not run.
**Code:** {mod}`ddma.core.symmetry` ({class}`~ddma.core.SymmetricOracle`,
{class}`~ddma.core.TranslationSymmetry`, {class}`~ddma.core.PlanarRigidSymmetry`,
{class}`~ddma.core.LinearSymmetry`); theory register [R-0071](../theory/R-0071.md);
reproduction `reproductions/nfm2024_sibai.py`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because symmetries give the same abstraction with fewer reachability calls (a speed-up); they belong in the speed comparison.

## System class

$\dot x = f(x, u, w)$ or $x^+ = F(x, u, w)$, input held over a period $\tau$, disturbance
in a box $W$, with a **symmetry**: maps $g_\alpha = (\phi_\alpha, \chi_\alpha,
\psi_\alpha)$ on states, inputs and disturbances, $\phi_\alpha$ invertible, under which the
dynamics commute (source Sec. 2.2, "equivariant"; R-0071). Examples: a vehicle whose motion
does not depend on its position (shifts), or on the direction it faces either (rigid
motions of the plane, the source's vessel, Sec. 5); identical rooms of a building
(exchanging them, a linear map).

## Assumptions

The symmetry is **declared** by the user and is an assumption of every result built with
it (Anas, CR-10, Q1). ddma tests it on samples ({meth}`~ddma.core.Symmetry.check_on_samples`,
step map or vector field) and decides it exactly only for linear systems
({meth}`~ddma.core.LinearSymmetry.check_linear`); only the exact check certifies it. Inputs
must be fixed by the maps (inputs in the body frame for rigid motions). A symmetry that
turns the disturbance (a current given in the plane) needs the representative cells'
oracle to hold for a larger disturbance box containing every turn of $W$; ddma checks this
on every query.

## Abstraction and relation

Any successor oracle ({mod}`ddma.core.oracles`) is wrapped: for each cell a
representative cell and a box of parameters covering the cell are chosen, the oracle runs
once per distinct representative and input, and its box is transported (R-0071, items
3, 6). The result is an ordinary grid abstraction with the feedback refinement relation
"x lies in the cell" (R-0071, item 4). Two cases (Anas, CR-10, Q2):

- **aligned** (shifts by whole cells): the transported box equals the oracle's direct box
  when the oracle commutes with the shift, so the abstraction is the same;
- **enlarged** (turns of the plane, or shifts by any amount within a cell): sound, but the
  box encloses a union and can be larger than the direct one. It can also be *smaller*
  than a crude direct oracle: on the maze car, turning a successor computed for one
  heading beats the growth bound's heading term (results below).

The source goes further and merges the cells whose relative cells and transported
specification coincide into abstract states (Alg. 4, 143-215 abstract states instead of
6,580-117,340 cells in Table 1). That changes the abstraction itself and depends on the
target and obstacles: a later method (Anas, CR-10, Q3), not built here.

## Guarantee

The oracle's guarantee (its own assumption) together with the symmetry assumption
(R-0071, published; the covering, disturbance and enclosure steps [elementary]; floating point and the cache's rounding are not covered, as for every oracle in ddma). Not
certified unless both are.

## Complexity

Reachability calls: one per orbit of (cell, input) instead of one per (cell, input). Maze
car, $51 \times 51 \times 35$ cells, 49 inputs: 1,715 instead of 4,460,715 with shifts, 49
with rigid motions. Book vessel, $30^3$ cells, 125 inputs: 3,750 with shifts (the book's own
count), 125 with rigid motions. Each query still costs a transport and the grid work; with a
cheap closed-form oracle (the maze growth bound) the wrapper is slower than direct
computation (6 s instead of 1.8 s), and it pays off only for expensive oracles (reachability
of continuous-time systems, outside tools).

## Results in ddma

| System | Symmetry | Calls | Transitions | Winning |
|---|---|---|---|---|
| maze car (growth bound, Reissig et al. 2017) | none (direct) | 4,460,715 | 51,688,161 | |
| | shifts by whole cells | 1,715 | 51,688,161 (identical) | |
| | rigid, heading by whole cells | 49 | 53,131,315 (4,495 fewer enabled pairs) | |
| | rigid, any heading in a cell | 49 | 50,640,353 (4,068 more enabled pairs) | |
| vessel (book Sec. 10.2, local bounds) | shifts by whole cells (book) | 3,750 | 36,309,856 | 78.9 % |
| | rigid, heading by whole cells | 125 | 42,869,692 | 71.1 % |
| | rigid, any heading in a cell | 125 | 41,871,984 | 71.1 % |

For the vessel, rigid motions cost 7.8 percentage points of winning cells: the turned
position box is larger than a grid cell, and the disturbance box must be enlarged from
$[-0.01, 0.01]^2$ to $[-0.0142, 0.0142]^2$ to contain all its turns. Every transported box
was checked on sampled exact solutions (none outside).

## Known issues

- **App. C, enclosure of a turned set (possible unsoundness, small).** The source
  encloses $\bigcup_{x_0 \in X_0} \phi^{-1}_{\gamma(x_0)}(\cdot)$ by the bounding box of the
  sets turned with the frames at the vertices of the cell (also in the authors' code,
  `transform_to_frames`). Intermediate headings can leave that box: the box
  $[1, 1.2] \times [-0.05, 0.05]$ turned over headings $[-0.1, 0.1]$ contains the point
  $(1.2, 0)$ (heading 0), but the boxes for headings $\pm 0.1$ reach only $x_1 = 1.1990$.
  Here the gap is $1.2 - 1.1990 = 0.001$. For a single point at distance $r$ from the
  centre of the turn it is $r(1 - \cos(\Delta\varphi / 2))$, 0.55 % of $r$ for 30 heading
  cells ($\Delta\varphi = 2\pi/30$, the source's coarsest grid). ddma encloses the whole heading
  interval (R-0071, item 6). Whether this changes the source's Table 1 is not checked.
- Sec. 5 calls the vessel's group SE(2) but describes it as "2-dimensional rotations and
  3-dimensional translations" (minor wording).
- Table 1's text lists three speed-ups (1.7, 1.5, 1.7) for four resolutions; from the table
  they are about 1.7, 1.5, 1.5 and 1.7.

## Not yet reproduced

Table 1 (times, abstract states and controller sizes of Strategies 0-5): needs the merged
abstract states of Alg. 4 and the source's docking set-up; see the "Not yet reproduced"
section of [reproduction report](../guides/reproduction.md).
