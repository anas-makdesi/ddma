# Symmetries: one reachability computation per orbit, merged symmetric cells (Sibai, Huriot, Martin and Arcak)

**Source:** `sibai2024symmetry` (NFM 2024, LNCS 14627, pp. 166-185), read on arXiv
2403.11816v2 (HTML) on 2026-12-14, Secs. 2-5 and Apps. A-C; the authors' code
(github.com/HusseinSibai/symmetric_control_synthesis) was read, not run.
**Code:** {mod}`ddma.core.system.symmetry` ({class}`~ddma.core.SymmetricOracle`,
{class}`~ddma.core.TranslationSymmetry`, {class}`~ddma.core.PlanarRigidSymmetry`,
{class}`~ddma.core.LinearSymmetry`); {mod}`ddma.methods.merged_symmetry` (Algs. 3-5);
theory register [R-0071](../theory/R-0071.md); reproductions
`reproductions/nfm2024_sibai.py` (transport) and `reproductions/nfm2024_sibai_table1.py`
(Table 1).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.merged_symmetry.reach`) on the bicycle entries. Transporting boxes and merging cells save work; they do not enlarge the winning set of the grid they run on.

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

Any successor oracle ({mod}`ddma.core.bound.oracles`) is wrapped: for each cell a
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

## Merged states and guided synthesis (Algs. 3-5)

Seen from the vehicle, every cell has the same start (the origin), and only the target and
the obstacles move. {mod}`ddma.methods.merged_symmetry` follows the source:

1. *Relative target* (Alg. 3, {func}`~ddma.methods.merged_symmetry.relative_target_points`):
   the target seen from the frames of a cell, $\bigcap_\alpha \phi_\alpha^{-1}(X_r)$, and its
   point nearest to the start.
2. *Merged states* (Alg. 4, {func}`~ddma.methods.merged_symmetry.merge_cells`): a cell is
   mapped to $(j, a^*)$, its representative start $j$ and the input $a^*$ whose successor box
   is nearest to that point among the inputs that hit no obstacle. If the first $M$ inputs all
   hit one, it is mapped to the avoid state.
3. *Guided synthesis* (Alg. 5, {func}`~ddma.methods.merged_symmetry.guided_reach_avoid`):
   the reach-avoid fixed point on the **grid**, trying for each cell first the inputs that
   have worked most often for cells of the same merged state, then the others by distance.

The merged states have no transitions. They are a guide, not an abstraction that is
synthesised on: Alg. 5 tests $\delta_\mathrm{rel}$, the transitions of the grid. Two consequences [elementary]: the
controller is sound whatever the merging does, because a cell is added only when every
successor under the chosen input is already winning; and when every input may be tried, the
winning set is exactly that of {func}`ddma.reach_avoid` on the same grid, because both reach
the least fixed point of one monotone operator (the source says so at the end of Sec. 4).
With a limit on the inputs it can be smaller.

ddma differs from the authors' code in three places:

- headings are compared modulo $2\pi$ when inputs are ranked (the code compares numbers in
  $[0, 2\pi)$, so a small turn to the right counts as almost a full turn);
- the cells tried again after a round are those whose own successor boxes reach a new
  winning cell (the code takes all cells within twice the largest travel plus a cell, and
  every heading);
- the controller's `value` is a proven number of steps. The source's $|\mathrm{Path}|$ is
  the round in which a cell was added. Cells added earlier in the same round already count
  as winning, so a round is not a step, and the paths can be longer (table below).

## Guarantee

For the merged states: that of the grid abstraction they are used on (see above). For the
transported boxes: the oracle's guarantee (its own assumption) together with the symmetry assumption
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

Guided synthesis: $O(|Q| |P| T)$ pairs in the worst case, as without guidance. On the
source's grids it examines 5 to 6 times fewer pairs with ddma's defaults than trying the
inputs in list order for every cell left (227 million against 42 million on the $50^3$ grid),
with the same winning set. Most of that comes from trying only the cells near the last
winning ones; that alone gives 47 million, and the merged states save a further 6 to 10 % on
the three coarser grids (12 % on the comparison course). The tests made while merging are not
counted. In ddma the pairs of a cell are tested together, so fewer pairs is not less
time here; the source's gain (1.5 to 1.7 times) is for one test at a time.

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

### Table 1 (docking vessel, `nfm2024_sibai_table1.py`)

Inputs $9^3$, period 3 s. Cells neither target nor avoid $|X^*|$, cells mapped to the avoid
state (CAO) and winning cells (Ctr) equal the source's on all four grids, and so does the
number of merged states $|X_\mathrm{sym}|$ of every strategy (it counts the avoid state).

| Grid | $\lvert X^*\rvert$ | CAO | Ctr | $\lvert X_\mathrm{sym}\rvert$ greedy / list order | list lengths, Strategy 5 (source) | Exp (source) | rounds, Strategy 5, mean/max (source) | steps, mean/max |
|---|---|---|---|---|---|---|---|---|
| $30^3$ | 6,580 | 210 | 1,750 | 143 / 35 | 1, 1.5, 1, 14 (1, 1.5, 1, 16) | 0.40 (0.40) | 4.6/11 (4.7/11) | 7.0/16 |
| $50^3$ | 34,544 | 3,488 | 31,056 | 167 / 34 | 2, 7.2, 4, 45 (2, 7.1, 5, 43) | 0.32 (0.29) | 11.0/32 (10.3/34) | 32.7/120 |
| $60 \times 70 \times 50$ | 58,030 | 850 | 57,180 | 215 / - | 1, 6.5, 5, 37 (1, 7.1, 4, 50) | 0.49 (0.47) | 12.0/34 (10.3/32) | 56.4/202 |
| $80 \times 100 \times 50$ | 117,340 | 11,840 | 105,500 | 149 / - | 1, 11.7, 8, 51 (1, 12.5, 8, 67) | 0.29 (0.28) | 8.8/26 (8.4/25) | 26.9/113 |

List lengths are minimum, mean, median, maximum. They, Exp and the rounds depend on the
order in which cells are visited and on random inputs, which are not published; on the
coarsest grid they agree for Strategies 0, 1, 3, 4 and 6 to every printed digit. Strategy 5
does not try every input; on the third grid one winning cell is
missed with the script's seed (57,179).

**With boxes that contain every solution** (all headings of a cell, obstacles checked over
the whole period, headings modulo $2\pi$, no slack), $|X^*|$, CAO and Ctr do not change on any
grid, and the same cells win. Only $|X_\mathrm{sym}|$ moves: 142, 169, 226, 153. So the
published counts do not depend on the solutions the source's boxes miss (next section).

**They do depend on what counts as contact.** The source treats a cell that only shares an
edge with an obstacle as free, but refuses an input whose box touches an obstacle (it even
adds a slack of 0.01). The box at time 0 is the cell itself, so every free cell that touches an
obstacle loses all its inputs: CAO counts mostly such cells. If touching is allowed for the
boxes too, again with boxes that contain every solution, more cells win:

| Grid | CAO (source) | Ctr (source) |
|---|---|---|
| $30^3$ | 24 (210) | 1,750 (1,750) |
| $50^3$ | 274 (3,488) | 34,232 (31,056) |
| $60 \times 70 \times 50$ | 48 (850) | 57,964 (57,180) |
| $80 \times 100 \times 50$ | 730 (11,840) | 116,536 (105,500) |

On the comparison course `vehicle_reach_course` (25 x 25 x 21 cells, 25 inputs) the method
wins 92.9 % of the free states with 25 reachability computations; direct computation with the
same oracle (`ddma.interval_reachability.ct_mixed_monotone.local.reach`) wins 93.0 % with
328,125. Its controller takes the first input that works, not the fastest: the proven time to
the target from the start is 13.2 s against 8.1 s.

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
  interval (R-0071, item 6). On the source's four grids the gap changes nothing: turning over every
  heading of the cell leaves the counts, and on the coarsest grid even the number of usable
  pairs, as they are.
- **Obstacles between the instants (code against paper).** Alg. 4 line 10 and Alg. 5 line 10
  test the reachable set over the whole period, and App. C says it is a sequence of boxes for
  four sub-intervals. The authors' code tests boxes at three instants (0, 1.5 and 3 s). Of
  about 730,000 sampled solutions on the coarsest grid, 4 touch an obstacle in between although the
  pair passes the test (none with boxes over each quarter of the period).
- **Headings beyond $2\pi$ are dropped (code).** When the successor's heading range crosses
  $2\pi$, the code keeps the part below it only, so the successor cells do not contain every
  solution: 17,008 of the same samples (2.3 %) end outside. With headings modulo $2\pi$
  none does, and the counts are the same.
- **Set-up.** App. C prints $X_{a,1}$ twice, $X_{a,4}$ as the whole state set and $X_{a,5}$ as
  $[10, 13] \times [6.5, 9.5]$; with these no cell would be free. The code uses
  $[-3, 13] \times [6.5, 9.5]$ and $[10, 13] \times [-3, 9.5]$, which gives the published
  counts. The inputs are said to be cell centres; the code uses 9 values per axis with
  both ends. Strategy 0.5 tries 375 inputs, not 400. Strategies 2 and 5 do not try a
  fixed number: after the list of the merged state they take the nearest inputs in batches
  that start at 5 (place of $a^*$ + 1), not 3, and grow fivefold while below 375, then 75 at
  random; that is 75 to 445 inputs besides the list.
- $|\mathrm{Path}|$ in Table 1 is described as the length of paths to the target. It is the mean
  and largest round index (see above); proven step counts of the controllers are larger.
- Sec. 5 calls the vessel's group SE(2) but describes it as "2-dimensional rotations and
  3-dimensional translations" (minor wording).

## Not yet reproduced

The computation times of Table 1 (R-tree and polytope code on the authors' machine); the
examined pairs are reported instead. List lengths, Exp and rounds of Strategies 2 and 5, and of
all strategies on the three finer grids, are close but not equal: see the
"Not yet reproduced" section of the [reproduction report](../guides/reproduction.md).
