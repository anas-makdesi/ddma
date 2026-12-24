# Neural abstraction-based controller synthesis and deployment (Majumdar, Salamati and Soudjani 2023)

**Source:** R. Majumdar, M. Salamati and S. Soudjani, "Neural Abstraction-Based Controller Synthesis
and Deployment", ACM Transactions on Embedded Computing Systems 22(5s), pp. 1-25, 2023,
`majumdar2023neural` (read as arXiv:2307.03783v1). **Theory:** R-0111. **Code:**
{mod}`ddma.methods.network_compression`. Catalogue entry #155, wave 8.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.network_compression.safety`, `ddma.network_compression.reach`).

## Role of the network

The network **stores a grid abstraction that already exists** (or can be computed pair by
pair), and a second one stores the controller. It replaces a table, not the dynamics:
{doc}`mathiesen2025certified` puts a network in place of $f$ and has to prove its error on a continuum
of states; here there are finitely many pairs (cell, input) and all of them are checked.

## System class

Any grid abstraction with cells $q$, input points $p$ and one box of successor cells per pair,
from a known or an unknown system. Uniform and rectangular grids; no periodic axes, and no
unions of boxes. Goals: everything that runs on a grid abstraction; the source treats
reach-avoid.

## Method

1. **Regression (Sec. 3.1, Alg. 1; {func}`~ddma.methods.network_compression.compress_corners`).** Train
   a network from (cell centre, input) to the centre and radius of the successor box. Compute its
   largest error over *all* pairs, and add it to every radius.
2. **Classification (Sec. 3.2, Alg. 2; {func}`~ddma.methods.network_compression.compress_indices`).** Train
   a network that scores, on every axis, which cell is the first and which the last. Pairs that come
   out wrong go to a table.
3. **Synthesis (Sec. 3.3, Alg. 3; {func}`~ddma.methods.network_compression.candidate_reach_avoid`).** A second
   network, for the predecessors, says which cells to look at next; the first one checks them. No
   transition is ever stored. {class}`~ddma.methods.network_compression.CompressedAbstraction` also
   works with {func}`ddma.reach_avoid` and {func}`ddma.safety`, without the second network.
4. **Deployment (Sec. 4, Alg. 4; {func}`~ddma.methods.network_compression.compress_controller`).** Train a
   network that scores the inputs at a cell. Where its best input is not allowed, keep the allowed
   inputs in a table.

## Guarantee

Every pair enabled in the compressed abstraction is enabled in the original and has at least the
original's successors. Pairs can be lost (a corrected box that leaves $X$ disables its pair: 0.2 % of the
enabled pairs for the 2D car and the pendulum, 1.3 % for TORA, 2.1 % for the 3D car, none with
classification). The relation "the state lies in the cell"
therefore stays a feedback refinement relation, whatever the network has learned (R-0111). A badly trained
network gives a coarse abstraction or a large table, never a wrong answer. The original's guarantee is passed on with all its assumptions. The check uses the stored single-precision weights and is computed in double precision with a small margin, not
outward rounded.

**Example.** Cells of width 0.2, one axis, successors cells 3 to 5, so the box between the cell
centres is $[0.7, 1.1]$. The network says $[0.71, 1.08]$ and its largest error over all pairs is
$0.03$: the stored box is $[0.68, 1.11]$, which still meets cells 3 to 5 only. With a largest error of
$0.15$ it would be $[0.56, 1.23]$ and add cells 2 and 6.

## Complexity

One network evaluation per pair for the check, $O(|Q| |P| p)$ for $p$ weights; training: iterations
times batch size times $p$. Memory: the weights and the table, instead of $O(|Q| |P| n)$. A solver
that reads transitions on demand evaluates the network again in every round.

## Comparison harness

`ddma.network_compression.safety` and `.reach` replace the abstraction of `ddma.jacobian_image.safety` and
`.reach` (same grid, input points and boxes) by a network 32 x 32, trained for 4000 iterations with
`head="nearest"`, and compare it with every pair. Quick preset (safe-set or winning fraction, larger is better;
the table is first and last cell of the enabled pairs as 2-byte numbers):

| benchmark | network | the table itself | memory, network / table (kB) | extra transitions |
|---|---|---|---|---|
| `acc2d_l4dc` | 0.905 | 0.905 | 16 / 53 | 0 % |
| `dc_motor_lavaei` | 1 | 1 | 16 / 80 | 0.5 % |
| `dc_motor_pola` | 0.982 | 0.982 | 17 / 62 | 0.01 % |
| `dcdc_boost` | 0 | 0 | 16 / 4 | 0 % |
| `jet_engine_lavaei` | 0.187 | 0.187 | 16 / 14 | 0.1 % |
| `lorenz_tac` | 0.558 | 0.560 | 126 / 1153 | 4 % |
| `lotka_volterra_2d` | 0.504 | 0.504 | 20 / 29 | 3 % |
| `lotka_volterra_2d_euler` | 1 | 1 | 17 / 79 | 5 % |
| `thermal_two_zone` | 1 | 1 | 22 / 1211 | 2 % |
| `marine_vessel` (reach) | 0.0271 | 0.0271 | 13 / 23 | 0 % |
| `vehicle_reach_ajeleye` (reach) | 0.0005 | 0.0005 | 665 / 5293 | 5 % |
| `vehicle_reach_kazemi` (reach) | 0.0005 | 0.0005 | 751 / 5521 | 5 % |
| `vehicle_reach_course` (reach) | 0 | 0 | 33 / 87 | 0.8 % |

The method can never win more than the table. It pays off when the table is large: on the smallest grids the
network is larger than the table.

## Reproduction (`reproductions/tecs2023_majumdar.py`)

Grids, sampling times and growth matrices of the authors' code, which give the printed numbers of pairs. Own
networks, stored in the repository and checked at every pair by the script. Printed values in
brackets; sizes in kB, forward plus backward.

**Table 2 (regression).** $e$: largest entry; $d$: extra transitions divided by true ones, all pairs, cell indices clamped
to $X$ as in the authors' script.

| system | pairs | $e_F$ | $e_B$ | $d_F$ | $d_B$ | networks |
|---|---|---|---|---|---|---|
| 2D car | 810000 | 0.0035 (0.0158) | 0.0051 (0.0281) | 0.167 (0.681) | 0.225 (0.964) | 1.2 (488) |
| 3D car | 451584 | 0.0131 (0.0226) | 0.0126 (0.0248) | 0.226 (0.711) | 0.248 (0.785) | 42 (488) |
| 4D car | 4967424 | 0.0204 (0.0240) | 0.0213 (0.0205) | 0.278 (0.424) | 0.272 (0.287) | 41 (488) |
| 5D car | 30735936 | 0.0397 (0.0222) | 0.0315 (0.0245) | 0.270 (0.534) | 0.202 (0.425) | 43 (488) |
| pendulum | 17360 | 0.0039 (0.0344) | 0.0032 (0.0297) | 0.060 (0.650) | 0.046 (0.561) | 37 (488) |
| TORA | 1433531 | 0.0058 (0.0267) | 0.0051 (0.0303) | 0.275 (0.434) | 0.272 (0.415) | 41 (488) |

The memory of the original transitions, $\mathrm M_T$, is $(2n + m)$ numbers of 4 bytes per transition: 77.8 MB (77.6) for the 2D
car, 135 MB (135) for the 3D car, 5.58 GB (5.58) for the 4D car.

**Table 3 (classification).** err: part of the pairs in the table. Sizes here include the table, which the
source leaves out.

| system | err$_F$ | err$_B$ | $d_F$ | $d_B$ | size |
|---|---|---|---|---|---|
| 2D car | 2.1e-3 (2.8e-2) | 2.1e-3 (3.3e-2) | 0 (2.7e-2) | 0 (2.9e-2) | 57 (13300) |
| 3D car | 4.3e-3 (2.7e-4) | 1.1e-2 (2.2e-6) | 4.4e-2 (3.7e-5) | 2.6e-2 (9.5e-7) | 175 (19100) |
| 4D car | 1.3e-2 (6.2e-4) | 1.4e-2 (0) | 2.0e-2 (2.8e-4) | 2.4e-2 (0) | 1730 (23700) |
| 5D car | 1.5e-2 (3.4e-5) | 1.5e-2 (5.3e-8) | 1.4e-2 (3.2e-5) | 1.4e-2 (2.2e-8) | 13200 (32700) |
| pendulum | 4.0e-3 (6.0e-2) | 5.1e-3 (5.9e-2) | 1.4e-2 (0) | 1.9e-2 (0) | 144 (20800) |
| TORA | 6.7e-3 (1.3e-1) | 7.0e-3 (1.3e-1) | 1.4e-2 (1.6e-1) | 1.5e-2 (1.5e-1) | 354 (23800) |

$d$ is measured differently in the two tables of the source. Counted as in Table 3 (enabled pairs, closed cells), the
regression networks above have $d_F$ = 0.051, 0.227, 0.281, 0.262, 0.055 and 0.036
(same order of systems), so classification adds fewer transitions on every system. The
memory of the networks grows much more slowly than the table of transitions, but the exceptions grow with the number of
pairs. The very small errors of the source for the 3D, 4D and 5D car are **not** reached: they come from networks with
about 100 times more weights, trained for hours on 32 cores.

**Table 4 (controllers).** The source does not say which target these controllers have. With the targets of the synthesis examples (for TORA the
one of the authors' code, which bounds $x_1$ only) the number of allowed pairs $|C|$ is within 10 to 35 % of the printed one.

| system | $\lvert C \rvert$ | err$_C$ | size |
|---|---|---|---|
| 2D car | 2.5e6 (2.2e6) | 0 (1.9e-5) | 56 (1210) |
| 3D car | 3.9e6 (2.9e6) | 3.8e-2 (2.2e-3) | 155 (1050) |
| pendulum | 7.0e5 (8.2e5) | 1.3e-4 (1.1e-3) | 71 (892) |
| TORA | 4.3e7 (4.8e7) | 7.4e-3 (3.8e-4) | 373 (892) |

**Synthesis (Alg. 3)** on the regression networks. Winning cells of the abstraction, and with the networks: 2D car
10000 and 10000 of 10000, 3D car 8944 and 8831 of 9216, pendulum 316 and 316 of 2480, TORA 15504 and 15327 of 130321.
Keeping candidates or not makes no difference in these four examples.

Not yet reproduced (listed in `docs/REPRODUCTION.md`): the errors of Table 3 for the cars, the exact controllers of
Table 4 and those of the 4D and 5D car, $\mathrm M_T$ of the pendulum and the 5D car, all run times, and Fig. 10.

## Known issues in the source

- **Runs that leave $X$ (major).** $\mathrm{Sol}$, $T_F$ and $\bar K$ (Secs. 2.2 and 2.3) keep only states in $X$, and
  eqs. (9), (19) and (20) ask that all successors *in $X$* are won. A pair whose box leaves $X$ thus looks
  better than it is; one whose box lies outside $X$ altogether has no successor and passes. Sec. 2.2 defines trajectories as staying in $X$, which would be right for a system that cannot leave $X$; the
examples can. The authors' regression code requires a successor and lets a box stick out by up to about one
cell, and ignores that part; the classification code clamps the indices without any such check. On the source's 3D car, with the
regression rule and the abstraction itself (no network) on all $25 \times 25 \times 16$ cells of $X$, all 10000 cells
win, but 2353 of 9232 simulated noise-free runs leave $X$, 1328 of them the road $[0, 5]^2$. ddma disables pairs whose box leaves $X$. The compression itself is not affected.
- **Lemma 3.2 does not cover the networks (major for completeness, not for safety).** The lemma holds for the
  exact transitions. Alg. 3 applies it with the network's transitions in eq. (19), and can then stop with winning
  cells left out: a cell that fails because of an added transition is not examined again when that
  successor is won later (three-cell example in R-0111).
- **Table 4, column $\mathrm M_C$.** $|C| (n + m)$ numbers take 4 bytes each in the rows of the 4D and 5D car, but 32 in
  those of the 2D car, the 3D car, the pendulum and TORA: bits were taken for bytes, and the memory of
  these four controllers is printed 8 times too large. The same factor explains $\mathrm M_T$ of TORA in
  Tables 2 and 3 ($1.57 \times 10^7$ kB printed, $1.97 \times 10^6$ from the count of transitions).
- **Table 1 against the runs.** The number of pairs in Table 2 belongs to other settings than those of
  Table 1: $u \in [-1.1, 1.1]$ (not $[-1, 1]$), cells of 0.1 (not 0.2) for the pendulum, input spacing 0.2 (not 0.3) for TORA, and angles in
  $[-0.9, 0.9]$ (not $[-1.6, 1.6]$) for the 5D car, as in the authors' code, which also takes $\tau = 0.3$ (not 0.5) for
  the 4D car and no disturbance for the 2D car. The code drops what is left at the upper end of a range (24 cells of 0.2 on
  $[0, 5]$, 19 on $[-2, 2]$). The controller of the pendulum in Table 4 has cells of 0.01 and $\tau = 0.01$.
- **Networks.** The layers printed for the regression, $(n + m, 20, 40, 30, 2n)$, have about 2300 weights (9 kB)
  for the 2D car, not 488 kB for two networks. The code uses four networks with up to 160 neurons per layer.
- **Predecessors.** Sec. 2.3 defines $T_B$ as the inverse of $T_F$; the code integrates backwards in time from the
  cell centre, which is a different set. In the model-based regression folder the backward pendulum has the wrong sign of the
  input ($-\sin x_1 + 8u$ instead of $-\sin x_1 - 8u$); in the classification folder the pendulum has no input at all. Missing predecessors cost winning cells, not soundness.
- **Avoid sets.** The synthesis code reads an obstacle (`Obs_range`) and never uses it, so it solves reach problems only. It
  also checks a candidate only with the input through which it was found.
- The third row of the growth matrix of TORA in the code's regression folders has its 1 on the diagonal; $\dot x_3 = x_4$ needs it in the
  fourth column. With equal cell sizes the resulting radius is still large enough (0.165 against 0.15).
- The proof of Lemma 3.3 writes $W_i$ where $P_i$ is meant.

## Deviations from the source

- **Networks** with ReLU activations and one network for centre and radius (the source: tanh for the regression),
  trained with ddma's NumPy trainer; much smaller.
- **Correction** by the largest distance by which a corner sticks out (as in the authors' code), never larger than
  $e_c + e_r$ of eq. (6), which is available as `correction="sum"`.
- **Training data**: the real boxes when an oracle gives them (as in the authors' code), or the boxes between the
  centres of the first and last cell. The data set of eq. (4) adds half a cell to the radius, and then the smallest
  error adds a cell on every side.
- **`head="nearest"`** (ddma's choice): the classification network is trained on the *positions* of the box corners, and
  its last layer is set so that the best score names the cell at that position. The check and the table are the
  source's. Trained on scores (`head="scores"`, the source's way), networks of this size put far more
  pairs in the table (3D car, same network and training: 51 % against 0.8 %).
- **Pairs that leave $X$** are disabled, and the classification has one more class per axis for "outside".
- **Alg. 3 keeps its candidates** (`keep_candidates=False`: as printed).
- **Controller**: refused when it relies on more than "any allowed input is right" (Lemma 4.1 needs this);
  the winning set can be stored as one bit per cell, so that the controller says when it is not responsible.
