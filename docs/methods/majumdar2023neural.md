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

Every transition of the original is a transition of the compressed abstraction, and every pair
enabled in the compressed one is enabled in the original. The relation "the state lies in the cell"
therefore stays a feedback refinement relation, whatever the network has learned (R-0111). A badly trained
network gives a coarse abstraction or a large table, never a wrong answer. The check uses the
stored single-precision weights and is computed in double precision with a small margin, not
outward rounded.

**Example.** Cells of width 0.2, one axis, successors cells 3 to 5, so the box between the cell
centres is $[0.7, 1.1]$. The network says $[0.71, 1.08]$ and its largest error over all pairs is
$0.03$: the stored box is $[0.68, 1.11]$, which still meets cells 3 to 5 only. With a largest error of
$0.15$ it would be $[0.56, 1.23]$ and add cells 2 and 6.

## Complexity

One network evaluation per pair for the check, $O(|Q| |P| p)$ for $p$ weights; training: iterations
times batch size times $p$. Memory: the weights and the table, instead of $O(|Q| |P| n)$. A solver
that reads transitions on demand evaluates the network again in every round.

@@HARNESS@@

@@REPRO@@

## Known issues in the source

- **Runs that leave $X$ (major).** $\mathrm{Sol}$, $T_F$ and $\bar K$ (Secs. 2.2 and 2.3) keep only states in $X$, and
  eqs. (9), (19) and (20) ask that all successors *in $X$* are won. A pair whose box leaves $X$ thus looks
  better than it is; one whose box lies outside $X$ altogether has no successor and passes. The authors'
  code requires a successor and lets a box stick out by up to about one cell, and ignores that part. On
  the source's 3D car, with this rule and the abstraction itself (no network), all 9216 cells win, but
  @@LEFT@@ of 8448 simulated noise-free runs leave the road. ddma disables pairs whose box leaves $X$ (8944
  cells win). The compression itself is not affected.
- **Lemma 3.2 does not cover the networks (major for completeness, not for safety).** The lemma holds for the
  exact transitions. Alg. 3 applies it with the network's transitions in eq. (19), and can then stop with winning
  cells left out: a cell that fails because of an added transition is not examined again when that
  successor is won later (three-cell example in R-0111).
- **Table 4, column $\mathrm M_C$.** $|C| (n + m)$ numbers take 4 bytes each in the rows of the 4D and 5D car, but 32 in
  those of the 2D car, the 3D car, the pendulum and TORA: bits were taken for bytes, and the memory of
  these four controllers is printed 8 times too large. The same factor explains $\mathrm M_T$ of TORA in
  Tables 2 and 3 ($1.57 \times 10^7$ kB printed, $1.97 \times 10^6$ from the count of transitions).
- **Table 1 against the runs.** The number of pairs in Table 2 belongs to other settings than those of
  Table 1: cells of 0.1 (not 0.2) for the pendulum, input spacing 0.2 (not 0.3) for TORA, and angles in
  $[-0.9, 0.9]$ (not $[-1.6, 1.6]$) for the 5D car, as in the authors' code, which also takes $\tau = 0.3$ (not 0.5) for
  the 4D car and no disturbance for the 2D car.
- **Networks.** The layers printed for the regression, $(n + m, 20, 40, 30, 2n)$, have about 2300 weights (9 kB)
  for the 2D car, not 488 kB for two networks. The code uses four networks with up to 160 neurons per layer.
- **Predecessors.** Sec. 2.3 defines $T_B$ as the inverse of $T_F$; the code integrates backwards in time from the
  cell centre, which is a different set. In the regression folder the backward pendulum has the wrong sign of the
  input ($-\sin x_1 + 8u$ instead of $-\sin x_1 - 8u$). Missing predecessors cost winning cells, not soundness.
- The third row of the growth matrix of TORA in the code has its 1 on the diagonal; $\dot x_3 = x_4$ needs it in the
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
  pairs in the table (@@SCORES@@).
- **Pairs that leave $X$** are disabled, and the classification has one more class per axis for "outside".
- **Alg. 3 keeps its candidates** (`keep_candidates=False`: as printed).
- **Controller**: refused when it relies on more than "any allowed input is right" (Lemma 4.1 needs this);
  the winning set can be stored as one bit per cell, so that the controller says when it is not responsible.
