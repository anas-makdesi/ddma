# Transition systems of network models (Yang et al. 2024)

**Source:** `yang2024transition` (Yang, Mo, Tran and Xiang, "A Transition System Abstraction Framework for
Neural Network Dynamical System Models", ACC 2024), read in full as arXiv:2402.11739v1 on 2026-12-23. The
authors' code and stored results (github.com/aicpslab/Abstraction-Toolbox-for-Neural-Transition-Systems,
commit 3a5a226, no licence) were read and checked. Theory register: [R-0118](../theory/R-0118.md).
**Code:** {mod}`ddma.methods.network_transitions`, {mod}`ddma.synthesis.ctl`; comparison recipe
{mod}`ddma.methods.network_transitions_recipe`; reproduction `reproductions/acc2024_yang.py`; tests
`tests/test_network_transitions.py`, `tests/test_ctl.py`.

Catalogue entry #177 (wave 8).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.network_transitions.safety`).

## System class

$x^+ = N(x, u)$ with a trained network $N$ and inputs $u$ from a box that nobody chooses. ddma adds a
proven model error (then the result holds for the system the network was trained on) and several
abstract inputs for a controller.

## Method

1. **Cells** (Algorithm 1; {func}`~ddma.methods.network_transitions.entropy_partition`): halve the longest side of a
   cell as long as this raises the entropy of the share of samples per cell by a threshold.
2. **Edges** (Algorithm 2; {func}`~ddma.methods.network_transitions.cell_transitions`): $i \to j$ when the image of cell $i$
   meets cell $j$.
3. **Loops.** The source deletes a loop when no run has more than 100 samples in the cell. ddma keeps it
   and proves, where it can, that every run leaves
   ({func}`~ddma.methods.network_transitions.leaving_proof`,
   {func}`~ddma.methods.network_transitions.leaving_sets`).
4. **Formulas** of computation tree logic on the graph
   ({meth}`~ddma.methods.network_transitions.CellTransitions.check`): yes, no or undecided per cell.

## Guarantee

"Yes": every state of the cell satisfies the formula. "No": none does. Both hold for the network,
or for the original system when the model error is proven.

**Example.** The network $x^+ = x + 0.3$ on $[-1, 1]$ with four cells of width 0.5. Every cell has a loop, as part of it
stays inside for one step, but the proof of leaving shows that at most two states in a row of a run lie in it. So "every run leaves the box" is `yes`
in every cell. Without the proof it would be undecided.

## Reproduction (`reproductions/acc2024_yang.py`)

**With the authors' files** (`--authors FOLDER`; not in CI, as the files have no licence).

| shape | cells: source, ddma | edges: file, ddma | share of the box covered | loops kept by the source's rule | deleted loops without a proof |
|---|---|---|---|---|---|
| Angle (Figs. 1(a), 2(a)) | 28, 28 | 90, 90 | 55.5 % | 2 of 28 | 2 |
| P (Figs. 1(b), 2(b)) | 27, 27 | 82, 82 | 57.9 % | 4 of 27 | 3 |
| C | 24, 24 (file) | 72, 72 | 76.7 % | 7 of 24 | 3 |
| L | 28, 28 (file) | 90, 90 | 49.6 % | 8 of 28 | 1 |
| Spoon | 32, 32 (file) | 100, 100 | 55.5 % | 1 of 32 | 3 |

Cells and edges are identical to the stored ones, cell by cell and edge by edge. The networks give the stored
trajectories up to rounding.

**Table I.** The formulas are true on the graph of Fig. 2, except
$\varphi_2$ from the cell named in the caption, and $\varphi_3$ from the cell in the caption unless it is read as
"such a move some day". As statements
about the network none is proven:

| formula, first cell | paper | graph of Fig. 2 | ddma, all states of the cell | share of 1000 simulated starts |
|---|---|---|---|---|
| $\varphi_1$: some run reaches $P_{12}$, from $P_{28}$ | true | yes | undecided | 100 % |
| the same from $P_{27}$ | true | yes | undecided | 90.1 % |
| $\varphi_2$: the next step is in $P_{25}$, from $P_{28}$ | true | yes | undecided | 0.8 % |
| the same from $P_{27}$ (caption of Table I) | true | no | undecided | 0.3 % |
| $\varphi_2$ read as "the next other cell is $P_{25}$", from $P_{28}$ | true | yes | undecided | 79.0 % |
| $\varphi_3$: some run stays in $P_4$ until $P_{16}$, from $P_4$ (text) | true | yes | undecided | 19.6 % |
| the same from $P_{26}$ (caption) | true | no | no | 0 % |
| from $P_{26}$, such a move some day | true | yes | undecided | 0 % |

**Without outside files** (in CI): an own network of 40 neurons for a known system that draws a hook,
trained on 7 runs, error at most 0.0008 (proven).

| question about the first cell | source's recipe | ddma, 48 cells | ddma, 768 cells | simulated runs |
|---|---|---|---|---|
| next other cell is the usual one | yes | undecided | undecided | 72.1 % |
| no run leaves the cells with samples | yes | undecided | undecided | 0 % |
| every run leaves the first cell | yes | yes | yes | 100 % |
| every run comes near rest or leaves the box | yes | undecided | yes | 100 % |

ddma's answers in this table hold for the system itself, not only for the network. The second row shows the
risk: the source's recipe answers "yes", and no run does it, because the cells the runs pass
through were deleted.

Not reproduced (`docs/REPRODUCTION.md`): the training of the networks (the authors' networks are used),
the runs of the NNV toolbox.

## Known issues in the source

- **The cells do not cover the region.** Algorithm 1 stops when a cut gains nothing; the code goes on and deletes
  the half without samples. Between 23 % and 50 % of the box is missing, against Def. 1, and runs
  of the network go there.
- **Loops are deleted on the evidence of samples** (Assumption 2). For most deleted loops ddma finds a proof
  that the cell is left, so there the step was right. For the other 12 of 117 no proof was found, but 300 simulated runs
  per cell all leave, the slowest after several hundred steps. (Assumption 2 says that few samples in a cell follow from
  leaving it. The recipe uses the converse.)
- **Table I is about the graph.** An edge says that some state of the cell can take it. "Some run"
  cannot be concluded from that for a given state, and $\varphi_2$ holds only because loops and cells were deleted.
- The caption of Table I starts from $P_{27}$ and $P_{26}$, the text from $P_{28}$ and $P_4$.
- Eq. (11) divides by the samples of the cell; the entropy of eq. (3) changes by the sum divided by all samples,
  and the code compares that. The threshold printed as $4 \times e^{-2}$ is $300 / 6993 = 0.043$ in the code.
- The text says 20 neurons and 20 random trajectories; the stored networks have 40 and the cells come from
  the 7 demonstrations.
- Proposition 1 asks that the whole image of a cell lies in one cell. With this short sampling time that is
  true for almost none.

## Comparison harness

Quick preset, share of the safe set that a controller keeps (larger is better). The same network and
error for all three columns, 400 cells:

| benchmark | cells by entropy (this page) | equal cells, same edges | `ddma.neural_abstraction` (equal cells) |
|---|---|---|---|
| `dc_motor_pola` | 0 | 0.982 | 0.982 |
| `thermal_two_zone` | 0.498 | 0.995 | 0.995 |
| `lotka_volterra_2d` | 0.420 | 0.487 | 0.485 |
| `lotka_volterra_2d_euler` | 1 | 1 | 1 |
| `dc_motor_lavaei` | 1 | | 1 |
| `acc2d_l4dc`, `lorenz_tac`, `jet_engine_lavaei` | 0 | | 0 |

Cells where the data are do not help safety: it is decided at the edge of the region, where runs are rare and
the cells large.

## Deviations from the source

- One more state for everything outside the box; cells without samples are kept.
- Edges by bounds on sub-boxes (`zhang2018crown`) in place of the NNV toolbox.
- A state without successor is refused by the formula check. (In the graph of Fig. 2(b), cell 27 has none after
  its loop is deleted.) For the source's graphs the script gives such a cell its loop back.
- A controller, the model error, and the search for sets that are left are ddma's additions.

## Complexity

One bound per box and a comparison with every cell. The number of boxes grows with the length of the
borders between cells, exponentially in the dimension. The table of edges is dense: cells squared times
inputs.

## Related later work

The journal version (Neural Networks 186, 2025, 107261, not opened) adds a magnetic levitation example. The
authors' follow-up arXiv:2411.10240 builds several small networks, one per region, and the same graph.
