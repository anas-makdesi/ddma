# Search for contracts of a linear network (Ghasemi, Sadraddini and Belta 2020)

**Source:** `ghasemi2020compositional` (HSCC 2020; read as arXiv:2002.06494v1 and in the printed version, whose
numbering is used here), Thms. 1 to 3, Secs. 5 to 7, with the corrections of the longer version `ghasemi2024compositional` (Automatica
169:111816, 2024; read as arXiv:2208.01701v1, the printed version could not be opened). Theory register [R-0167](../theory/R-0167.md).
**Code:** {mod}`ddma.methods.contract_search` ({func}`~ddma.methods.contract_search.find_contracts`,
{func}`~ddma.methods.contract_search.verify_contracts`); comparison method `ddma.contract_search.safety`; reproduction
`reproductions/hscc2020_ghasemi.py`; tests `tests/test_contract_search.py`.

Catalogue entry #72 of the [abstraction-methods plan](https://claude.ai/artifact/1pe6XfVMirekhkQQ3acG2s), wave 12 (second paper of that entry).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.contract_search.safety`), task `invariant_set`, on discrete-time linear entries with bounded boxes.

## Problem

Many small linear systems disturb each other. Each part must keep its state and input in given sets, and should be controlled from its own state only.
If every part knew how far its neighbours move, it could treat them as a disturbance. But how far they move depends on what they assume about it.

A **contract** settles this: each part promises to stay in a set, and relies on the promises of the others. This method finds the promises. If they are too small, a part cannot
keep its own; if they are too large, the neighbours cannot cope with it.

## Idea

The promised sets are zonotopes with fixed directions and unknown lengths, the weights $\alpha$. For given weights, a linear program looks for a set
$\Omega_i$ and a controller for each part. The **potential** $V(\alpha)$ adds up by how much the parts miss their promises. Where it is zero, the contracts fit.

- **Single program**: weights, sets and controllers of all parts at once.
- **Compositional**: start with some weights, solve one small program per part, and move the weights downhill on $V$. $V$ is convex, and its slope comes with the solutions.

The controller is $u = \bar u + M \zeta$ for a state $x = \bar x + T \zeta$ with factors $|\zeta_j| \le 1$. $\Omega_i$ contains all such states.

## Assumptions

- Linear parts in discrete time, linear couplings through states and inputs, bounded disturbances. All sets are zonotopes or bounded boxes.
- Over a finite horizon matrices and sets may change with time. For unlimited time they are constant.

## Relation and guarantee

No abstraction is built. The result carries a {class}`~ddma.core.Guarantee`: from every state in $\Omega_1 \times \dots \times \Omega_N$, all states and
inputs stay in their sets, for ever or over the horizon. It does not rest on the solver: `verify_contracts` proves it again from the stored numbers with all rounding errors
of the sets counted. The rounding in evaluating the controller is an assumption of the guarantee. The controller also answers for points outside $\Omega_i$ by less than about $10^{-7}$ of its largest radius,
which the guarantee does not cover.

"Not found" proves nothing. The programs look for sets and controllers of one form.

## Differences from the source

- **Boxes in the single program.** The source replaces what a part receives by a box only in the compositional method, and its longer version says that the single program would no longer be convex.
  It stays linear (R-0167, item 4). On all networks tried, this single program (`assumed="box"`) is the fastest of the three ways on one computer: 0.2 s for 100 states and 1.1 s for 500.
- **Theorem 2** of the 2020 paper scales the centres of the sets by mistake; ddma uses the corrected form of 2024 (R-0167, item 5).
- **Step length.** The source gives none. ddma uses Polyak's rule for a known minimum, with the factor 1.8 (R-0167, item 8).
- **Number of generators $k$.** As in the source it is raised until contracts are found, up to a bound, since with $\beta = 0$ no number may be enough (R-0167, item 6).
- **Large sets** (`size="large"`, ddma's choice). The source makes the sets small. For a large region of safe states, ddma asks every part to tolerate as much extra disturbance as possible.

## Use

```python
import numpy as np

from ddma.core import Box, LinearCoupling, LinearSystem, interconnect
from ddma.methods.contract_search import find_contracts

A, B = [[1.0, 0.2], [0.0, 1.0]], [[0.0], [0.2]]
X, U = Box([-5, -5], [5, 5]), Box([-5], [5])
part = LinearSystem(A, B, state_space=X, input_space=U, E=np.eye(2))  # x+ = A x + B u + w
near, none = 0.02 * np.ones((2, 2)), np.zeros((2, 2))
coupling = LinearCoupling(np.block([[none, near], [near, none]]), np.eye(4))  # w = near x_j + d
net = interconnect(
    [part, part],
    disturbance_coupling=coupling,
    disturbance=Box([-0.1] * 4, [0.1] * 4),
    reads="state",
)
result = find_contracts(net)  # compositional; method="single" for one program
result.contracts[0].states[0].radius()  # what part 0 promises
result.safe_input([0.1, 0.0, -0.1, 0.0])  # both inputs
result.local_input(1, [-0.1, 0.0])  # part 1 alone
```

{func}`~ddma.core.split_system` makes such a network from one {class}`~ddma.core.LinearSystem`. For matrices and sets that change over $h$ steps, give $h + 1$ networks, one per instant.
{class}`~ddma.methods.contract_search.LinearNetwork` holds the matrices $A_{ij}$, $B_{ij}$ and sets that the method reads from the network. It refuses a network for which they would have to be rounded, because the proof is about exact numbers.
The couplings are stored as full matrices: 5000 parts with 10,000 states need about 4 GB of memory and 15 s to set up.

## Complexity

The single program with boxes has $O(\sum_i (n_i + m_i) k)$ unknowns. The compositional method solves one program of size $O((n_i + m_i) k)$ per part and step; the steps of different parts could run in parallel (ddma runs them one after
the other). 5000 parts (10,000 states) take about one minute.

## Reproduction

`reproductions/hscc2020_ghasemi.py` (5 s; `--full` a few minutes).

| result | paper | ddma |
|---|---|---|
| Case Study 1, Fig. 1: slopes of the edges of the region of correct weights | 0.42 and 2.05 (measured in the figure) | 0.415 and 2.052 |
| Case Study 1: the region itself | lower edge from (0.78, 0.555) to (1, 0.644), upper edge to (1, 1) | with $D_i = [-0.0295, 0.0295]^2$ the lower edge is the same; the upper edge lies 0.17 higher |
| Case Study 2, Fig. 2: three parts, 14 steps, sets that change | contracts found | found and proven in all three ways |
| Case Study 3, Table 1: random networks | solved, 10 to 20,000 states | solved and proven in every row up to 4000 states |
| 2024 version of Case Study 3 | solved, 10 to 10,000 states | solved and proven for 5, 15, 50 and 5000 parts; at least $k = 6$ generators needed, 12 for one network |

In Case Study 1 the paper does not print $D_i$ and $U_i$. The slopes do not depend on them (for a large $U_i$), the position of the edges does. In Case Study 2 the text gives $X_1(t)$ without its sines,
so that a half width becomes negative at $t = 5$; the figure and the 2024 version have them. The figure shows the sets for 14 steps; contracts are also found for 15.

Not reproduced: the position of the upper edge of Fig. 1, the run times of Table 1, the shapes of the sets in Fig. 2 (they are not unique), the networks of Table 1 with 10,000 and 20,000 states (one with 10,000 was solved by hand, in 68 s), and Case Studies 1, 2 and 4 of the 2024 version. See `docs/REPRODUCTION.md`.

## In the comparison

`ddma.contract_search.safety` tries 5 values of $\beta$ and 4 numbers of generators and keeps the largest sets. It certifies all of the safe set on `thermal_two_zone` and `dc_motor_lavaei` in 0.3 s,
and 4.8 % on `dc_motor_pola` (sampled). Parts with three or more states may need one linear program per state that is asked for, which is slow for many states.
On the new entry `double_integrators_ghasemi` (two coupled parts with four states) it certifies only about 2 % of the safe set: each part is controlled from its own two states, and its set must be a zonotope kept by a rule that is linear in the factors $\zeta$. The other methods with a guarantee for this entry
certify nothing: a grid that is fine enough for this disturbance has more than $6 \cdot 10^6$ cells.

## Limits

- The sets are often much smaller than the largest safe set, see above.
- Only linear systems with known matrices. Safety only.
- The base directions $C$ are given by the user (default: the sets $X_i$, $U_i$ themselves).
- The decomposition of the shared state set into one set per part (Case Study 1 of the 2024 version) is not built.
