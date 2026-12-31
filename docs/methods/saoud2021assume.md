# Contracts between the parts of a network in continuous time (Saoud, Girard and Fribourg 2021)

**Source:** `saoud2021assume` (Automatica 134:109910, 2021; read as the preprint HAL hal-02196511v2, whose
numbering is used here), Defs. 5 to 9, Thms. 1 to 3, Props. 2 and 4, Examples 5 to 11. Theory register
[R-0159](../theory/R-0159.md).
**Code:** {mod}`ddma.methods.continuous_contracts` ({func}`~ddma.methods.continuous_contracts.check_network_contracts`,
{func}`~ddma.methods.continuous_contracts.check_invariant_box`,
{func}`~ddma.methods.continuous_contracts.composition_rule`); reproduction
`reproductions/automatica2021_saoud.py`; tests `tests/test_continuous_contracts.py`.

Catalogue entry #72 of the [abstraction-methods plan](https://claude.ai/artifact/1pe6XfVMirekhkQQ3acG2s),
wave 12. The second paper of that entry, on the search for contracts of linear networks in discrete time, is
{doc}`ghasemi2020compositional`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the method proves that given boxes are kept by a given network, and computes no controller, safe set or finite abstraction, which the shared tasks measure.

## Problem

A network of continuous-time systems must keep every part in its own safe box. The whole network may have hundreds of
states. Can each part be checked alone, assuming that its neighbours behave, although the neighbours assume the same of it?

In discrete time the answer is yes ({doc}`../guides/composition`, [R-0079](../theory/R-0079.md)): at step $k + 1$ everybody relies on step $k$ only. In
continuous time there is no next step. For $\dot x = \sqrt{w}$ with $w = x$, the part keeps $x = 0$ as long as $w = 0$, but the loop has the run
$x = t^2 / 4$.

## Assumptions

- Static linear couplings between the parts (put a nonlinear coupling into the vector field of the part that reads it).
- Boxes for the states $K_i$, for the assumptions $A_i$ and for the external signals.
- Nonlinear parts: the user states what is Lipschitz and gives bounds of the vector field over boxes
  ({func}`ddma.methods.embedding.natural_inclusion` builds them). For linear parts nothing is needed.

## Relation and guarantee

No abstraction is built. The result is a {class}`~ddma.core.Guarantee` with the claim
{class}`~ddma.methods.continuous_contracts.ContinuousContractsKept`: while the external signals stay in their sets,
every run keeps every part in its box. It rests on one of three theorems:

| theorem | loops | needs |
|---|---|---|
| 1 | none | each part keeps its box |
| 3 | allowed | each part keeps its box, everything Lipschitz |
| 2 | allowed | each part keeps its box, and in every loop one part has a margin $\varepsilon > 0$: its neighbours accept its box enlarged by $\varepsilon$ |

A part keeps its box $K_i$ when its vector field is Lipschitz in the state and does not point outwards on any face. For a linear part these are $2 n_i$ numbers, computed without
rounding.

ddma differs from the source in one premise. The source's Theorem 3 asks for contracts that hold; ddma asks for the boxes
that prove them. With state sets that contain boundary points, the printed version is not enough (R-0159, item 6, with a
counterexample; the journal version could not be compared).

## Use

```python
import numpy as np

from ddma.core import Box, ContinuousTime, LinearCoupling, LinearSystem
from ddma.core.network.interconnection import interconnect
from ddma.methods.continuous_contracts import InvarianceContract, check_network_contracts

room = LinearSystem(  # x' = -x + 0.5 w_1 + w_2: a neighbour and a disturbance
    A=[[-1.0]],
    E=[[0.5, 1.0]],
    state_space=Box([-9], [9]),
    input_space=Box([], []),
    disturbance=Box([-9, -9], [9, 9]),
    time=ContinuousTime(),
)
net = interconnect(
    [room, room],
    disturbance_coupling=LinearCoupling(
        F_y=[[0, 1], [0, 0], [1, 0], [0, 0]], F_v=[[0, 0], [1, 0], [0, 0], [0, 1]]
    ),
    disturbance=Box([-1, -1], [1, 1]),
)
report = check_network_contracts(net, [InvarianceContract(Box([-2], [2]))] * 2, initial="invariant")
report.rule.theorem  # 3
report.guarantee.claim  # both rooms stay in [-2, 2]
```

## Complexity

For linear parts, one pass over the entries of the couplings and $2 n_i (n_i + n_{u,i} + n_{w,i})$ products per part. The microgrid below
(100 units, 200 faces) takes well under a second. The number of parts adds up; the state sets are never multiplied.

## Reproduction

The paper has no numerical results. Its Examples 5 to 11 are checked: where it says that contracts compose, ddma proves it (Examples 7, 8, 10,
11), where it says that they do not, ddma refuses and the run of the paper is confirmed (Examples 6, 9).

As a numerical case, the DC microgrid of `cherkaoui2026invariance` (Sec. V; 100 units, each linked to six neighbours): every voltage stays in $[47.2, 48.6]$
V for all loads in $[0, 12]$ A. ddma proves this, with 1 A to spare at both ends, so it holds for all
loads in $[-1, 13]$ A and for no larger interval. The voltage for equal loads of 10.5 A is 47.45 V; the paper prints 47.35 V.

## Limits

- Outputs that are not linear give no guarantee (their range is only sampled); let the couplings read the states instead.
- A margin is never cut at the edge of the state set, since runs may leave it. If a signal cannot leave a set for another reason, the user states that
  (`signal_set`), and it becomes an assumption of the guarantee.
- Bounds of a nonlinear vector field are used as given. `natural_inclusion` computes them in ordinary floating point, without an
  allowance for rounding. The error is relative to the largest number met on the way: for `(x + 1e16) - 1e16` the bounds at $x = 1$ are 0 and the speed is 1. The guarantee lists this as
  the assumption `bounds_rounding`.
- The boxes $K_i$ are given by the user; ddma does not search for them.
- No contracts on whole signals in continuous time, no controllers that enforce a contract. In discrete time both exist, see {doc}`../guides/composition`.
- Components with a sampled or delayed output (Examples 7 and 8) can be declared strong in
  {func}`~ddma.methods.continuous_contracts.composition_rule`, but ddma's networks have no delays, so
  `check_network_contracts` does not cover them.
- The small-gain results of the source (Thms. 4 and 5) are not built.
