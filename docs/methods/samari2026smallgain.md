# Symbolic models of large networks with unknown couplings (Samari, Nejati and Lavaei 2026)

**Sources:** `samari2026smallgain` (IEEE TAC 71(8), 2026, read as arXiv:2411.06743v2, whose numbering is used), Defs. 1 to 6, Thms. 1 and 2, Algs. 1 and 2, Sec. VII. Relations agent by
agent: `mallik2019compositional`, Thm. 1. Neighbours anywhere in their safe set: `meyer2018compositional`. Theory register [R-0161](../theory/R-0161.md).
**Code:** {mod}`ddma.methods.sampled_network` ({func}`~ddma.methods.sampled_network.build_agent_model`, {class}`~ddma.methods.sampled_network.NetworkModel`); reproduction
`reproductions/tac2026_samari.py`; tests `tests/test_sampled_network.py`.

Agents that are given as a {class}`~ddma.core.Network`: {func}`~ddma.methods.sampled_network.build_network_model`.

Catalogue entry #178 of the [abstraction-methods plan](https://claude.ai/artifact/1pe6XfVMirekhkQQ3acG2s), wave 12. The same idea for one system is in
[Lavaei and Frazzoli 2023](lavaei2023datadriven.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.sampled_network.safety`), on safety entries without disturbance whose states split into agents that share no input.

## Problem

A network of many agents $x_i^+ = f_i(x_i, u_i, w_i)$. Neither the $f_i$ nor who influences whom is known. Each agent can be run alone from chosen states. Find symbolic models, one per agent, whose
controllers work on the network.

## Assumptions

- The signal $w_i$ that an agent gets from the others stays in a known set $W_i$ while all agents are in their state sets $X_i$. Nothing else is needed about the couplings.
- Lipschitz constants of the $f_i$ are known (given to ddma; the source estimates them from data). No other disturbance, exact measurements.
- Each agent forgets its initial state by itself. Otherwise the relation is as wide as $X_i$ and gives nothing ({attr}`~ddma.methods.sampled_network.AgentModel.informative` is then
  `False`, or no cell wins).
- The neighbours' effect is small compared with $X_i$ (see "The price" below).

## Abstraction and relation

The states of an agent's model are the cells of a grid on $X_i$. The successor of a cell under an input is the cell reached from its centre with one fixed value $\hat w_i$ of the signal. The relation is
$\|x_i - c_q\|_P \le r$ with the smallest level $r$ that no step leaves, for every $w_i \in W_i$. It is an approximate alternating simulation: the agent gets the same input as the model.

ddma differs from the source in five points:

| | source | ddma |
|---|---|---|
| function | fitted polynomial with a constant term | $\|x - c_q\|_P$, no constant term |
| what is minimised | a margin that says nothing about the precision | the precision |
| error of one agent | bounded only through the whole state, so the bound grows with the number of agents | bounded for itself |
| a step that leaves $X_i$ | assumed impossible | no transition |
| safe sets | shrinking by the precision not mentioned | shrunk by the precision |

## Main results (R-0161)

- (Item 3, ddma.) The relation of least level, from samples near each cell centre.
- (Item 4.) All local safety controllers together keep the network safe.
- (Item 5, ddma.) **The price:** for an agent $x^+ = a x + b w + g(u)$ and signals within $R$ of $\hat w$, no model with one successor per state and input that ignores the signal and gets the
  same inputs has a precision below $|b| R / (1 - |a|)$. More data or a better function do not help. A model with sets of successors avoids this: with the neighbours as a disturbance,
  {func}`ddma.methods.symbolic.build_abstraction` follows an agent within half a cell. For safety that is often the better choice (see the table below).

## Guarantee

`new_unproven`: elementary proofs in R-0161. Conditional on the Lipschitz constants and on $W_i$, which ddma cannot check.

## Use

```python
import numpy as np
from ddma.benchmarks.ring_samari import agent, coupling_range, ring
from ddma.core import Box
from ddma.methods.sampled_network import NetworkModel, build_agent_model

lo, hi = coupling_range()  # what the neighbours can do to an agent
inputs = np.arange(-2, 2.1, 0.5)[:, None]
model = build_agent_model(
    agent, Box([-0.25], [0.25]), Box([lo], [hi]), inputs, 100, L_x=[[0.66]], L_w=[[1.0]]
)
network = NetworkModel((model,), np.zeros(1000, int))  # 1000 equal agents
controller = network.safety()
x = np.random.default_rng(0).uniform(-0.2, 0.2, (1, 1000))
for _ in range(20):
    x = ring(x, controller.safe_input(x))
print(model.eps, controller.contains(x))
```

## Complexity

Linear in the number of different agents: one model each, with samples per cell, input and coupling value. Exponential in the number of states of one agent. A
scalar agent with 200 cells takes about 0.02 s; one with two states and slow dynamics on 60 x 60 cells took 98 s.

## Known issues

- **The source's condition says nothing about the precision** (MAJOR). A constant function meets its condition (16) for every agent, stable or not, and then every state is related to every symbolic state. Its program (14) has no
  minimum as printed; with bounds on the coefficients (its Remark 15) the bounds decide. Example: for the rooms, $\mathcal V = 1.1$ works, whatever the rooms do.
- **The three printed certificates are of this kind** (MAJOR). The level of the relation is at least 3.5, 78 and 0.43, and the functions never exceed 1.05, 2.14 and 0.27. The precision is not reported in the source. With $\alpha = 1$ it is at least 1.87 °C for rooms that
  must stay in a range of 1 °C.
- **The printed Lipschitz constants (15) are too small**, if the printed $\mu$ is the least one for the $\alpha$ that was used: at least 1.237, 1.920 and 0.453 instead of 0.968, 1.575 and 0.175. With the right one condition (16) fails for the rooms. For the
  third case study it fails if $\alpha = 1$, which the source does not print. For the vehicles the bounds do not refute it.
- The assumption $f_i(X_i, U_i, W_i) \subseteq X_i$ fails in all three case studies, so the symbolic model is not defined there.
- The source does not say that the safe set is shrunk by the precision before the controllers are computed, and reports no precision.
- The vehicles of the second case study do not forget their initial state: two of them, 0.05 apart in the second state and with the same inputs, are 0.45 apart in the first after 9 steps. So no model with one successor per input is useful there under the same inputs. A feedback refinement relation
  works (see below).

## Reproduction

`reproductions/tac2026_samari.py` (quick tier):

| | source | ddma |
|---|---|---|
| rooms: function (21), $\mu$, $\mathscr L$ | $\mu = -0.0496$, $\mathscr L = 0.9675$ | $\mu$ equal with $\alpha = 1$; $\mathscr L \ge 1.237$; relation is everything |
| vehicles: function (22) | $\mu = -0.7717$, $\mathscr L = 1.5753$ | $\mathscr L \ge 1.920$; relation is everything |
| nonlinear: function (23) | $\mu = -0.0233$, $\mathscr L = 0.3133$ (0.1754 for (15)) | $\mu$ equal with $\alpha = 1$; $\mathscr L \ge 0.453$; relation is everything |
| nonlinear: precision of one agent | not reported (at least 0.66 if $\alpha = 1$) | 0.0206 with 200 cells; at least 0.0168 for any model with one successor per input |
| nonlinear: with sets of successors | | all 100 cells win |
| nonlinear: 1000 agents stay in $[-0.25, 0.25]$ | 4 of them shown | certified and simulated |
| vehicles: 5000 agents stay in $[0, 1] \times [-0.15, 0.55]$ | 10 of them shown | certified with {func}`ddma.methods.symbolic.build_abstraction` (known model, neighbours as a disturbance) and simulated |
| data against number of agents (Fig. 6) | linear against exponential | the same |

Not reproduced: the rooms in closed loop (their thermal coefficients are not printed) and the output of the source's program (it has no minimum).

## Open

- Agents that do not forget their state: a feedback between the model's input and the real one (as in [Samari et al. 2025](samari2025abstraction.md)) would also lower the price of the couplings.
- Lipschitz constants from data with a stated confidence.
- MATLAB parity.
