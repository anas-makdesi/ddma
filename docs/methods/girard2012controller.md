# Static safety and reach-avoid controllers from approximately bisimilar models (Girard 2012)

**Sources:** `girard2012controller` (Automatica 48(5), 2012; read in full as
arXiv:1010.4672 on 2026-12-11), Def. 2.1-2.3, 3.1-3.4, Lemma 3.2, 3.5, 4.2, Thm. 3.6, 3.7,
4.4, 4.5, Sec. 5. Theory register [R-0044](../theory/R-0044.md) (published).
**Code:** {mod}`ddma.methods.switched_symbolic`
({func}`~ddma.methods.switched_symbolic.switched_safety_controller`,
{func}`~ddma.methods.switched_symbolic.switched_reach_controller`); comparison method
`ddma.switched_symbolic.reach` (task `reach_avoid`, model track); reproduction
`reproductions/automatica2012_girard.py`; tests `tests/test_switched_symbolic.py`.

This is a controller-refinement result, not an abstraction: it turns a controller of a
finite model into a controller of the real system when the two are approximately
bisimilar with **shared labels**. In ddma it serves the lattice models of switched systems
of [Girard, Pola and Tabuada 2010](girard2010approximately.md), the setting of the paper's
own Sec. 5.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.switched_symbolic.reach`).

## Setting

Two metric transition systems $T_i = (Q_i, L, \delta_i, O, H_i)$ with the same labels $L$
and outputs $O$ (metric $d$), and an $\varepsilon$-approximate bisimulation relation
$R \subseteq Q_1 \times Q_2$ (Def. 2.3): related states have outputs within $\varepsilon$,
and every $l$-transition of one is matched by an $l$-transition of the other, with the
**same** label $l$, into related states. $T_1$ is the real (sampled) system, $T_2$ the
finite model. A controller is a static map $\mathcal S : Q \to 2^L$ with
$\mathcal S(q) \subseteq \mathrm{Enab}(q)$ (Def. 2.2).

Specifications are shrunk or enlarged by $\varphi \ge 0$ (Def. 3.4):
$C_\varphi(O') = \{o' \in O' : d(o, o') \le \varphi \Rightarrow o \in O'\}$ (contraction) and
$E_\varphi(O') = \{o : d(o, O') \le \varphi\}$ (expansion).

## Main results

- **Safety (Thm. 3.6).** If $\mathcal S_{2}$ is a safety controller of $T_2$ for
  $C_\varepsilon(O_s)$ (Def. 3.1: from every state where it is non-empty, every trajectory
  stays in the set and in such states), then $\mathcal S_1(q_1) = \mathcal S_2(R(q_1))$ is a
  well-defined safety controller of $T_1$ for $O_s$. Thm. 3.7 brackets the maximal safety
  controller of $T_1$ between controllers built for $C_{2\varepsilon}$ and $E_{2\varepsilon}$.
- **Reach-avoid (Thm. 4.4).** For any controller $\mathcal S_2$ of $T_2$ with entry time
  $J(T_2, \mathcal S_2, C_\varepsilon(O_s), C_\varepsilon(O_t), q_2)$ (Def. 4.1: the worst-case
  number of steps to $C_\varepsilon(O_t)$ inside $C_\varepsilon(O_s)$), the controller
  $\mathcal S_1(q_1) = \mathcal S_2(\arg\min_{q_2 \in R(q_1)} J(\dots, q_2))$ (4.2) is
  well defined and $J(T_1, \mathcal S_1, O_s, O_t, q_1) \le \min_{q_2 \in R(q_1)} J(\dots, q_2)$
  (4.3): from every real state related to a winning model state, the real system enters
  $O_t$ within that many steps without leaving $O_s$. Thm. 4.5 brackets the time-optimal
  value function between bounds from $C_{2\varepsilon}$ and $E_{2\varepsilon}$
  specifications. Sec. 4.1 assumes $T$ non-blocking (states in $O_s$ suffice).
- Both controllers are **static** (no copy of the model in the loop), unlike the refinement
  by feedback composition of Tabuada 2009 Sec. 11.3.

## What ddma computes

- The model's controllers are the fixed points of the shared finite contract
  ({class}`ddma.core.FiniteTransitions`): the maximal safety controller for safety, and for
  reach-avoid the least fixed point whose value $J_2(q)$ is the worst-case number of steps
  under the modes that lower it (the dynamic-programming controller of Lemma 4.2; it is
  time-optimal on the model).
- $C_\varepsilon$ of a box with the Euclidean metric: lattice points whose closed
  $\varepsilon$-ball lies in the box; avoid boxes: lattice points farther than
  $\varepsilon$ from them; the target is contracted inside the contracted safe set.
- $R(x)$ is found by a k-d tree ball query in the metric $V$ (all related lattice points, so
  the arg min of (4.2) is exact). The controller applies **one** allowed mode of the
  minimising state (safety: of one related winning state), a non-empty part of
  $\mathcal S_1(x)$; Thm. 3.6 (by Lemma 3.2) and the induction of Thm. 4.4 hold for every
  mode of $\mathcal S_1(x)$ [elementary].
- Bounded lattice: transitions leaving the box are dropped; the proofs use the matching of a
  real transition only for labels enabled at the model state, so they hold unchanged
  [elementary]. Model states with no enabled label are losing ($J_2 = \infty$).

## Guarantee

The controllers carry the model's status: `published` in the source setting of
[R-0044](../theory/R-0044.md) (continuous time, affine modes, bounds on all of
$\mathbb R^n$, certified flow), `new_unproven` otherwise (discrete-time analogue, interval
bounds; the comparison harness runs the sampled entries, so its runs are `new_unproven`).
Claims: `SpecificationSatisfied("safety")` and `SpecificationSatisfied("reach_avoid")`,
from `contains(x)`, within `entry_bound(x)` steps for reach-avoid.

The controllers of the model with dwell counters are always `new_unproven`: the source
labels those transitions by the current mode and leaves the next one open, while ddma labels
them by the next mode so that the controller picks it. The relabelled systems are again
related (an elementary step, see [R-0044](../theory/R-0044.md)), but the source does not
state it.

## Where it does not apply

- The lattice models of [Pola, Girard and Tabuada 2008](pola2008approximately.md) and
  [Pola and Tabuada 2009](pola2009symbolic.md): their relations (PGT08 Def. 3.2; Tabuada 2009
  Thm. 11.12, 11.14, 11.26) do **not** match labels (the real input set is all constant
  inputs, the model's a lattice of them), so Def. 2.3 does not hold as stated. Girard's
  Remark 2.4 says the results "can be easily extended" to alternating approximate
  bisimulation but gives no proof; ddma therefore keeps those methods' controllers
  `new_unproven` and offers no static reach-avoid refinement for them (their reach-avoid and
  temporal-logic controllers track the lattice point instead, R-0058, new, unproven).
- Temporal-logic goals (Büchi, automata) on any lattice model: no published theorem found
  that refines such a controller statically (the paper's conclusion lists "richer
  specifications given e.g. in temporal logic" as future work). Tabuada 2009 Prop. 11.10
  refines a controller for a specification *system* by feedback composition, with the
  closed loop $\frac12\varepsilon$-approximately simulated by the specification; turning
  that into satisfaction of an LTL formula is not in the book. ddma's controllers with memory
  for these goals ({func}`ddma.core.tracking_controller`) rest on R-0057 and R-0058 (new).

## Reproduction

`reproductions/automatica2012_girard.py` (quick tier, about 8 s), boost converter of
GPT10 with the printed metric $M$ and the largest $\eta$ of (4.1):

- Safety ($\tau = 1$, $\varepsilon = 0.05$): **169744** lattice points in $C_\varepsilon(O_s)$
  (printed 169744); 379662 in $E_\varepsilon(O_s)$ (printed 383161); the maximal safety fixed
  points take 7 and 17 rounds (printed "2" and "4" iterations, not explained, see the
  reproduction report); 144677 and 347701 winning points. A lazy closed loop of the exact
  flow stays related and in $O_s$ for 300 periods.
- Reach-avoid ($\tau = 0.5$, $\varepsilon = 0.1$): 674862 and 1508696 points (printed 674041
  and 1520289); **93** and **65** rounds, largest values 92 and 64 (printed 94 and 66
  iterations; whether the paper counts one more round, for example a last round that finds
  nothing new, is a guess, and the sentence with "66 iterations" speaks of a safety
  controller in the reach example, probably a slip); 60 closed loops from random related states all enter $O_t$ within the bound
  (4.3) and none leaves $O_s$ (mean 13.6 steps, mean bound 16.0).

Not reproduced: the safety iteration counts, the exact state counts of the $E_\varepsilon$
sets, and the maps of Figs. 1-3 ([reproduction report](../guides/reproduction.md), "Not yet
reproduced").

## Comparison (harness)

`ddma.switched_symbolic.reach` (task `reach_avoid`) runs on switched entries with affine
modes and a box target; no shipped entry has one yet (`dcdc_boost` is a safety entry), so
the test suite runs it on a small test entry. A reach-avoid entry for the boost converter
(Girard 2012 Sec. 5; Kazemi et al. 2024 use a reach-and-stay variant) is open.
