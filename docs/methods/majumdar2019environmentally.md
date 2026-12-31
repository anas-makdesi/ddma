# Win without blocking the others (Majumdar, Piterman and Schmuck 2019)

**Source:** `majumdar2019environmentally` (Majumdar, Piterman and Schmuck, "Environmentally-friendly GR(1) synthesis", TACAS 2019), read in arXiv 1902.05629. The general notion: `chatterjee2010obliging` (obliging games) and `majumdar2023supervisory`. Theory register: R-0400 (real systems, new).
**Code:** {mod}`ddma.synthesis.friendly_games` ({func}`~ddma.synthesis.friendly_games.solve_gr1`), {mod}`ddma.synthesis.without_blocking` ({func}`~ddma.synthesis.without_blocking.win_without_blocking`); reproduction `reproductions/tacas2019_majumdar.py`; tests `tests/test_friendly_games.py`, `tests/test_without_blocking.py`.

Roadmap M2.92.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because no benchmark there has several players, and none asks whether others can keep a promise.

## What it answers

"If the other robot visits its corners again and again, I visit mine" is also true for a robot that stands in the doorway for ever. The controller found here has to satisfy two conditions:

1. **the goal**: if the others keep their promises, I reach mine;
2. **no blocking**: after everything that can happen under my controller, the others can still go on so that all promises are kept.

| | who may do what | question |
|---|---|---|
| {func}`~ddma.synthesis.players.win_with_promises` | I may do anything within my limits | can the others keep the promise against all of it? |
| {func}`~ddma.synthesis.without_blocking.win_without_blocking` | I follow the controller that is found | does it leave them a way at every moment? |

The first answer is stronger, but often not available. An example with two cars and the code is in {doc}`/guides/players`.

## Finite games

*Assumptions* $A_1, \dots, A_m$ are sets of nodes the others promise to visit again and again, *guarantees* $G_1, \dots, G_n$ are sets I promise. For each guarantee $a$ the winning nodes are (eq. (15) of the source)

$$Z_a = \mu Y.\ \bigcup_b \nu X.\ \mu W.\ \big(G_a \cap \mathrm{Pre}(Z_{a+1})\big) \cup \mathrm{Pre}(Y) \cup \big(\overline{A_b} \cap \mathrm{CondPre}(W, X \setminus A_b)\big).$$

- $\mathrm{Pre}(S)$: I can make sure that the next node is in $S$.
- $\mathrm{CondPre}(W, X)$: I can make sure that the next node is in $W \cup X$, **and the others can choose one in $W$**.

In the last term the promise $A_b$ is not met for as long as the others want to stay, but one of their moves always leads one step closer to $G_a$. So a run that stays there for ever breaks promise $b$, and the others can leave whenever they like. The rank $(i, j)$ of a node counts these steps ({class}`~ddma.synthesis.friendly_games.GR1Solution`), and the controller follows it.

- **Condition.** No blocking is only certain if every run that meets all guarantees meets all assumptions. Assumptions for which this fails are added to the guarantees, as the source proposes at the end of its Sec. 4; this changes nothing in condition 1.
- **Usual game.** `blocking=True` solves the game with condition 1 only (`bloem2012synthesis`, eq. (8) of the source).
- **Heuristic.** `pairs="same"` tries only assumption $b = a$ (Sec. 6 of the source). It can miss winning nodes.
- **Cost.** Four nested fixed points in place of three, for every pair $(a, b)$.

ddma's game ({class}`~ddma.synthesis.friendly_games.WitnessGame`) is a little more general: a move can lead to several nodes, and so can an answer of the others (a *witness*), because of a disturbance. {func}`~ddma.synthesis.friendly_games.turn_based_game` builds the game of the source.

## Real systems (R-0400, new)

A grid model has moves that the real system can't make. "The others can still do it" must not rest on such a move. So two models of the same grid are used:

- **my model**: from a cell and my input, every cell that can follow whatever the others do;
- **the model of both**: from a cell, my input and one input of the others, every cell that can follow then.

The controller counts on an answer of the others only if one such input leads closer from every state of the cell and under every disturbance. *Example:* gap 5.1 m, open from 6 m, the other car adds at most 1.4 m. If I don't squeeze, its push 1.4 leads to 6.5 m. If I squeeze by 2 m, no push helps (4.5 m), so this input is not used here.

**Guarantee** ({class}`~ddma.core.NeverBlocked`): from the states of `contains(x)`, condition 1 holds for the real system, and at every step at which no promise is broken for good, the others together have a plan that keeps all promises, against my controller and every disturbance.

**Assumptions.** Everybody measures the whole state exactly, time runs in steps, all inputs stay within the limits. Goals and promises are deterministic automata that ask for sets to be visited again and again and may forbid things for ever. The models have to be true as the grid builder states them. It computes with ordinary rounding, so a next state within a few rounding errors of the *outer* border of the grid is not covered.

The statement for real systems was not found in two rounds of search (papers that cite the source, obliging games, and later papers of the same authors; 2026-12-31). One close paper could not be read: Anand, Nayak and Schmuck, "Contract-based multi-agent logical controller synthesis under uncertainty", Nonlinear Analysis: Hybrid Systems 62, 101783 (2026).

## Reproduction

- **Figs. 5 and 6:** all printed ranks equal.
- **Theorem 3** (the fixed point finds *all* winning nodes): on thousands of random games the winning nodes equal those of an independent solution as an obliging game with {func}`~ddma.synthesis.games.solve_emerson_lei`.
- **Table 1** (a robot and an obstacle in a maze). The source does not print who moves first or whether a player may wait; here the obstacle moves first and both may. A star means that the obstacle can get blocked, checked on the graph of the closed loop. States of the controller, printed in brackets:

| maze | usual | never blocks | heuristic |
|---|---|---|---|
| 3 x 2 | 13* (10*) | 70 (46) | 79 (12) |
| 3 x 10 | 61* (34*) | 5912 (1401) | 2541 (1307) |
| 3 x 20 | 121* (64*) | 39397 (5799) | 10481 (5732) |
| 25 x 2 | 638* (94*) | 3095 (2144) | **3259 (no result)** |
| 63 x 2 | 3431* (397*) | 18580 (14259) | **19580 (no result)** |

The main points come out: the usual controller always blocks, the other one never does, and it is larger and about ten times slower to compute.

## Known issues

- **The heuristic wins where the source reports no result.** Sec. 6 says that it finds a controller only if the maze is not wider than 3 cells. With the printed fixed point and $b = a$ it wins at widths 5, 7, 9, 25 and 63, and the controller blocks nobody. The authors' program may pair goals and promises in another way, or leave out the added guarantees; neither the pairing nor the program is published.
- **"Jump over the robot".** The source changes the maze so that the promise can't be made impossible: the obstacle may take 2 steps and jump over the robot. In our reading this is not enough, because the robot can stand on the corner that the obstacle has to visit, and the usual controller still blocks (in all five sizes of Table 1). It is enough if the obstacle may also stop on the robot's cell.

## Not reproduced

- The numbers of states and the run times of Table 1, since the exact maze and the way the authors' program stores a controller are not published.
- "No result" of the heuristic for wide mazes (see above).
- The three safety examples of the tool slugs (Sec. 6, last paragraph).
