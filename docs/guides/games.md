# Games and omega-regular synthesis

Roadmap milestone MS (specifications and controller synthesis). This page states the
mathematics behind {mod}`ddma.synthesis.games` (two-player games with Emerson-Lei winning conditions)
and {mod}`ddma.synthesis.omega` (the product of a finite abstraction with a deterministic
automaton, and the controller it gives). Specifications, automata and cell labels are on the
[Specifications](specifications.md) page; notation follows the
[Concepts](../getting-started/concepts.md) page; full references are in `docs/references.bib`.

First user: the traffic case study of Coogan and Arcak 2015, Sec. 5.2 (a Rabin condition,
[method page](../methods/coogan2015.md)). The same solver covers Büchi, generalized Büchi,
co-Büchi, parity and Streett conditions, so it can also solve the patrolling problem of
Reissig et al. 2017, Sec. IX-A (safety plus visiting two targets infinitely often, which the
source solves by a fixed point; roadmap MS.6, not reproduced yet).

## Games with coloured edges

An **arena** has finitely many vertices $V = V_0 \cup V_1$ (player 0, the controller; player 1,
the environment) and edges $E \subseteq V \times V$; each edge $e$ carries a set of colours
$c(e) \subseteq \{0, \dots, k-1\}$ (ddma allows parallel edges with different colours). A play
is an infinite path; $\mathrm{Inf}$ is the union of the colour sets of the edges taken
infinitely often. Player 0 wins when $\mathrm{Inf}$ satisfies an **Emerson-Lei condition**, a
Boolean combination of $\mathrm{Inf}(i)$ ("colour $i$ in $\mathrm{Inf}$") and
$\mathrm{Fin}(i)$ (its negation): the acceptance conditions of the HOA format
(`babiak2015hanoi`). Büchi is $\mathrm{Inf}(0)$, co-Büchi $\mathrm{Fin}(0)$, a Rabin pair
$\mathrm{Fin}(i) \wedge \mathrm{Inf}(j)$, Rabin a disjunction of pairs, Streett a conjunction
of $\mathrm{Fin}(i) \vee \mathrm{Inf}(j)$, parity a nested combination. Every Emerson-Lei
condition is a Muller condition (a family of winning sets of colours), so the results on
Muller games below apply (`zielonka1998`, `dziembowski1997memory`, both with one colour per
vertex; `hausmann2023emersonlei`, Def. 1, uses the same Zielonka tree with a set of colours
per vertex). Colours on edges are the vertex-coloured game on the arena where every edge is
subdivided by a new vertex carrying the edge's colours [elementary]; ddma never builds that
arena, the attractors below treat an edge as that vertex.

A vertex without outgoing edges loses for its owner (a blocked controller has failed). ddma
removes these vertices, with everything the other player can force into them, before solving.

**Attractor.** $\mathrm{Attr}_p(T)$, for a set $T$ of vertices (and edges), is the set of
vertices from which player $p$ can force the play into $T$: the least set containing $T$ and
every vertex of $p$ with an edge into it and every vertex of the opponent with all edges into
it (`gradel2002automata`, Ch. 2). Its complement is a *trap* for $p$: player $p$ cannot
leave it, the opponent may. {func}`ddma.synthesis.games.attractor` computes it with one counter per
vertex, in time linear in the number of edges, and returns for each of $p$'s vertices an edge
that moves closer to $T$ (the attractor strategy).

## Zielonka tree and the recursive algorithm

**Zielonka tree** (`dziembowski1997memory`, Def. 2, after `zielonka1998`). The root is the set
$C$ of all colours of the condition, labelled with its winner (who wins when
$\mathrm{Inf} = C$). The children of a node with set $C$ are the *maximal* subsets of $C$ whose
winner differs from the winner of $C$, each with its own subtree. By maximality, a set
$S \subseteq C$ contained in no child has the winner of $C$ [elementary].
{func}`ddma.synthesis.games.zielonka_tree` builds it by enumerating subsets (up to 20 colours).

**Algorithm** ({func}`ddma.synthesis.games.solve_emerson_lei`; the McNaughton-Zielonka recursion over
the Zielonka tree, `zielonka1998`). To solve a game whose colours lie in the set $C$ of a node
won by player $s$ (opponent $o$):

1. if the node is a leaf, $s$ wins every vertex;
2. otherwise, for each child $D$: let $T$ be $s$'s attractor to the edges with a colour outside
   $D$; solve the subgame on the vertices outside $T$, without those edges, at node $D$
   (outside $T$, player $s$ cannot leave and the opponent avoids the removed edges, so the
   subgame is a game); if $o$ wins some vertices $W$ there, remove $\mathrm{Attr}_o(W)$ from
   the game, add it to $o$'s region, and start the round again;
3. when no child gives $o$ a vertex, $s$ wins all remaining vertices.

**Strategies.** Player $o$'s strategy is built from the attractor strategy into $W$ on each
removed $\mathrm{Attr}_o(W)$ and the subgame's strategy on $W$; it is positional when the
subgames' strategies are (a play that leaves a removed region does so only into a region
removed earlier, so it settles in one of them). Player $s$'s is positional when the
node has exactly one child $D$: on $T$ the attractor strategy to a colour outside $D$, elsewhere
the subgame's strategy (a play that sees a colour outside $D$ infinitely often has an
$\mathrm{Inf}$ contained in $C$ but not in $D$, won by $s$; otherwise it stays in the subgame
from some point on). By induction over the tree, the strategies the recursion builds for a
player are positional when every node won by that player has at most one child, and ddma
returns them exactly then [elementary, from the two compositions above]. With one colour per
vertex this is also the case where that player never needs memory: `dziembowski1997memory`,
Thms. 6 and 14 (the memory needed is the largest number of leaves of a subtree that keeps one
child at each node of the opponent and all children at the player's own nodes). Rabin conditions, hence Büchi, co-Büchi
and parity, need no memory for player 0 (`dziembowski1997memory`, remark after Thm. 6, citing
earlier work). Generalized Büchi needs memory: ddma then reports the winning regions without
a strategy, and the automaton should carry the memory instead (a deterministic parity or
Rabin automaton).

Tested in `tests/test_games.py` against brute force on random arenas (every vertex where a
player has a positional winning strategy is in that player's region; the regions partition
the vertices; the returned strategies win), for Büchi, co-Büchi, Rabin, parity, Streett and
generalized Büchi conditions.

## Product with a deterministic automaton

{func}`ddma.synthesis.omega.product_game`. The abstraction has cells $q$, abstract inputs $p$
(enabled pairs $(q, p)$) and successor cells $\delta(q, p)$; the specification is a
deterministic automaton over $2^{\mathsf{AP}}$ whose propositions name sets of states
($A_a \subseteq X$, labelled on cells conservatively, [Specifications](specifications.md)) or
sets of inputs ($B_b$, exact: the input set of the abstraction is finite).

**Word of a closed loop.** The trace is the sequence of pairs $(x_t, u_t)$; its letters are
$\sigma_t = \{a : x_t \in A_a\} \cup \{b : u_t \in B_b\}$. Without input propositions this is
the word $L(x_0) L(x_1) \dots$ of the Specifications page. (Propositions on inputs are needed
for "the cross streets are actuated" in the traffic example. ddma's choice, new and
elementary.)

**Product game.** Controller vertex $(q, s)$, where $s$ has read $\sigma_0 \dots \sigma_{t-1}$;
the controller picks an enabled $p$. At the labelling vertex $(q, s, p)$ the environment picks
a valuation of the state propositions that the cell's labels allow ($a$ true if the literal $a$
holds on $q$, false if $\neg a$ holds, either value otherwise), the input propositions are
fixed by $p$, and the automaton takes its edge for the letter, which carries the edge's
acceptance sets as colours (no edge: the play is blocked and the controller loses). At the
move vertex $(q, s', p)$ the environment picks $q' \in \delta(q, p)$, and the play is at
$(q', s')$. This is the standard product of a game with a deterministic automaton
(`gradel2002automata`, Ch. 1-2; for abstractions `belta2017formal`, Ch. 5, Def. 5.6), with the environment resolving what conservative labels do
not decide. A play is won by player 0 iff the automaton's run on the letters taken is
accepting [elementary]. The winning region does not depend on which deterministic automaton
for the specification is used: a play is won iff the word it produces lies in the
automaton's language [elementary]; the Spot cross-check in CI compares ddma's automaton with
Spot's parity automaton on the traffic example.

## The controller and why it works

{func}`ddma.synthesis.omega.synthesize_omega` returns an
{class}`~ddma.synthesis.omega.OmegaController`: the winning controller vertices and a positional
strategy $(q, s) \mapsto p$ on them. On the concrete system it runs with the automaton state
as memory: read the cell $q$ of $x_t$ (any cell containing it, a quantizer), apply $u_p$, update
$s$ with the letter of $(x_t, p)$.

**Claim.** Let the abstraction be related to the concrete system by a feedback refinement
relation $R$ in which $x$ is related to the cells containing it (`reissig2017feedback`,
Def. V.2: (i) every input enabled at a related cell is accepted by the concrete system at
$x$; (ii) every concrete successor of $x$ under $u_p$ is related only to cells in
$\delta(q, p)$). Then from every $x_0$ with a cell $q_0$ such that $(q_0, s_0)$ is winning,
every closed-loop trace satisfies the specification. (Elementary, ddma's; the argument is
direct because the memory update reads the concrete state, so the controller is not one
that sees the plant only through its cell as in `reissig2017feedback`, Thm. VI.3.)

*Proof.* Let $x_t$ be the run, $q_t$ the cells read, $s_t$ the memory and $p_t$ the inputs.
By induction, $(q_t, s_t)$ is a winning controller vertex and the prefix is a play of the
product that follows the winning strategy. At step $t$: $p_t$ is the strategy's (enabled)
input, which the concrete system accepts by (i). The concrete letter $\sigma_t$ is a
valuation the environment may pick at $(q_t, s_t, p_t)$: a state proposition whose literal
holds on $q_t$ has that value at every point of the cell (labelling lemma on the
[Specifications](specifications.md) page), the others are free, and the input propositions
are fixed by $p_t$. So the automaton edge for $\sigma_t$ is a product edge to
$(q_t, s_{t+1}, p_t)$ (it exists: the strategy never enters a blocked vertex from a winning
one). By (ii) the cell $q_{t+1}$ read at $x_{t+1}$ lies in $\delta(q_t, p_t)$, so
$(q_t, s_{t+1}, p_t) \to (q_{t+1}, s_{t+1})$ is a product edge. A play that follows a
winning strategy from a winning vertex stays in the winning region (every vertex it meets is
won by the same strategy, and the condition is prefix independent), so $(q_{t+1}, s_{t+1})$
is winning. The infinite play is won, so the automaton's run on $\sigma_0 \sigma_1 \ldots$
is accepting, i.e. the trace satisfies the specification. Every enabled pair keeps the state
in the abstraction's domain, so the run never stops. $\square$

Boundary reading: propositions are closed sets (ddma's sets and cells are closed). A source
that writes a strict inequality ("less than 30") is read as the closed set ($x \le 30$); the
guarantee then covers that weaker reading, and a run that sits exactly on the boundary may
satisfy ddma's specification but not the source's.

**On the real system.** `synthesize_omega` first asks whether the goal carries over through the
relation of the abstraction ([Which goals carry over](../getting-started/concepts.md)). If not, it
raises {class}`~ddma.core.GoalRefused` with the reason, for example for an abstraction that is
right for most states of a cell only; `model_only=True` solves the game for the model alone. If
yes, the controller's `guarantee` states what holds on the real system, and
{func}`ddma.core.refine` gives the controller to run there:

```python
c = synthesize_omega(abstraction, automaton, {"a": A, "b": B})
c.guarantee.describe()
runner = ddma.core.refine(c, abstraction.as_abstraction())
states, inputs, memories = runner.closed_loop(x0, plant, 100)  # plant(x, u, rng) -> next state
```

The claim above uses only (i) and (ii), so it also holds for the cells of
{class}`ddma.SymbolicAbstraction`, where an abstract input is a whole cell of inputs and any
input of the cell may be applied (theory register R-0029, new, reviewed: (i) and (ii) hold for
every input of the cell; not with an assumption or projection box, which clips
successors). {func}`~ddma.synthesis.controllers.generalized_buchi`, {func}`ddma.safety` and
{func}`ddma.reach_avoid` ask the same question first and keep the answer in `carries`.
Where a controller has to follow an abstract state instead of reading the cell (lattice models),
`guarantee` is empty and {func}`ddma.core.tracking_controller` gives the controller.

## Progress facts

A grid abstraction cannot see that a real system makes progress inside a cell. In the
cruise control of TAC 2024 (`makdesi2024datadriven`, Sec. V-B, eq. (38)) the gap changes by
$(v_f - v_l)T_0$ per step with $T_0 = 0.7$ s; while the follower is at least 1 m/s faster,
the gap shrinks by at least 0.7 m per step [elementary], yet on a grid with 3 m gap cells a
cell has a transition back to itself under every input. The plain reach-avoid solver must
then assume the leader can keep the run in that cell for ever.

A **progress fact** $(G, V)$, with $G \subseteq Q$ abstract states and $V \subseteq P$
inputs, states that no run of the concrete system stays for ever in
$X_G = \bigcup_{q \in G} X_q$ while all its inputs lie in $U_V = \bigcup_{p \in V} U_p$
({class}`ddma.core.ProgressFact`). It is the progress group of augmented finite transition
systems (`ozay2013computing`; `sun2014efficient`, Def. 1, a group per single action, used
as the environment assumption (3)); ddma allows a set of inputs and states the fact on the
concrete system (R-0061, new, reviewed).

**Solver** ({meth}`ddma.core.FiniteTransitions.reach_avoid_progress`, `progress=` of
{func}`ddma.reach_avoid` and {func}`ddma.generalized_buchi`). With $A$ the avoid set and
$\mathrm{Pre}_V$ the controllable predecessor restricted to inputs of $V$, the set of a fact
for a current winning set $Z$ is
$Y(Z) = \nu Y.\ (G \setminus (A \cup Z)) \cap \mathrm{Pre}_V(Y \cup Z)$: from $Y$
the inputs of $V$ keep the run in $Y \cup Z$, and the fact forbids staying in $Y$ for
ever. Each round adds the plain predecessors $\mathrm{Pre}(Z) \setminus A$ if there are
any, else the set $Y(Z)$ of the first fact for which it is nonempty, so a round's states are
won in one way only (adapted from `sun2014efficient`, Algorithm 1 and Thm. 1, stated for
single actions, which adds both kinds of states in one pass with a bounded forward closure
instead of a greatest fixed point). Along a run under the allowed inputs the round number never grows, and it
stays the same only inside one $Y \subseteq G$ with inputs of $V$, which the fact excludes;
so the run reaches the target. With a feedback refinement relation (a state is related to
its cell) every concrete run under the quantized controller induces such an abstract run,
and the fact holds for it because it holds for the concrete run (R-0061). The values are
ranks (round numbers), not numbers of steps: a fact bounds no time.

A fact that the abstraction contradicts is refused
({meth}`ddma.core.FiniteTransitions.check_progress`): if some nonempty $S \subseteq G$
has at each state an input of $V$ whose successor cells all lie in $S$, every concrete run
from $X_S$ under those inputs stays in $X_S$ for ever, so the fact can only hold if those
cells hold no state [elementary; the well-formedness of `sun2014efficient`, Def. 2, for sets
of inputs; for one action enabled on all of $G$ the two are equivalent]. Without the check such a fact would win those states vacuously.

**Where facts come from** (Anas, 2026-12-14: both ways).

- *Computed*: {func}`ddma.core.progress_from_increment_bound` takes an upper bound of the
  change $h(x^+) - h(x)$ of a ranking function $h$ over each cell, input cell and
  disturbance; a bound at most $-\delta < 0$ on $G \times V$, with $h$ bounded below on
  $X_G$, gives the fact [elementary]. ddma cannot check a bound it is given, so the fact
  is certified only when the caller says the bound holds by construction. {func}`ddma.core.affine_increment_bound` is the exact
  bound for a linear $h$ and an affine, known part of the dynamics (the gap equation above).
- *Declared*: {func}`ddma.core.declare_progress` takes the user's $h$ and $\delta$ and tests
  them on samples (a sample whose successor stays in $X_G$ with $h$ dropping by less than
  $\delta$ refutes the fact). A passed test proves nothing, so a declared fact is never
  certified and a controller using it has a conditional guarantee.

**Example** (`tests/test_progress.py`). Box abstraction of eq. (38) with the true model,
$15 \times 30 \times 20$ cells on $X = [-50, -5] \times [0, 30] \times [5, 25]$, 13 input
points in $[-3, 3]$, the leader's speed kept in $[5, 25]$ as contract (39) assumes; target:
gap at most 15 m ($d \ge -15$). $G$ = cells outside the target where $v_f - v_l \ge 1$ m/s
on the whole cell, $V$ = all inputs, $h = -d$, $\delta = 0.69$ m (below $0.7$ for rounding).
The plain solver wins 2,202 of 9,000 cells; with the computed fact, or the same fact
declared and tested on 50,000 samples, it wins 4,262. Closed loops of the concrete system
from cells won by the fact reach the target.

**In temporal-logic goals** (`progress=` of {func}`ddma.synthesis.omega.synthesize_omega`
and {func}`ddma.synthesis.omega.product_game`). Sun, Ozay, Wolff, Liu and Murray
(`sun2014efficient`, Sec. III-C) note that progress groups force on the runs exactly the
formula $\varphi_g = \bigwedge_j \neg \Diamond\Box(G_j \wedge V_j)$ (their eq. (3)), so
synthesis for $\varphi$ under the groups is synthesis for $\varphi_g \rightarrow \varphi$
without them. ddma puts this implication into the acceptance condition of the product game:
every controller edge $(q, s) \to (q, s, p)$ whose pair $(q, p)$ lies outside
$G_j \times V_j$ carries a new colour $c_j$, and the controller must meet
$\mathrm{Acc} \vee \bigvee_j \mathrm{Fin}(c_j)$. Each step of a play passes exactly one
controller edge, so a play sees $c_j$ infinitely often exactly when its cell-input pairs do
not stay in $G_j \times V_j$ from some time on [elementary]. A concrete run under
{class}`ddma.synthesis.omega.OmegaController` is a play of the winning strategy (transfer
argument above) whose pairs contain its states and inputs, so the facts, true of the
concrete run, give $\mathrm{Inf}(c_j)$ for every $j$, and the won play satisfies the
automaton's condition (R-0062, new). The disjuncts keep a Rabin or parity condition Rabin,
so the controller still has positional strategies (the solver checks this on the Zielonka
tree); a generalized Büchi automaton still needs translating first. Facts the abstraction
contradicts are refused, and facts cannot be combined with `labels=` (tracking controllers,
R-0058) or periodic grids, because they transfer only through cells that partition the
domain (a finite system given without cells gets the result for its own runs only).

*Example* (`tests/test_progress_omega.py`). A shuttle $x^+ = x + 0.3u + w$ on $[0, 10]$,
$u \in \{-1, 1\}$, $|w| \le 0.05$, ten cells of width 1, must visit both ends again and
again ($\Box\Diamond(x \le 1) \wedge \Box\Diamond(x \ge 9)$, a two-state Büchi
automaton). A step moves less than a cell, so every cell has a transition back to itself and
the plain product game wins nowhere. With the two computed facts "$u = 1$ is not used for
ever" ($h = -x$ drops by $0.25$) and "$u = -1$ is not used for ever" ($h = x$), it wins every
cell, and concrete closed loops visit both ends at least ten times in 2,000 steps.

*Relation with the reach-avoid solver.* The product game asks for infinite plays, so it
contains the reach-avoid set of R-0061 only when every state has an enabled input (else a
target state without inputs wins reach-avoid but loses the game). Under that hypothesis the
game for "avoid $o$ until $t$" is exact for the infinite-play game with the facts read as
fairness on the abstraction. On random systems with every pair enabled it wins exactly the
reach-avoid set under the same facts, in all 312 cases of the tests (12 seeds plus 300 more). This equality is a theorem: under that hypothesis the two games coincide, and the reach-avoid solver is complete for the game under the facts (R-0061 (f), new, reviewed).

## Limits and next steps

- The solver and the successor listing of the product run in the C++ core when it is
  installed (`backend="auto"`, the default; `backend="numpy"` keeps the NumPy reference).
  Both give the same winning regions and the same strategy edges: the C++ code makes every
  choice in the order of the NumPy code (tested on random games, parity games and the traffic
  product). Traffic product (518,401 vertices, 8.7 million edges): built in about 0.5 s,
  solved in about 0.3 s (NumPy: 2.4 s and 1.5-2 s). Timings against Oink and SCOTS:
  `benchmarks/games.py`. MATLAB parity is open (roadmap MS.2, MS.6).
- The product is built explicitly: (cells x automaton states x inputs) vertices, transitions x
  automaton states edges. Safety, reach-avoid, generalized Büchi and finite-horizon safety
  run without a table (on demand); the product game does not yet.
- Progress facts enter the product game as one colour each; the Zielonka tree is enumerated
  for at most 20 colours, so automaton sets and facts together are limited to 20.
- Strategies with memory beyond the automaton (generalized Büchi on a Büchi automaton) are not
  returned; translate to a parity or Rabin automaton first.
- Finite runs (co-safe specifications with the good-prefix convention) are not treated here;
  reach-avoid stays with {func}`ddma.reach_avoid`.
