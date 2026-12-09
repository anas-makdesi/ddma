# Games and omega-regular synthesis

Roadmap milestone MS (specifications and controller synthesis). This page states the
mathematics behind {mod}`ddma.games` (two-player games with Emerson-Lei winning conditions)
and {mod}`ddma.omega_synthesis` (the product of a finite abstraction with a deterministic
automaton, and the controller it gives). Specifications, automata and cell labels are on the
[Specifications](specifications.md) page; notation follows the
[Concepts](../getting-started/concepts.md) page; full references are in `docs/references.bib`.

First user: the traffic case study of Coogan and Arcak 2015, Sec. 5.2 (a Rabin condition,
[method page](../methods/coogan2015.md)). The same solver covers Büchi, co-Büchi, parity and
Streett conditions, so it is also the solver for the Büchi patrolling problem of Reissig et
al. 2017, Sec. IX-A (roadmap MS.6, not reproduced yet).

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
Muller games below apply (`zielonka1998`, `dziembowski1997memory`, both with colours on
vertices). Colours on edges are the vertex-coloured game on the arena where every edge is
subdivided by a new vertex carrying the edge's colours [elementary]; ddma never builds that
arena, the attractors below treat an edge as that vertex.

A vertex without outgoing edges loses for its owner (a blocked controller has failed). ddma
removes these vertices, with everything the other player can force into them, before solving.

**Attractor.** $\mathrm{Attr}_p(T)$, for a set $T$ of vertices (and edges), is the set of
vertices from which player $p$ can force the play into $T$: the least set containing $T$ and
every vertex of $p$ with an edge into it and every vertex of the opponent with all edges into
it (`gradel2002automata`, Ch. 2). Its complement is a *trap* for $p$: player $p$ cannot
leave it, the opponent may. {func}`ddma.games.attractor` computes it with one counter per
vertex, in time linear in the number of edges, and returns for each of $p$'s vertices an edge
that moves closer to $T$ (the attractor strategy).

## Zielonka tree and the recursive algorithm

**Zielonka tree** (`dziembowski1997memory`, Def. 2, after `zielonka1998`). The root is the set
$C$ of all colours of the condition, labelled with its winner (who wins when
$\mathrm{Inf} = C$). The children of a node with set $C$ are the *maximal* subsets of $C$ whose
winner differs from the winner of $C$, each with its own subtree. By maximality, a set
$S \subseteq C$ contained in no child has the winner of $C$ [elementary].
{func}`ddma.games.zielonka_tree` builds it by enumerating subsets (up to 20 colours).

**Algorithm** ({func}`ddma.games.solve_emerson_lei`; the McNaughton-Zielonka recursion over
the Zielonka tree, `zielonka1998`). To solve a game whose colours lie in the set $C$ of a node
won by player $s$ (opponent $o$):

1. if the node is a leaf, $s$ wins every vertex;
2. otherwise, for each child $D$: let $T$ be $s$'s attractor to the edges with a colour outside
   $D$; solve the subgame on the vertices outside $T$, without those edges, at node $D$
   (outside $T$, player $s$ cannot leave and the opponent avoids the removed edges, so the
   subgame is a game); if $o$ wins some vertices $W$ there, remove $\mathrm{Attr}_o(W)$ from
   the game, add it to $o$'s region, and start the round again;
3. when no child gives $o$ a vertex, $s$ wins all remaining vertices.

**Strategies.** Player $o$'s strategy is positional: on each removed $\mathrm{Attr}_o(W)$ the
attractor strategy into $W$, on $W$ the subgame's strategy. Player $s$'s is positional when the
node has exactly one child $D$: on $T$ the attractor strategy to a colour outside $D$, elsewhere
the subgame's strategy (a play that sees a colour outside $D$ infinitely often has an
$\mathrm{Inf}$ contained in $C$ but not in $D$, won by $s$; otherwise it stays in the subgame
from some point on). With several children player $s$ needs memory. ddma returns a positional
strategy for a player when every node won by that player has at most one child; this is
exactly when that player never needs memory: `dziembowski1997memory`, Thms. 6 and 14 (the memory
needed is the number of leaves of the subtree that keeps one child at each node of the
opponent and all children at the player's own nodes). Rabin conditions, hence Büchi, co-Büchi
and parity, need no memory for player 0 (`dziembowski1997memory`, remark after Thm. 6, citing
earlier work). Generalized Büchi needs memory: ddma then reports the winning regions without
a strategy, and the automaton should carry the memory instead (a deterministic parity or
Rabin automaton).

Tested in `tests/test_games.py` against brute force on random arenas (every vertex where a
player has a positional winning strategy is in that player's region; the regions partition
the vertices; the returned strategies win), for Büchi, co-Büchi, Rabin, parity, Streett and
generalized Büchi conditions.

## Product with a deterministic automaton

{func}`ddma.omega_synthesis.product_game`. The abstraction has cells $q$, abstract inputs $p$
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
(`gradel2002automata`, Ch. 1-2; for abstractions `belta2017formal`, Ch. 5 and
`reissig2017feedback`, Sec. IX-A), with the environment resolving what conservative labels do
not decide. A play is won by player 0 iff the automaton's run on the letters taken is
accepting [elementary].

## The controller and why it works

{func}`ddma.omega_synthesis.synthesize_omega` returns an
{class}`~ddma.omega_synthesis.OmegaController`: the winning controller vertices and a positional
strategy $(q, s) \mapsto p$ on them. On the concrete system it runs with the automaton state
as memory: read the cell $q$ of $x_t$ (any cell containing it, a quantizer), apply $u_p$, update
$s$ with the letter of $(x_t, p)$.

Argument (each step cited; the composition is elementary): (i) the abstraction is related to the
concrete system by a feedback refinement relation (for the grid abstractions of ddma, $x$ is
related to the cells containing it; for the traffic example, Coogan and Arcak 2015, Thm. 2 with
`reissig2017feedback`, Def. V.2, as on the [method page](../methods/coogan2015.md)); (ii) the
controller of the product, restricted to its winning region, is a controller of the abstraction
with memory that enforces the abstract specification from every winning cell (it wins the
game, and every concrete letter is a valuation the environment could pick: conservative labels,
labelling lemma on the [Specifications](specifications.md) page; input propositions exact);
(iii) composed with the quantizer it enforces the specification on the concrete system from
every state whose cell is winning with the initial automaton state (`reissig2017feedback`,
Thm. VI.3, which allows dynamic controllers, Def. IV.2, and asks the controller to solve the
problem from all abstract states it is defined on). The specification is a set of infinite
traces here: every enabled pair keeps the state in the abstraction's domain, so a concrete
trajectory never stops.

This argument is not yet a ddma guarantee record: which relation kinds carry which
specification classes, with guarantee records, is roadmap MS.3.

## Limits and next steps

- Python (NumPy) only; the C++ kernel and MATLAB parity are open (roadmap MS.2, MS.6).
- The product is built explicitly: (cells x automaton states x inputs) vertices, transitions x
  automaton states edges. 3,600 cells x 16 states: about 12 s.
- Strategies with memory beyond the automaton (generalized Büchi on a Büchi automaton) are not
  returned; translate to a parity or Rabin automaton first.
- Finite runs (co-safe specifications with the good-prefix convention) are not treated here;
  reach-avoid stays with {func}`ddma.reach_avoid`.
