# Specifications

Roadmap milestone MS (specifications and controller synthesis), item MS.1. This page states
the mathematics behind ddma's specification records: specifications over named sets, LTL
formulas and their negation normal form, automata in the HOA format, and the conservative
labelling of partition cells. Solving games on the product of an abstraction with an automaton
is MS.2; which relation kinds carry which specifications to the concrete system is MS.3;
translating formulas into automata with Spot is MS.4. Notation follows the
[Concepts](../getting-started/concepts.md) page; full references are in
`docs/references.bib`.

**Nothing on this page changes a result of ddma today.** Safety and reach-avoid, written as
specifications, label exactly the cells that {func}`ddma.safety` and {func}`ddma.reach_avoid`
are given today (tested in both languages).

## Specifications over named sets

A *specification* is a set of allowed runs (Reissig, Weber, Rungger 2017,
`reissig2017feedback`, Def. VI.1). ddma writes one over *named sets*: a finite set
$\mathsf{AP}$ of atomic propositions, and for each $a \in \mathsf{AP}$ a set
$A_a \subseteq X$. The labelling of a state is

$$L(x) = \{a \in \mathsf{AP} : x \in A_a\},$$

and a state sequence $x(0)\,x(1) \ldots$ satisfies an LTL formula $\varphi$ over
$\mathsf{AP}$ when the word $L(x(0))\,L(x(1)) \ldots \in (2^{\mathsf{AP}})^\omega$ does
(`reissig2017feedback`, Sec. VI-A, with the labelling on states; LTL syntax and semantics:
Baier, Katoen 2008, `baier2008principles`, Def. 5.1 and 5.6). A benchmark already names its
sets (`safe`, `target`, `avoid`, ...), so its specification needs no new data. Sets keep the
core set protocol (membership), so any set with the box tests below can name a proposition.

A specification can also be given directly as an automaton over $2^{\mathsf{AP}}$, which
covers properties that LTL cannot express (`reissig2017feedback`, Sec. VI-A, citing
`baier2008principles`, Remark 5.43). Every solver of MS works on the automaton.

### Formula syntax

ddma reads the syntax of Spot (`duretlutz2026spot`, Sec. 2), so that a formula written for
Spot means the same in ddma:

| operator | Spot spellings read by ddma | meaning (on a word $\sigma$ at position $i$) |
|---|---|---|
| $\top$, $\bot$ | `true`, `1`, `false`, `0` | constants |
| $a$ | `a`, `"any text"` | $x(i) \in A_a$ |
| $\neg$, $\wedge$, $\vee$ | `!` `~`, `&` `&&` `/\`, `\|` `\|\|` `\/` | Boolean connectives |
| $\to$, $\leftrightarrow$, $\oplus$ | `->` `=>` `-->`, `<->` `<=>` `<-->`, `xor` `^` | implication, equivalence, exclusive or |
| $X$, $F$, $G$ | `X`, `F` `<>`, `G` `[]` | next, eventually, always |
| $U$, $R$ | `U`, `R` `V` | until, release (`baier2008principles`, Def. 5.6 and Sec. 5.1.5) |
| $W$, $M$ | `W`, `M` | weak until $\varphi W \psi \equiv (\varphi U \psi) \vee G\varphi$; strong release $\varphi M \psi \equiv \psi U (\varphi \wedge \psi)$ (`duretlutz2026spot`, App. A) |

Priorities, lowest first: $\to$ and $\leftrightarrow$ (right associative), xor, $\vee$,
$\wedge$ (left associative), $U\,W\,M\,R$ (right associative), then the prefix operators
(`duretlutz2026spot`, Sec. 2). As in Spot, `GFa` is $G\,F\,a$; a name that starts with `F`,
`G` or `X` must be quoted unless a digit follows. Spot's PSL and SERE operators and `X[!]`
are not read.

## Negation normal form

A formula is in negation normal form (NNF) when negation stands only in front of
propositions and $\to$, $\leftrightarrow$, $\oplus$ do not occur. ddma uses the *release
positive normal form* of `baier2008principles`, Def. 5.23 (constants, literals $a$ and
$\neg a$, $\wedge$, $\vee$, $X$, $U$, $R$), and keeps the derived positive operators $F$, $G$,
$W$, $M$. Negations are pushed inwards with

$$\neg\neg\varphi \equiv \varphi,\quad \neg(\varphi \wedge \psi) \equiv \neg\varphi \vee \neg\psi,\quad
\neg X\varphi \equiv X\neg\varphi,\quad \neg F\varphi \equiv G\neg\varphi,\quad \neg G\varphi \equiv F\neg\varphi,$$

$$\neg(\varphi U \psi) \equiv \neg\varphi R \neg\psi,\quad \neg(\varphi R \psi) \equiv \neg\varphi U \neg\psi,\quad
\neg(\varphi W \psi) \equiv (\varphi \wedge \neg\psi) U (\neg\varphi \wedge \neg\psi)$$

(`baier2008principles`, Sec. 5.1.5: Example 5.21, the rules after Def. 5.20 and 5.23, and
$\varphi U \psi \equiv \neg(\neg\varphi R \neg\psi)$ on p. 257), and, from the definition of
$M$, $\neg(\varphi M \psi) \equiv \neg\psi R (\neg\varphi \vee \neg\psi)$. Implication,
equivalence and xor are expanded:
$\varphi \to \psi \equiv \neg\varphi \vee \psi$,
$\varphi \leftrightarrow \psi \equiv (\varphi \wedge \psi) \vee (\neg\varphi \wedge \neg\psi)$,
$\varphi \oplus \psi \equiv \neg(\varphi \leftrightarrow \psi)$. For the core operators the
result has linear size (`baier2008principles`, Thm. 5.24); expanding $\leftrightarrow$ and
$\oplus$ copies their arguments, so nested equivalences can grow exponentially. The tests
check equivalence on random formulas and random ultimately periodic words against a direct
fixed-point evaluation.

The *literals* of an NNF formula are the $a$ and $\neg a$ that occur in it, for example
$G\neg\mathit{avoid} \wedge GF\,\mathit{target}$ has the literals $\neg\mathit{avoid}$ and
$\mathit{target}$.

## Conservative labels on cells

An abstraction speaks about cells $X_q$, $q \in Q$, not states. On a cell that straddles the
boundary of $A_a$, neither "$x \in A_a$" nor "$x \notin A_a$" holds for all its states, so a
single label per cell cannot be both sound for $a$ and for $\neg a$. ddma therefore makes each
literal a proposition of its own (the controller-synthesis design of 7 Dec 2026, decision 2)
and labels the closed cells $\overline{X}_q$:

$$a \in L^{\pm}(q) \iff \overline{X}_q \subseteq A_a, \qquad
\neg a \in L^{\pm}(q) \iff \overline{X}_q \cap A_a = \emptyset.$$

On a cell that meets $A_a$ without lying inside it, neither literal holds. This is how
Reissig et al. build their abstract specification in Sec. IX-A of `reissig2017feedback`:
target cells are the cells inside the targets, obstacle cells are the cells meeting the
obstacles, and initial cells are the cells meeting the initial set (the initial set occurs
under a negation in eq. (28), so its literal is $\neg A_0$ and holds on the cells disjoint
from $A_0$).

**Lemma (new, elementary; no published statement found).** Let $\varphi$ be an LTL formula in
NNF over $\mathsf{AP}$, and read it as a *positive* formula $\varphi^{\pm}$ over the
literals, each a proposition of its own. If the cell sequence $q(0)\,q(1) \ldots$ satisfies
$\varphi^{\pm}$ under the labels $L^{\pm}$, then every state sequence with
$x(t) \in X_{q(t)}$ for all $t$ satisfies $\varphi$.

*Proof.* By induction on the structure of $\varphi$ we show, for every sub-formula $\psi$ and
every position $i$: if $(L^{\pm}(q(t)))_t$ satisfies $\psi^{\pm}$ at $i$, then
$(L(x(t)))_t$ satisfies $\psi$ at $i$. Constants are immediate. For a literal $a$:
$a \in L^{\pm}(q(i))$ gives $x(i) \in X_{q(i)} \subseteq \overline{X}_{q(i)} \subseteq A_a$;
for $\neg a$: $\overline{X}_{q(i)} \cap A_a = \emptyset$ gives $x(i) \notin A_a$. The
remaining operators of the NNF ($\wedge$, $\vee$, $X$, $U$, $R$, and $F$, $G$, $W$, $M$ defined
from them without negation) are *monotone*: their semantics
(`baier2008principles`, Def. 5.6 and Sec. 5.1.5) states that $\psi_1 \circ \psi_2$ holds at
$i$ through a condition built only from "$\psi_1$ holds at $j$", "$\psi_2$ holds at $j$",
conjunction, disjunction and quantifiers over positions, never their negation. So if every
position where $\psi_k^{\pm}$ holds on the cells is a position where $\psi_k$ holds on the
states, the same is true of $\psi_1 \circ \psi_2$. $\square$

In the terms of `reissig2017feedback`, Def. VI.2: with the relation $Q = \{(x, q) : x \in X_q\}$,
the set of cell runs that satisfy $\varphi^{\pm}$ under $L^{\pm}$ is an abstract specification
associated with the concrete specification "$\varphi$ holds" (specifications on states only;
the input component is unconstrained).

**Guards of automata (same lemma at one position).** An edge of an automaton carries a Boolean
guard $g$ over $\mathsf{AP}$. Put $g$ in NNF and evaluate it positively over $L^{\pm}(q)$; if
it is true, $g$ holds at every valuation $L(x)$, $x \in X_q$. Hence a run of the automaton
that only takes edges whose guards hold this way on the labelled cell word is also a run on
the word of every state sequence through those cells, with the same edges and so the same
acceptance; this holds for deterministic and nondeterministic automata alike. The evaluation is
conservative, not exact: on a cell that only partly meets $A_a$ the guard $a \vee \neg a$ is
false. The tests check the soundness on random guards against every completion of the
partial valuation.

**The region of cells only partly inside a set** (Anas's addition to decision 2,
7 Dec 2026): $\{q : \overline{X}_q \cap A_a \ne \emptyset,\ \overline{X}_q \not\subseteq A_a\}$,
the cells where neither literal holds. ddma computes it next to the labels **for plots and
diagnostics only**: no game, controller or guarantee reads it.

**Closed cells.** ddma's rectangular cells are half-open (the last one closed), so testing
their closures is conservative: a cell that touches $A_a$ only on a face it does not contain
counts as meeting $A_a$. These are the tests ddma already uses: `cells_inside` for safe and
target sets, `cells_meeting` (closed cells) for obstacles.

**Which sets.** The tests on boxes are exact for a {class}`~ddma.core.Box`, an
{class}`~ddma.core.EmptySet` and a {class}`~ddma.core.FiniteSet`. For a
{class}`~ddma.core.UnionSet`, "meets" is exact and "inside" asks for one member that contains
the whole cell (sound; a cell covered only by several members together counts as partly
inside). Any other set can name a proposition by offering the capability
{class}`~ddma.core.BoxTests` (`boxes_inside`, `boxes_meeting`).

## Automata and the HOA format

ddma stores automata in the Hanoi Omega-Automata format, version 1 (Babiak et al. 2015,
`babiak2015hanoi`; the format document at <https://adl.github.io/hoaf/>), which Spot and
other tools read and write. An automaton has states $0, \ldots, n-1$, initial states, edges
labelled by Boolean guards over $\mathsf{AP}$, and *transition-based* acceptance: a positive
Boolean condition over $\mathrm{Inf}(i)$ and $\mathrm{Fin}(i)$ on acceptance sets of edges
(state acceptance and state labels move to the outgoing edges, as the format document
prescribes). The reader handles the whole grammar: comments, aliases, implicit, state and
transition labels, and universal branching. ddma recognises these acceptance conditions from
their formula: all ($\top$, safety automata), none, Büchi, co-Büchi, generalized (co-)Büchi
and the canonical parity conditions of the format document; anything else is "generic" and
kept as read. It also checks determinism and completeness by enumerating the valuations of
up to 16 propositions.

A co-safe specification is accepted by a finite run; its automaton can be stored as a Büchi
automaton whose accepting edges form an accepting sink. The test file
`tests/data/hoa/sequence.hoa` is such an automaton for "visit `target1`, then `target2`,
never touching `avoid`".

## Specification classes

From the design of 7 Dec 2026; the games come with MS.2 and MS.6, the transfer to the concrete
system with MS.3.

| class | example | automaton | game | source |
|---|---|---|---|---|
| safety | always stay in $S$ | the set itself | safety | `tabuada2009verification`, Def. 6.4, Thm. 6.6 |
| reach-avoid | reach $T$, never touching $O$ on the way | the sets themselves | reachability | `tabuada2009verification`, Thm. 6.10 (avoid states blocking, R-0006); `reissig2017feedback`, eq. (29) |
| co-safe LTL | visit red, then yellow, then green | finite automaton on finite runs | reachability | `belta2017formal`, Def. 2.3, 2.4, Sec. 5.3 |
| safety LTL | never enter $B$ right after $A$ | deterministic automaton of bad prefixes | safety | `baier2008principles`, Sec. 4.2 |
| LTL with a deterministic Büchi automaton | visit $A$ and $B$ again and again | deterministic Büchi | Büchi | `belta2017formal`, Sec. 5.2 |
| full LTL | eventually stay in $B$, ... | deterministic Rabin or parity | Rabin or parity | `belta2017formal`, Sec. 5.1; `baier2008principles`, Def. 10.53 |

## Safety and reach-avoid as specifications

{meth}`TemporalSpecification.safety <ddma.core.TemporalSpecification.safety>` is $G\,\mathit{safe}$;
{meth}`TemporalSpecification.reach_avoid <ddma.core.TemporalSpecification.reach_avoid>` is
$\neg\mathit{avoid}\ U\ (\mathit{target} \wedge \neg\mathit{avoid})$ (ddma's formula for the
problem {func}`ddma.reach_avoid` solves: the target cell itself must be off the obstacles).
Their literals label exactly the masks given to the solvers today: $\mathit{safe}$ is
`cells_inside(safe)`, $\mathit{target} \wedge \neg\mathit{avoid}$ is
`cells_inside(target) & ~cells_meeting(avoid)`, and $\neg\mathit{avoid}$ is
`~cells_meeting(avoid)`. The benchmark records give these views through
{meth}`Specification.temporal <ddma.benchmarks.Specification.temporal>`.

## In code

| | Python ({mod}`ddma.core`) | MATLAB |
|---|---|---|
| read a formula, write it back | {func}`~ddma.core.parse_ltl`, `Formula.to_spot` | `ddma.ltl_parse`, `ddma.ltl_string` |
| negation normal form, literals | `Formula.nnf`, `Formula.literals` | `ddma.ltl_nnf`, `ddma.ltl_literals` |
| propositions; guard values | `Formula.atoms`; `Formula.evaluate` (exact), `Formula.holds` (conservative) | `ddma.ltl_atoms`; `ddma.ltl_evaluate`, `ddma.ltl_holds` |
| read and write HOA | {func}`~ddma.core.read_hoa`, `Automaton.to_hoa` | `ddma.hoa_read`, `ddma.hoa_write` (states 1-based) |
| automaton moves, properties | `Automaton.step`, `step_conservative`, `is_deterministic`, `is_complete` | `ddma.automaton_step`, `ddma.automaton_properties` |
| cell labels, partly-inside region | {func}`~ddma.core.label_cells` → {class}`~ddma.core.CellLabels` (`mask`, `holds`, `partly`) | `ddma.cell_labels` (fields `inside`, `outside`, `partly`), `ddma.label_mask` |
| specification record | {class}`~ddma.core.TemporalSpecification` | `ddma.temporal_specification` |

Python numbers cells in C order, MATLAB in column-major order (as everywhere in ddma).
