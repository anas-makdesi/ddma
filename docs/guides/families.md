# Families of abstractions: yes, no or undecided

One abstraction answers one question badly in two ways: a cell it loses may still be
controllable (its cells are too coarse), and it never tells you so. ddma therefore lets
several abstractions of the same system work together and reports, for every start state,
one of three answers:

| Answer | Meaning | Who may give it |
|---|---|---|
| **yes** | a controller is proven to satisfy the specification from this state | an abstraction whose relation transfers controllers (feedback refinement; alternating simulation with the abstraction on the left) |
| **no** | it is proven that no controller satisfies it from this state, under the conditions the claim states | only an abstraction whose relation transfers the negative answer: the concrete system on the left of an **exact** alternating simulation (a *lower* abstraction), or a two-sided relation |
| **undecided** | neither is proven | everything else |

The rule in the second row was decided with Anas on 2026-12-15: a cell that a grid loses is
*undecided*, not *no*, because a finer grid may win it. Approximate relations
($\varepsilon > 0$) answer yes or undecided, since ddma has no cited negative transfer for
them. Sources: Tabuada 2009, Thms. 6.6 and 6.10 (the fixed points are complete for the
abstraction) and Prop. 8.7 with the roles swapped (the negative transfer); Saoud, Makdesi,
Maghenem, Girard and Arcak 2026, Thm. 2 (upper and lower sparse abstractions as a pair).

## Example: Fig. 4 of Saoud et al. 2026

The vehicle of Sec. VI on $20 \times 14$ cells with 10 inputs: the safe domain of the upper
abstraction is the smaller region and that of the lower abstraction the larger one. States
inside the first are *yes*, states outside the second are *no*, the band between them is
*undecided*. On $280 \times 60$ cells (their Fig. 5) the band almost disappears. (The lower
sparse abstraction itself is not in ddma yet; this figure is listed as not yet reproduced.)

## What ddma offers

| Object | Does |
|---|---|
| {func}`~ddma.core.answer_finite` | solves one finite abstraction (safety or reach-avoid) and turns its winning set into yes and/or no pieces, by what its relation transfers |
| {class}`~ddma.core.Answers` | the answers of any number of pieces on different partitions: `at(x)` per state, `on(P)` per cell, `counts(P)`, `undecided(P)`, `a \| b` to combine; raises {class}`~ddma.core.AnswerConflict` when one state is both yes and no |
| {class}`~ddma.core.FamilyMember`, {class}`~ddma.core.AbstractionFamily` | abstractions with their own cells, relation and period (`steps` base steps per abstract step); `family.answers(spec, masks)` solves all and combines |
| {class}`~ddma.core.FamilyController` | runs the members' controllers: for safety it may switch to any member whose domain contains the state; otherwise the member chosen at the start stays active |
| {func}`~ddma.core.refine_until_decided` | solve, cut the undecided cells ({func}`~ddma.core.split_cells`), solve again, until nothing is undecided or a budget (rounds, cells, seconds) is spent |

```python
from ddma import core


def solve(P):  # build the abstraction(s) on partition P and answer
    T = build_upper(P)  # FiniteTransitions whose states are the cells of P
    rel = core.Relation(
        "feedback_refinement",
        "concrete",
        witness=core.CellMembership(P),
        interface=core.SameInput(),
    )
    g = core.Guarantee(core.RelationHolds(rel), sources=my_sources)
    return core.answer_finite(T, P, "safety", relation=rel, guarantee=g, safe=safe_cells(P))


run = core.refine_until_decided(
    core.AdaptiveBoxPartition.from_box(lo, hi), solve, max_rounds=8, max_cells=100_000
)
run.counts()  # {"yes": ..., "no": ..., "undecided": ...} on the last cells
run.answers.at(x0)  # YES (1), NO (-1) or UNDECIDED (0) per row of x0
[r.n_undecided for r in run.rounds]
```

## Rules

1. **Specifications on cells.** The masks given to a member are its *abstract*
   specification. For a member that answers yes, a cell is safe (or in the target) when all
   its states are; for one that answers no, when some state of it is. Then every cell a
   concrete run visits is safe whenever the run is, so losing the enlarged game still means
   losing the concrete one [elementary].
2. **No only with conditions.** A no carries the claim {class}`~ddma.core.NoController` with
   the relation kind's transfer conditions, e.g. for the lower sparse abstraction of Saoud et
   al. 2026: only controllers whose inputs lie in the abstraction's input set, lower-closed
   specifications.
3. **Answers are kept.** Answers are proven statements about concrete states, so the answers
   of every round of the refine step are kept together: a state decided once stays decided
   [elementary].
4. **Switching between members.** For safety, switching at the end of a held input to any
   member whose domain contains the state keeps the state in the union of the domains
   [elementary]. For reach-avoid, switching can make the closed loop cycle (the coarsest-layer
   rule of Hsu et al. 2018, literature erratum 89), so the member chosen at the start stays
   active; a method that proves a decreasing rank across members (the multi-layer method,
   R-0047) may switch.
5. Which witness: for now a member's relation must be cell membership in its own partition.

## Pitfalls

- Without a member that answers no, refinement keeps cutting cells that truly lose: on
  $x^+ = 2x + u$, $u \in \{-0.5, 0, 0.5\}$, safe set $[-1, 1]$, the yes set reaches the exact
  $[-0.5, 0.5]$, and every round after that only cuts the cells outside it (8 rounds: 523
  cells, 513 undecided). Give a budget.
- `Answers.on(P)` calls a cell yes only when one piece covers it whole; a cell covered by the
  union of several pieces stays undecided there (use `at` for single states).

## Room left

Stochastic layers with their own probability error (van Huijgevoort et al. 2024) and
stochastic refinement (Dutreix and Coogan) come with wave 6: each member already carries its
own guarantee, which is what they need. Witnesses other than cell membership (the order-based
relation of the lower sparse abstraction) come with the thread that builds it.
