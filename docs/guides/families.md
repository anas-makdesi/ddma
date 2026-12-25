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
($\varepsilon > 0$) answer yes or undecided: ddma does not use approximate negative transfers
yet (the registry states one for upper alternating simulations, for a deflated
specification). Sources: the fixed points are complete for the abstraction against every
controller (Tabuada 2009, Prop. 6.5 and Thm. 6.6 for safety; Thm. 6.10 and Grädel et al.
2002, Ch. 2 for reach-avoid), and a concrete controller from $x$ gives an abstract one from
its cell (Tabuada 2009, Prop. 8.7 with the roles swapped, Prop. 6.3 and the paragraph after
Prop. 8.7). Saoud, Makdesi, Maghenem, Girard and Arcak 2026 (Thm. 2 and the text after it)
use upper and lower abstractions as a pair, with their own order-based relations.

A no is about the concrete transition system as modelled: its input set and its period. A
member that holds each input for 2 base steps may lose where the base system wins, so its no
is kept but not counted for the base system; its yes counts (a controller that holds its
inputs is still a controller).

## Example: Fig. 4 of Saoud et al. 2026

The vehicle of Sec. VI on $20 \times 14$ cells with 10 inputs: the safe domain of the upper
abstraction is the smaller region and that of the lower abstraction the larger one. States
inside the first are *yes*, states outside the second are *no*, the band between them is
*undecided*. On $280 \times 60$ cells (their Fig. 5) the upper domain almost reaches the
true maximal safe domain. ddma builds both ({doc}`../methods/saoud2026complete`): on
$20 \times 14$ cells 229 cells are yes, 49 undecided and 2 no, on $280 \times 60$ cells
15,749, 314 and 737, with no wrong answer on 200,000 random states.

```python
from ddma.methods.sparse_monotone import SparsePair

pair = SparsePair(model, grid, inputs, input_box=(U_lo, U_hi))
answers, _, _ = pair.answers(safe_lo, safe_hi)  # yes and no pieces
answers.at(x)  # 1 yes, -1 no, 0 undecided
```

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

## Small cells only where they are needed

A finer grid in one spot means grid lines through the whole space. Take a space of
$10 \times 10 \times 10$ with cells of size 1, where one corner of size
$1 \times 1 \times 1$ needs cells of size 0.1: the grid lines give $19^3 = 6859$ cells,
splitting only that corner gives $999 + 1000 = 1999$. For systems without noise the builders
of finite models take such cells as they take a grid: {func}`~ddma.methods.symbolic.build_abstraction`,
{func}`~ddma.methods.symbolic.build_box_abstraction` (and the methods that call it: mixed
monotone systems, Jacobian bounds, successor oracles, readings with an error) and
{func}`~ddma.core.build_hybrid_abstraction`.

| Cells | Object |
|---|---|
| boxes that are cut one by one | {class}`~ddma.core.AdaptiveBoxPartition` |
| any list of boxes that fill a box without a gap or an overlap, for example from a learned partition | {class}`~ddma.core.BoxPartition` |

The relation is the one of a grid: Reissig, Weber and Rungger 2017 (Def. VIII.3, Thm. VIII.4)
allow a cover by boxes, each with its own centre and radius.

Example: a car that must keep its position and speed in $[-1, 1]$. Every 0.25 time units it
picks one of 5 accelerations in $[-1, 1]$, and the speed is disturbed by up to 0.01.

```python
import numpy as np
import ddma
from ddma import core
from ddma.methods.symbolic import build_box_abstraction

A, B, w = np.array([[1, 0.25], [0, 1]]), np.array([0.25**2 / 2, 0.25]), np.array([0, 0.01])


def image(lo, hi, u):  # the exact box of successors: the entries of A are not negative
    return lo @ A.T + u * B - w, hi @ A.T + u * B + w


def solve(P):
    a = build_box_abstraction(image, core.Box([-1, -1], [1, 1]), np.linspace(-1, 1, 5)[:, None], P)
    safe = np.ones(P.n_cells, bool)
    answers, _ = core.answer_finite(
        core.as_finite(a), P, "safety", relation=a.relation, guarantee=a.guarantee, safe=safe
    )
    return answers, a


start = core.AdaptiveBoxPartition(ddma.RectangularPartition.uniform([-1, -1], [1, 1], [16, 16]))
run = core.refine_until_decided(start, solve, max_rounds=4, split=core.split_near_decided)
run.partition.n_cells  # 646
```

| Cells | Number of cells | Transitions | Area proven safe |
|---|---|---|---|
| grid, $16 \times 16$ | 256 | 6,936 | 2.8125 |
| grid, $128 \times 128$ | 16,384 | 526,602 | 3.6138 |
| every undecided cell cut, 4 rounds ({func}`~ddma.core.split_cells`, the default) | 2,362 | 45,998 | 3.6138 |
| only undecided cells next to decided ones cut, 4 rounds ({func}`~ddma.core.split_near_decided`) | 646 | 14,694 | 3.5776 |

All smallest cells of the last three rows have the same size. Cutting every undecided cell
finds the same states as the full grid here. The second rule is a rule of thumb of ddma (no
claim that it finds the same set): it leaves large cells that lose anyway uncut, and it can
stop short of what the full grid proves. Refining only where it is needed is an old idea; Li
and Liu 2021 (IEEE TAC 66(3), 1199-1206) do it for reach-and-stay with interval computations.
Each round builds the finite model again from the start.

## The multi-layered and lazy methods on the family

Both methods keep their own algorithms and give exactly the results they gave before (the
tests compare the family forms with them state by state); they now also speak the family's
language.

| Method | Answers | Family form | Refine step |
|---|---|---|---|
| multi-layered (Hsu et al. 2018, {doc}`../methods/hsu2018multilayered`) | yes on the domain of the multi-layered controller (`MultiLayerController.answers`); refused for the coarsest-layer choice in reach-avoid when its cycle check fails (erratum 89) | `MultiLayerAbstraction.family(system)`: one member per layer, coarsest first, layer $k$ holding its input for $2^k$ base steps; `MultiLayerController.family_controller()`: the same inputs and holding times through {class}`~ddma.core.FamilyController` (safety: first layer whose domain holds the state, i.e. the coarsest; reach-avoid: by rank, with the method's joint guarantee) | `refine_multilayer`: the finest grid halved everywhere (the layers must stay uniform and nested), the same base period |
| lazy monotone (Ivanova et al. 2022, {doc}`../methods/ivanova2022lazy`) | yes on the domain of the maximal safety controller (`MonotoneSafetyResult.answers`), about $p \circ f$ | `LazyMonotoneSafety.member()`: the box abstraction as a member; the shared fixed point gives the same domain (Prop. 8) | `refine_lazy_monotone`: the grid intervals under undecided cells halved ({func}`~ddma.core.split_grid`; a product grid cannot cut single cells) |

Neither method answers no: both are feedback refinements, so a lost cell may be won on a
finer grid. Each round of the refine step is the method's own result on its grid, and the
yes answers of all rounds are kept. On the tests' examples: the lazy method on a monotone
linear system, from $6 \times 6$ cells in 4 rounds, 26, 61, 204 and 551 cells yes (36, 96,
288, 780 cells); the multi-layered safety example (2 layers, $8 \times 8$ cells in 3
rounds) 56 of 64, 224 of 256 and 896 of 1,024 cells yes, the rest being the unsafe notch
itself, which only a member that answers no could close (see *Pitfalls*). The lazy
method's answers are about the projected system $p \circ f$ on the grid box, the sparse pair's
about $f$ on $\downarrow G$, so those two are not combined. To pair the lazy method with the
lower abstraction on one system, use
{meth}`SparsePair.lazy_answers <ddma.methods.sparse_monotone.SparsePair.lazy_answers>`: it
reads the lazy domain through the order relation of Saoud et al. 2026 (Thm. 2 with each cell
owning its upper face), so its yes pieces are about $f$ on $\downarrow G$ too and combine with
the lower abstraction's no pieces ({doc}`../methods/saoud2026complete`).

## Rules

1. **Specifications on cells.** The masks given to a member are its *abstract*
   specification:

   | Mask | member that answers yes (inner) | member that answers no (outer) |
   |---|---|---|
   | `safe`, `target` | cells whose states all are | cells with some state that is |
   | `avoid` | cells with some state that is | cells whose states all are |

   With the outer masks every cell a concrete run visits is safe (a target cell, not an
   avoid cell) whenever the concrete state is, so losing the enlarged game still means
   losing the concrete one [elementary]. A two-sided member answers both and needs both:
   the inner masks as usual and the outer ones as `outer={...}` (the same masks when the
   concrete sets are unions of cells). Mixing up the directions gives wrong no answers.
2. **No only with conditions.** A no carries the claim {class}`~ddma.core.NoController` with
   the relation kind's transfer conditions, or the method's own when it proves more: the
   lower sparse abstraction of Saoud et al. 2026 rules out every controller of the system for
   a lower-closed safe set (R-0077, new).
3. **Answers are kept.** Answers are proven statements about concrete states, so the answers
   of every round of the refine step are kept together: a state decided once stays decided
   [elementary].
4. **Switching between members.** For safety, switching at the end of a held input to any
   member whose domain contains the state keeps the state in the union of the domains
   [elementary]; this needs memoryless member controllers guaranteed from every state of
   their domains, and holds at the instants each member's guarantee states. For
   reach-avoid, switching can make the closed loop cycle (the coarsest-layer rule of Hsu et
   al. 2018, literature erratum 89), so the member chosen at the start stays active. A
   method that synthesises the members together and proves more gives the family
   controller a *joint* guarantee (`guarantee=`), which replaces the members' own; only
   with it may the controller switch by rank (`switching="rank"`: the member whose cell was
   won first), as the multi-layered method does (R-0047).
5. Which witness: a member's relation must be cell membership in its own partition, or a
   witness that contains it ({class}`~ddma.core.CornerOrder`, the order relation of the sparse
   abstractions: per-cell answers only read which cell a state is in).

## Pitfalls

- Without a member that answers no, refinement keeps cutting cells that truly lose: on
  $x^+ = 2x + u$, $u \in \{-0.5, 0, 0.5\}$, safe set $[-1, 1]$, the yes set reaches the exact
  $[-0.5, 0.5]$, and every round after that only cuts the cells outside it (from 8 cells, 8
  rounds: 523 cells, 513 undecided). Give a budget.
- `Answers.on(P)` calls a cell yes only when one piece covers it whole; a cell covered by the
  union of several pieces stays undecided there (use `at` for single states).

## Room left

Stochastic layers with their own probability error (van Huijgevoort et al. 2024) and
stochastic refinement (Dutreix and Coogan) come with wave 6: each member already carries its
own guarantee, which is what they need. Order-based witnesses beyond the sparse
abstractions' corner order, and reach-avoid for the sparse pair, are not built yet.
