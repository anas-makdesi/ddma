# Bisimulation learning for programs with choices (Abate et al. 2025)

**Source:** `abate2025branching` (Abate, Giacobbe, Micheletti and Schnitzer, "Branching Bisimulation
Learning", CAV 2025), read in full as arXiv:2504.12246v2 on 2026-12-23; the version of the publisher
(LNCS 15934) was compared on the same day: same Thm. 3, Cor. 1 and Sec. 6, but no appendix, so the tables exist
only on arXiv. The authors' files (doi:10.5281/zenodo.15313537, CC BY 4.0) were read and not run.
Theory register: [R-0122](../theory/R-0122.md). It extends
{doc}`abate2024bisimulation </methods/abate2024bisimulation>` from one to several next states.
**Code:** {mod}`ddma.methods.branching_bisimulation`, {mod}`ddma.synthesis.ctl_star`;
reproduction `reproductions/cav2025_abate.py`; tests `tests/test_branching_bisimulation.py`,
`tests/test_ctl_star.py`. Needs the solver Z3 (`demoura2008z3`): `pip install "ddma[smt]"`.

Catalogue entry #115 (wave 8).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the method answers questions about a program on integers whose
  choices nobody controls, and every benchmark of the harness has real states and a controller or a
  one-step image to compute.

## System class

A program on $S \subseteq \mathbb{Z}^n$ with finitely many possible next states $\sigma_1(x), \dots, \sigma_k(x)$, any of
which can occur at every step, and finitely many propositions given by predicates on the state. $S$ may
be infinite. The steps stay in $S$ (proven first). With products of variables Z3 may fail to decide,
and ddma then says so.

## Method

1. **Classes** $f$: the propositions of the state, then a small decision tree with affine tests for
   each set of propositions (Sec. 6).
2. **Quotient** (Def. 3): an edge $c \to d$ if some state of $c$ can step to $d$; an edge $c \to c$ if one can
   stay in $c$ for ever.
3. **Conditions** (Thm. 3, in the form of R-0122, item 2): for every edge $c \to d$ an affine function
   $h_{cd} \ge 0$, so that each state of $c$ can step to $d$, or can step inside $c$ to a smaller value of $h_{cd}$.
   Without an edge $c \to c$, a function $h_{cc} \ge 0$ falls at every step inside $c$.
4. **Loop** (Sec. 5.1): Z3 chooses the parameters from sampled states and then looks for a state that
   breaks the conditions; that state becomes a sample. No such state: proven.

{func}`~ddma.methods.branching_bisimulation.learn_branching_bisimulation` returns the result. `check`
decides a formula of CTL* without "next" on the quotient, for example `AG (request -> E F served)`
(`A`: every run, `E`: some run, `G`: always, `F`: at some time).
{func}`~ddma.synthesis.ctl_star.check_ctl_star` does this for any finite graph.

## Guarantee

For every run from a state there is a run from each other state of its class that visits the same
classes in the same order; only the number of steps in each class may differ (Def. 4). So program and
quotient satisfy the same formulas of CTL* without "next" (Thm. 1), and a formula holds from all states of
a class or from none. With `strong=True` every step is counted and "next" is allowed. The proof is over all
integers, without overflow, and trusts Z3. `check_pairs` also proves the source's conditions as printed.

**Example.** A number $x > 0$ goes one up or one down; at $x \le 0$ it stays. Two classes: $x \le 0$, and $x > 0$ with
an edge to $x \le 0$ ($h(x) = x$ falls when it goes down) and an edge to itself (it can go up for ever).
From $x = 5$, "some run ends" is true and "every run ends" is false.

## Complexity

The number of states does not matter; the number and the shape of the classes do. There is one unknown
function for each pair of classes. One set of propositions that needs up to six classes takes
seconds; ten were not found within about two minutes. The search need not end.

## Reproduction (`reproductions/cav2025_abate.py`)

**Example (Figs. 4 and 5).** The three classes and four edges of the paper, and "some run ends, and some run
goes on for ever" holds exactly in the middle class.

**Tables 3, 4 and 5.** The tables print times and no answers. ddma proves the answer of every printed
formula for the authors' C programs and all integer starting values allowed there, with two exceptions: one formula of P25 to P27 (below), and
three misprinted formulas of Table 5 about variables that P5 to P7 do not have
(`reproductions/expected/cav2025_abate.txt` lists them). Some of them:

| program | formula | answer |
|---|---|---|
| term-loop-nd ($x$ moves away from 0, for $x > 1$ by choice) | F(G $x \le 1$ or G $x \ge -1$) | yes, from every start |
| the same | some run always has $x > 1$ or $x < -1$ | depends on the start: yes exactly outside $[-1, 1]$ |
| term-loop-nd-y | $x < y$ implies: every run ends | yes |
| P4 | $n = 1$ at some time | no: a run can wait for ever |
| P23 | always possible to reach $w = 1$ again | no |
| two robots (three versions) | robot 1 past the crossing implies: never a clash | yes |

The entries "oot" (out of time) for term-loop-nd-y (Table 4) and P4 (Table 3) come from two kinds of ranking
templates: one function for all classes in Table 4, one per class in Table 3. The authors' result file says for both
that no parameters exist, not that time ran out. ddma solves both programs (8 and 27 classes). The finite versions of Table 5 are not built: the answers are for
unbounded variables.

**Tables 1 and 2** (one next state). The answers are those of the method of 2024 for all 12 programs and all six
values of $r$.

Not reproduced (`docs/REPRODUCTION.md`): the columns of nuXmv, Ultimate, CPAChecker and T2, all printed
times, and for P25 to P27 the formula "some run always has: $c = 5$ later, or $c > 5$ for ever and in the end
$r > 5$ for ever". It needs ten classes with the same propositions, and the search did not find them within 110 s. For the other
formulas of these programs the trees were given one more quantity by hand, the number of steps still to come.

## Known issues in the source

In the paper:

- Table 1 prints 2500 states for $r = 100$; the rule $r \cdot 2.5\,r$ of the other rows gives 25,000.
- Table 3 prints for P6 a formula about $r$ and $a$, and Table 5 prints for P5, P6 and P7 formulas about $a$ and $r$. These programs
  have the variables $i, p, s, u$ only. For P6 ddma takes the formula of the authors' file `P6.ltl`: $p < i$ implies F G $u = 1$.

In the authors' files (read, not run):

- **Eleven of the programs differ between the C files and the Python file** (P25 to P27 counted once), and the times printed for the method
  belong to the Python file, while Ultimate got the C files.
  - P3: $r$ stays 0 in C and switches between 0 and 1 in Python (also in `P3.smv`). "Whenever $a = 1$, some run reaches $r = 1$" is
    false in C and true in Python.
  - P18: $x \le 2$ goes up in both choices in C, and can stay in Python. "Some run reaches a state from which some run keeps
    $x < 1$" is false from every start in C, and true from $x < 1$ in Python.
  - P6 and P7: in C one choice leaves $s$ and $u$ as they are. Python has instead a choice that sets $u = 1$, and every choice sets
    $s = 1$. For P6, "on every run $s = 1$ at some time, or $u \neq 1$ at all times from some time on" is false in C (from
    $s = 0$, $u = 1$ nothing need ever change) and true from every start in Python. For P7, "whenever $s = 1$, some run
    reaches $u = 1$" is false in C (from $s = 1$, $u = 0$, $i \ge p$) and true in Python.
  - P4: $r$ uses the new $n$ in C, the old $n$ in Python.
  - quadratic-nd ends at $x < 0$ in C and at $x \le 0$ in Python; cubic-nd and nlr-cond-nd have other bounds and another
    polynomial.
  - P25 (also used for P26 and P27) and P28: see the next point. The two robots: see below.
- **In P25 to P28 the Python file loses a step.** There the new values of $c$ and $r$ are
  overwritten with the old ones, so $c$ and $r$ never change; in the C files they do. Example for P26:
  $c = 6$, $r = 0$, $cs = 6$. "$c > 5$ and $r \le 5$ at all times on every run" is false for the C file (six steps make
  $r = 6$) and true for the Python file.
- **Trees that do not separate the formulas' propositions.** The paper asks for the propositions at the top
  of the tree. For P17 the top test is $x \le 5$, while the formulas speak of $x \ge 1$ and $x \le 1$. Two classes, $x \le 5$ and
  $x > 5$, meet all conditions, and 0 and 2 share a class, but "$x \le 1$ implies always $x \le 1$" is false at 0 (it can go
  up) and true at 2. So this quotient cannot answer the formula. The tests for P1 to P4 ($n \ge 0$, $r < a$), P5 to P7
  ($p < i$) and the two robots ($x_1 \ge 1$) are missing too. For P19 and P20 the
  top test is $x \le 1$, and the formulas also ask $x \ge 1$ and $x < 1$; P18, P21, P24, P25, P28,
  term-loop-nd-2 and term-loop-nd-y have gaps of the same kind.
- **No lower bound on ranking functions**, as in the files of 2024: the paper asks for one (Sec. 6),
  the code does not. On all integers this accepts false statements (R-0122, item 4).
- **One index is wrong in the ranking template with a function per class** (`h_brn_expl` in `shared/template.py`): the
  list holds two weight vectors per class, and the code takes entries $c$ and $c + 1$ instead of $2c$ and $2c + 1$. So neighbouring
  classes share weights. This makes the template weaker, not wrong, and may be why P4 has no solution there (a guess).
- An answer "unknown" of Z3 to the verifier counts as "no counterexample".
- **`two-robots-actions.c`**: the step is $1 + n \bmod 3$ for a random integer $n$. In C the remainder of a negative number is
  negative, so a robot can also stand still or go back: from $(2, 0)$ with $n = -2$ twice to $(0, 0)$, a clash. "$x_1 \ge 1$ implies
  never a clash" is false for this file. The Python file has the steps 1, 2 and 4, used here.
- Several entries "out of time" for T2 in Table 4 are crashes of T2 (signal 11) in the authors'
  result file.

## Deviations from the source

- **One state at a time, one function per edge** (R-0122, item 2); the source uses pairs of states and one
  affine function of both.
- **A lower bound** $h_{cd}(x) \ge 0$ where the function is used (R-0122, item 4).
- **Edges are part of the search**, and proven with the classes.
- **Templates found by the search.** Their first size is guessed from a finite part of the program around zero
  (R-0122, item 6, with unexplored states at rest); the proof does not use the guess. The authors write one tree per
  program by hand.
- **Integer parameters in growing ranges**, fresh starts of the solver when it takes long, and more from each
  counterexample, as for {doc}`abate2024bisimulation </methods/abate2024bisimulation>`.

## Literature note

The eight papers that cite the source (OpenAlex, 2026-12-23) were checked by abstract (one has none); none
extends or corrects this method.
